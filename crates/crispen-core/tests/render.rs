//! Behavior of the reference renderer through the public API.

use crispen_core::color::perceptual::{describe, describe_key};
use crispen_core::color::transfer::decode_rgb;
use crispen_core::color::{Aces1Peak, Aces2Limit, ColorSpace, Transfer};
use crispen_core::engine::cpu;
use crispen_core::engine::plan::{
    EffectCall, EffectError, EffectHost, EffectInput, NoEffects, Plan, plan,
};
use crispen_core::grade::graph::Effect;
use crispen_core::grade::*;
use crispen_core::*;

fn ramp() -> Image {
    Image::from_fn(64, 48, |x, y| {
        let (u, v) = (x as f32 / 63.0, y as f32 / 47.0);
        [
            u,
            v * 0.9 + 0.1 * ((x / 3 + y / 3) % 2) as f32,
            1.0 - u,
            1.0,
        ]
    })
}

fn render_with(
    g: &NodeGraph,
    src: &Image,
    space: ColorSpace,
    out: &OutputTransform,
    view: View,
) -> Image {
    render_to(g, src, space, Some(out), view)
}

/// In and out in the timeline's own signal.
fn working(g: &NodeGraph, src: &Image) -> Image {
    render_to(g, src, ColorSpace::DAVINCI, None, View::Final)
}

fn render_to(
    g: &NodeGraph,
    src: &Image,
    space: ColorSpace,
    out: Option<&OutputTransform>,
    view: View,
) -> Image {
    let unused = OutputTransform::default();
    let luts = LutLibrary::default();
    let size = [src.width, src.height];
    let rq = RenderRequest {
        reach: &[],
        graphs: &[g],
        luts: &luts,
        source_size: size,
        output_size: size,
        source_space: space,
        timeline: ColorSpace::DAVINCI,
        output: out.unwrap_or(&unused),
        output_lut: None,
        dead: &[],
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame: 0,
        view,
        frames: 1,
        keep_timeline: out.is_none(),
    };
    cpu::render(&plan(&rq).unwrap(), src)
}

fn srgb(g: &NodeGraph, src: &Image) -> Image {
    render_with(
        g,
        src,
        ColorSpace::SRGB,
        &OutputTransform::default(),
        View::Final,
    )
}

fn max_error(a: &Image, b: &Image) -> f32 {
    let d = a
        .pixels
        .iter()
        .zip(&b.pixels)
        .flat_map(|(p, q)| (0..3).map(|c| (p[c] - q[c]).abs()));
    d.fold(0.0, f32::max)
}

fn edited(f: impl FnOnce(&mut Corrector)) -> NodeGraph {
    let mut g = NodeGraph::default();
    f(g.corrector_mut(1).unwrap());
    g
}

#[test]
fn an_ungraded_srgb_picture_is_reproduced_to_well_under_one_code_value() {
    let src = ramp();
    let out = srgb(&NodeGraph::default(), &src);
    assert!(
        max_error(&src, &out) < 0.1 / 255.0,
        "{}",
        max_error(&src, &out)
    );
}

#[test]
fn every_tool_at_neutral_is_identity_and_every_tool_acts() {
    let src = ramp();
    let base = srgb(&NodeGraph::default(), &src);
    let edits: Vec<(&str, Box<dyn FnOnce(&mut Corrector)>)> = vec![
        ("lift", Box::new(|c| c.primaries.lift.master = 0.1)),
        ("lift r", Box::new(|c| c.primaries.lift.r = 0.1)),
        ("gamma", Box::new(|c| c.primaries.gamma.master = 1.3)),
        ("gain", Box::new(|c| c.primaries.gain.b = 0.8)),
        ("offset", Box::new(|c| c.primaries.offset.g = 0.05)),
        ("y gain", Box::new(|c| c.primaries.gain.y = 1.1)),
        ("temperature", Box::new(|c| c.primaries.temperature = 800.0)),
        ("contrast", Box::new(|c| c.primaries.contrast = 1.3)),
        ("shadows", Box::new(|c| c.primaries.shadows = 0.5)),
        ("highlights", Box::new(|c| c.primaries.highlights = -0.8)),
        ("saturation", Box::new(|c| c.primaries.saturation = 0.5)),
        ("boost", Box::new(|c| c.primaries.color_boost = 0.5)),
        ("hue", Box::new(|c| c.primaries.hue = 20.0)),
        (
            "midtone detail",
            Box::new(|c| c.primaries.midtone_detail = 0.8),
        ),
        ("log wheels", Box::new(|c| c.log_wheels.midtone.r = 0.05)),
        ("hdr", Box::new(|c| c.hdr.light.exposure = 0.5)),
        ("mixer", Box::new(|c| c.mixer.red = [0.8, 0.2, 0.0])),
        (
            "curves",
            Box::new(|c| c.curves.master = Curve::new([[0.0, 0.0], [0.4, 0.5], [1.0, 1.0]])),
        ),
        (
            "hue vs hue",
            Box::new(|c| c.hue_curves.hue_vs_hue = Curve::new([[0.1, 0.05], [0.6, 0.0]])),
        ),
        (
            "lum vs sat",
            Box::new(|c| c.hue_curves.lum_vs_sat = Curve::new([[0.0, 0.0], [1.0, 1.0]])),
        ),
        (
            "sat vs lum",
            Box::new(|c| c.hue_curves.sat_vs_lum = Curve::new([[0.0, 1.0], [1.0, 0.5]])),
        ),
        (
            "warper",
            Box::new(|c| {
                c.warper.points.push(WarpPoint {
                    hue: 11,
                    sat: 3,
                    dx: 0.2,
                    dy: 0.1,
                    lum: 0.0,
                })
            }),
        ),
        (
            "warper pin",
            Box::new(|c| {
                c.warper.pins.push(WarpPin {
                    x: 0.1,
                    dx: 0.1,
                    ..Default::default()
                })
            }),
        ),
        ("slice", Box::new(|c| c.slice.blue.density = 0.8)),
        ("blur", Box::new(|c| c.blur.blur = [0.05; 3])),
        ("sharpen", Box::new(|c| c.blur.sharpen = 1.0)),
        (
            "glow",
            Box::new(|c| (c.glow.amount, c.glow.threshold) = (0.5, 0.0)),
        ),
        ("grain", Box::new(|c| c.grain.amount = 0.1)),
        ("richness", Box::new(|c| c.film.richness = 0.5)),
        ("skin of film", Box::new(|c| c.film.skin = 0.5)),
        ("bleach bypass", Box::new(|c| c.film.bleach_bypass = 0.5)),
        ("fade", Box::new(|c| c.film.fade = 0.5)),
        ("split tone", Box::new(|c| c.film.split_tone = 0.5)),
        ("vignette", Box::new(|c| c.film.vignette = 1.0)),
        ("weave", Box::new(|c| c.film.weave = 1.0)),
        (
            "noise reduction",
            Box::new(|c| c.noise_reduction.luma = 0.8),
        ),
    ];
    for (name, edit) in edits {
        let out = srgb(&edited(edit), &src);
        assert!(
            out.pixels.iter().flatten().all(|v| v.is_finite()),
            "{name} made NaN"
        );
        assert!(max_error(&base, &out) > 2.0 / 255.0, "{name} did nothing");
    }
}

#[test]
fn a_film_look_keeps_what_it_should() {
    let tl = ColorSpace::DAVINCI;
    let grade = |edit: &dyn Fn(&mut FilmLook), px: [f32; 3]| {
        let src = Image::from_pixels(1, 1, vec![[px[0], px[1], px[2], 1.0]]).unwrap();
        let out = OutputTransform {
            space: tl,
            ..Default::default()
        };
        let g = edited(|c| edit(&mut c.film));
        let [r, g, b, _] = render_with(&g, &src, tl, &out, View::Final).at(0, 0);
        [r, g, b]
    };
    let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 2e-5);
    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let mid = tl.transfer.encode(0.18);
    for grey in [0.0, 0.2, mid, 0.6, 0.9] {
        // Color tools leave grey alone.
        let rich = grade(&|f| f.richness = 1.0, [grey; 3]);
        assert!(near(rich, [grey; 3]), "{grey}: {rich:?}");
        // Tints do not change how bright it is.
        let tinted = grade(&|f| f.split_tone = 1.0, [grey; 3]);
        assert!((luma(tinted) - grey).abs() < 1e-4, "{grey}: {tinted:?}");
    }
    let all = |f: &mut FilmLook| (f.bleach_bypass, f.split_tone, f.fade) = (1.0, 1.0, 1.0);
    assert!(near(grade(&all, [mid; 3]), [mid; 3]));
    let warm = grade(&|f| f.split_tone = 1.0, [0.8; 3]);
    let cold = grade(&|f| f.split_tone = 1.0, [0.12; 3]);
    assert!(warm[0] > warm[2] && cold[0] < cold[2]);
    // A richer color is darker, and its strongest channel stays.
    let red = [0.6, 0.45, 0.4];
    let rich = grade(&|f| f.richness = 1.0, red);
    assert!((rich[0] - red[0]).abs() < 1e-5 && rich[1] < red[1] && rich[2] < red[2]);
    // Skin gets rosier and paler or more golden and stronger.
    let skin = [0.55, 0.49, 0.45];
    let hue = |[r, g, b]: [f32; 3]| (g - b) / (r - b);
    let rosy = grade(&|f| f.skin = 1.0, skin);
    let golden = grade(&|f| f.skin = -1.0, skin);
    assert!(luma(rosy) > luma(skin) + 0.01 && luma(golden) < luma(skin) - 0.005);
    assert!(
        hue(rosy) < hue(skin) && hue(golden) > hue(skin),
        "{rosy:?} {golden:?}"
    );
    let range = |c: [f32; 3]| c[0] - c[2];
    assert!(range(rosy) < range(skin) && range(golden) > range(skin));
    // Greys, yellow, green, blue and magenta stay.
    for other in [
        [0.4; 3],
        [0.5, 0.5, 0.3],
        [0.3, 0.5, 0.35],
        [0.3, 0.4, 0.5],
        [0.5, 0.3, 0.45],
    ] {
        assert!(near(grade(&|f| f.skin = 1.0, other), other), "{other:?}");
    }
    // Tones keep their order, however strong it is.
    let strong = |f: &mut FilmLook| {
        all(f);
        f.richness = 1.0;
    };
    let ramp: Vec<_> = (0..=100)
        .map(|i| grade(&strong, [i as f32 / 100.0; 3])[1])
        .collect();
    assert!(ramp.windows(2).all(|w| w[1] >= w[0] - 1e-5), "{ramp:?}");
}

#[test]
fn lift_moves_black_and_holds_white() {
    let g = edited(|c| (c.primaries.lift.master, c.primaries.lum_mix) = (0.1, 0.0));
    let out = |v: f32| {
        let src = Image::from_pixels(1, 1, vec![[v, v, v, 1.0]]).unwrap();
        let tl = ColorSpace::DAVINCI;
        render_with(
            &g,
            &src,
            tl,
            &OutputTransform {
                space: tl,
                ..Default::default()
            },
            View::Final,
        )
        .at(0, 0)[0]
    };
    assert!((out(0.0) - 0.1).abs() < 1e-5);
    assert!((out(1.0) - 1.0).abs() < 1e-5);
}

#[test]
fn balance_with_lum_mix_keeps_luma() {
    let g = edited(|c| c.primaries.gain.r = 1.3);
    let tl = ColorSpace::DAVINCI;
    let src = Image::from_pixels(1, 1, vec![[0.4, 0.4, 0.4, 1.0]]).unwrap();
    let o = render_with(
        &g,
        &src,
        tl,
        &OutputTransform {
            space: tl,
            ..Default::default()
        },
        View::Final,
    )
    .at(0, 0);
    let y = 0.2126 * o[0] + 0.7152 * o[1] + 0.0722 * o[2];
    assert!((y - 0.4).abs() < 1e-5 && o[0] > 0.45, "{o:?}");
}

#[test]
fn scene_highlights_are_rolled_off_rather_than_clipped() {
    let level = |v: f32| {
        let src = Image::from_pixels(1, 1, vec![[v, v, v, 1.0]]).unwrap();
        let o = OutputTransform::default();
        render_with(
            &NodeGraph::default(),
            &src,
            ColorSpace::ACESCG,
            &o,
            View::Final,
        )
        .at(0, 0)[1]
    };
    assert!(level(1.0) < level(4.0) && level(4.0) < level(16.0) && level(16.0) < 1.0);
    // Mid grey renders to 10 cd/m², sRGB code 0.349.
    assert!((level(0.18) - 0.349).abs() < 0.004, "{}", level(0.18));
}

#[test]
fn aces_sdr_reference_grey() {
    // SDR 100-nit ODT: scene 0.18 lands at 10 % of peak before surround adjustment.
    let src = Image::from_pixels(1, 1, vec![[0.18, 0.18, 0.18, 1.0]]).unwrap();
    let o = OutputTransform {
        space: "rec709".parse().unwrap(),
        tone_map: ToneMap::Aces1 {
            peak: Aces1Peak::SdrVideo,
        },
        ..Default::default()
    };
    let v = render_with(
        &NodeGraph::default(),
        &src,
        ColorSpace::ACESCG,
        &o,
        View::Final,
    )
    .at(0, 0);
    assert!(
        (v[0] - v[2]).abs() < 1e-3 && (v[1] - 0.390).abs() < 0.01,
        "{v:?}"
    );
}

#[test]
fn a_window_limits_the_grade_and_an_outside_node_gets_the_rest() {
    let src = Image::from_fn(100, 100, |_, _| [0.5, 0.5, 0.5, 1.0]);
    let mut g = edited(|c| {
        c.primaries.gain.master = 1.2;
        c.windows.push(Window {
            shape: WindowShape::Circle { softness: 0.02 },
            ..Default::default()
        });
    });
    let out = srgb(&g, &src);
    assert!(out.at(50, 50)[0] > 0.6);
    assert!((out.at(2, 2)[0] - 0.5).abs() < 1e-3);

    let outside = g.add_outside(1).unwrap();
    g.corrector_mut(outside).unwrap().primaries.gain.master = 0.8;
    let both = srgb(&g, &src);
    assert!((both.at(50, 50)[0] - out.at(50, 50)[0]).abs() < 1e-3);
    assert!(both.at(2, 2)[0] < 0.4);
}

#[test]
fn a_drawn_window_is_soft_by_another_width_inside_than_outside() {
    // Black to white by the window's strength, from its left edge at x = 50.
    let edge = |shape: serde_json::Value| {
        let src = Image::from_fn(200, 200, |_, _| [0.0, 0.0, 0.0, 1.0]);
        let g = edited(|c| {
            c.primaries.offset.master = 0.5;
            c.windows.push(Window {
                shape: serde_json::from_value(shape).unwrap(),
                ..Default::default()
            });
        });
        let out = srgb(&g, &src);
        let full = out.at(100, 100)[0];
        [30, 39, 49, 50, 55, 60, 70].map(|x| out.at(x, 100)[0] / full)
    };
    let corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    let both = edge(serde_json::json!({"kind": "polygon", "points": corners, "softness": 0.1}));
    // Half of 0.1 of 200 lines on each side.
    assert_eq!((both[1], both[5]), (0.0, 1.0), "{both:?}");
    let points = corners.map(|[x, y]| [x, y, 0, 0, 0, 0]);
    let sides = edge(serde_json::json!(
        {"kind": "curve", "points": points, "softness": 0.0, "inside": 0.2}
    ));
    assert_eq!(sides[..3], [0.0; 3], "{sides:?}");
    assert!(sides[3] > 0.2 && sides[3] < both[3], "{sides:?}");
    assert!(sides[4] < both[4] && sides[5] < 0.99, "{sides:?}");
    assert_eq!(sides[6], 1.0);
}

#[test]
fn a_window_stays_the_same_when_it_becomes_a_curve() {
    let src = Image::from_fn(200, 200, |_, _| [0.5, 0.5, 0.5, 1.0]);
    let picture = |shape: &WindowShape| {
        let g = edited(|c| {
            c.primaries.saturation = 0.5;
            c.primaries.gain.master = 1.3;
            c.windows.push(Window {
                shape: shape.clone(),
                size: [0.3, 0.3],
                rotation: 20.0,
                ..Default::default()
            });
        });
        srgb(&g, &src)
    };
    let points = vec![[-1.0, -1.0], [1.0, -0.5], [0.4, 1.0]];
    for shape in [
        WindowShape::Circle { softness: 0.04 },
        WindowShape::Linear { softness: [0.0; 4] },
        WindowShape::Polygon {
            points,
            softness: 0.1,
            inside: 0.02,
        },
    ] {
        let (before, after) = (picture(&shape), picture(&shape.as_curve().unwrap()));
        for y in 0..200 {
            for x in 0..200 {
                let (a, b) = (before.at(x, y)[0], after.at(x, y)[0]);
                assert!((a - b).abs() < 0.03, "{shape:?} at {x}, {y}: {a} and {b}");
            }
        }
    }
    assert!(WindowShape::Gradient { softness: 0.1 }.as_curve().is_none());
}

#[test]
fn hsl_qualifier_isolates_a_hue() {
    let src = Image::from_fn(3, 1, |x, _| {
        [
            [0.8, 0.2, 0.2, 1.0],
            [0.2, 0.7, 0.2, 1.0],
            [0.5, 0.5, 0.5, 1.0],
        ][x as usize]
    });
    let g = edited(|c| {
        c.qualifier.enabled = true;
        (c.qualifier.hue_center, c.qualifier.hue_width) = (describe_key([0.8, 0.2, 0.2])[0], 0.12);
        c.qualifier.saturation.low = 0.15;
        c.primaries.saturation = 0.0;
    });
    let matte = render_with(
        &g,
        &src,
        ColorSpace::SRGB,
        &OutputTransform::default(),
        View::Matte { graph: 0, node: 1 },
    );
    assert_eq!(
        [matte.at(0, 0)[0], matte.at(1, 0)[0], matte.at(2, 0)[0]],
        [1.0, 0.0, 0.0]
    );
}

#[test]
fn matte_finesse_works_on_shapes() {
    // A disc with a hole, a speck beside it, and noise below.
    let src = Image::from_fn(100, 100, |x, y| {
        let near = |cx: f32, cy: f32, r: f32| (x as f32 - cx).hypot(y as f32 - cy) < r;
        let v = if y >= 70 {
            [0.35, 0.65][((x * 7 + y * 5) % 3 % 2) as usize]
        } else {
            (near(35.0, 35.0, 20.0) && !near(35.0, 35.0, 2.0) || near(80.0, 35.0, 2.0)) as u8 as f32
        };
        [v, v, v, 1.0]
    });
    let matte = |set: &dyn Fn(&mut MatteFinesse)| {
        let g = edited(|c| {
            c.qualifier.enabled = true;
            c.qualifier.mode = QualifierMode::Rgb;
            (c.qualifier.red.low, c.qualifier.red.low_soft) = (0.5, 1.0);
            set(&mut c.qualifier.finesse);
        });
        let out = OutputTransform::default();
        let view = View::Matte { graph: 0, node: 1 };
        render_with(&g, &src, ColorSpace::DAVINCI, &out, view)
    };
    let width = |m: &Image, dx: i32, dy: i32| {
        let on = |i: &i32| m.at((35 + i * dx) as u32, (35 + i * dy) as u32)[0] > 0.5;
        // Above and to the left of the hole, away from the noise.
        (-30..-3).filter(on).count() as i32
    };
    let marks = |m: &Image| [m.at(35, 35)[0], m.at(80, 35)[0]].map(|v| v > 0.5);
    let plain = matte(&|_| {});
    assert_eq!(marks(&plain), [false, true]);
    let opened = matte(&|f| f.open_close = -0.04);
    let closed = matte(&|f| f.open_close = 0.04);
    assert_eq!(marks(&opened), [false, false]);
    assert_eq!(marks(&closed), [true, true]);
    assert_eq!(width(&closed, 1, 0), width(&plain, 1, 0));
    // Growing keeps a disc round.
    let grown = matte(&|f| f.shrink_grow = 0.1);
    let added = [(1, 0), (0, 1), (1, 1)].map(|(x, y)| width(&grown, x, y) - width(&plain, x, y));
    assert_eq!(added, [10, 10, 7]);
    // Noise goes, edges stay.
    let calm = matte(&|f| f.denoise = 1.0);
    let spread = |m: &Image| {
        let row = (20..80).map(|x| m.at(x, 88)[0]);
        row.clone().fold(0.0, f32::max) - row.fold(1.0, f32::min)
    };
    assert!(spread(&calm) < spread(&plain) * 0.4, "{}", spread(&calm));
    assert!(calm.at(20, 35)[0] > 0.9 && calm.at(12, 35)[0] < 0.1);
}

#[test]
fn growing_has_the_shape_of_resolve() {
    // One white pixel, grown by 27.
    let src = Image::from_fn(81, 540, |x, y| {
        let v = ((x, y) == (40, 270)) as u8 as f32;
        [v, v, v, 1.0]
    });
    let g = edited(|c| {
        c.qualifier.enabled = true;
        c.qualifier.mode = QualifierMode::Rgb;
        (c.qualifier.red.low, c.qualifier.red.low_soft) = (0.5, 1.0);
        c.qualifier.finesse.shrink_grow = 0.05;
    });
    let out = OutputTransform::default();
    let view = View::Matte { graph: 0, node: 1 };
    let m = render_with(&g, &src, ColorSpace::DAVINCI, &out, view);
    // How far DaVinci Resolve reaches to the right, from the middle row down.
    let reach = [
        27, 26, 26, 26, 25, 25, 25, 24, 24, 24, 23, 23, 23, 22, 22, 22, 21, 20, 19, 18, 17, 16, 15,
    ];
    for (row, reach) in reach.into_iter().enumerate() {
        let on = |x: &u32| m.at(*x, 270 + row as u32)[0] > 0.5;
        assert_eq!((40..81).filter(on).count(), reach + 1, "row {row}");
    }
}

#[test]
fn strong_cleaning_removes_specks_and_holes() {
    // A speck far from a block, and a hole in it.
    let src = Image::from_fn(1280, 720, |x, y| {
        let on = ((20..50).contains(&x) && (5..35).contains(&y)) != ((x, y) == (30, 20));
        let v = if on || (x, y) == (8, 200) { 1.0 } else { 0.0 };
        [v, v, v, 1.0]
    });
    let matte = |clean: f32| {
        let g = edited(|c| {
            c.qualifier.enabled = true;
            c.qualifier.mode = QualifierMode::Rgb;
            (c.qualifier.red.low, c.qualifier.red.low_soft) = (0.3, 0.1);
            let f = &mut c.qualifier.finesse;
            (f.clean_black, f.clean_white) = (clean, clean);
        });
        let out = OutputTransform::default();
        let view = View::Matte { graph: 0, node: 1 };
        render_with(&g, &src, ColorSpace::DAVINCI, &out, view)
    };
    let marks =
        |m: &Image| [(8, 200), (30, 20), (20, 5), (49, 34)].map(|(x, y)| m.at(x, y)[0] > 0.5);
    assert_eq!(marks(&matte(0.1)), [true, false, true, true]);
    assert_eq!(marks(&matte(0.5)), [false, true, true, true]);
}

#[test]
fn matte_filters_use_the_picture() {
    // Thin dark strands in front of a bright wall, with noise.
    let strand = |x: u32| x > 60 && x % 9 < 2;
    let noise = |x: u32, y: u32| ((x * 7919 + y * 104_729) % 97) as f32 / 97.0 - 0.5;
    let picture = Image::from_fn(120, 80, |x, y| {
        let v = if x <= 40 || strand(x) { 0.2 } else { 0.7 };
        let v = v + 0.12 * noise(x, y);
        [v, v * 0.9, v * 0.8, 1.0]
    });
    let matte = |set: &dyn Fn(&mut MatteFinesse)| {
        let g = edited(|c| {
            c.qualifier.enabled = true;
            c.qualifier.mode = QualifierMode::Rgb;
            (c.qualifier.red.low, c.qualifier.red.low_soft) = (0.55, 0.5);
            set(&mut c.qualifier.finesse);
        });
        let out = OutputTransform::default();
        let view = View::Matte { graph: 0, node: 1 };
        render_with(&g, &picture, ColorSpace::DAVINCI, &out, view)
    };
    // How far apart strands and wall are, and how uneven the wall.
    let apart = |m: &Image| {
        let row = |on: bool| (64..110).filter(move |x| strand(*x) == on);
        let mean = |on: bool| row(on).map(|x| m.at(x, 40)[0]).sum::<f32>() / row(on).count() as f32;
        mean(false) - mean(true)
    };
    let uneven = |m: &Image| {
        let v = (10..70).map(|y| m.at(50, y)[0]);
        v.clone().fold(0.0, f32::max) - v.fold(1.0, f32::min)
    };
    let soft = matte(&|f| f.blur = 0.015);
    let fitted = matte(&|f| (f.blur, f.edge_fit) = (0.015, 1.0));
    assert!(apart(&soft) < 0.45, "{}", apart(&soft));
    assert!(apart(&fitted) > 0.45, "{}", apart(&fitted));
    // An edge that was blurred gets steeper again.
    let edge = |m: &Image| m.at(42, 40)[0] - m.at(38, 40)[0];
    let wide = matte(&|f| f.blur = 0.02);
    let back = matte(&|f| (f.blur, f.edge_fit) = (0.02, 1.0));
    assert!(
        edge(&wide) < 0.7 && edge(&back) > edge(&wide) + 0.08,
        "{} {}",
        edge(&wide),
        edge(&back)
    );

    let plain = matte(&|_| {});
    // Away from edges; around them, noise stays.
    let calm = matte(&|f| f.pre_filter = 0.2);
    assert!(
        uneven(&calm) < uneven(&plain) * 0.7,
        "{} {}",
        uneven(&calm),
        uneven(&plain)
    );
    assert!(apart(&calm) > apart(&plain) * 0.95);
}

#[test]
fn a_node_selects_in_the_picture_before_its_own_cleaning() {
    let noise = |x: u32, y: u32| ((x * 7919 + y * 104_729) % 97) as f32 / 97.0 - 0.5;
    let picture = Image::from_fn(120, 80, |x, y| {
        let v = 0.5 + 0.1 * noise(x, y);
        [v, v * 0.9, v * 0.8, 1.0]
    });
    let render = |luma: f32, cleanup: &dyn Fn(&mut MatteFinesse), view| {
        let g = edited(|c| {
            c.qualifier.enabled = true;
            c.qualifier.mode = QualifierMode::Rgb;
            (c.qualifier.red.low, c.qualifier.red.low_soft) = (0.55, 0.1);
            c.noise_reduction.luma = luma;
            cleanup(&mut c.qualifier.finesse);
        });
        let out = OutputTransform::default();
        render_with(&g, &picture, ColorSpace::DAVINCI, &out, view)
    };
    let cleanups: [&dyn Fn(&mut MatteFinesse); 7] = [
        &|_| {},
        &|f| f.pre_filter = 0.3,
        &|f| f.denoise = 0.1,
        &|f| f.clean_white = 0.2,
        &|f| f.midtone = 0.5,
        &|f| f.post_filter = 0.3,
        &|f| (f.blur, f.edge_fit) = (0.02, 0.5),
    ];
    for (i, cleanup) in cleanups.into_iter().enumerate() {
        let apart = |view| {
            let [a, b] = [0.0, 1.0].map(|luma| render(luma, cleanup, view));
            let pairs = a.pixels.iter().zip(&b.pixels);
            pairs.map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0, f32::max)
        };
        let key = apart(View::Matte { graph: 0, node: 1 });
        assert!(key < 1e-6, "{i}: {key}");
        // The noise reduction does something where there is a key.
        assert!(i > 0 || apart(View::Final) > 1e-3);
    }
}

#[test]
fn shadows_brighten_areas_and_keep_their_texture() {
    // Fine stripes on a dark area beside a bright one.
    let stripe = |x: u32| if x % 4 < 2 { 0.03 } else { -0.03 };
    let picture = Image::from_fn(200, 100, |x, _| {
        let v = if x < 100 { 0.2 + stripe(x) } else { 0.7 };
        [v, v, v, 1.0]
    });
    let lifted = |reach: f32| {
        let g = edited(|c| (c.primaries.shadows, c.primaries.tone_reach) = (1.0, reach));
        srgb(&g, &picture)
    };
    let contrast = |m: &Image| (m.at(49, 50)[0] - m.at(50, 50)[0]).abs();
    let (areas, pixels) = (lifted(0.03), lifted(0.0));
    assert!(contrast(&areas) > contrast(&picture) * 1.5);
    assert!(contrast(&areas) > contrast(&pixels) * 1.2);
    // The bright area stays as it would be alone, up to the edge.
    let light = pixels.at(150, 50)[0];
    for x in [102, 150] {
        assert!((areas.at(x, 50)[0] - light).abs() < 0.02);
    }
}

#[test]
fn parallel_mix_adds_changes_and_layer_uses_the_top_key() {
    let src = Image::from_fn(8, 8, |_, _| [0.4, 0.4, 0.4, 1.0]);
    let mut g = edited(|c| c.primaries.offset.master = 0.1);
    let b = g.add_parallel(1).unwrap();
    g.corrector_mut(b).unwrap().primaries.offset.master = -0.1;
    assert!((srgb(&g, &src).at(4, 4)[0] - 0.4).abs() < 2e-3);
    // Two nodes in one branch, and a third branch: what they do adds up, just as
    // one node with all of it.
    let offset = |g: &mut NodeGraph, n, v| {
        g.corrector_mut(n).unwrap().primaries.offset.master = v;
    };
    let c = g.add_parallel(1).unwrap();
    offset(&mut g, b, 0.05);
    offset(&mut g, c, -0.04);
    let d = g.insert_after(c, Corrector::default()).unwrap();
    offset(&mut g, d, 0.02);
    let once = edited(|c| c.primaries.offset.master = 0.1 + 0.05 - 0.04 + 0.02);
    let (many, once) = (srgb(&g, &src).at(4, 4), srgb(&once, &src).at(4, 4));
    assert!((many[0] - once[0]).abs() < 1e-4, "{many:?} {once:?}");

    let mut g = edited(|c| c.primaries.offset.master = 0.1);
    let top = g.add_layer(1).unwrap();
    let only_top = {
        let mut t = g.clone();
        t.corrector_mut(1).unwrap().primaries.offset.master = 0.0;
        srgb(&t, &src).at(4, 4)
    };
    assert_eq!(srgb(&g, &src).at(4, 4), only_top);
    g.corrector_mut(top).unwrap().key.gain = 0.0;
    assert!(srgb(&g, &src).at(4, 4)[0] > 0.45);
}

#[test]
fn point_only_grades_run_in_one_pass() {
    let mut g = edited(|c| c.primaries.contrast = 1.2);
    for _ in 0..10 {
        g.append(Corrector {
            primaries: Primaries {
                saturation: 1.1,
                ..Default::default()
            },
            ..Default::default()
        });
    }
    let luts = LutLibrary::default();
    let out = OutputTransform::default();
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&g],
        luts: &luts,
        source_size: [64, 64],
        output_size: [64, 64],
        source_space: ColorSpace::SRGB,
        timeline: ColorSpace::DAVINCI,
        output: &out,
        output_lut: None,
        dead: &[],
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame: 0,
        view: View::Final,
        frames: 1,
        keep_timeline: false,
    };
    assert_eq!(plan(&rq).unwrap().passes.len(), 1);
}

#[test]
fn alpha_survives_grading() {
    let src = Image::from_fn(4, 4, |x, _| [0.5, 0.4, 0.3, x as f32 / 3.0]);
    let out = srgb(&edited(|c| c.primaries.gain.master = 1.1), &src);
    assert_eq!(out.at(1, 0)[3], src.at(1, 0)[3]);
}

/// A textured background panning by `pan` pixels a frame behind a hard-edged
/// square that moves the other way.
fn moving(frame: i32, pan: f32, noise: f32) -> Image {
    Image::from_fn(240, 136, |x, y| {
        let u = x as f32 + pan * frame as f32;
        let v = y as f32;
        let mut c = 0.4
            + 0.1 * (u * 0.21).sin() * (v * 0.17).cos()
            + 0.05 * ((u * 0.61 + v * 0.43).sin() + (u * 0.37 - v * 0.52).sin());
        let left = 150.0 - 4.0 * frame as f32;
        if (left..left + 40.0).contains(&(x as f32)) && (50..90).contains(&y) {
            c = 0.75;
        }
        let hash = |k: u32| {
            let mut h = x
                .wrapping_mul(374_761_393)
                .wrapping_add(y.wrapping_mul(668_265_263))
                .wrapping_add((frame as u32).wrapping_mul(2_246_822_519))
                .wrapping_add(k.wrapping_mul(3_266_489_917));
            h = (h ^ (h >> 15)).wrapping_mul(2_246_822_519);
            h = (h ^ (h >> 13)).wrapping_mul(3_266_489_917);
            (h ^ (h >> 16)) as f32 / u32::MAX as f32
        };
        // Three uniform values make a passable normal distribution.
        let n = |c: u32| (hash(c) + hash(c + 3) + hash(c + 6) - 1.5) * 2.0 * noise;
        [c + n(0), c + n(1), c + n(2), 1.0]
    })
}

#[test]
fn flicker_goes_and_steady_changes_stay() {
    let mut g = NodeGraph::default();
    g.corrector_mut(1).unwrap().repair.flicker = 1.0;
    let t = ColorSpace::DAVINCI.transfer;
    // The light of a frame: flicker, stronger on the left, times a slow fade.
    let picture = |frame: u32, flicker: f32, fade: f32| {
        let mut i = moving(frame as i32, 2.0, 0.0);
        let k = [
            0.9, -0.6, 0.2, -1.0, 0.8, 1.0, -0.7, 0.5, -0.9, 0.3, -0.2, 0.7, -0.8,
        ];
        for (n, p) in i.pixels.iter_mut().enumerate() {
            let side = 1.0 - 0.5 * (n % 240) as f32 / 240.0;
            let light = (k[frame as usize] * flicker * side + fade * frame as f32).exp2();
            for v in &mut p[..3] {
                *v = t.encode(t.decode(*v) * light);
            }
        }
        i
    };
    let mean = |i: &Image, half: u32| {
        let xs = half * 120..half * 120 + 120;
        let all = xs.flat_map(|x| (0..136).map(move |y| (x, y)));
        all.map(|(x, y)| i.at(x, y)[1]).sum::<f32>() / (120.0 * 136.0)
    };
    let render = |frame, flicker, fade| {
        let rq = RenderRequest {
            reach: &[],
            graphs: &[&g],
            luts: &LutLibrary::default(),
            source_size: [240, 136],
            output_size: [240, 136],
            source_space: ColorSpace::DAVINCI,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &Default::default(),
            masks: &NoMasks,
            frame,
            frames: 13,
            view: View::Final,
            keep_timeline: true,
        };
        let p = plan(&rq).unwrap();
        let frames: Vec<Image> = (p.sources.iter())
            .map(|s| picture(s.frame, flicker, fade))
            .collect();
        cpu::render_with(&p, &frames.iter().collect::<Vec<_>>(), &mut NoEffects).unwrap()
    };
    for half in 0..2 {
        // How much neighbouring frames differ beyond what the scene does.
        let jumps = |get: &dyn Fn(u32) -> Image| {
            let off = |f| mean(&get(f), half) - mean(&picture(f, 0.0, 0.0), half);
            (4..8).map(|f| (off(f + 1) - off(f)).abs()).sum::<f32>()
        };
        let (before, after) = (
            jumps(&|f| picture(f, 0.2, 0.0)),
            jumps(&|f| render(f, 0.2, 0.0)),
        );
        assert!(after < 0.3 * before, "{half}: {after} of {before}");
    }
    let (kept, fade) = (render(6, 0.0, 0.1), picture(6, 0.0, 0.1));
    assert!(
        max_error(&kept, &fade) < 0.01,
        "{}",
        max_error(&kept, &fade)
    );
}

#[test]
fn neural_noise_reduction_sees_the_frames_around() {
    let frames_seen = |frame, frames| {
        let mut g = NodeGraph::default();
        g.corrector_mut(1).unwrap().noise_reduction.ai = 0.4;
        let rq = RenderRequest {
            reach: &[],
            graphs: &[&g],
            luts: &LutLibrary::default(),
            source_size: [64, 36],
            output_size: [64, 36],
            source_space: ColorSpace::SRGB,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &Default::default(),
            masks: &NoMasks,
            frame,
            frames,
            view: View::Final,
            keep_timeline: true,
        };
        let p = plan(&rq).unwrap();
        let others = p.effects[0].others.iter().map(|o| o.0);
        std::iter::once(frame).chain(others).collect::<Vec<_>>()
    };
    // Its own frame comes first. Time runs backwards beyond the ends.
    assert_eq!(frames_seen(5, 11), [5, 3, 4, 6, 7]);
    assert_eq!(frames_seen(0, 11), [0, 2, 1, 1, 2]);
    assert_eq!(frames_seen(10, 11), [10, 8, 9, 9, 8]);
    assert_eq!(frames_seen(1, 3), [1, 1, 0, 2, 1]);
    // A still has no other frames.
    assert_eq!(frames_seen(0, 1), [0]);
}

#[test]
fn temporal_noise_reduction_cleans_moving_pictures_without_ghosts() {
    let mut g = NodeGraph::default();
    let nr = &mut g.corrector_mut(1).unwrap().noise_reduction;
    (nr.temporal_frames, nr.temporal_luma, nr.temporal_chroma) = (2, 0.7, 0.7);
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&g],
        luts: &LutLibrary::default(),
        source_size: [240, 136],
        output_size: [240, 136],
        source_space: ColorSpace::DAVINCI,
        timeline: ColorSpace::DAVINCI,
        output: &OutputTransform::default(),
        output_lut: None,
        dead: &[],
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame: 5,
        frames: 11,
        view: View::Final,
        keep_timeline: true,
    };
    let p = plan(&rq).unwrap();
    let mut wanted: Vec<u32> = p.sources.iter().map(|s| s.frame).collect();
    assert_eq!(wanted[0], 5);
    wanted.sort();
    assert_eq!(wanted, [3, 4, 5, 6, 7]);
    for pan in [0.0, 3.0, 7.4] {
        let clean = moving(5, pan, 0.0);
        let frames: Vec<Image> = p
            .sources
            .iter()
            .map(|s| moving(s.frame as i32, pan, 0.02))
            .collect();
        let out = cpu::render_with(&p, &frames.iter().collect::<Vec<_>>(), &mut NoEffects).unwrap();
        // Root mean square error over a region.
        let rms = |i: &Image, xs: std::ops::Range<u32>, ys: std::ops::Range<u32>| {
            let mut sum = (0.0f64, 0);
            for y in ys {
                for x in xs.clone() {
                    let (a, b) = (i.at(x, y), clean.at(x, y));
                    for c in 0..3 {
                        sum.0 += ((a[c] - b[c]) as f64).powi(2);
                        sum.1 += 1;
                    }
                }
            }
            (sum.0 / sum.1 as f64).sqrt()
        };
        let all = (16..224, 8..128);
        let (before, after) = (
            rms(&frames[0], all.0.clone(), all.1.clone()),
            rms(&out, all.0, all.1),
        );
        // Around the square's edges, where a ghost would show.
        let (edge_before, edge_after) = (
            rms(&frames[0], 115..180, 40..100),
            rms(&out, 115..180, 40..100),
        );
        eprintln!(
            "pan {pan}: noise {before:.4} to {after:.4}, at edges {edge_before:.4} to {edge_after:.4}"
        );
        assert!(after < before * 0.62, "pan {pan}: {before} to {after}");
        assert!(
            edge_after < edge_before * 0.75,
            "pan {pan}: {edge_before} to {edge_after}"
        );
    }
}

#[test]
fn a_clip_without_neighbours_needs_only_its_frame() {
    let mut g = NodeGraph::default();
    g.corrector_mut(1).unwrap().noise_reduction.temporal_frames = 3;
    let src = moving(0, 0.0, 0.02);
    let a = render_with(
        &g,
        &src,
        ColorSpace::SRGB,
        &OutputTransform::default(),
        View::Final,
    );
    assert!(max_error(&a, &srgb(&NodeGraph::default(), &src)) < 1e-4);
}

#[test]
fn effects_run_in_the_graph_on_the_timeline_signal() {
    struct Invert(Vec<(String, u32)>);
    impl EffectHost for Invert {
        fn run(&mut self, call: &EffectCall, i: EffectInput) -> Result<Image, EffectError> {
            let mut i = i.picture;
            self.0.push((call.kind.name().to_owned(), call.frame));
            for p in &mut i.pixels {
                *p = [1.0 - p[0], 1.0 - p[1], 1.0 - p[2], p[3]];
            }
            Ok(i)
        }
    }
    let mut g = NodeGraph::default();
    let effect = |n: &str| Effect {
        plugin: n.into(),
        ..Default::default()
    };
    let a = g.insert_effect(1, effect("a")).unwrap();
    g.insert_effect(a, effect("b")).unwrap();
    let src = moving(0, 0.0, 0.0);
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&g],
        luts: &LutLibrary::default(),
        source_size: [240, 136],
        output_size: [240, 136],
        source_space: ColorSpace::SRGB,
        timeline: ColorSpace::DAVINCI,
        output: &OutputTransform::default(),
        output_lut: None,
        dead: &[],
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame: 0,
        frames: 1,
        view: View::Final,
        keep_timeline: false,
    };
    let mut host = Invert(Vec::new());
    let p = plan(&rq).unwrap();
    let out = cpu::render_with(&p, &[&src], &mut host).unwrap();
    assert_eq!(host.0, [("a".to_owned(), 0), ("b".to_owned(), 0)]);
    // Inverted twice, the picture is back.
    assert!(max_error(&out, &srgb(&NodeGraph::default(), &src)) < 1e-3);
    let refused = cpu::render_with(&p, &[&src], &mut NoEffects);
    assert_eq!(refused.unwrap_err().plugin, "a");
}

/// Grey with fine texture, and a reddish disc whose edge is sharper than a mask.
fn disc_scene() -> (Image, impl Fn(u32, u32) -> f32) {
    let inside = |x: u32, y: u32| {
        let d = (x as f32 + 0.5 - 480.0).hypot(y as f32 + 0.5 - 270.0);
        (120.0 - d + 0.5).clamp(0.0, 1.0)
    };
    let image = Image::from_fn(960, 540, |x, y| {
        let t = 0.03 * ((x / 2 + y / 3) % 2) as f32;
        let k = inside(x, y);
        let c = [[0.35, 0.36, 0.38], [0.6, 0.35, 0.3]];
        let v = |i: usize| c[0][i] + (c[1][i] - c[0][i]) * k + t;
        [v(0), v(1), v(2), 1.0]
    });
    (image, inside)
}

/// What a model delivers: the disc in coarse steps, placed slightly wrong.
struct CoarseDisc;

impl MaskSource for CoarseDisc {
    fn mask(&self, id: &str, frame: u32) -> Option<Mask> {
        let n = mask::MASK_SIZE;
        let values: Vec<f32> = (0..n * n)
            .map(|i| {
                let x = ((i % n) as f32 + 1.0) * 960.0 / n as f32 - 480.0;
                let y = ((i / n) as f32 + 0.8) * 540.0 / n as f32 - 270.0;
                (x.hypot(y) < 120.0) as u8 as f32
            })
            .collect();
        (id == "disc" && frame == 0).then(|| Mask::new(&values))
    }
}

#[test]
fn an_object_mask_follows_the_edges_of_the_picture() {
    let (src, inside) = disc_scene();
    let mut g = NodeGraph::default();
    let c = g.corrector_mut(1).unwrap();
    c.primaries.gain.master = 1.5;
    c.object.mask = "disc".into();
    let matte = |g: &NodeGraph, frame| {
        let rq = RenderRequest {
            reach: &[],
            graphs: &[g],
            luts: &LutLibrary::default(),
            source_size: [960, 540],
            output_size: [960, 540],
            source_space: ColorSpace::SRGB,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &Default::default(),
            masks: &CoarseDisc,
            frame,
            view: View::Matte { graph: 0, node: 1 },
            frames: 2,
            keep_timeline: false,
        };
        cpu::render(&plan(&rq).unwrap(), &src)
    };
    let error = |m: &Image, sign: f32, base: f32| {
        let mut wrong = 0.0;
        for y in 0..540 {
            for x in 0..960 {
                wrong += (m.at(x, y)[0] - (base + sign * inside(x, y))).abs();
            }
        }
        // As the width of a band along the disc's edge, in pixels.
        wrong / (std::f32::consts::TAU * 120.0)
    };
    let fitted = error(&matte(&g, 0), 1.0, 0.0);
    assert!(fitted < 0.5, "off by {fitted} pixels");

    // A frame without an outline is left alone, whether or not it is inverted.
    let empty = |m: Image| m.pixels.iter().all(|p| p[0] == 0.0);
    assert!(empty(matte(&g, 1)));
    g.corrector_mut(1).unwrap().object.invert = true;
    assert!(empty(matte(&g, 1)));
    let inverted = error(&matte(&g, 0), -1.0, 1.0);
    assert!(inverted < 0.5, "off by {inverted} pixels");
}

/// An outline of a rectangle in the middle of the picture.
struct Middle;

impl MaskSource for Middle {
    fn mask(&self, _: &str, _: u32) -> Option<Mask> {
        let n = mask::MASK_SIZE;
        let near = |i: usize| ((i as f32 + 0.5) / n as f32 - 0.5).abs() < 0.2;
        let values: Vec<f32> = (0..n * n)
            .map(|i| (near(i % n) && near(i / n)) as u8 as f32)
            .collect();
        Some(Mask::new(&values))
    }
}

/// An outline that lies these parts of the picture away from all borders.
struct Inset(usize);

impl MaskSource for Inset {
    fn mask(&self, _: &str, _: u32) -> Option<Mask> {
        let n = mask::MASK_SIZE;
        let on = |i: usize| (self.0..n - self.0).contains(&i);
        let values: Vec<f32> = (0..n * n)
            .map(|i| (on(i % n) && on(i / n)) as u8 as f32)
            .collect();
        Some(Mask::new(&values))
    }
}

#[test]
fn an_outline_that_almost_reaches_the_border_does_so() {
    // The same color everywhere, so that the outline alone tells.
    let src = Image::from_fn(1024, 1024, |_, _| [0.3, 0.35, 0.4, 1.0]);
    let mut g = NodeGraph::default();
    g.corrector_mut(1).unwrap().object.mask = "inset".into();
    let matte = |src: &Image, by: usize| {
        let rq = RenderRequest {
            reach: &[],
            graphs: &[&g],
            luts: &LutLibrary::default(),
            source_size: [1024, 1024],
            output_size: [1024, 1024],
            source_space: ColorSpace::SRGB,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &Default::default(),
            masks: &Inset(by),
            frame: 0,
            view: View::Matte { graph: 0, node: 1 },
            frames: 1,
            keep_timeline: false,
        };
        cpu::render(&plan(&rq).unwrap(), src)
    };
    let places = [
        [0, 0],
        [512, 0],
        [512, 1023],
        [0, 512],
        [1023, 512],
        [1023, 1023],
    ];
    for by in [0, 1, 2, 3] {
        let m = matte(&src, by);
        for [x, y] in places {
            assert!(m.at(x, y)[0] > 0.99, "{by} {x} {y}: {:?}", m.at(x, y));
        }
    }
    // What ends farther inside is an edge of the object.
    let m = matte(&src, 12);
    for [x, y] in places {
        assert!(m.at(x, y)[0] < 0.01, "{x} {y}: {:?}", m.at(x, y));
    }
    // So is one close to the border, where another color begins.
    let frame = Image::from_fn(1024, 1024, |x, y| {
        let on = |v: u32| (12..1012).contains(&v);
        match on(x) && on(y) {
            true => [0.3, 0.35, 0.4, 1.0],
            false => [0.7, 0.6, 0.3, 1.0],
        }
    });
    let m = matte(&frame, 3);
    for [x, y] in places {
        assert!(m.at(x, y)[0] < 0.1, "{x} {y}: {:?}", m.at(x, y));
    }
    assert!(m.at(20, 512)[0] > 0.9 && m.at(512, 1003)[0] > 0.9);
}

#[test]
fn what_is_found_in_reduced_pictures_stays_in_place() {
    // Neither size can be divided evenly by what tools reduce it by.
    let [w, h] = [1914u32, 1078u32];
    let src = Image::from_fn(w, h, |_, _| [0.3, 0.35, 0.4, 1.0]);
    for (blur, post_filter) in [(0.0, 0.0), (0.2, 0.0), (0.0, 1.0)] {
        let mut g = NodeGraph::default();
        let c = g.corrector_mut(1).unwrap();
        c.object.mask = "middle".into();
        (c.object.blur, c.object.post_filter) = (blur, post_filter);
        let rq = RenderRequest {
            reach: &[],
            graphs: &[&g],
            luts: &LutLibrary::default(),
            source_size: [w, h],
            output_size: [w, h],
            source_space: ColorSpace::SRGB,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &Default::default(),
            masks: &Middle,
            frame: 0,
            view: View::Matte { graph: 0, node: 1 },
            frames: 1,
            keep_timeline: false,
        };
        let m = cpu::render(&plan(&rq).unwrap(), &src);
        let row = |x: u32| m.at(x, h / 2)[0] - m.at(w - 1 - x, h / 2)[0];
        let column = |y: u32| m.at(w / 2, y)[0] - m.at(w / 2, h - 1 - y)[0];
        let aside = (0..w / 2).map(row).sum::<f32>().abs();
        let down = (0..h / 2).map(column).sum::<f32>().abs();
        assert!(
            aside < 0.2 && down < 0.2,
            "off by {aside} and {down} pixels with {blur}, {post_filter}"
        );
    }
}

#[test]
fn positions_convert_between_the_source_and_the_framed_picture() {
    let sizing = Sizing {
        pan: 0.1,
        tilt: -0.05,
        zoom: 2.0,
        rotation: 30.0,
        flip_x: true,
        flip_y: false,
    };
    let size = [1920, 1080];
    let there = Framing::from(sizing).to_source(size, [0.6, 0.45]);
    // The middle of the source was moved to that position.
    assert!((there[0] - 0.5).abs() < 1e-5 && (there[1] - 0.5).abs() < 1e-5);
    let p =
        Framing::from(sizing).from_source(size, Framing::from(sizing).to_source(size, [0.3, 0.8]));
    assert!((p[0] - 0.3).abs() < 1e-4 && (p[1] - 0.8).abs() < 1e-4);
    assert_eq!(
        Framing::from(Sizing::default()).to_source(size, [0.3, 0.8]),
        [0.3, 0.8]
    );
}

/// A detailed picture seen by a camera in the given pose.
fn seen(pose: Pose, size: [u32; 2]) -> Image {
    let m = pose.inverse().matrix(size.map(|s| s as f32));
    Image::from_fn(size[0], size[1], |x, y| {
        let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
        let (u, v) = (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]);
        let a = 0.5 + 0.3 * (u * 0.11).sin() * (v * 0.13).cos();
        let b = 0.5 + 0.3 * (u * 0.05 + v * 0.07).sin();
        [a, b, 0.5 * (a + b), 1.0]
    })
}

#[test]
fn a_shaky_shot_is_held_still() {
    let size = [240, 160];
    let pose = |i: i32| Pose {
        dx: 0.03 * (i % 3 - 1) as f32,
        dy: 0.02 * (i % 2) as f32,
        zoom: 0.02 * (i % 2) as f32,
        rotation: 1.5 * (i % 3) as f32,
    };
    let still = Stabilizer {
        mode: Steadiness::Lock,
        fill: false,
        path: (0..6).map(pose).collect(),
        ..Stabilizer::default()
    };
    let graph = NodeGraph::default();
    let shown = |frame: u32, stabilizer| {
        let rq = RenderRequest {
            reach: &[],
            graphs: &[&graph],
            luts: &LutLibrary::default(),
            source_size: size,
            output_size: size,
            source_space: ColorSpace::SRGB,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer,
            blanking: None,
            mattes: &Default::default(),
            masks: &NoMasks,
            frame,
            frames: 6,
            view: View::Final,
            keep_timeline: false,
        };
        cpu::render(&plan(&rq).unwrap(), &seen(pose(frame as i32), size))
    };
    let middle = |a: &Image, b: &Image| {
        let mut worst = 0.0f32;
        for y in 25..135 {
            for x in 25..215 {
                worst = worst.max((a.at(x, y)[0] - b.at(x, y)[0]).abs());
            }
        }
        worst
    };
    let first = shown(0, None);
    for frame in 1..6 {
        assert!(middle(&first, &shown(frame, None)) > 0.1, "the test shakes");
        let error = middle(&first, &shown(frame, Some(&still)));
        assert!(error < 0.01, "frame {frame} is off by {error}");
    }
}

#[test]
fn blanking_covers_only_what_lies_outside_the_ratio() {
    let graph = NodeGraph::default();
    let src = Image::from_fn(200, 100, |_, _| [0.5, 0.5, 0.5, 1.0]);
    let rows = |ratio: f32| {
        let rq = RenderRequest {
            reach: &[],
            graphs: &[&graph],
            luts: &LutLibrary::default(),
            source_size: [200, 100],
            output_size: [200, 100],
            source_space: ColorSpace::SRGB,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: Some(ratio),
            mattes: &Default::default(),
            masks: &NoMasks,
            frame: 0,
            frames: 1,
            view: View::Final,
            keep_timeline: false,
        };
        let o = cpu::render(&plan(&rq).unwrap(), &src);
        let lit = |p: [f32; 4]| (p[0] > 0.4) as u32;
        let across = (0..200).map(|x| lit(o.at(x, 50))).sum::<u32>();
        (across, (0..100).map(|y| lit(o.at(100, y))).sum::<u32>())
    };
    assert_eq!(rows(4.0), (200, 50));
    assert_eq!(rows(1.0), (100, 100));
    assert_eq!(rows(2.0), (200, 100));
}

#[test]
fn a_matte_file_limits_the_node_and_must_exist() {
    let mut g = edited(|c| {
        c.primaries.offset.master = 0.2;
        c.matte.path = "m".into();
        c.matte.delay = 2;
    });
    let src = Image::from_fn(64, 32, |_, _| [0.4, 0.4, 0.4, 1.0]);
    // Half the size of the picture; white on the left.
    let matte = Image::from_fn(32, 16, |x, _| if x < 16 { [1.0; 4] } else { [0.0; 4] });
    let info = MatteInfo {
        size: [32, 16],
        frames: 5,
        space: ColorSpace::SRGB,
    };
    let render = |g: &NodeGraph, known: bool| {
        let mattes = known
            .then(|| (g.corrector(1).unwrap().matte.file(), info))
            .into_iter()
            .collect();
        let rq = RenderRequest {
            reach: &[],
            graphs: &[g],
            luts: &LutLibrary::default(),
            source_size: [64, 32],
            output_size: [64, 32],
            source_space: ColorSpace::SRGB,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &mattes,
            masks: &NoMasks,
            frame: 9,
            frames: 20,
            view: View::Final,
            keep_timeline: false,
        };
        let p = plan(&rq)?;
        assert_eq!(p.sources[1].frame, 4, "the last frame is held");
        Ok::<_, engine::plan::PlanError>(
            cpu::render_with(&p, &[&src, &matte], &mut NoEffects).unwrap(),
        )
    };
    let o = render(&g, true).unwrap();
    assert!(o.at(8, 16)[0] > 0.5 && (o.at(56, 16)[0] - 0.4).abs() < 0.01);
    g.corrector_mut(1).unwrap().matte.invert = true;
    let o = render(&g, true).unwrap();
    assert!(o.at(56, 16)[0] > 0.5 && (o.at(8, 16)[0] - 0.4).abs() < 0.01);
    assert!(render(&g, false).is_err());
}

#[test]
fn node_sizing_copies_one_place_over_another() {
    // A bright spot on the left is covered with the plain area beside it.
    let src = Image::from_fn(200, 100, |x, y| {
        let spot = (x as f32 - 50.0).hypot(y as f32 - 50.0) < 8.0;
        let v = if spot { 0.9 } else { 0.3 };
        [v, v, v, 1.0]
    });
    let g = edited(|c| {
        c.sizing.pan = -0.3;
        c.windows.push(Window {
            center: [0.25, 0.5],
            size: [0.15, 0.15],
            shape: WindowShape::Circle { softness: 0.02 },
            ..Window::default()
        });
    });
    let o = srgb(&g, &src);
    assert!((o.at(50, 50)[0] - 0.3).abs() < 0.01, "{:?}", o.at(50, 50));
    assert!((o.at(150, 50)[0] - 0.3).abs() < 0.01);
}

#[test]
fn black_offset_moves_only_the_darkest_tones() {
    let src = Image::from_fn(256, 1, |x, _| [x as f32 / 255.0; 4]);
    let at = |offset: f32| srgb(&edited(|c| c.hdr.black_offset = offset), &src);
    let (none, up, down) = (at(0.0), at(1.0), at(-1.0));
    assert!(up.at(0, 0)[0] > 0.1, "{:?}", up.at(0, 0));
    assert!(down.at(30, 0)[0] < none.at(30, 0)[0] - 0.02);
    for o in [&up, &down] {
        assert!((o.at(190, 0)[0] - none.at(190, 0)[0]).abs() < 0.003);
        for x in 1..256 {
            assert!(
                o.at(x, 0)[0] >= o.at(x - 1, 0)[0] - 1e-5,
                "tones keep their order"
            );
        }
    }
}

/// Render a row of linear colors through one node, without a display transform.
fn linear_light(src: &Image, edit: impl FnOnce(&mut Corrector)) -> Image {
    linear_light_at(src, 0, edit)
}

fn linear_light_at(src: &Image, frame: u32, edit: impl FnOnce(&mut Corrector)) -> Image {
    let mut graph = NodeGraph::default();
    edit(graph.corrector_mut(1).unwrap());
    let linear: ColorSpace = "davinci-wg/linear".parse().unwrap();
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&graph],
        luts: &LutLibrary::default(),
        source_size: [src.width, src.height],
        output_size: [src.width, src.height],
        source_space: linear,
        timeline: linear,
        output: &OutputTransform::default(),
        output_lut: None,
        dead: &[],
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame,
        view: View::Final,
        frames: frame + 1,
        keep_timeline: true,
    };
    cpu::render(&plan(&rq).unwrap(), src)
}

#[test]
fn low_hdr_contrast_does_not_blow_up_noise_around_black() {
    let noise: [[f32; 3]; 4] = [
        [0.001; 3],
        [-0.001; 3],
        [0.001, -0.0004, 0.0008],
        [-0.0009, 0.0003, 0.001],
    ];
    let src = Image::from_fn(4, 1, |x, _| {
        let [r, g, b] = noise[x as usize];
        [r, g, b, 1.0]
    });
    let out = linear_light(&src, |c| c.hdr.contrast = 0.5);
    let grey = out.at(0, 0)[0];
    assert!((grey - (0.18f32 * 0.001).sqrt()).abs() < 1e-4, "{grey}");
    for x in 0..4 {
        let most = out.at(x, 0)[..3].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            most < 1.5 * grey,
            "{:?} became {:?}",
            src.at(x, 0),
            out.at(x, 0)
        );
    }
}

#[test]
fn hdr_saturation_stays_smooth_in_extreme_highlights() {
    // From linear 50 to 3 million, all of one hue.
    let src = Image::from_fn(400, 1, |x, _| {
        let v = 50.0 * (x as f32 * 0.04).exp2();
        [v, v * 0.7, v * 0.5, 1.0]
    });
    let out = linear_light(&src, |c| c.hdr.global.saturation = 2.0);
    let balance = |x: u32| out.at(x, 0)[2] / out.at(x, 0)[0];
    for x in 1..400 {
        assert!(out.at(x, 0)[2] < src.at(x, 0)[2], "{x} got more colorful");
        assert!((balance(x) - balance(x - 1)).abs() < 0.01, "step at {x}");
    }
}

fn with_lens(src: &Image, lens: Lens) -> Image {
    let size = [src.width, src.height];
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&NodeGraph::default()],
        luts: &LutLibrary::default(),
        source_size: size,
        output_size: size,
        source_space: ColorSpace::SRGB,
        timeline: ColorSpace::DAVINCI,
        output: &OutputTransform::default(),
        output_lut: None,
        dead: &[],
        lens,
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame: 0,
        frames: 1,
        view: View::Final,
        keep_timeline: false,
    };
    cpu::render(&plan(&rq).unwrap(), src)
}

#[test]
fn a_bent_line_becomes_straight() {
    let (w, h) = (320.0f32, 180.0f32);
    // A horizontal line at 0.35 of the half height above the center, as a wide
    // lens shows it: points move inward with the square of their distance.
    let bend = 0.6 * 0.35;
    let src = Image::from_fn(320, 180, |x, y| {
        let (dx, dy) = (x as f32 + 0.5 - w / 2.0, y as f32 + 0.5 - h / 2.0);
        let mut r = 1.0f32;
        for _ in 0..30 {
            let far = 4.0 * (dx * dx + dy * dy) * r * r / (w * w + h * h);
            r = 1.0 / (1.0 - bend * far);
        }
        let line = (1.5 - (dy * r + 60.0).abs()).clamp(0.0, 1.0);
        [0.1 + 0.8 * line; 4]
    });
    let height = |i: &Image, x: u32| {
        let (mut sum, mut total) = (0.0, 0.0);
        for y in 0..90 {
            let v = i.at(x, y)[1] - 0.1;
            (sum, total) = (sum + v * y as f32, total + v);
        }
        sum / total
    };
    let spread = |i: &Image| {
        let at: Vec<f32> = (10..310).step_by(20).map(|x| height(i, x)).collect();
        at.iter().copied().fold(f32::MIN, f32::max) - at.iter().copied().fold(f32::MAX, f32::min)
    };
    assert!(spread(&src) > 5.0, "{}", spread(&src));
    let distortion = |distortion| Lens {
        distortion,
        ..Lens::default()
    };
    let fixed = with_lens(&src, distortion(0.6));
    assert!(spread(&fixed) < 0.3, "{}", spread(&fixed));
    // Neither direction shows what is outside the picture.
    let grey = Image::from_fn(64, 36, |_, _| [0.5, 0.5, 0.5, 1.0]);
    for d in [-1.0, 1.0] {
        let o = with_lens(&grey, distortion(d));
        assert!(o.pixels.iter().all(|p| (p[0] - 0.5).abs() < 0.01), "{d}");
    }
}

#[test]
fn dirt_goes_and_moving_detail_stays() {
    let size = [240, 135];
    let scene = |f: i32, dirty: bool| {
        Image::from_fn(size[0], size[1], move |x, y| {
            // A textured background and a small bright ball moving over it.
            let u = x as f32 + 1.5 * f as f32;
            let v = y as f32;
            let c = 0.35 + 0.08 * (u * 0.31).sin() + 0.08 * (v * 0.23 + u * 0.11).cos();
            let ball = (x as f32 - 60.0 - 4.0 * f as f32).hypot(v - 40.0) < 5.0;
            let speck = dirty && f == 5 && x.abs_diff(150) < 3 && y.abs_diff(90) < 3;
            let scratch = dirty && f == 5 && x == 200 && y > 20 && y < 110;
            let c = match () {
                _ if speck => 0.95,
                _ if scratch => 0.02,
                _ if ball => 0.8,
                _ => c,
            };
            [c, c, c, 1.0]
        })
    };
    let g = edited(|c| c.repair.dirt = 0.6);
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&g],
        luts: &LutLibrary::default(),
        source_size: size,
        output_size: size,
        source_space: ColorSpace::SRGB,
        timeline: ColorSpace::DAVINCI,
        output: &OutputTransform::default(),
        output_lut: None,
        dead: &[],
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame: 5,
        frames: 10,
        view: View::Final,
        keep_timeline: false,
    };
    let p = plan(&rq).unwrap();
    let frames: Vec<Image> = p
        .sources
        .iter()
        .map(|s| scene(s.frame as i32, true))
        .collect();
    let out = cpu::render_with(&p, &frames.iter().collect::<Vec<_>>(), &mut NoEffects).unwrap();
    let clean = scene(5, false);
    let off = |xs: std::ops::Range<u32>, ys: std::ops::Range<u32>| {
        let mut worst = 0.0f32;
        for y in ys {
            for x in xs.clone() {
                worst = worst.max((out.at(x, y)[1] - clean.at(x, y)[1]).abs());
            }
        }
        worst
    };
    assert!(
        off(146..155, 86..95) < 0.1,
        "speck: {}",
        off(146..155, 86..95)
    );
    assert!(
        off(198..203, 30..100) < 0.1,
        "scratch: {}",
        off(198..203, 30..100)
    );
    assert!(off(70..90, 30..50) < 0.02, "ball: {}", off(70..90, 30..50));
    assert!(off(10..60, 60..130) < 0.02, "background");
}

/// Steps for a frame of a clip graded with `g`.
fn passes_of_clip(g: &NodeGraph, size: [u32; 2], frame: u32) -> usize {
    plan_of_clip(g, size, frame).passes.len()
}

fn plan_of_clip(g: &NodeGraph, size: [u32; 2], frame: u32) -> Plan {
    let rq = RenderRequest {
        reach: &[],
        graphs: &[g],
        luts: &LutLibrary::default(),
        source_size: size,
        output_size: size,
        source_space: ColorSpace::SRGB,
        timeline: ColorSpace::DAVINCI,
        output: &OutputTransform::default(),
        output_lut: None,
        dead: &[],
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame,
        frames: 10,
        view: View::Final,
        keep_timeline: false,
    };
    plan(&rq).unwrap()
}

/// A frame of `scene` graded with `g`, in the display's encoding.
fn of_clip(g: &NodeGraph, size: [u32; 2], frame: u32, scene: impl Fn(u32) -> Image) -> Image {
    let p = plan_of_clip(g, size, frame);
    let frames: Vec<Image> = p.sources.iter().map(|s| scene(s.frame)).collect();
    cpu::render_with(&p, &frames.iter().collect::<Vec<_>>(), &mut NoEffects).unwrap()
}

#[test]
fn motion_blur_matches_a_long_exposure() {
    // A textured square that moves 12 pixels a frame in front of a still wall.
    let size = [320, 180];
    let light = |x: f32, y: f32, f: f32| {
        let left = 60.0 + 12.0 * f;
        let u = x - left;
        if (0.0..60.0).contains(&u) && (60.0..120.0).contains(&y) {
            0.45 + 0.2 * (u * 0.35).sin() * (y * 0.3).cos()
        } else {
            0.06 + 0.02 * (x * 0.4).sin() * (y * 0.5).cos()
        }
    };
    let code = |v: f32| Transfer::Srgb.encode(v);
    let picture = |v: &dyn Fn(f32, f32) -> f32| {
        Image::from_fn(size[0], size[1], |x, y| {
            let c = code(v(x as f32 + 0.5, y as f32 + 0.5));
            [c, c, c, 1.0]
        })
    };
    let scene = |f: u32| picture(&|x, y| light(x, y, f as f32));
    for frame in [4, 9] {
        let exposed = picture(&|x, y| {
            let at = |i: i32| frame as f32 + (i as f32 + 0.5) / 48.0 - 0.5;
            (0..48).map(|i| light(x, y, at(i))).sum::<f32>() / 48.0
        });
        let g = edited(|c| c.motion_blur.shutter = 1.0);
        let out = of_clip(&g, size, frame, scene);
        let still = scene(frame);
        let error = |i: &Image| {
            let left = 60 + 12 * frame;
            let mut sum = 0.0;
            for y in 66..114 {
                for x in left - 10..left + 70 {
                    sum += (i.at(x, y)[1] - exposed.at(x, y)[1]).abs();
                }
            }
            sum / (48.0 * 80.0)
        };
        assert!(
            error(&out) < 0.2 * error(&still),
            "frame {frame}: {} of {}",
            error(&out),
            error(&still)
        );
        for (x, y) in [(20, 20), (300, 150), (30, 90)] {
            assert!((out.at(x, y)[1] - still.at(x, y)[1]).abs() < 2e-3);
        }
    }
}

/// A light square on grey that moves 20 pixels a frame.
fn passing(frame: u32) -> Image {
    Image::from_fn(200, 100, |x, y| {
        let there = (20 * frame..20 * frame + 10).contains(&x) && (40..50).contains(&y);
        let c = if there { 0.9 } else { 0.3 };
        [c, c, if there { 0.2 } else { c }, 1.0]
    })
}

#[test]
fn other_frames_show_as_trails_and_smears() {
    let t = Transfer::Srgb;
    let shown = |edit: &dyn Fn(&mut Trails), frame: u32, at: [u32; 2]| {
        let g = edited(|c| edit(&mut c.trails));
        let out = of_clip(&g, [200, 100], frame, passing);
        t.decode(out.at(at[0], at[1])[1])
    };
    let [grey, light] = [0.3, 0.9].map(|v| t.decode(v));
    let near = |got: f32, want: f32| assert!((got - want).abs() < 2e-3, "{got} {want}");
    // Three copies with half of the one before them, as the mean of all.
    let trails = |t: &mut Trails| (t.kind, t.frames, t.fade) = (TrailKind::Trails, 3, 0.5);
    let all = 1.0 + 0.5 + 0.25 + 0.125;
    for (x, share) in [
        (105, 1.0),
        (85, 0.5),
        (65, 0.25),
        (45, 0.125),
        (25, 0.0),
        (125, 0.0),
    ] {
        near(
            shown(&trails, 5, [x, 45]),
            grey + (light - grey) * share / all,
        );
    }
    // There are only two frames before the third.
    near(
        shown(&trails, 2, [5, 45]),
        grey + (light - grey) * 0.25 / 1.75,
    );
    let lighter = |t: &mut Trails| {
        trails(t);
        t.blend = TrailBlend::Lighter;
    };
    near(shown(&lighter, 5, [105, 45]), light);
    near(shown(&lighter, 5, [85, 45]), light * 0.5);
    near(shown(&lighter, 5, [25, 45]), grey);
    let darker = |t: &mut Trails| {
        trails(t);
        t.blend = TrailBlend::Darker;
    };
    near(shown(&darker, 5, [105, 45]), light + (grey - light) * 0.5);
    near(shown(&darker, 5, [85, 45]), grey);
    // Only what is brighter, or has a color, is taken from other frames.
    for bright in [true, false] {
        let only = |t: &mut Trails| {
            (t.kind, t.frames) = (TrailKind::Smear, 2);
            match bright {
                true => t.brighter = 0.4,
                false => t.colorful = 0.5,
            }
        };
        near(shown(&only, 5, [105, 45]), light);
        for x in [65, 85, 125, 145] {
            near(shown(&only, 5, [x, 45]), (grey + light) * 0.5);
        }
        near(shown(&only, 5, [45, 45]), grey);
    }
    let smear = |t: &mut Trails| (t.kind, t.frames) = (TrailKind::Smear, 2);
    near(shown(&smear, 5, [145, 45]), grey + (light - grey) / 5.0);
}

#[test]
fn copies_of_one_frame_are_moved_and_turned() {
    let copies = |edit: &dyn Fn(&mut Trails)| {
        let g = edited(|c| {
            let t = &mut c.trails;
            (t.kind, t.frames, t.fade, t.same_frame) = (TrailKind::Trails, 2, 1.0, true);
            t.blend = TrailBlend::Lighter;
            edit(t);
        });
        // The square is right of the middle, which is at 100, 50.
        let out = of_clip(&g, [200, 100], 7, |_| passing(7));
        move |x: u32, y: u32| out.at(x, y)[1] > 0.8
    };
    let up = copies(&|t| (t.pan, t.pan_angle) = (0.15, 90.0));
    for (y, there) in [(45, true), (30, true), (15, true), (37, false), (60, false)] {
        assert_eq!(up(145, y), there, "{y}");
    }
    // Clockwise and around the middle: from the right to below it, then to the left.
    let turned = copies(&|t| t.turn = 90.0);
    assert!(turned(145, 45) && turned(105, 95) && turned(55, 55));
    assert!(!turned(95, 5) && !turned(55, 45));
    let wide = copies(&|t| t.zoom = 1.4);
    assert!(wide(163, 43) && wide(188, 40) && !wide(188, 60));
}

#[test]
fn stop_motion_holds_a_picture_and_keeps_the_nodes_before_it() {
    let mut g = NodeGraph::default();
    g.corrector_mut(1).unwrap().motion_blur.shutter = 1.0;
    let steps = g.insert_after(1, Corrector::default()).unwrap();
    let t = &mut g.corrector_mut(steps).unwrap().trails;
    (t.kind, t.frames) = (TrailKind::Steps, 4);
    let size = [200, 100];
    let blurred = edited(|c| c.motion_blur.shutter = 1.0);
    for (frame, held) in [(4, 4), (5, 4), (7, 4), (8, 8)] {
        let (a, b) = (
            of_clip(&g, size, frame, passing),
            of_clip(&blurred, size, held, passing),
        );
        let off = a
            .pixels
            .iter()
            .zip(&b.pixels)
            .map(|(a, b)| (a[1] - b[1]).abs());
        let off = off.fold(0.0, f32::max);
        assert!(off < 2e-3, "{frame}: {off}");
    }
    // What nobody sees of the frame itself is not worked out.
    let count = |frame: u32| {
        let count = |g: &NodeGraph| passes_of_clip(g, size, frame);
        (count(&g), count(&blurred))
    };
    let ((here, alone), (held, _)) = (count(4), count(5));
    assert!(
        held <= here + 1 && here <= alone + 2,
        "{held} {here} {alone}"
    );
}

/// The light of a still graded with `edit`, all in sRGB.
fn light_of(src: &Image, edit: impl FnOnce(&mut Corrector)) -> impl Fn(u32, u32) -> [f32; 3] {
    let size = [src.width, src.height];
    let out = of_clip(&edited(edit), size, 0, |_| src.clone());
    move |x, y| {
        let v = out.at(x, y);
        [v[0], v[1], v[2]].map(|v| Transfer::Srgb.decode(v))
    }
}

fn close(got: [f32; 3], want: [f32; 3]) {
    let off = (0..3).map(|c| (got[c] - want[c]).abs()).fold(0.0, f32::max);
    assert!(off < 3e-3, "{got:?} {want:?}");
}

#[test]
fn a_gate_shows_the_picture_in_an_opening() {
    // Left half dark, right half light.
    let [dark, light] = [0.1, 0.5];
    let t = Transfer::Srgb;
    let src = Image::from_fn(320, 180, |x, _| {
        let v = t.encode(if x < 160 { dark } else { light });
        [v, v, v, 1.0]
    });
    let square = |g: &mut Gate| (g.enabled, g.ratio) = (true, 1.0);
    let bars = light_of(&src, |c| {
        square(&mut c.gate);
        c.gate.color = [0.3, 0.3, 0.3];
    });
    // The opening reaches from 70 to 250.
    for (x, want) in [
        (69, 0.3),
        (70, dark),
        (159, dark),
        (160, light),
        (249, light),
        (250, 0.3),
    ] {
        for y in [0, 90, 179] {
            close(bars(x, y), [want; 3]);
        }
    }
    // At half the size, the picture is as much smaller.
    let small = light_of(&src, |c| {
        square(&mut c.gate);
        (c.gate.scale, c.gate.round) = (0.5, 1.0);
    });
    close(small(160, 44), [0.0; 3]);
    close(small(150, 90), [dark; 3]);
    close(small(200, 90), [light; 3]);
    close(small(206, 90), [0.0; 3]);
    // A circle has no corners: 32 and 32 away from the middle is outside of 45.
    close(small(193, 123), [0.0; 3]);
    close(small(190, 120), [light; 3]);
    // Without a ratio, the opening has the shape of the clip.
    let whole = light_of(&src, |c| c.gate.enabled = true);
    for x in [0, 319] {
        close(whole(x, 0), [if x == 0 { dark } else { light }; 3]);
    }
}

#[test]
fn bars_are_filled_and_a_picture_throws_a_shadow() {
    let t = Transfer::Srgb;
    // An old picture with black bars, darker on the left.
    let src = Image::from_fn(320, 180, |x, _| {
        let v = match x {
            0..40 | 280.. => 0.0,
            40..160 => 0.1,
            _ => 0.5,
        };
        [t.encode(v), t.encode(v), t.encode(v), 1.0]
    });
    let filled = light_of(&src, |c| {
        let g = &mut c.gate;
        (g.enabled, g.ratio, g.fill) = (true, 240.0 / 180.0, GateFill::Picture);
        (g.blur, g.fade) = (0.0, 0.0);
    });
    for x in 0..320 {
        let want = if x < 160 { 0.1 } else { 0.5 };
        close(filled(x, 90), [want; 3]);
    }
    let faded = light_of(&src, |c| {
        let g = &mut c.gate;
        (g.enabled, g.ratio, g.fill) = (true, 240.0 / 180.0, GateFill::Picture);
        (g.blur, g.fade, g.color) = (0.0, 0.5, [0.2; 3]);
    });
    close(faded(20, 90), [0.15; 3]);
    close(faded(60, 90), [0.1; 3]);
    let lifted = light_of(&src, |c| {
        let g = &mut c.gate;
        (g.enabled, g.ratio, g.color) = (true, 240.0 / 180.0, [0.4; 3]);
        (g.scale, g.shadow) = (0.5, 0.75);
        (g.shadow_angle, g.shadow_distance, g.shadow_blur) = (-90.0, 0.1, 0.0);
    });
    // The picture ends at 135, and its shadow 18 pixels below that.
    close(lifted(160, 40), [0.4; 3]);
    close(lifted(160, 140), [0.1; 3]);
    close(lifted(160, 152), [0.1; 3]);
    close(lifted(160, 155), [0.4; 3]);
    close(lifted(98, 90), [0.4; 3]);
}

#[test]
fn a_prism_spreads_colors_away_from_a_point() {
    let t = Transfer::Srgb;
    // A white line 100 pixels right of the middle.
    let src = Image::from_fn(320, 180, |x, _| {
        let v = if (258..262).contains(&x) { 0.6 } else { 0.0 };
        [t.encode(v), t.encode(v), t.encode(v), 1.0]
    });
    let middle = |light: &dyn Fn(u32, u32) -> [f32; 3], c: usize| {
        let row: Vec<f32> = (200..320).map(|x| light(x, 90)[c]).collect();
        let sum: f32 = row.iter().sum();
        let at: f32 = row
            .iter()
            .zip(200..)
            .map(|(v, x)| v * (x as f32 + 0.5))
            .sum();
        (at / sum, sum)
    };
    for (distance, smear) in [(0.1, 0.0), (0.1, 1.0), (-0.1, 0.5)] {
        let out = light_of(&src, |c| {
            (c.prism.distance, c.prism.smear) = (distance, smear)
        });
        let red = out(200, 90);
        close(red, [0.0; 3]);
        // The primaries of the timeline are not those of the display, so look at red and
        // blue where the other is not.
        let (r, b) = (middle(&out, 0).0, middle(&out, 2).0);
        let gap = b - r;
        assert!(
            (gap - 200.0 * distance).abs() < 3.0,
            "{distance} {smear}: red at {r}, blue at {b}"
        );
    }
    let clear = light_of(&src, |c| c.prism.distance = 0.1);
    let streaks = light_of(&src, |c| (c.prism.distance, c.prism.smear) = (0.1, 1.0));
    let lit = |l: &dyn Fn(u32, u32) -> [f32; 3]| (200..320).filter(|x| l(*x, 90)[1] > 0.02).count();
    assert!(lit(&streaks) > lit(&clear));
}

#[test]
fn mist_spreads_light_without_adding_any() {
    let light = |i: &Image| -> f32 {
        let t = Transfer::Srgb;
        i.pixels.iter().map(|p| t.decode(p[1])).sum()
    };
    let src = Image::from_fn(200, 200, |x, y| {
        let c = if x.abs_diff(100) < 8 && y.abs_diff(100) < 8 {
            0.95
        } else {
            0.3
        };
        [c, c, c, 1.0]
    });
    let out = srgb(
        &edited(|c| (c.mist.amount, c.mist.radius) = (0.4, 0.03)),
        &src,
    );
    assert!((light(&out) / light(&src) - 1.0).abs() < 0.01);
    assert!(out.at(100, 100)[1] < 0.93, "the light itself is dimmer");
    assert!(out.at(88, 100)[1] > 0.33, "and has a halo");
    assert!((out.at(5, 5)[1] - 0.3).abs() < 0.002);
}

#[test]
fn skin_smoothing_evens_out_blemishes_and_keeps_texture_and_edges() {
    // Skin with a spot, pores, and a dark feature on the right.
    let src = Image::from_fn(400, 400, |x, y| {
        let spot = (x as f32 - 120.0).hypot(y as f32 - 200.0) < 3.0;
        let pore = if (x + y) % 2 == 0 { 0.01 } else { -0.01 };
        let v = if x >= 300 { 0.15 } else { 0.6 } - if spot { 0.05 } else { 0.0 } + pore;
        [v, v * 0.8, v * 0.7, 1.0]
    });
    let out = srgb(&edited(|c| c.skin.amount = 1.0), &src);
    let mean = |i: &Image, x: u32, y: u32| {
        let near = [(0, 0), (1, 0), (0, 1), (1, 1)];
        near.map(|(a, b)| i.at(x + a, y + b)[0]).iter().sum::<f32>() / 4.0
    };
    let spot = |i: &Image| mean(i, 60, 200) - mean(i, 120, 200);
    assert!(spot(&out) < 0.5 * spot(&src), "{}", spot(&out));
    let pore = |i: &Image| (i.at(60, 200)[0] - i.at(61, 200)[0]).abs();
    assert!(pore(&out) > 0.8 * pore(&src), "{}", pore(&out));
    for x in [290, 297, 301, 308] {
        let change = mean(&out, x, 200) - mean(&src, x, 200);
        assert!(change.abs() < 0.01, "{x}: {change}");
    }
}

#[test]
fn skin_smoothing_makes_no_edge_steeper() {
    // An edge as soft as in a photo.
    let src = Image::from_fn(300, 300, |x, _| {
        let v = 0.6 - 0.35 / (1.0 + (-(x as f32 - 150.0) / 0.9).exp());
        [v, v * 0.8, v * 0.7, 1.0]
    });
    let steepest = |i: &Image| {
        let step = |x| i.at(x, 150)[1] - i.at(x + 1, 150)[1];
        (100..200).map(step).fold(0.0, f32::max)
    };
    for texture in [0.0, 1.0] {
        let g = edited(|c| (c.skin.amount, c.skin.size, c.skin.texture) = (1.0, 0.04, texture));
        let change = steepest(&srgb(&g, &src)) / steepest(&src);
        assert!(
            (0.97..1.12).contains(&change),
            "texture {texture}: {change}"
        );
    }
}

#[test]
fn a_small_preview_shows_what_the_full_size_gives() {
    // Spots of different sizes on skin, and grain.
    let src = Image::from_fn(640, 640, |x, y| {
        let spot = |n: u32, r: f32| {
            let at = |v: u32| (v % n) as f32 - n as f32 * 0.5;
            at(x).hypot(at(y)) < r
        };
        let v = 0.6
            - if spot(80, 5.0) || spot(56, 2.0) {
                0.06
            } else {
                0.0
            };
        let n = ((x * 7919 + y * 104_729).wrapping_mul(2_654_435_761) >> 24) as f32 / 255.0 - 0.5;
        [v + n * 0.05, v * 0.8 + n * 0.04, v * 0.7 + n * 0.04, 1.0]
    });
    let render = |g: &NodeGraph, size: u32| {
        let rq = RenderRequest {
            reach: &[],
            graphs: &[g],
            luts: &LutLibrary::default(),
            source_size: [640; 2],
            output_size: [size; 2],
            source_space: ColorSpace::SRGB,
            timeline: ColorSpace::SRGB,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &Default::default(),
            masks: &NoMasks,
            frame: 0,
            frames: 1,
            view: View::Final,
            keep_timeline: false,
        };
        cpu::render(&plan(&rq).unwrap(), &src)
    };
    // What a tool changes, in 40×40 cells.
    let change = |g: &NodeGraph, size: u32| {
        let (on, off) = (render(g, size), render(&NodeGraph::default(), size));
        let cell = size / 40;
        (0..1600)
            .map(|i| {
                let (cx, cy) = (i % 40 * cell, i / 40 * cell);
                let all = (0..cell * cell).map(|k| (cx + k % cell, cy + k / cell));
                let sum: f32 = all.map(|(x, y)| on.at(x, y)[1] - off.at(x, y)[1]).sum();
                sum / (cell * cell) as f32
            })
            .collect::<Vec<_>>()
    };
    let tools: [(&str, NodeGraph, f32); 2] = [
        ("skin", edited(|c| c.skin.amount = 1.0), 0.2),
        ("noise", edited(|c| c.noise_reduction.luma = 0.8), 0.4),
    ];
    for (name, g, limit) in tools {
        let full = change(&g, 640);
        let whole = full.iter().map(|v| v.abs()).sum::<f32>();
        for size in [480, 400, 320] {
            let small = change(&g, size);
            let off: f32 = small.iter().zip(&full).map(|(a, b)| (a - b).abs()).sum();
            assert!(off < limit * whole, "{name} at {size}: {}", off / whole);
        }
    }
}

#[test]
fn dehazing_brings_back_what_haze_hides() {
    let t = Transfer::Srgb;
    // Colored blocks behind haze that thickens to the right, and the sky above.
    let scene = |x: u32, y: u32| {
        let k = ((x / 6 + y / 6 * 5) % 7) as f32 / 7.0;
        [
            0.02 + 0.5 * k,
            0.02 + 0.3 * (1.0 - k),
            0.02 + 0.2 * (k * 9.0).sin().abs(),
        ]
    };
    let haze = [0.7, 0.75, 0.8];
    let clear = |x: u32| 1.0 - 0.8 * x as f32 / 240.0;
    let picture = |hazy: bool| {
        Image::from_fn(240, 160, |x, y| {
            let lin = scene(x, y);
            let k = match (y < 30, hazy) {
                (true, _) => 0.0,
                (_, true) => clear(x),
                _ => 1.0,
            };
            let [r, g, b] = std::array::from_fn(|c| t.encode(lin[c] * k + haze[c] * (1.0 - k)));
            [r, g, b, 1.0]
        })
    };
    let (clean, hazy) = (picture(false), picture(true));
    let error = |i: &Image| {
        let below = |i: &Image| i.pixels[240 * 40..].to_vec();
        let pairs = below(i).into_iter().zip(below(&clean));
        pairs.map(|(a, b)| (a[1] - b[1]).abs()).sum::<f32>() / (240.0 * 120.0)
    };
    let out = srgb(&edited(|c| c.dehaze.amount = 1.0), &hazy);
    assert!(
        error(&out) < 0.5 * error(&hazy),
        "{} {}",
        error(&out),
        error(&hazy)
    );
    let more = srgb(&edited(|c| c.dehaze.amount = -0.5), &hazy);
    assert!(error(&more) > 1.1 * error(&hazy));
}

#[test]
fn dehazing_does_not_take_a_lamp_for_haze() {
    // Dim haze that thickens to the right, and a lamp far brighter than it.
    let t = Transfer::Srgb;
    let haze = [0.18, 0.2, 0.24];
    let lamp = |x: u32, y: u32| (40..64).contains(&x) && (20..44).contains(&y);
    let picture = |hazy: bool| {
        Image::from_fn(240, 160, |x, y| {
            let near = ((x / 6 + y / 6 * 5) % 7) as f32 / 7.0;
            let lin = match lamp(x, y) {
                true => [0.9; 3],
                false => [0.01 + 0.3 * near, 0.01 + 0.1 * near, 0.02],
            };
            let k = if hazy { 1.0 - x as f32 / 240.0 } else { 1.0 };
            let [r, g, b] = std::array::from_fn(|c| t.encode(lin[c] * k + haze[c] * (1.0 - k)));
            [r, g, b, 1.0]
        })
    };
    let (clean, hazy) = (picture(false), picture(true));
    // Up to where the haze still lets a fifth through.
    let error = |i: &Image| {
        let at = (0..160).flat_map(|y| (0..192).map(move |x| (x, y)));
        at.map(|(x, y)| (i.at(x, y)[1] - clean.at(x, y)[1]).abs())
            .sum::<f32>()
            / (160.0 * 192.0)
    };
    let found = srgb(&edited(|c| c.dehaze.amount = 0.9), &hazy);
    let told = srgb(
        &edited(|c| (c.dehaze.amount, c.dehaze.color) = (0.9, haze)),
        &hazy,
    );
    let errors = [&hazy, &found, &told].map(error);
    assert!(errors[1] < 0.6 * errors[0], "{errors:?}");
    assert!(errors[2] < 0.5 * errors[0], "{errors:?}");
}

#[test]
fn a_blur_keeps_the_light_beside_the_border() {
    // Lines along two borders and a dot in a corner.
    let picture = Image::from_fn(96, 64, |x, y| {
        let v = if x == 0 || y == 63 || (x > 93 && y < 2) {
            0.9
        } else {
            0.1
        };
        [v, v, v, 1.0]
    });
    let sum = |i: &Image| i.pixels.iter().map(|p| p[0] as f64).sum::<f64>();
    for radius in [0.02, 0.05, 0.3] {
        let out = working(&edited(|c| c.blur.blur = [radius; 3]), &picture);
        let light = sum(&out) / sum(&picture);
        assert!((light - 1.0).abs() < 1e-3, "{radius}: {light}");
        assert!(out.at(0, 30)[0] < 0.85, "{radius}: nothing is blurred");
    }
}

#[test]
fn a_lens_blur_makes_even_discs_and_keeps_the_light() {
    let t = Transfer::Srgb;
    let src = Image::from_fn(200, 200, |x, y| {
        let c = if x == 100 && y == 100 { 1.0 } else { 0.1 };
        [c, c, c, 1.0]
    });
    let out = |blades| {
        let g = edited(|c| (c.lens_blur.radius, c.lens_blur.blades) = (0.04, blades));
        srgb(&g, &src)
    };
    let lin = |i: &Image, x, y| t.decode(i.at(x, y)[1]) - t.decode(0.1);
    let round = out(0);
    let middle = lin(&round, 100, 100);
    assert!(
        (lin(&round, 106, 100) / middle - 1.0).abs() < 0.02,
        "even inside"
    );
    assert!(lin(&round, 110, 100).abs() < 1e-3, "nothing outside");
    let light = |i: &Image| i.pixels.iter().map(|p| t.decode(p[1])).sum::<f32>();
    assert!((light(&round) / light(&src) - 1.0).abs() < 0.002);
    // The corner of a triangle points right; the opposite side is nearer.
    let three = out(3);
    assert!(lin(&three, 107, 100) > middle && lin(&three, 94, 100).abs() < 1e-3);
}

#[test]
fn a_lens_blur_has_the_shape_of_the_lens() {
    let t = Transfer::Srgb;
    let src = Image::from_fn(200, 200, |x, y| {
        let c = if x == 100 && y == 100 { 1.0 } else { 0.1 };
        [c, c, c, 1.0]
    });
    let out = |set: &dyn Fn(&mut LensBlur)| {
        let g = edited(|c| {
            c.lens_blur.radius = 0.05;
            set(&mut c.lens_blur);
        });
        let out = srgb(&g, &src);
        let light = |i: &Image| i.pixels.iter().map(|p| t.decode(p[1])).sum::<f32>();
        assert!((light(&out) / light(&src) - 1.0).abs() < 0.002);
        move |x: i32, y: i32| {
            t.decode(out.at((100 + x) as u32, (100 + y) as u32)[1]) - t.decode(0.1)
        }
    };
    let round = out(&|_| {})(0, 0);
    // A lens with an oval of 2 to 1.
    let oval = out(&|l| l.oval = 2.0);
    assert!(oval(0, 12) > 0.9 * round && oval(9, 0).abs() < 1e-3);
    // The corner of a triangle points right, or down once it is turned.
    let turned = out(&|l| (l.blades, l.rotation) = (3, 90.0));
    assert!(turned(0, 8) > round && turned(8, 0).abs() < 1e-3);
    let curved = out(&|l| (l.blades, l.curvature) = (3, 1.0));
    assert!((curved(-8, 0) / round - 1.0).abs() < 0.02);
    let ring = out(&|l| l.mirror = 0.5);
    assert!(ring(0, 0).abs() < 1e-3 && ring(7, 0) > 1.2 * round);
    let bubble = out(&|l| l.rim = 0.8);
    let soft = out(&|l| l.rim = -0.8);
    assert!(bubble(9, 0) > 3.0 * bubble(0, 0));
    assert!(soft(0, 0) > 3.0 * soft(9, 0));
}

#[test]
fn despill_neutralizes_the_screen_and_spares_other_colors() {
    let colors: [[f32; 3]; 5] = [
        [0.2, 0.8, 0.25],
        [0.55, 0.62, 0.5],
        [0.8, 0.58, 0.46],
        [0.85, 0.8, 0.15],
        [0.3, 0.35, 0.8],
    ];
    let src = Image::from_fn(5, 1, |x, _| {
        let [r, g, b] = colors[x as usize];
        [r, g, b, 1.0]
    });
    let out = srgb(&edited(|c| c.despill.amount = 1.0), &src);
    let spread = |p: [f32; 4]| p[1] - (p[0] + p[2]) / 2.0;
    assert!(spread(out.at(0, 0)) < 0.12, "{:?}", out.at(0, 0));
    assert!(spread(out.at(1, 0)) < 0.03, "{:?}", out.at(1, 0));
    for x in 2..5 {
        for c in 0..3 {
            let moved = (out.at(x, 0)[c] - src.at(x, 0)[c]).abs();
            assert!(moved < 2e-3, "color {x}: {:?}", out.at(x, 0));
        }
    }
}

#[test]
fn a_patch_covers_something_in_the_light_around_it() {
    // A textured wall in uneven light with a dark spot.
    let wall = |x: u32, y: u32| {
        let light = 0.3 + 0.3 * x as f32 / 239.0 + 0.1 * y as f32 / 159.0;
        let texture = 0.02 * ((x * 7 + y * 3) % 5) as f32 / 5.0;
        [light + texture, light * 0.9 + texture, light * 0.7, 1.0]
    };
    let clean = Image::from_fn(240, 160, wall);
    let spot = |x: u32, y: u32| (x as f32 - 119.5).hypot(y as f32 - 79.5);
    let src = Image::from_fn(240, 160, |x, y| {
        if spot(x, y) < 14.0 {
            [0.1, 0.05, 0.2, 1.0]
        } else {
            wall(x, y)
        }
    });
    let patched = |fill, with_window| {
        let g = edited(|c| {
            (c.patch.enabled, c.patch.fill) = (true, fill);
            c.patch.source = [0.25, 0.1];
            if with_window {
                c.windows.push(Window {
                    shape: WindowShape::Circle { softness: 0.1 },
                    size: [0.13, 0.13],
                    ..Window::default()
                });
            }
        });
        srgb(&g, &src)
    };
    let off = |out: &Image| {
        let mut worst = 0.0f32;
        for (o, c) in out.pixels.iter().zip(&clean.pixels) {
            worst = (0..3).fold(worst, |w, i| w.max((o[i] - c[i]).abs()));
        }
        worst
    };
    // The other place is a good deal brighter, and the texture repeats elsewhere.
    let blend = off(&patched(PatchFill::Blend, true));
    let smooth = off(&patched(PatchFill::Smooth, true));
    let clone = off(&patched(PatchFill::Clone, true));
    assert!(blend < 0.03, "{blend}");
    assert!(smooth < 0.03, "{smooth}");
    assert!((0.06..0.12).contains(&clone), "{clone}");
    // Without anything that says where, there is nothing to cover.
    assert!(max_error(&src, &patched(PatchFill::Blend, false)) < 0.001);
}

#[test]
fn colors_come_closer_to_a_picked_one() {
    // Blotchy skin in light and shade, a grey, and a blue that is no skin.
    let colors: [[f32; 3]; 6] = [
        [0.80, 0.55, 0.45],
        [0.85, 0.50, 0.42],
        [0.74, 0.58, 0.40],
        [0.40, 0.23, 0.18],
        [0.50, 0.50, 0.50],
        [0.25, 0.35, 0.75],
    ];
    let src = Image::from_fn(6, 1, |x, _| {
        let [r, g, b] = colors[x as usize];
        [r, g, b, 1.0]
    });
    let linear = |c: [f32; 3]| c.map(|v| Transfer::Srgb.decode(v));
    let render = |hue, saturation, luminance| {
        let c = edited(|c| {
            c.color_space = Some(ColorSpace::SRGB);
            c.even_out = EvenOut {
                color: linear(colors[0]),
                hue,
                saturation,
                luminance,
            }
        });
        srgb(&c, &src)
    };
    let off = |a: [f32; 4], b: [f32; 3]| (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0, f32::max);

    // All of it: everything alike becomes the color itself, and the blue keeps its hue.
    let all = render(1.0, 1.0, 1.0);
    for x in 0..5 {
        assert!(
            off(all.at(x, 0), colors[0]) < 0.01,
            "{x}: {:?}",
            all.at(x, 0)
        );
    }
    let [r, _, b, _] = all.at(5, 0);
    assert!(b > r + 0.1, "{:?}", all.at(5, 0));

    // Without brightness, shade stays shade.
    let flat = render(1.0, 1.0, 0.0);
    let [r, g, b, _] = flat.at(3, 0);
    assert!((0.33..0.43).contains(&r), "{:?}", flat.at(3, 0));
    let ratio = |r: f32, g: f32| Transfer::Srgb.decode(g) / Transfer::Srgb.decode(r);
    let [r0, g0, b0] = colors[0];
    assert!((ratio(r, g) - ratio(r0, g0)).abs() < 0.03);
    assert!((ratio(r, b) - ratio(r0, b0)).abs() < 0.03);

    // Halfway is between both, and the picked color stays.
    let half = render(0.5, 0.5, 0.0);
    assert!(off(half.at(0, 0), colors[0]) < 2e-3);
    for x in 1..3 {
        let (was, is, end) = (src.at(x, 0)[1], half.at(x, 0)[1], flat.at(x, 0)[1]);
        assert!((is - (was + end) / 2.0).abs() < 0.01, "{was} {is} {end}");
    }
}

#[test]
fn a_screen_key_finds_transparency_and_color() {
    // A subject that fades out from the middle, in front of a screen that is half as
    // bright at the right as at the left.
    let t = Transfer::Srgb;
    let subject = |y: u32| [[0.35, 0.25, 0.2], [0.3; 3], [0.2, 0.2, 0.26]][y as usize / 32];
    let k = |x: u32| (1.0 - (x as f32 - 96.0).abs() / 40.0).clamp(0.0, 0.5) * 2.0;
    let scene = |screen: [f32; 3]| {
        Image::from_fn(192, 96, |x, y| {
            let light = 1.0 - 0.5 * x as f32 / 192.0;
            let [r, g, b] = std::array::from_fn(|c| {
                t.encode(subject(y)[c] * k(x) + screen[c] * light * (1.0 - k(x)))
            });
            [r, g, b, 1.0]
        })
    };
    for (screen, picked) in [
        ([0.05, 0.5, 0.1], false),
        ([0.05, 0.5, 0.1], true),
        ([0.03, 0.12, 0.6], false),
    ] {
        let mut graph = edited(|c| {
            (c.screen.enabled, c.screen.black, c.screen.white) = (true, 0.0, 1.0);
            c.screen.spare = 1.0;
        });
        if picked {
            // In the linear light of the timeline.
            let tl = ColorSpace::DAVINCI.gamut;
            let m = Gamut::Rec709.convert_to(tl);
            let color = std::array::from_fn(|r| (0..3).map(|c| m[r][c] as f32 * screen[c]).sum());
            graph.corrector_mut(1).unwrap().screen.color = color;
        }
        graph.connect_alpha(Some(1)).unwrap();
        let out = srgb(&graph, &scene(screen));
        // The blue one shares its color with the last subject.
        let rows = if screen[2] > 0.5 { 64 } else { 96 };
        let (mut key, mut mean, mut color) = (0.0f32, 0.0f32, 0.0f32);
        for (x, y) in (0..rows).flat_map(|y| (0..192).map(move |x| (x, y))) {
            let o = out.at(x, y);
            let off = (o[3] - k(x)).abs();
            (key, mean) = (key.max(off), mean + off / (rows * 192) as f32);
            if k(x) > 0.3 {
                let wanted = subject(y).map(|v| t.encode(v));
                color = (0..3).fold(color, |e, c| e.max((o[c] - wanted[c]).abs()));
            }
        }
        // Skin that lets some green through looks like yellow, so its key is too dense.
        assert!(key < 0.27 && mean < 0.03, "{screen:?}: {key} {mean}");
        assert!(color < 0.12, "{screen:?}: {color}");
    }
    // Without a screen, everything stays.
    let plain = Image::from_fn(96, 64, |x, _| [0.6, 0.4, x as f32 / 200.0, 1.0]);
    let out = srgb(&edited(|c| c.screen.enabled = true), &plain);
    let same = srgb(&NodeGraph::default(), &plain);
    assert!(max_error(&out, &same) < 2e-3);
}

#[test]
fn a_node_can_blend_and_leave_channels_alone() {
    let src = ramp();
    let before = srgb(&NodeGraph::default(), &src);
    let red = srgb(
        &edited(|c| {
            c.primaries.offset.master = 0.05;
            c.channels = [true, false, false];
        }),
        &src,
    );
    // Channels are those of the timeline, whose primaries differ from sRGB's.
    assert!(max_error(&before, &red) > 0.02);
    let multiplied = srgb(&edited(|c| c.blend = BlendMode::Multiply), &src);
    let mean = |i: &Image| i.pixels.iter().map(|p| p[1]).sum::<f32>();
    assert!(mean(&multiplied) < mean(&before) * 0.8);
    let off = srgb(
        &edited(|c| {
            c.primaries.offset.master = 0.3;
            c.channels = [false; 3];
        }),
        &src,
    );
    assert!(max_error(&before, &off) < 1e-4);
}

#[test]
fn the_chroma_luma_grid_moves_only_colors_near_its_axis() {
    // Orange, its opposite, and a green far from both; then greys.
    let colors = [
        [0.8, 0.45, 0.2],
        [0.2, 0.45, 0.6],
        [0.2, 0.6, 0.2],
        [0.5; 3],
    ];
    let src = Image::from_fn(4, 1, |x, _| {
        let [r, g, b] = colors[x as usize];
        [r, g, b, 1.0]
    });
    let g = |dx: f32, dy: f32| {
        edited(move |c| {
            c.warper.chroma_luma[0].points = (0..7)
                .flat_map(|luma| {
                    (6..9).map(move |chroma| AxisPoint {
                        chroma,
                        luma,
                        dx,
                        dy,
                    })
                })
                .collect();
        })
    };
    let (before, more) = (srgb(&g(0.0, 0.0), &src), srgb(&g(0.15, 0.0), &src));
    let spread = |i: &Image, x: u32| i.at(x, 0)[0] - i.at(x, 0)[2];
    let change = |i: &Image, x: u32| {
        let (a, b) = (before.at(x, 0), i.at(x, 0));
        (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max)
    };
    assert!(spread(&more, 0) > spread(&before, 0) + 0.02, "more orange");
    for x in 1..4 {
        assert!(change(&more, x) < 0.02, "{x}: {}", change(&more, x));
    }
    let brighter = srgb(&g(0.0, 0.05), &src);
    assert!(brighter.at(0, 0)[1] > before.at(0, 0)[1] + 0.02);
}

#[test]
fn a_pin_brings_its_color_to_the_target_and_an_idle_one_holds_its_own() {
    // Two hues, in the plane that sampling a color reports.
    let place = |rgb: [f32; 3]| {
        let [hue, saturation, _] = describe(ColorSpace::DAVINCI, rgb);
        let (s, c) = (hue * std::f32::consts::TAU).sin_cos();
        [saturation * c, saturation * s]
    };
    let colors = [[0.43, 0.4, 0.38], [0.38, 0.4, 0.43]];
    let src = Image::from_fn(2, 1, |x, _| {
        let [r, g, b] = colors[x as usize];
        [r, g, b, 1.0]
    });
    let [from, other] = colors.map(place);
    let pin = |at: [f32; 2]| WarpPin {
        x: at[0],
        y: at[1],
        range: 1.5,
        ..Default::default()
    };
    let render = |pins: Vec<WarpPin>| {
        let g = edited(move |c| c.warper.pins = pins.clone());
        working(&g, &src)
    };
    let at = |i: &Image, x: u32| place([0, 1, 2].map(|c| i.at(x, 0)[c]));
    let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < 2e-3;

    let mut moved = pin(from);
    (moved.dx, moved.dy) = (0.05, -0.08);
    let target = [from[0] + 0.05, from[1] - 0.08];
    let alone = render(vec![moved]);
    assert!(near(at(&alone, 0), target), "{:?}", at(&alone, 0));
    assert!(!near(at(&alone, 1), other), "within its range");
    let held = render(vec![moved, pin(other)]);
    assert!(near(at(&held, 0), target));
    assert!(near(at(&held, 1), other));

    // Exposure is a gain in light, and tones can be left out.
    let mut bright = pin(from);
    bright.exposure = 1.0;
    let t = ColorSpace::DAVINCI.transfer;
    let out = render(vec![bright]);
    for c in 0..3 {
        let gain = t.decode(out.at(0, 0)[c]) / t.decode(colors[0][c]);
        assert!((gain - 2.0).abs() < 0.01, "{gain}");
    }
    (bright.low, bright.high, bright.pivot) = (0.0, 1.0, 1.5);
    assert!(max_error(&render(vec![bright]), &render(vec![])) < 1e-4);
}

#[test]
fn twelve_printer_points_are_a_stop() {
    let mut c = Corrector::default();
    c.add_printer_points(ColorSpace::DAVINCI, [12.0, 12.0, 12.0]);
    let t = ColorSpace::DAVINCI.transfer;
    let light = t.decode(t.encode(0.18) + c.primaries.offset.master);
    assert!((light / 0.18 - 2.0).abs() < 1e-3, "{light}");
    c.add_printer_points(ColorSpace::DAVINCI, [0.0, 0.0, -1.0]);
    let o = c.primaries.offset;
    assert!(o.r == 0.0 && o.b < 0.0);
}

#[test]
fn a_key_makes_the_finished_picture_transparent() {
    let mut g = edited(|c| c.primaries.gain.master = 1.2);
    let key = g.append(Corrector::default());
    let c = g.corrector_mut(key).unwrap();
    c.windows.push(Window {
        shape: WindowShape::Linear { softness: [0.0; 4] },
        center: [0.25, 0.5],
        size: [0.25, 0.5],
        ..Window::default()
    });
    // It may lie beside the way to the output.
    g.output = 1;
    let src = Image::from_fn(64, 32, |_, _| [0.4, 0.4, 0.4, 1.0]);
    let opaque = srgb(&g, &src);
    g.connect_alpha(Some(key)).unwrap();
    let o = srgb(&g, &src);
    assert_eq!(o.at(8, 16)[0], opaque.at(8, 16)[0]);
    assert_eq!(o.at(56, 16)[0], opaque.at(56, 16)[0]);
    assert!(o.at(8, 16)[3] > 0.99 && o.at(56, 16)[3] < 0.01);
    let last = g.append(Corrector::default());
    g.connect_alpha(Some(last)).unwrap();
    assert!(srgb(&g, &src).at(56, 16)[3] > 0.99);
    g.remove(last).unwrap();
    assert_eq!(g.alpha, None);
    assert!(g.connect_alpha(Some(99)).is_err());
}

/// A ball in the middle, in front of a wall. Known for the first frame only.
struct Ball;

impl MaskSource for Ball {
    fn mask(&self, _: &str, _: u32) -> Option<Mask> {
        None
    }
    fn depth(&self, frame: u32) -> Option<Depth> {
        let n = crispen_core::depth::DEPTH_SIZE;
        let values: Vec<f32> = (0..n * n)
            .map(|i| {
                let at = |v: usize| v as f32 / n as f32 - 0.5;
                let inside = 0.09 - at(i % n).powi(2) - at(i / n).powi(2);
                if inside > 0.0 {
                    0.6 + inside.sqrt()
                } else {
                    0.1
                }
            })
            .collect();
        (frame == 0).then(|| Depth::new(&values))
    }
}

#[test]
fn depth_selects_and_relights() {
    let src = Image::from_fn(100, 100, |x, y| {
        let ball = (x as f32 - 49.5).hypot(y as f32 - 49.5) < 30.0;
        let v = if ball { 0.5 } else { 0.4 };
        [v, v, v, 1.0]
    });
    let render_of = |g: &NodeGraph, frame, src: &Image| {
        let rq = RenderRequest {
            reach: &[],
            graphs: &[g],
            luts: &LutLibrary::default(),
            source_size: [100; 2],
            output_size: [100; 2],
            source_space: ColorSpace::SRGB,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &Default::default(),
            masks: &Ball,
            frame,
            frames: 2,
            view: View::Final,
            keep_timeline: false,
        };
        cpu::render(&plan(&rq).unwrap(), src)
    };
    let render = |g: &NodeGraph, frame| render_of(g, frame, &src);
    let level = |i: &Image, x, y| i.at(x, y)[0];

    let mut g = edited(|c| {
        c.primaries.offset.master = 0.2;
        (c.depth.enabled, c.depth.low_soft) = (true, 0.1);
    });
    let o = render(&g, 0);
    assert!(level(&o, 50, 50) > 0.6, "the ball changes");
    assert!((level(&o, 5, 50) - 0.4).abs() < 0.01, "the wall does not");
    g.corrector_mut(1).unwrap().depth.invert = true;
    let o = render(&g, 0);
    assert!((level(&o, 50, 50) - 0.5).abs() < 0.01 && level(&o, 5, 50) > 0.5);
    // Where the depth is not known, nothing happens.
    assert!(max_error(&render(&g, 1), &src) < 0.01);

    // Focused on the ball, the wall behind it is blurred but not into the ball.
    let mut line = src.clone();
    for y in 0..100 {
        for x in [5, 50] {
            line.pixels[y * 100 + x] = [0.9, 0.9, 0.9, 1.0];
        }
    }
    let blurred = |focus| {
        let g = edited(|c| {
            (c.lens_blur.radius, c.lens_blur.by_depth) = (0.05, true);
            c.lens_blur.focus = focus;
        });
        render_of(&g, 0, &line)
    };
    let ball_sharp = blurred(1.0);
    assert!(level(&ball_sharp, 50, 50) > 0.88 && level(&ball_sharp, 5, 50) < 0.75);
    assert!((level(&ball_sharp, 40, 50) - 0.5).abs() < 0.01);
    let wall_sharp = blurred(0.0);
    assert!(level(&wall_sharp, 50, 50) < 0.75 && level(&wall_sharp, 5, 50) > 0.88);
    // A tilted lens needs no depth, but depth comes first.
    let both = |by_depth, tilt| {
        let g = edited(|c| {
            (c.lens_blur.radius, c.lens_blur.focus) = (0.05, 1.0);
            (c.lens_blur.by_depth, c.lens_blur.tilt) = (by_depth, tilt);
        });
        render_of(&g, 0, &line)
    };
    assert_eq!(max_error(&both(true, true), &ball_sharp), 0.0);
    assert!(max_error(&both(false, true), &ball_sharp) > 0.01);

    let lit = |kind, position, height| {
        edited(|c| {
            c.relight = Relight {
                enabled: true,
                kind,
                position,
                height,
                ..Relight::default()
            }
        })
    };
    let g = lit(LightKind::Sun, [0.0, 0.5], 0.5);
    let o = render(&g, 0);
    assert!(level(&o, 30, 50) > level(&o, 70, 50) + 0.1);
    assert!((level(&o, 50, 32) - level(&o, 50, 68)).abs() < 0.01);
    assert!(max_error(&render(&g, 1), &src) < 0.01);
    // A lamp in front of the wall lights it most where it hangs.
    let o = render(&lit(LightKind::Lamp, [0.1, 0.1], 1.0), 0);
    assert!(level(&o, 10, 10) > level(&o, 90, 10) + 0.1);
}

#[test]
fn a_connected_key_leaves_the_color_space_of_a_node_alone() {
    let picture = Image::from_fn(16, 16, |x, y| {
        [0.2 + x as f32 * 0.03, 0.4, 0.3 + y as f32 * 0.02, 1.0]
    });
    let make = |linked: bool| {
        let mut graph = NodeGraph::empty();
        // Its key is 1 everywhere.
        let all = graph.append(Corrector::default());
        let mut c = Corrector {
            color_space: Some("acescct".parse().unwrap()),
            ..Default::default()
        };
        c.primaries.gain.r = 1.2;
        let node = graph.append(c);
        if linked {
            graph.add_key(all, node).unwrap();
        }
        working(&graph, &picture)
    };
    let (plain, linked) = (make(false), make(true));
    for (a, b) in plain.pixels.iter().zip(&linked.pixels) {
        assert!(
            a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5),
            "{a:?} {b:?}"
        );
    }
}

#[test]
fn curved_outlines_are_as_exact_as_the_picture_is_large() {
    // A circle of four curves, a square of four straight ones.
    let k = 0.552_284_8;
    let circle = [
        [0.0, -1.0, -k, 0.0, k, 0.0],
        [1.0, 0.0, 0.0, -k, 0.0, k],
        [0.0, 1.0, k, 0.0, -k, 0.0],
        [-1.0, 0.0, 0.0, k, 0.0, -k],
    ];
    let square = [[-1.0f32, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
        .map(|[x, y]| [x, y, 0.0, 0.0, 0.0, 0.0]);
    let corners: Vec<_> = square.iter().map(|p| [p[0], p[1]]).collect();
    assert_eq!(curve_lines(&square, [2000.0; 2]), corners);
    for radius in [20.0f32, 400.0, 2000.0] {
        let lines = curve_lines(&circle, [radius; 2]);
        for (i, a) in lines.iter().enumerate() {
            let b = lines[(i + 1) % lines.len()];
            let middle = ((a[0] + b[0]) * 0.5).hypot((a[1] + b[1]) * 0.5);
            // Four Bézier curves are a circle to 0.03 percent.
            assert!((1.0 - middle) * radius < 0.26, "{radius}: {middle}");
        }
        assert!(lines.len() < 220, "{radius}: {}", lines.len());
    }
}

#[test]
fn a_node_leaves_the_picture_in_another_space() {
    let src = ramp();
    let to = |space: &str| SpaceTransform {
        to: Some(space.parse().unwrap()),
        ..Default::default()
    };
    let changed = |t: SpaceTransform| edited(|c| c.transform = Some(t));
    // The same as the output's transform, with every kind of rendering.
    let aces = ToneMap::Aces1 {
        peak: Aces1Peak::SdrVideo,
    };
    let log: ColorSpace = "arri-logc3".parse().unwrap();
    for (space, tone_map) in [
        ("srgb", ToneMap::Auto),
        ("rec709", aces),
        (
            "rec2100-pq",
            ToneMap::Aces2 {
                limit: Aces2Limit::Output,
            },
        ),
        ("s-log3", ToneMap::Auto),
    ] {
        let out = OutputTransform {
            space: space.parse().unwrap(),
            tone_map,
            ..Default::default()
        };
        let plain = NodeGraph::default();
        let shown = render_with(&plain, &src, log, &out, View::Final);
        let g = changed(SpaceTransform {
            tone_map,
            ..to(space)
        });
        let own = render_to(&g, &src, log, None, View::Final);
        let e = max_error(&shown, &own);
        assert!(e < 5e-6, "{space}: {e}");
    }
    // There and back, also for what is brighter than white.
    // PQ holds neither more than 10,000 nits nor colors beyond Rec.2020.
    let bright = Image::from_fn(16, 4, |x, _| [x as f32 / 15.0, 0.4, 0.2, 1.0]);
    let mild = Image::from_fn(16, 4, |x, _| [0.3 + x as f32 / 50.0, 0.45, 0.4, 1.0]);
    for (space, src) in [
        ("cineon", &bright),
        ("rec709", &bright),
        ("acescg", &bright),
        ("rec2100-pq", &mild),
    ] {
        let plain = working(&NodeGraph::default(), src);
        let mut g = changed(SpaceTransform {
            tone_map: ToneMap::None,
            gamut_compress: false,
            ..to(space)
        });
        let back = g.append(Corrector::default());
        g.corrector_mut(back).unwrap().transform = Some(SpaceTransform {
            from: Some(space.parse().unwrap()),
            tone_map: ToneMap::None,
            ..Default::default()
        });
        let e = max_error(&plain, &working(&g, src));
        assert!(e < 2e-4, "{space}: {e}");
    }
    // One without settings does nothing.
    let same = working(&changed(SpaceTransform::default()), &src);
    assert_eq!(same, working(&NodeGraph::default(), &src));
}

/// CIE x and y of light in Rec.2020, by the matrix that ITU-R BT.2020 gives.
fn chromaticity([r, g, b, _]: [f32; 4]) -> [f32; 2] {
    let x = 0.636958 * r + 0.144617 * g + 0.168881 * b;
    let y = 0.262700 * r + 0.677998 * g + 0.059302 * b;
    let z = 0.028073 * g + 1.060985 * b;
    [x, y].map(|v| v / (x + y + z))
}

/// How far a chromaticity lies outside of P3.
fn beyond_p3([x, y]: [f32; 2]) -> f32 {
    let p = [[0.68, 0.32], [0.265, 0.69], [0.15, 0.06]];
    let side = |a: [f32; 2], b: [f32; 2]| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        (dy * (x - a[0]) - dx * (y - a[1])) / dx.hypot(dy)
    };
    let all = [side(p[0], p[1]), side(p[1], p[2]), side(p[2], p[0])];
    all.into_iter().fold(0.0, f32::max)
}

#[test]
fn a_display_can_be_limited_to_the_colors_of_a_smaller_one() {
    // All hues, from grey to beyond Rec.2020, and from dark to bright.
    let wide = ColorSpace::ACESCG;
    let src = Image::from_fn(72, 40, |x, y| {
        let hue = x as f32 / 72.0 * std::f32::consts::TAU;
        let (strong, light) = (
            (y % 8) as f32 / 7.0,
            [0.02, 0.18, 0.6, 2.0, 8.0][y as usize / 8],
        );
        let part = |turn: f32| light * (1.0 + 1.1 * strong * ((hue - turn).cos() - 0.3));
        [part(0.0), part(2.1), part(4.2), 1.0]
    });
    let pq: ColorSpace = "rec2100-pq".parse().unwrap();
    let light = |i: &Image| {
        let tf = pq.transfer.params();
        let all = i.pixels.iter().map(|p| {
            let v = decode_rgb(&tf, [p[0], p[1], p[2]]);
            [v[0], v[1], v[2], 1.0]
        });
        all.collect::<Vec<_>>()
    };
    let aces = ToneMap::Aces2 {
        limit: Aces2Limit::Output,
    };
    let film = ToneMap::Aces1 {
        peak: Aces1Peak::Nits1000,
    };
    for tone_map in [ToneMap::Neutral, ToneMap::None, aces, film] {
        for gamut_compress in [true, false] {
            let all = OutputTransform {
                space: pq,
                tone_map,
                gamut_compress,
                ..Default::default()
            };
            let limited = OutputTransform {
                gamut_limit: Some(Gamut::P3D65),
                ..all.clone()
            };
            let plain = NodeGraph::default();
            let [free, kept] =
                [&all, &limited].map(|o| light(&render_with(&plain, &src, wide, o, View::Final)));
            let worst = |v: &[[f32; 4]]| {
                let seen = v.iter().filter(|p| p[0] + p[1] + p[2] > 1e-3);
                seen.map(|p| beyond_p3(chromaticity(*p)))
                    .fold(0.0, f32::max)
            };
            assert!(worst(&free) > 0.03, "{tone_map:?}: {}", worst(&free));
            assert!(worst(&kept) < 1e-3, "{tone_map:?}: {}", worst(&kept));
            // Greys stay as they are.
            for y in (0..40).step_by(8) {
                let (a, b) = (free[y * 72], kept[y * 72]);
                let far = (0..3)
                    .map(|c| (a[c] / b[c] - 1.0).abs())
                    .fold(0.0, f32::max);
                assert!(far < 2e-3, "{tone_map:?}: {a:?} {b:?}");
            }
        }
    }

    // A larger gamut is no limit, and neither is any on a working space.
    for (space, limit) in [("p3-d65", Gamut::Rec2020), ("acescg", Gamut::Rec709)] {
        let all = OutputTransform {
            space: space.parse().unwrap(),
            ..Default::default()
        };
        let limited = OutputTransform {
            gamut_limit: Some(limit),
            ..all.clone()
        };
        let plain = NodeGraph::default();
        let [a, b] = [&all, &limited].map(|o| render_with(&plain, &src, wide, o, View::Final));
        assert_eq!(a, b, "{space}");
    }
}

#[test]
fn a_node_can_limit_colors() {
    let pq: ColorSpace = "rec2100-pq".parse().unwrap();
    let green = Image::from_pixels(1, 1, vec![[0.1, 0.6, 0.1, 1.0]]).unwrap();
    let g = edited(|c| {
        c.transform = Some(SpaceTransform {
            from: Some(pq),
            to: Some(pq),
            gamut_limit: Some(Gamut::P3D65),
            ..Default::default()
        });
    });
    let [before, after] = [&NodeGraph::default(), &g].map(|g| {
        let p = render_to(g, &green, pq, None, View::Final).at(0, 0);
        let v = decode_rgb(&pq.transfer.params(), [p[0], p[1], p[2]]);
        beyond_p3(chromaticity([v[0], v[1], v[2], 1.0]))
    });
    assert!(before > 0.05 && after < 1e-3, "{before} {after}");
}

#[test]
fn light_rays_carry_the_light_of_their_source() {
    // One bright square on black, in linear light.
    let src = Image::from_fn(480, 270, |x, y| {
        let lit = (200..204).contains(&x) && (100..104).contains(&y);
        let v = if lit { 8.0 } else { 0.0 };
        [v, v * 0.5, 0.0, 1.0]
    });
    let render = |change: &dyn Fn(&mut Corrector)| {
        linear_light(&src, |c| {
            (c.rays.amount, c.rays.threshold) = (1.0, 0.0);
            (c.rays.length, c.rays.soften) = (0.4, 0.0);
            change(c);
        })
    };
    let brightness = |i: &Image| {
        let own = |p: usize| i.pixels[p][0] - src.pixels[p][0];
        (0..i.pixels.len()).map(own).sum::<f32>()
    };
    // 16 pixels of what lies above mid grey.
    let light = 16.0 * (8.0 - 0.18);

    // Parallel rays only go one way, and no light gets lost.
    let right = render(&|c| (c.rays.parallel, c.rays.angle) = (true, -90.0));
    assert!((brightness(&right) / light - 1.0).abs() < 0.02);
    assert!(right.at(230, 102)[0] > 0.1 && right.at(190, 102)[0] == 0.0);
    assert!(right.at(230, 90)[0] == 0.0 && right.at(330, 102)[0] == 0.0);
    let ratio = right.at(230, 102)[1] / right.at(230, 102)[0];
    assert!((ratio - 0.5).abs() < 1e-3, "{ratio}");
    // They are even at first and then fade; without that they end at once.
    let [a, b, c] = [220, 250, 300].map(|x| right.at(x, 102)[0]);
    assert!((a / b - 1.0).abs() < 0.03 && c < 0.4 * b, "{a} {b} {c}");
    let hard = render(&|c| {
        (c.rays.parallel, c.rays.angle, c.rays.fade) = (true, -90.0, 0.0);
    });
    let [b, c] = [250, 290].map(|x| hard.at(x, 102)[0]);
    assert!((b / c - 1.0).abs() < 0.03, "{b} {c}");
    assert!((brightness(&hard) / light - 1.0).abs() < 0.02);

    // From a place to the upper left, they go on to the lower right and get wider.
    let away = render(&|c| c.rays.position = [100.0 / 480.0, 0.0]);
    assert!(away.at(240, 140)[0] > 0.05 && away.at(160, 60)[0] == 0.0);
    assert!(away.at(240, 102)[0] == 0.0 && away.at(202, 140)[0] == 0.0);

    // Only from what the key selects, but over the whole picture.
    let window = |x: f32| {
        move |c: &mut Corrector| {
            (c.rays.parallel, c.rays.angle, c.rays.from_key) = (true, -90.0, true);
            c.windows.push(Window {
                shape: WindowShape::Circle { softness: 0.0 },
                center: [x, 102.0 / 270.0],
                size: [0.05, 0.05],
                ..Window::default()
            });
        }
    };
    let inside = render(&window(202.0 / 480.0));
    assert!((inside.at(250, 102)[0] / right.at(250, 102)[0] - 1.0).abs() < 0.02);
    let beside = render(&window(0.8));
    assert_eq!(brightness(&beside), 0.0);

    // Shimmer and haze only take light away.
    for change in [
        |c: &mut Corrector| c.rays.shimmer = 1.0,
        |c: &mut Corrector| c.rays.haze = 1.0,
    ] {
        let less = render(&|c| {
            (c.rays.parallel, c.rays.angle) = (true, -90.0);
            change(c);
        });
        let part = brightness(&less) / light;
        assert!((0.05..0.95).contains(&part), "{part}");
    }
}

#[test]
fn stars_follow_from_the_shape_of_the_iris() {
    let at = [201, 131];
    let src = Image::from_fn(480, 270, |x, y| {
        let v = if [x, y] == at { 100.0 } else { 0.0 };
        [v, v * 0.5, 0.0, 1.0]
    });
    let render = |change: &dyn Fn(&mut Corrector)| {
        linear_light(&src, |c| {
            (c.starburst.amount, c.starburst.threshold) = (1.0, 0.0);
            (c.starburst.length, c.starburst.width) = (0.35, 0.02);
            change(c);
        })
    };
    let own = |i: &Image, p: usize, c: usize| i.pixels[p][c] - src.pixels[p][c];
    let all = |i: &Image, c: usize| (0..i.pixels.len()).map(|p| own(i, p, c)).sum::<f32>();
    // Brightness so far from the light, clockwise from above.
    let there = |i: &Image, degrees: f32, far: f32| {
        let (s, c) = degrees.to_radians().sin_cos();
        let x = at[0] as f32 + 0.5 + s * far;
        i.bilinear(x, at[1] as f32 + 0.5 - c * far)[0]
    };

    // All light arrives, in its own color, and none beyond the arms.
    let star = render(&|_| ());
    for (c, light) in [(0, 99.82), (1, 49.91), (2, 0.0)] {
        assert!((all(&star, c) - light).abs() < 0.002 * 100.0, "{c}");
    }
    assert!(there(&star, 0.0, 97.0).abs() < 1e-5);
    // Arms at right angles to the six blades, and the same on both sides.
    for degrees in [0.0, 60.0, 120.0, 180.0, 240.0, 300.0] {
        let (arm, gap) = (
            there(&star, degrees, 50.0),
            there(&star, degrees + 30.0, 50.0),
        );
        assert!(arm > 2.0 * gap && gap > 0.0, "{degrees}: {arm} {gap}");
        let same = there(&star, 0.0, 50.0);
        assert!((arm / same - 1.0).abs() < 0.1, "{degrees}: {arm} {same}");
    }
    // Five blades make ten arms, and turning the iris turns them.
    let five = render(&|c| (c.starburst.blades, c.starburst.rotation) = (5, 10.0));
    for i in 0..10 {
        let degrees = 10.0 + 36.0 * i as f32;
        let (arm, gap) = (
            there(&five, degrees, 60.0),
            there(&five, degrees + 18.0, 60.0),
        );
        assert!(arm > 1.5 * gap, "{degrees}: {arm} {gap}");
    }

    // Behind a round iris there is Airy's disc, whose first dark ring is at 1.22 times
    // the wavelength by the width of the iris, and whose first bright one has 1.75 % of
    // the light in the middle. All waves together fill the dark ring a little.
    let round = render(&|c| {
        let s = &mut c.starburst;
        (s.curvature, s.faint, s.rainbow, s.width) = (1.0, 0.0, 1.0, 0.1);
        s.length = 1.0;
    });
    let ring = |c: usize| {
        let light = |far: usize| own(&round, at[1] as usize * 480 + at[0] as usize + far, c);
        let dark = (20..50).min_by(|&a, &b| light(a).total_cmp(&light(b)));
        let dark = dark.expect("not empty");
        let bright = (dark..70).map(light).fold(0.0, f32::max);
        (
            dark as f32 / 27.0,
            light(dark) / light(0),
            bright / light(0),
        )
    };
    let ((red, empty, bright), (green, ..)) = (ring(0), ring(1));
    assert!((red / (1.22 * 605.0 / 550.0) - 1.0).abs() < 0.04, "{red}");
    assert!(
        (green / (1.22 * 545.0 / 550.0) - 1.0).abs() < 0.04,
        "{green}"
    );
    assert!(
        empty < 0.003 && (0.012..0.0175).contains(&bright),
        "{empty} {bright}"
    );
}

#[test]
fn reflections_are_scaled_around_the_lens() {
    // A light to the upper left of the middle, 60 and 30 pixels away.
    let src = Image::from_fn(480, 270, |x, y| {
        let lit = (176..184).contains(&x) && (101..109).contains(&y);
        let v = if lit { 4.0 } else { 0.0 };
        [v, v, v * 0.5, 1.0]
    });
    let render = |e: Reflection, change: &dyn Fn(&mut Corrector)| {
        linear_light(&src, |c| {
            (c.reflections.amount, c.reflections.threshold) = (1.0, 0.0);
            c.reflections.elements = vec![e];
            change(c);
        })
    };
    // Sum, middle and standard deviations of what was added to one channel.
    let found = |i: &Image, c: usize| {
        let (mut sum, mut at, mut square) = (0.0f64, [0.0f64; 2], [0.0f64; 2]);
        for (p, (a, b)) in i.pixels.iter().zip(&src.pixels).enumerate() {
            let v = f64::from(a[c] - b[c]);
            let place = [p as u32 % 480, p as u32 / 480].map(|v| f64::from(v) + 0.5);
            sum += v;
            for k in 0..2 {
                at[k] += v * place[k];
                square[k] += v * place[k] * place[k];
            }
        }
        let at = at.map(|a| a / sum);
        let wide = [0, 1].map(|k| (square[k] / sum - at[k] * at[k]).max(0.0).sqrt());
        (sum, at, wide)
    };
    let near = |a: [f64; 2], b: [f64; 2], most: f64| {
        assert!(
            (a[0] - b[0]).abs() < most && (a[1] - b[1]).abs() < most,
            "{a:?} {b:?}"
        );
    };
    let plain = |position| Reflection {
        position,
        blur: 0.0,
        brightness: 1.0,
        ..Reflection::default()
    };
    let light = 64.0 * (4.0 - 0.18);

    // Opposite, as large as the light and half as large, and twice as large around it.
    for (position, place) in [
        (1.0, [300.0, 165.0]),
        (0.5, [270.0, 150.0]),
        (-2.0, [120.0, 75.0]),
    ] {
        let (sum, at, _) = found(&render(plain(position), &|_| ()), 0);
        near(at, place, 0.1);
        let size = f64::from(position * position);
        assert!(
            (sum / (light * size) - 1.0).abs() < 0.02,
            "{position}: {sum}"
        );
    }
    // Blur keeps the light and its place. A disc with a radius of 13.5 pixels has a
    // standard deviation of half of that, and so has the soft one.
    for soft in [false, true] {
        let blurred = Reflection {
            blur: 0.05,
            soft,
            ..plain(1.0)
        };
        let round = |c: &mut Corrector| c.reflections.blades = 0;
        let (sum, at, wide) = found(&render(blurred, &round), 1);
        near(at, [300.0, 165.0], 0.3);
        near(wide, [7.1, 7.1], 0.5);
        assert!((sum / light - 1.0).abs() < 0.03, "{soft}: {sum}");
    }
    // Stretched to both sides only.
    let long = Reflection {
        stretch: 0.4,
        fade: 0.0,
        ..plain(1.0)
    };
    let (sum, at, wide) = found(&render(long, &|_| ()), 0);
    near(at, [300.0, 165.0], 0.6);
    near(wide, [108.0 / 3f64.sqrt(), 2.3], 1.5);
    assert!((sum / light - 1.0).abs() < 0.02, "{sum}");
    // An anamorphic lens has them further out to the sides, and wider.
    let squeeze = |c: &mut Corrector| c.reflections.anamorphic = 2.0;
    let (_, at, wide) = found(&render(plain(1.0), &squeeze), 0);
    near(at, [360.0, 165.0], 0.1);
    near(wide, [4.6, 2.3], 0.3);
    // Red is larger than blue.
    let rainbow = Reflection {
        rainbow: 1.0,
        ..plain(1.0)
    };
    let split = render(rainbow, &|_| ());
    let [red, blue] = [0, 2].map(|c| found(&split, c).1[0]);
    assert!(
        (red - 303.0).abs() < 0.2 && (blue - 297.0).abs() < 0.2,
        "{red} {blue}"
    );
}

#[test]
fn a_moving_camera_spreads_light_along_its_way() {
    // A dot 80 pixels to the right of the middle.
    let src = Image::from_fn(480, 270, |x, y| {
        let lit = (318..322).contains(&x) && (133..137).contains(&y);
        let v = if lit { 50.0 } else { 0.0 };
        [v, v, v, 1.0]
    });
    let render = |change: &dyn Fn(&mut CameraBlur)| {
        let i = linear_light(&src, |c| change(&mut c.camera_blur));
        let (mut sum, mut at) = (0.0f64, [0.0f64; 2]);
        for (p, v) in i.pixels.iter().enumerate() {
            let place = [p as u32 % 480, p as u32 / 480].map(|v| f64::from(v) + 0.5);
            sum += f64::from(v[0]);
            at = [0, 1].map(|k| at[k] + f64::from(v[0]) * place[k]);
        }
        (i, sum / 800.0, at.map(|a| a / sum))
    };
    let near = |a: [f64; 2], b: [f64; 2]| {
        assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 0.3, "{a:?} {b:?}");
    };

    // 54 pixels up: even on the way, and nothing beyond it.
    let (up, sum, at) = render(&|m| (m.length, m.angle) = (0.2, 90.0));
    near(at, [320.0, 135.0]);
    assert!((sum - 1.0).abs() < 0.01, "{sum}");
    let light = |y| up.at(320, y)[0];
    for y in [112, 125, 135, 158] {
        assert!(
            (light(y) / (50.0 * 4.0 / 54.0) - 1.0).abs() < 0.03,
            "{y}: {}",
            light(y)
        );
    }
    assert!(light(104) < 1e-3 && light(166) < 1e-3);
    // From here on, it only goes up.
    let here = |m: &mut CameraBlur| (m.length, m.angle, m.from_here) = (0.2, 90.0, true);
    near(render(&here).2, [320.0, 135.0 - 27.0]);
    // With soft ends there is most light in the middle.
    let soft = |m: &mut CameraBlur| (m.length, m.angle, m.soft) = (0.2, 90.0, true);
    let (slow, sum, _) = render(&soft);
    let [end, middle] = [113, 135].map(|y| slow.at(320, y)[0]);
    assert!(
        (sum - 1.0).abs() < 0.01 && middle > 3.0 * end,
        "{sum} {end} {middle}"
    );

    // Half as large again: from 80 to 120 pixels away.
    let (zoomed, ..) = render(&|m| (m.zoom, m.from_here) = (0.5, true));
    let lit: Vec<_> = (240..480).filter(|&x| zoomed.at(x, 135)[0] > 0.5).collect();
    let ends = [lit[0], lit[lit.len() - 1]];
    assert!(
        ends[0].abs_diff(318) <= 2 && ends[1].abs_diff(362) <= 3,
        "{ends:?}"
    );
    // Zooming in shows nothing from beyond the edges: a ramp stays one, and its middle
    // stays where it is.
    let ramp = Image::from_fn(480, 270, |x, _| {
        let v = (x as f32 + 0.5) / 480.0;
        [v, v, v, 1.0]
    });
    let closer = linear_light(&ramp, |c| c.camera_blur.zoom = 0.6);
    for x in [60, 150, 240, 330, 420] {
        // The mean of 1 / size over the movement, from 1 / √1.6 to √1.6.
        let (half, rate) = (1.6f32.sqrt(), 1.6f32.ln());
        let scale = (half - 1.0 / half) / rate;
        let v = 0.5 + ((x as f32 + 0.5) / 480.0 - 0.5) * scale;
        assert!(
            (closer.at(x, 135)[0] - v).abs() < 0.004,
            "{x}: {} {v}",
            closer.at(x, 135)[0]
        );
    }
    // A quarter turn clockwise ends below the middle.
    let (turned, sum, at) = render(&|m| (m.roll, m.from_here) = (90.0, true));
    assert!(turned.at(240, 214)[0] > 0.1 && turned.at(240, 56)[0] < 1e-3);
    let mean = 80.0 * std::f64::consts::FRAC_2_PI;
    near(at, [240.0 + mean, 135.0 + mean]);
    assert!((sum - 1.0).abs() < 0.01, "{sum}");
}

#[test]
fn a_mosaic_shows_the_mean_light_of_its_cells() {
    let src = Image::from_fn(300, 200, |x, y| {
        let v = ((x * 7 + y * 13) % 11) as f32 / 10.0 + x as f32 / 300.0;
        [v, 1.0 - v / 3.0, 0.2, 1.0]
    });
    let render = |cells| linear_light(&src, |c| (c.mosaic.size, c.mosaic.cells) = (0.1, cells));
    // Cells of 20 pixels, one of them in the middle.
    let squares = render(MosaicCells::Squares);
    for (x, y) in [(140, 90), (40, 130), (280, 30)] {
        let mut mean = [0.0f32; 3];
        for (i, j) in (0..400).map(|i| (x + i % 20, y + i / 20)) {
            mean = std::array::from_fn(|c| mean[c] + src.at(i, j)[c] / 400.0);
        }
        for (i, j) in [(1, 1), (10, 10), (18, 3)] {
            let v = squares.at(x + i, y + j);
            let far = (0..3).map(|c| (v[c] - mean[c]).abs()).fold(0.0, f32::max);
            assert!(far < 2e-3, "{x} {y}: {v:?} {mean:?}");
        }
    }
    // Hexagons are even inside too, differ from their neighbours and keep the light.
    let hexagons = render(MosaicCells::Hexagons);
    assert_eq!(hexagons.at(150, 100), hexagons.at(154, 106));
    assert!((hexagons.at(150, 100)[0] - hexagons.at(170, 100)[0]).abs() > 0.01);
    let light = |i: &Image| i.pixels.iter().map(|p| p[0]).sum::<f32>();
    assert!((light(&hexagons) / light(&src) - 1.0).abs() < 0.01);
}

#[test]
fn a_lens_flare_follows_its_light() {
    let src = Image::from_fn(480, 270, |x, y| {
        let lit = (110..130).contains(&x) && (90..110).contains(&y);
        let v = if lit { 2.0 } else { 0.02 };
        [v, v, v, 1.0]
    });
    let render = |change: &dyn Fn(&mut Corrector)| {
        linear_light(&src, |c| {
            c.flare.amount = 1.0;
            c.flare.position = [120.0 / 480.0, 100.0 / 270.0];
            change(c);
        })
    };
    let added = |i: &Image, x: u32, y: u32| i.at(x, y)[1] - src.at(x, y)[1];
    let plain = render(&|_| ());
    // Brightest at the light, and a reflection on the other side of the middle.
    assert!(added(&plain, 120, 100) > 1.0);
    let [x, y] = [120.0 + 1.7 * 120.0, 100.0 + 1.7 * 35.0];
    let ghost = added(&plain, x as u32, y as u32) - added(&plain, x as u32 + 20, y as u32);
    assert!(ghost > 0.05, "{ghost}");

    // Only as bright as the light in the picture, and gone when that is dark.
    let lit = render(&|c| c.flare.from_light = true);
    let ratio = added(&lit, 300, 150) / added(&plain, 300, 150);
    assert!((1.2..2.05).contains(&ratio), "{ratio}");
    let dark = render(&|c| {
        (c.flare.from_light, c.flare.position) = (true, [0.8, 0.8]);
    });
    assert!(added(&dark, 384, 216) < 0.1);

    // With a tracked window, it goes along and is not cut off by it.
    let windowed = render(&|c| {
        (c.flare.follow_window, c.flare.position) = (true, [0.9, 0.9]);
        c.windows.push(Window {
            center: [120.0 / 480.0, 100.0 / 270.0],
            size: [0.05, 0.05],
            ..Window::default()
        });
    });
    for (x, y) in [(120, 100), (300, 150), (x as u32, y as u32)] {
        assert!((added(&windowed, x, y) - added(&plain, x, y)).abs() < 1e-3);
    }
}

#[test]
fn contrast_pop_keeps_to_its_range() {
    // Fields of rising brightness with fine structure, then a plain edge below.
    let src = Image::from_fn(480, 200, |x, y| {
        let v = if y < 140 {
            let level = [0.05, 0.25, 0.5, 0.65, 0.95][x as usize / 96];
            level
                + if (x / 3 + y / 3) % 2 == 0 {
                    0.02
                } else {
                    -0.02
                }
        } else if x < 240 {
            0.3
        } else {
            0.7
        };
        [v, v * 0.97, v * 0.94, 1.0]
    });
    let render = |amount: f32| {
        let c = edited(|c| {
            c.color_space = Some(ColorSpace::SRGB);
            c.contrast_pop.amount = amount;
        });
        srgb(&c, &src)
    };
    // How far apart the bright and the dark squares are, against 0.04 before.
    let structure = |i: &Image, field: u32| {
        let at = |y| i.at(field * 96 + 49, y)[0];
        (at(70) - at(73)).abs() / 0.04
    };
    let strong = render(1.0);
    let part: Vec<f32> = (0..5).map(|f| structure(&strong, f)).collect();
    assert!((part[0] - 1.0).abs() < 0.01 && (part[4] - 1.0).abs() < 0.01);
    // At most six times, where nothing of it is taken for an edge.
    assert!((5.5..6.0).contains(&part[2]), "{part:?}");
    assert!((5.5..6.0).contains(&part[3]), "{part:?}");
    let soft = render(-1.0);
    assert!((0.0..0.1).contains(&structure(&soft, 2)));

    // Colors keep their differences, and far from an edge nothing changes.
    let [r, g, b, _] = strong.at(240 + 49, 70);
    let [r0, g0, b0, _] = src.at(240 + 49, 70);
    assert!((r - g - (r0 - g0)).abs() < 1e-3 && (g - b - (g0 - b0)).abs() < 1e-3);
    assert!((strong.at(150, 190)[0] - src.at(150, 190)[0]).abs() < 0.01);
}

#[test]
fn texture_changes_by_its_size_and_leaves_edges() {
    // Fine squares and broad waves of the same height, and a high edge in the middle.
    let wave = |x: u32| (x as f32 * std::f32::consts::TAU / 64.0).sin();
    let src = Image::from_fn(512, 1080, |x, y| {
        let fine = if (x + y) % 2 == 0 { 0.012 } else { -0.012 };
        let v = if x < 256 { 0.35 } else { 0.65 };
        let v = v + if y < 540 { fine } else { 0.012 * wave(x) };
        [v, v * 0.9, v * 0.8, 1.0]
    });
    let render = |f: fn(&mut Texture)| {
        let c = edited(|c| {
            c.color_space = Some(ColorSpace::SRGB);
            f(&mut c.texture);
        });
        srgb(&c, &src)
    };
    let fine = |i: &Image, x| (i.at(x, 200)[0] - i.at(x + 1, 200)[0]).abs() / 0.024;
    let broad = |i: &Image, x: u32| (i.at(x + 16, 800)[0] - i.at(x + 48, 800)[0]).abs() / 0.024;
    let smooth = render(|t| t.tiny = -1.0);
    assert!(fine(&smooth, 128) < 0.05, "{}", fine(&smooth, 128));
    assert!((broad(&smooth, 64) - 1.0).abs() < 0.02);
    let flat = render(|t| (t.medium, t.coarse, t.rough) = (-1.0, -1.0, -1.0));
    assert!((fine(&flat, 128) - 1.0).abs() < 0.05);
    assert!(broad(&flat, 64) < 0.5, "{}", broad(&flat, 64));
    let strong = render(|t| t.tiny = 1.0);
    assert!((2.0..4.5).contains(&fine(&strong, 128)));

    // The edge stays where it is and as sharp as it was, without halos.
    for i in [&smooth, &flat] {
        for (x, want) in [(240, 0.35), (252, 0.35), (260, 0.65), (272, 0.65)] {
            let mean = (i.at(x, 200)[0] + i.at(x + 1, 200)[0]) * 0.5;
            assert!((mean - want).abs() < 0.008, "{x}: {mean}");
        }
    }
    // It can keep to the shadows.
    let part = render(|t| (t.tiny, t.midtones, t.low, t.high) = (-1.0, 0.0, 0.5, 0.9));
    assert!(fine(&part, 128) < 0.05 && (fine(&part, 384) - 1.0).abs() < 0.02);

    // Half as large, a picture shows the same.
    let small = Image::from_fn(256, 540, |x, y| {
        let [a, b] = [src.at(2 * x, 2 * y), src.at(2 * x + 1, 2 * y)];
        std::array::from_fn(|c| (a[c] + b[c]) * 0.5)
    });
    let c = edited(|c| {
        c.color_space = Some(ColorSpace::SRGB);
        (c.texture.medium, c.texture.coarse, c.texture.rough) = (-1.0, -1.0, -1.0);
    });
    let small = srgb(&c, &small);
    let there = |x: u32| small.at(x / 2, 400)[0];
    assert!((broad(&flat, 64) - (there(80) - there(112)).abs() / 0.024).abs() < 0.1);
}

#[test]
fn texture_of_color_changes_without_brightness_or_hue() {
    // Small squares that differ in color only, and on the right in brightness only.
    let src = Image::from_fn(400, 1080, |x, y| {
        let side = if (x / 2 + y / 2) % 2 == 0 { 1.0 } else { -1.0 };
        let (red, blue) = (0.03 * side, -0.02 * side);
        let green = -(0.2126 * red + 0.0722 * blue) / 0.7152;
        if x < 200 {
            [0.5 + red, 0.5 + green, 0.5 + blue, 1.0]
        } else {
            let v = 0.5 + 0.02 * side;
            [v, v, v, 1.0]
        }
    });
    let render = |f: fn(&mut Texture)| {
        let c = edited(|c| {
            c.color_space = Some(ColorSpace::SRGB);
            f(&mut c.texture);
        });
        srgb(&c, &src)
    };
    let step = |i: &Image, x: u32| {
        let (a, b) = (i.at(x, 500), i.at(x + 2, 500));
        [0, 1, 2].map(|c| a[c] - b[c])
    };
    let light = |d: [f32; 3]| 0.2126 * d[0] + 0.7152 * d[1] + 0.0722 * d[2];
    let before = [step(&src, 100), step(&src, 300)];

    let calm = render(|t| {
        (t.apart, t.color_strength) = (true, 0.6);
        (t.color[0], t.color[1], t.color[2]) = (-1.0, -1.0, -1.0);
    });
    let (color, grey) = (step(&calm, 100), step(&calm, 300));
    assert!(color[0].abs() < 0.3 * before[0][0].abs(), "{color:?}");
    assert!(light(color).abs() < 1e-3, "{color:?}");
    assert!((grey[0] / before[1][0] - 1.0).abs() < 0.01, "{grey:?}");

    let vivid = render(|t| (t.apart, t.color_strength, t.color[0]) = (true, 0.6, 0.5));
    let color = step(&vivid, 100);
    assert!(color[0] / before[0][0] > 1.3, "{color:?}");
    assert!(light(color).abs() < 1e-3, "{color:?}");
    // Red and blue grow by the same share, so the hue stays.
    let (own, was) = (color[2] / color[0], before[0][2] / before[0][0]);
    assert!((own / was - 1.0).abs() < 0.02, "{own} {was}");

    // The other way round.
    let flat = render(|t| (t.apart, t.tiny, t.fine, t.small) = (true, -1.0, -1.0, -1.0));
    let (color, grey) = (step(&flat, 100), step(&flat, 300));
    assert!((color[0] / before[0][0] - 1.0).abs() < 0.01, "{color:?}");
    assert!(grey[0].abs() < 0.3 * before[1][0].abs(), "{grey:?}");

    // The sizes of color do nothing until they are asked for.
    let same = render(|t| t.color = [-1.0; 6]);
    assert_eq!(step(&same, 100), step(&render(|_| ()), 100));
}

#[test]
fn a_warp_pulls_the_picture_by_its_pins() {
    // A bright dot and a dark one on grey.
    let dot = |x: u32, y: u32, [cx, cy]: [f32; 2]| {
        let d = (x as f32 + 0.5 - cx).hypot(y as f32 + 0.5 - cy);
        (1.0 - d / 6.0).max(0.0)
    };
    let src = Image::from_fn(320, 180, |x, y| {
        let v = 0.4 + 0.5 * dot(x, y, [128.0, 90.0]) - 0.3 * dot(x, y, [240.0, 90.0]);
        [v, v, v, 1.0]
    });
    let render = |f: &dyn Fn(&mut Distort)| srgb(&edited(|c| f(&mut c.distort)), &src);
    let pin = |from, to| DistortPin {
        from,
        to,
        joined: false,
    };
    let out = render(&|w| {
        w.pins = vec![pin([0.4, 0.5], [0.45, 0.3]), pin([0.75, 0.5], [0.75, 0.5])];
    });
    // What was under the first pin is where that was pulled to, and the other one stays.
    assert!(out.at(143, 53)[0] > 0.8, "{:?}", out.at(143, 53));
    assert!((out.at(127, 89)[0] - 0.4).abs() < 0.05);
    assert!(out.at(239, 89)[0] < 0.15, "{:?}", out.at(239, 89));
    // Pins that stay change nothing, and nothing else is rendered.
    let same = render(&|w| w.pins = vec![pin([0.3, 0.3], [0.3, 0.3])]);
    assert_eq!(same.pixels, render(&|_| ()).pixels);
    // Two pins for one place, or too many, do no harm.
    render(&|w| w.pins = vec![pin([0.4, 0.5], [0.5, 0.5]), pin([0.6, 0.5], [0.5, 0.5])]);
    let mut many = edited(|c| c.distort.pins = vec![DistortPin::default(); Distort::MAX_PINS + 1]);
    let refused = many.corrector_mut(1).unwrap().normalize().unwrap_err();
    assert!(refused.to_string().contains("pins"), "{refused}");
}

#[test]
fn a_warp_pulls_the_picture_along_lines() {
    // Dark above y = 90 and bright below, with a vertical step at x = 250.
    let src = Image::from_fn(320, 180, |x, y| {
        let v = if y < 90 { 0.2 } else { 0.7 };
        [v, if x < 250 { 0.2 } else { 0.7 }, 0.0, 1.0]
    });
    let pin = |from, to, joined| DistortPin { from, to, joined };
    let edge = |i: &Image, x: u32| (0..180).position(|y| i.at(x, y)[0] > 0.45).unwrap();
    let render = |f: &dyn Fn(&mut Distort)| srgb(&edited(|c| f(&mut c.distort)), &src);
    // The edge goes up by a tenth between x = 64 and 192.
    let ends = |joined| {
        vec![
            pin([0.2, 0.5], [0.2, 0.4], false),
            pin([0.6, 0.5], [0.6, 0.4], joined),
        ]
    };
    let line = render(&|w| w.pins = ends(true));
    for x in (66..190).step_by(4) {
        assert!(
            (71..=73).contains(&edge(&line, x)),
            "{x}: {}",
            edge(&line, x)
        );
    }
    // A line that stays holds what is on it all the way.
    let hold = |joined| {
        let mut pins = ends(true);
        pins.push(pin([0.78, 0.1], [0.78, 0.1], false));
        pins.push(pin([0.78, 0.9], [0.78, 0.9], joined));
        render(&move |w| w.pins = pins.clone())
    };
    let step = |i: &Image, y: u32| (200..320).position(|x| i.at(x, y)[1] > 0.45).unwrap() + 200;
    let held = hold(true);
    for y in (20..160).step_by(5) {
        assert!(
            (249..=251).contains(&step(&held, y)),
            "{y}: {}",
            step(&held, y)
        );
    }
    assert!((edge(&held, 249) as i32 - 90).abs() <= 1);
    assert!((edge(&hold(false), 249) as i32 - 90).abs() > 1);
    // A round line bends through its pins; one with corners is straight between them.
    let bow = |round| {
        render(&move |w| {
            w.round = round;
            w.pins = [(0.2, 0.5), (0.5, 0.35), (0.8, 0.5)]
                .map(|(x, y)| pin([x, 0.5], [x, y], x > 0.3))
                .to_vec();
        })
    };
    let (round, corners) = (bow(true), bow(false));
    assert!(edge(&round, 160).abs_diff(63) <= 1 && edge(&corners, 160).abs_diff(63) <= 1);
    assert!(edge(&corners, 112).abs_diff(76) <= 2);
    assert!(edge(&round, 112) + 1 < edge(&corners, 112));
}

#[test]
fn a_mirror_shows_one_side_twice_and_what_shrinks_does_not_flicker() {
    let src = Image::from_fn(320, 180, |x, y| {
        let v = if (x + y) % 2 == 0 { 0.7 } else { 0.3 };
        let v = if x < 160 { v } else { 0.1 };
        [v, v * 0.9, v * 0.8, 1.0]
    });
    let render = |f: &dyn Fn(&mut Distort)| srgb(&edited(|c| f(&mut c.distort)), &src);
    for angle in [90.0, -90.0] {
        let out = render(&|w| (w.kind, w.angle) = (DistortKind::Mirror, angle));
        for x in [20, 100, 150] {
            let (a, b) = (out.at(x, 60)[0], out.at(319 - x, 60)[0]);
            assert!((a - b).abs() < 1e-3, "{angle} {x}: {a} {b}");
        }
        let bright = out.at(40, 60)[0] > 0.2;
        assert_eq!(bright, angle < 0.0, "{angle}");
    }
    // Squares of one pixel that get half as large become even.
    let out = render(&|w| {
        (w.kind, w.amount, w.size) = (DistortKind::Bulge, -1.0, 0.4);
        w.center = [0.25, 0.5];
    });
    let (a, b) = (out.at(80, 90)[0], out.at(81, 90)[0]);
    assert!((a - b).abs() < 0.06, "{a} {b}");
}

#[test]
fn ripples_have_shapes_and_shine() {
    // Only lighter to the right.
    let src = Image::from_fn(320, 180, |x, _| {
        let v = 0.2 + 0.5 * x as f32 / 320.0;
        [v, v, v, 1.0]
    });
    let ripples = |src: &Image, shape, f: &dyn Fn(&mut Distort)| {
        let g = edited(|c| {
            (c.distort.kind, c.distort.shape) = (DistortKind::Ripples, shape);
            (c.distort.amount, c.distort.size) = (0.9, 0.45);
            f(&mut c.distort);
        });
        srgb(&g, src)
    };
    let moved = |out: &Image, x, y| (out.at(x, y)[0] - src.at(x, y)[0]).abs();
    let most = |out: &Image| {
        let all = (0..180).flat_map(|y| (0..320).map(move |x| (x, y)));
        all.map(|(x, y)| moved(out, x, y)).fold(0.0, f32::max)
    };
    for shape in RippleShape::ALL {
        let out = ripples(&src, shape, &|_| ());
        assert!(most(&out) > 3e-3, "{shape:?}: {}", most(&out));
        // Nothing changes outside the circle.
        assert!(moved(&out, 20, 90) < 1e-3 && moved(&out, 300, 20) < 1e-3);
    }
    // Straight ones that run downward move nothing sideways.
    let down = ripples(&src, RippleShape::Straight, &|d| d.angle = 90.0);
    assert!(most(&down) < 1e-3, "{}", most(&down));

    // Even grey shows the shine alone, never brighter than white.
    let grey = Image::from_fn(320, 180, |_, _| [0.4, 0.4, 0.4, 1.0]);
    for shape in RippleShape::ALL {
        let plain = ripples(&grey, shape, &|_| ());
        let shining = ripples(&grey, shape, &|d| d.shine = 1.0);
        let light = |i: &Image| i.pixels.iter().map(|p| p[0]).fold(0.0, f32::max);
        assert!((light(&plain) - 0.4).abs() < 1e-3, "{shape:?}");
        // Straight ones run sideways here, and most of the light comes from above.
        let least = if shape == RippleShape::Straight {
            0.405
        } else {
            0.6
        };
        let l = light(&shining);
        assert!(l > least && l < 1.001, "{shape:?}: {l}");
    }
}

#[test]
fn a_picture_looks_painted_drawn_or_shown_on_a_screen() {
    // A light and a dark area with grain.
    let src = Image::from_fn(300, 300, |x, y| {
        let grain = ((x * 7 + y * 13) % 5) as f32 * 0.01 - 0.02;
        let v = if x < 150 { 0.7 } else { 0.2 } + grain;
        [v, v * 0.9, v * 0.7, 1.0]
    });
    let render = |f: &dyn Fn(&mut Stylize)| srgb(&edited(|c| f(&mut c.stylize)), &src);
    let uneven = |i: &Image, x: u32| {
        let v: Vec<f32> = (0..50).map(|k| i.at(x + k % 7, 100 + k)[0]).collect();
        let mean = v.iter().sum::<f32>() / 50.0;
        (v.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 50.0).sqrt()
    };
    // Paint makes areas even and keeps the border between them where it is.
    let out = render(&|s| (s.kind, s.size) = (StylizeKind::Paint, 0.02));
    assert!(
        uneven(&out, 60) < 0.25 * uneven(&src, 60),
        "{}",
        uneven(&out, 60)
    );
    assert!(out.at(147, 150)[0] > 0.6 && out.at(152, 150)[0] < 0.3);
    // Outlines show the border and nothing else.
    let out = render(&|s| s.kind = StylizeKind::Outlines);
    assert!(out.at(150, 150)[0] > 0.8 && out.at(60, 150)[0] < 0.02 && out.at(240, 150)[0] < 0.02);
    // A relief is grey where nothing changes, and the light comes from one side.
    let relief = |angle| render(&|s| (s.kind, s.angle) = (StylizeKind::Emboss, angle));
    let (a, b) = (relief(0.0), relief(180.0));
    assert!((a.at(60, 150)[1] - b.at(240, 150)[1]).abs() < 0.1);
    assert!((a.at(150, 150)[1] - b.at(150, 150)[1]).abs() > 0.4);
    // Paper stays white where it is light, and the dark side is hatched.
    let out = render(&|s| s.kind = StylizeKind::Sketch);
    assert!(out.at(60, 150)[0] > 0.9 && uneven(&out, 60) < 0.02 && uneven(&out, 220) > 0.05);
    // The lines of a screen are as far apart as they should be.
    let out = render(&|s| (s.kind, s.size) = (StylizeKind::Scanlines, 0.02));
    let dark = (1..299u32).filter(|&y| {
        let v = |y| out.at(60, y)[0];
        v(y) < 0.05 && v(y - 1) >= 0.05
    });
    assert!((23..=26).contains(&dark.count()));
    // Watercolor lets paper through the dark, and is darkest at its borders.
    let out = render(&|s| {
        (s.kind, s.size, s.strength, s.outline) = (StylizeKind::Watercolor, 0.02, 0.0, 1.0);
    });
    let (light, dark, border) = (out.at(60, 150)[0], out.at(240, 150)[0], out.at(151, 150)[0]);
    assert!(
        light > 0.72 && dark > 0.27 && border < dark - 0.06,
        "{light} {dark} {border}"
    );
    // None of it shows at an amount of 0.
    let off = render(&|s| (s.kind, s.amount) = (StylizeKind::Sketch, 0.0));
    assert_eq!(off.pixels, render(&|_| ()).pixels);
}

#[test]
fn detail_comes_back_in_the_look_of_the_grade() {
    // Fine cloth on the left, faint noise on the right, and a hard edge in the middle.
    let src = Image::from_fn(320, 180, |x, y| {
        let odd = (x * 7 + y * 13) % 5;
        let v = match x {
            0..160 => 0.35 + 0.02 * odd as f32,
            _ => 0.7 + 0.002 * odd as f32,
        };
        [v, v * 0.8, v * 0.6, 1.0]
    });
    let grade = |c: &mut Corrector| {
        c.primaries.contrast = 1.5;
        c.primaries.saturation = 0.5;
    };
    // Node 1 smooths and node 2 grades.
    let render = |smooth: f32, f: &dyn Fn(&mut OriginalDetail)| {
        let mut g = edited(|c| c.blur.blur = [smooth; 3]);
        let mut c = Corrector::default();
        grade(&mut c);
        f(&mut c.original_detail);
        g.append(c);
        working(&g, &src)
    };
    let graded = render(0.0, &|_| ());
    let lost = render(0.004, &|_| ());
    let back = render(0.004, &|t| (t.amount, t.size) = (1.0, 0.02));
    // Apart from the edge, which is as far from both ends as the detail is large.
    let off = |a: &Image, from: u32, to: u32| {
        let all = (from..to).flat_map(|x| (20..160).map(move |y| (x, y)));
        let sum = |(x, y)| {
            (0..3)
                .map(|c| (a.at(x, y)[c] - graded.at(x, y)[c]).powi(2))
                .sum::<f32>()
        };
        let all: Vec<f32> = all.map(sum).collect();
        (all.iter().sum::<f32>() / all.len() as f32).sqrt()
    };
    let (gone, left) = (off(&lost, 20, 140), off(&back, 20, 140));
    // Here the grade is steeper than over the whole picture, which is all there is to tell.
    assert!(left < 0.4 * gone, "{left} of {gone}");
    // The edge is sharp again, without a rim beside it.
    let (gone, left) = (off(&lost, 150, 170), off(&back, 150, 170));
    assert!(left < 0.25 * gone, "{left} of {gone}");
    // A picture that lost nothing stays.
    let same = render(0.0, &|t| (t.amount, t.size) = (1.0, 0.02));
    // One slope cannot follow a curved grade across a hard edge, so a little is off there.
    for (from, to, most) in [(20, 130, 0.1), (130, 190, 0.2), (190, 300, 0.1)] {
        let (off, usual) = (off(&same, from, to), off(&lost, 20, 140));
        assert!(off < most * usual, "{from}: {off} of {usual}");
    }
    // Noise stays out, and cloth still comes back.
    let over = render(0.004, &|t| (t.amount, t.size, t.over) = (1.0, 0.02, 0.01));
    let uneven = |i: &Image, x: u32| {
        let v: Vec<f32> = (0..50).map(|k| i.at(x + k % 7, 60 + k)[1]).collect();
        let mean = v.iter().sum::<f32>() / 50.0;
        (v.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 50.0).sqrt()
    };
    // The blur left a quarter of it.
    assert!(uneven(&over, 240) < 0.35 * uneven(&back, 240));
    assert!(uneven(&over, 60) > 0.8 * uneven(&back, 60));
    // Without its color, all channels get the same.
    let grey = render(0.004, &|t| (t.amount, t.size, t.color) = (1.0, 0.02, 0.0));
    let added = |x, y| {
        let (a, b) = (grey.at(x, y), lost.at(x, y));
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    };
    for x in 60..70 {
        let [r, g, b] = added(x, 90);
        assert!((r - g).abs() < 1e-5 && (b - g).abs() < 1e-5);
    }
}

#[test]
fn compression_leaves_what_a_jpeg_file_has() {
    // The same picture, saved by libjpeg with quality 20 and halved color: position and levels.
    let file: [([u32; 2], [u8; 3]); 12] = [
        ([25, 2], [156, 108, 86]),
        ([5, 7], [57, 117, 105]),
        ([5, 25], [102, 136, 119]),
        ([27, 18], [185, 70, 51]),
        ([1, 3], [44, 163, 69]),
        ([10, 13], [85, 116, 98]),
        ([19, 15], [124, 102, 88]),
        ([8, 5], [33, 66, 57]),
        ([22, 23], [123, 97, 64]),
        ([1, 3], [44, 163, 69]),
        ([14, 12], [127, 113, 87]),
        ([28, 16], [184, 93, 66]),
    ];
    let src = Image::from_fn(32, 32, |x, y| {
        let g = if (x / 5 + y / 7) % 2 == 0 { 180 } else { 70 };
        let c = [(x * 5 + y * 2) % 200 + 30, g, (x * y) % 90 + 60];
        let [r, g, b] = c.map(|v| v as f32 / 255.0);
        [r, g, b, 1.0]
    });
    let render = |f: &dyn Fn(&mut Compression)| {
        let set = |c: &mut Corrector| {
            c.color_space = Some(ColorSpace::SRGB);
            c.compression.enabled = true;
            (c.compression.quality, c.compression.size) = (20.0, 8.0 / 32.0);
            f(&mut c.compression);
        };
        srgb(&edited(set), &src)
    };
    let out = render(&|_| ());
    // A wave halfway between two steps may be rounded the other way.
    let mut sum = 0.0;
    for ([x, y], levels) in file {
        for (is, want) in out.at(x, y).into_iter().zip(levels) {
            let off = (is.clamp(0.0, 1.0) * 255.0 - f32::from(want)).abs();
            assert!(off < 8.0, "{x} {y}: {is} {want}");
            sum += off / 36.0;
        }
    }
    assert!(sum < 2.0, "{sum}");
    // The best quality changes hardly anything but fine color.
    let grey = |p: [f32; 4]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
    let best = render(&|t| t.quality = 100.0);
    for i in 0..32 * 32 {
        let (x, y) = (i % 32, i / 32);
        assert!(
            (grey(best.at(x, y)) - grey(src.at(x, y))).abs() < 0.03,
            "{x} {y}"
        );
    }
    // Squares twice as large are those of a picture with half as many samples.
    let large = render(&|t| (t.quality, t.size) = (1.0, 0.5));
    assert!((grey(large.at(3, 3)) - grey(large.at(12, 12))).abs() < 0.25);
    assert_ne!(large.pixels, render(&|t| t.quality = 1.0).pixels);
}

#[test]
fn a_picture_comes_from_an_old_television() {
    // A red square on grey.
    let (w, h) = (320u32, 200u32);
    let inside = |x: u32, y: u32| (100..200).contains(&x) && (60..120).contains(&y);
    let src = Image::from_fn(w, h, |x, y| match inside(x, y) {
        true => [0.7, 0.2, 0.2, 1.0],
        false => [0.5, 0.5, 0.5, 1.0],
    });
    // Nothing but what is asked for.
    let render = |f: &dyn Fn(&mut Television)| {
        let set = |c: &mut Corrector| {
            c.tv = Television {
                enabled: true,
                softness: 0.0,
                color_softness: 0.0,
                color_shift: 0.0,
                noise: 0.0,
                color_noise: 0.0,
                ..Television::default()
            };
            f(&mut c.tv);
        };
        srgb(&edited(set), &src)
    };
    let red = |p: [f32; 4]| p[0] - p[1];
    assert!(max_error(&src, &render(&|_| ())) < 2e-3);
    // Color alone moves and becomes soft, and only along the lines.
    let out = render(&|t| t.color_shift = 0.05);
    assert!(red(out.at(105, 90)) < 0.01 && red(out.at(205, 90)) > 0.4);
    let out = render(&|t| t.color_softness = 1.0);
    assert!(red(out.at(96, 90)) > 0.1 && red(out.at(150, 57)) < 0.01);
    let light = |p: [f32; 4]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    assert!((light(out.at(96, 90)) - 0.5).abs() < 0.03);
    // The echo of the square is as far to its right as it should be.
    let out = render(&|t| (t.ghost, t.ghost_offset) = (0.5, 0.25));
    let echo = |x| light(out.at(x, 90)) - light(out.at(300, 90));
    assert!(
        echo(245) < -0.03 && echo(255).abs() < 0.01,
        "{} {}",
        echo(245),
        echo(255)
    );
    // A quarter around: what was at y = 60 is at 10, with a bar where the picture ends.
    let out = render(&|t| t.roll = 0.25);
    assert!(red(out.at(150, 12)) > 0.4 && red(out.at(150, 8)) < 0.01);
    assert!(light(out.at(20, 150)) < 0.01 && light(out.at(20, 170)) > 0.4);
    // Snow is as strong as asked and differs from frame to frame only by time.
    let out = render(&|t| t.noise = 0.5);
    let off: Vec<f32> = (0..w).map(|x| light(out.at(x, 20)) - 0.5).collect();
    let spread = (off.iter().map(|v| v * v).sum::<f32>() / w as f32).sqrt();
    assert!((0.05..0.2).contains(&spread), "{spread}");
    assert_eq!(out.pixels, render(&|t| t.noise = 0.5).pixels);
    assert_ne!(out.pixels, render(&|t| (t.noise, t.seed) = (0.5, 1)).pixels);
    // As many lines as asked, and none where there are too few pixels for them.
    let out = render(&|t| (t.lines, t.line_count) = (1.0, 20));
    let dark = (1..h).filter(|&y| out.at(20, y)[1] < 0.2 && out.at(20, y - 1)[1] >= 0.2);
    assert!((19..=21).contains(&dark.count()));
    assert!(max_error(&src, &render(&|t| (t.lines, t.line_count) = (1.0, 200))) < 2e-3);
    // Glass has dark corners and a middle that stays.
    let out = render(&|t| t.curve = 1.0);
    assert!(out.at(1, 1)[1] < 0.01 && (out.at(160, 100)[0] - 0.7).abs() < 0.02);
    // A torn end leaves the rest alone.
    let out = render(&|t| t.tracking = 1.0);
    assert!((0..180 * w as usize).all(|i| (out.pixels[i][0] - src.pixels[i][0]).abs() < 2e-3));
    assert!((0..w).any(|x| (light(out.at(x, 198)) - 0.5).abs() > 0.05));
    // Streaks where the tape is damaged are bright.
    let out = render(&|t| t.dropouts = 1.0);
    let hit = (0..w * h)
        .filter(|i| light(out.at(i % w, i / w)) > 0.7)
        .count();
    assert!((20..2000).contains(&hit), "{hit}");
}

#[test]
fn bands_become_gradients_and_grain_stays() {
    // A sky from one brightness to another, smooth on the left, with faint grain on the
    // right, above an edge; all rounded to 8 bits.
    let exact = |x: u32, y: u32| {
        let t = y as f32 / 540.0;
        let mut v = [0.32 - 0.1 * t, 0.42 - 0.13 * t, 0.56 - 0.15 * t];
        if x >= 240 {
            let n = (x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B))
                .wrapping_mul(0xC2B2_AE35);
            let n = ((n >> 16) as f32 / 65535.0 - 0.5) * 0.012;
            v = v.map(|v| v + n);
        }
        if y >= 480 { [0.2; 3] } else { v }
    };
    let src = Image::from_fn(480, 540, |x, y| {
        let [r, g, b] = exact(x, y).map(|v| (v * 255.0).round() / 255.0);
        [r, g, b, 1.0]
    });
    let render = |bands: f32| {
        let c = edited(|c| {
            c.color_space = Some(ColorSpace::SRGB);
            c.repair.bands = bands;
        });
        srgb(&c, &src)
    };
    // In steps of 8 bits, for columns from x on.
    let error = |i: &Image, x: u32| {
        let (mut sum, mut n) = (0.0f64, 0.0);
        for y in 20..460 {
            for x in x..x + 180 {
                let (got, want) = (i.at(x, y), exact(x, y));
                for c in 0..3 {
                    sum += f64::from((got[c] - want[c]) * 255.0).powi(2);
                    n += 1.0;
                }
            }
        }
        (sum / n).sqrt()
    };
    for step in [0.8, 1.0, 2.0] {
        let out = render(step / 255.0);
        assert!(error(&src, 20) > 0.27);
        assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
        assert!(error(&out, 20) < 0.1, "{step}: {}", error(&out, 20));
        // Grain is not farther from the truth than it was, and the edge stays.
        if step <= 1.0 {
            assert!(error(&out, 280) < error(&src, 280) + 0.01, "{step}");
        }
        assert!((out.at(120, 479)[2] - src.at(120, 479)[2]).abs() < 0.005);
        assert!((out.at(120, 480)[2] - 0.2).abs() < 0.005);
    }
}

/// A soft edge in grain: the edge gets steeper, and the grain stays as it is.
#[test]
fn a_shaken_camera_never_shows_what_is_beyond_the_picture() {
    let flat = Image::from_fn(160, 90, |_, _| [0.5, 0.5, 0.5, 1.0]);
    let shakes: [fn(&mut CameraShake); 5] = [
        |s| s.pan = 0.1,
        |s| s.tilt = 0.1,
        |s| s.roll = 12.0,
        |s| s.zoom = 0.2,
        |s| (s.pan, s.tilt, s.roll, s.zoom, s.shutter) = (0.05, 0.08, 5.0, 0.1, 1.0),
    ];
    for (i, change) in shakes.into_iter().enumerate() {
        let darkest = |cover| {
            let frames = (0..90).step_by(2).map(|frame| {
                let o = linear_light_at(&flat, frame, |c| {
                    (c.camera_shake.period, c.camera_shake.cover) = (7.0, cover);
                    change(&mut c.camera_shake);
                });
                o.pixels.iter().map(|p| p[1]).fold(1.0, f32::min)
            });
            frames.fold(1.0, f32::min)
        };
        assert!(darkest(true) > 0.499, "{i}: {}", darkest(true));
        assert!(darkest(false) < 0.3, "{i}: {}", darkest(false));
    }
}

#[test]
fn worn_film_has_dirt_for_a_frame_and_scratches_for_longer() {
    let flat = |k: u32| Image::from_fn(480 * k, 270 * k, |_, _| [0.4, 0.4, 0.4, 1.0]);
    let small = flat(1);
    let worn = |src: &Image, frame, dirt, scratches, bright| {
        linear_light_at(src, frame, |c| {
            c.damage = FilmDamage {
                dirt,
                scratches,
                bright,
                size: 0.008,
                seed: 1,
            };
        })
    };
    // The share of light that the damage takes away or adds.
    let harm = |i: &Image, sign: f32| {
        let each = i.pixels.iter().map(|p| ((p[1] - 0.4) * sign).max(0.0));
        each.sum::<f32>() / i.pixels.len() as f32 / 0.4
    };
    // Dirt: dark or bright as asked, more with more of it, and other in each frame.
    let dark = worn(&small, 5, 1.0, 0.0, 0.0);
    assert!(
        (0.002..0.05).contains(&harm(&dark, -1.0)),
        "{}",
        harm(&dark, -1.0)
    );
    assert!(harm(&dark, 1.0) < 1e-5);
    let light = worn(&small, 5, 1.0, 0.0, 1.0);
    assert!(harm(&light, 1.0) > 0.002 && harm(&light, -1.0) < 1e-5);
    let less = (0..8)
        .map(|f| harm(&worn(&small, f, 0.2, 0.0, 0.0), -1.0))
        .sum::<f32>();
    let more = (0..8)
        .map(|f| harm(&worn(&small, f, 1.0, 0.0, 0.0), -1.0))
        .sum::<f32>();
    assert!(less > 0.0 && less < 0.4 * more, "{less} {more}");
    assert_eq!(max_error(&dark, &worn(&small, 5, 1.0, 0.0, 0.0)), 0.0);
    let both = |a: &Image, b: &Image| {
        let pairs = a.pixels.iter().zip(&b.pixels);
        pairs.filter(|(a, b)| a[1] < 0.3 && b[1] < 0.3).count()
    };
    let next = worn(&small, 6, 1.0, 0.0, 0.0);
    assert!(both(&dark, &next) * 10 < both(&dark, &dark));

    // Scratches run from top to bottom, and are about where they were in the last frame.
    let columns = |frame, least| {
        let o = worn(&small, frame, 0.0, 1.0, 0.0);
        let mean = |x| (0..270).map(|y| 0.4 - o.at(x, y)[1]).sum::<f32>() / 270.0;
        (0..480).filter(|&x| mean(x) > least).collect::<Vec<_>>()
    };
    let (mut all, mut stay) = (0, 0);
    for frame in 20..32 {
        let (now, then) = (columns(frame, 0.015), columns(frame + 1, 0.003));
        let stays = |x: &&u32| then.iter().any(|t| t.abs_diff(**x) <= 2);
        (all, stay) = (all + now.len(), stay + now.iter().filter(stays).count());
    }
    // Now and then one ends.
    assert!(all >= 12 && stay * 10 > all * 8, "{stay} of {all}");

    // A larger picture has the same damage.
    let large = harm(&worn(&flat(2), 5, 1.0, 0.0, 0.0), -1.0);
    let change = large / harm(&dark, -1.0);
    assert!((0.9..1.1).contains(&change), "{change}");
}

#[test]
fn a_shaken_camera_blurs_along_its_way() {
    // A dot to the right of the middle and above it.
    let src = Image::from_fn(480, 270, |x, y| {
        let lit = (338..342).contains(&x) && (83..87).contains(&y);
        let v = if lit { 50.0 } else { 0.0 };
        [v, v, v, 1.0]
    });
    // Its place, and how far it spreads around that: in x, in y and in both together.
    let dot = |frame, shutter, change: fn(&mut CameraShake)| {
        let o = linear_light_at(&src, frame, |c| {
            let s = &mut c.camera_shake;
            (s.period, s.jolts, s.shutter, s.cover) = (16.0, 0.0, shutter, false);
            change(s);
        });
        let at = |p: usize| [(p % 480) as f64, (p / 480) as f64];
        let light = || (0..).zip(&o.pixels).map(|(p, v)| (at(p), f64::from(v[0])));
        let sum: f64 = light().map(|(_, v)| v).sum();
        let mean = [0, 1].map(|k| light().map(|(p, v)| p[k] * v).sum::<f64>() / sum);
        let spread = [(0, 0), (1, 1), (0, 1)].map(|(a, b)| {
            let each = light().map(|(p, v)| (p[a] - mean[a]) * (p[b] - mean[b]) * v);
            each.sum::<f64>() / sum
        });
        (mean, spread)
    };
    let shakes: [fn(&mut CameraShake); 4] = [
        |s| s.pan = 0.3,
        |s| (s.pan, s.tilt) = (0.25, 0.2),
        |s| s.roll = 40.0,
        |s| s.zoom = 0.4,
    ];
    for (i, change) in shakes.into_iter().enumerate() {
        let mut farthest = 0.0f64;
        for frame in [3, 10, 20, 27] {
            let [before, after] = [frame - 1, frame + 1].map(|f| dot(f, 0.0, change).0);
            let way = [0, 1].map(|k| (after[k] - before[k]) / 2.0);
            let (sharp, blurred) = (dot(frame, 0.0, change), dot(frame, 1.0, change));
            let off = (sharp.0[0] - blurred.0[0]).hypot(sharp.0[1] - blurred.0[1]);
            assert!(off < 1.0, "{i} at {frame}: off by {off}");
            // Light spread evenly over a line.
            let line = [way[0] * way[0], way[1] * way[1], way[0] * way[1]].map(|v| v / 12.0);
            for k in 0..3 {
                let more = blurred.1[k] - sharp.1[k];
                let room = 0.5 + 0.25 * (line[0] + line[1]);
                assert!(
                    (more - line[k]).abs() < room,
                    "{i} at {frame}: {more} {line:?}"
                );
            }
            farthest = farthest.max(way[0].hypot(way[1]));
        }
        assert!(farthest > 4.0, "{i}: {farthest}");
    }
}

#[test]
fn lights_stand_out_of_a_blur_but_bright_areas_do_not_change() {
    let level = |o: &Image, x: usize, y: usize| o.pixels[y * 200 + x][1];
    let mut image = Image::new(200, 100);
    for (i, pixel) in image.pixels.iter_mut().enumerate() {
        let (x, y) = (i % 200, i / 200);
        let light = x.abs_diff(50) < 2 && y.abs_diff(50) < 2;
        let v = if light || x >= 100 { 0.95 } else { 0.2 };
        *pixel = [v, v, v, 1.0];
    }
    // The stronger blur works on a smaller picture.
    for radius in [0.08, 0.3] {
        let blurred = |highlights| {
            let g = edited(|c| {
                (c.lens_blur.radius, c.lens_blur.highlights) = (radius, highlights);
            });
            srgb(&g, &image)
        };
        let (plain, more) = (blurred(0.0), blurred(0.8));
        let over = |o| level(o, 50, 50) - 0.2;
        assert!(over(&more) > 3.0 * over(&plain), "{}", over(&more));
        for (x, v) in [(170, 0.95), (5, 0.2)] {
            assert!(
                (level(&more, x, 50) - v).abs() < 2e-3,
                "{}",
                level(&more, x, 50)
            );
        }
    }
}

#[test]
fn a_tilted_lens_is_sharp_along_a_line() {
    let level = |o: &Image, x: usize, y: usize| o.pixels[y * 100 + x][1];
    // Thin lines, whose contrast tells how sharp a row or column is.
    let lines = |across: bool| {
        let mut image = Image::new(100, 100);
        for (i, pixel) in image.pixels.iter_mut().enumerate() {
            let along = if across { i % 100 } else { i / 100 };
            let v = if along % 4 == 0 { 0.8 } else { 0.2 };
            *pixel = [v, v, v, 1.0];
        }
        image
    };
    let tilted = |angle: f32, image: &Image| {
        let g = edited(|c| {
            let l = &mut c.lens_blur;
            (l.radius, l.tilt, l.tilt_center) = (0.06, true, [0.5, 0.4]);
            (l.tilt_angle, l.tilt_sharp, l.tilt_fade) = (angle, 0.1, [0.2, 0.4]);
        });
        srgb(&g, image)
    };
    let upright = lines(true);
    let o = tilted(0.0, &upright);
    let contrast = |y| level(&o, 48, y) - level(&o, 50, y);
    let whole = level(&upright, 48, 0) - level(&upright, 50, 0);
    for y in [32, 40, 48] {
        assert!(
            (contrast(y) - whole).abs() < 1e-3,
            "row {y}: {}",
            contrast(y)
        );
    }
    // It fades twice as fast above the line as below it.
    assert!(contrast(5) < 0.1 * whole && contrast(95) < 0.1 * whole);
    assert!(
        contrast(18) < 0.5 * contrast(62),
        "{} {}",
        contrast(18),
        contrast(62)
    );

    // Turned by a quarter, the line goes down the picture, and what was below is left.
    let o = tilted(90.0, &lines(false));
    let contrast = |x| level(&o, x, 48) - level(&o, x, 50);
    assert!((contrast(50) - whole).abs() < 1e-3);
    assert!(
        contrast(82) < 0.5 * contrast(28),
        "{} {}",
        contrast(82),
        contrast(28)
    );
}

#[test]
fn only_edges_are_sharpened() {
    let (w, h) = (160u32, 90u32);
    let noise = |x: u32, y: u32| {
        let n =
            (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263)).wrapping_mul(1_274_126_177);
        ((n ^ (n >> 16)) & 0xffff) as f32 / 65535.0 - 0.5
    };
    let image = Image::from_fn(w, h, |x, y| {
        let edge = ((x as f32 - 80.0) / 3.0).clamp(-1.0, 1.0) * 0.15;
        let v = 0.45 + edge + noise(x, y) * 0.06;
        [v, v, v, 1.0]
    });
    let sharpened = |edges: f32| {
        let graph = edited(|c| {
            (c.blur.sharpen, c.blur.sharpen_radius) = (2.0, 2.0 / h as f32);
            c.blur.sharpen_edges = edges;
        });
        working(&graph, &image)
    };
    let (all, only) = (sharpened(0.0), sharpened(0.15));
    // Grain in the flat part, as its spread.
    let spread = |i: &Image| {
        let all: Vec<f32> = (10..80)
            .flat_map(|y| (10..60).map(move |x| i.at(x, y)[1]))
            .collect();
        let mean = all.iter().sum::<f32>() / all.len() as f32;
        (all.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / all.len() as f32).sqrt()
    };
    // Mean height of the overshoot beside the edge.
    let step = |i: &Image| {
        let side = |x: u32| (10..80).map(|y| i.at(x, y)[1]).sum::<f32>() / 70.0;
        side(83) - side(77)
    };
    let (grain, height) = (spread(&image), step(&image));
    assert!(spread(&all) > grain * 2.0);
    assert!(
        (spread(&only) / grain - 1.0).abs() < 0.02,
        "{} {grain}",
        spread(&only)
    );
    let gained = (step(&only) - height) / (step(&all) - height);
    assert!(gained > 0.85, "{gained}");
}

#[test]
fn purple_halos_go_and_purple_things_stay() {
    // Bright sky behind a dark mast from x = 40 to 60, both grey-blue or brown, with a halo
    // on the mast's side; and a violet wall with bright trim on the right.
    const SKY: [f32; 3] = [0.72, 0.76, 0.84];
    const MAST: [f32; 3] = [0.2, 0.17, 0.14];
    const WALL: [f32; 3] = [0.45, 0.2, 0.6];
    let scene = |halo: [f32; 3], x: u32| match x {
        40..=42 | 58..=60 => std::array::from_fn(|c| MAST[c] + halo[c]),
        43..=57 => MAST,
        100..=139 => WALL,
        _ => SKY,
    };
    let image = |halo| {
        Image::from_fn(160, 90, |x, _| {
            let [r, g, b] = scene(halo, x);
            [r, g, b, 1.0]
        })
    };
    let (purple, green) = ([0.2, 0.02, 0.3], [0.0, 0.2, 0.0]);
    let luma = |p: [f32; 4]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    // How strong the color is that was not there.
    let color = |p: [f32; 4], like: [f32; 3]| {
        let y = [luma(p), luma([like[0], like[1], like[2], 1.0])];
        (p[2] - y[0] - like[2] + y[1]).hypot(p[0] - y[0] - like[0] + y[1])
    };
    let set = |c: &mut Corrector| (c.halos.purple, c.halos.size) = (1.0, 0.045);
    let src = image(purple);
    let out = working(&edited(set), &src);
    for x in [40, 41, 42, 58, 59, 60] {
        let (before, after) = (src.at(x, 45), out.at(x, 45));
        let left = color(after, MAST) / color(before, MAST);
        assert!(left < 0.35, "{x}: {left} of the halo stays: {after:?}");
        assert!((luma(after) - luma(before)).abs() < 1e-4);
    }
    for x in (0..38).chain(44..57).chain(63..97).chain(104..136) {
        assert!(color(out.at(x, 45), scene([0.0; 3], x)) < 0.01, "{x}");
    }
    // The wall's rim is wider than a halo, until it is said that areas do not count.
    let rim = |i: &Image| color(i.at(101, 45), WALL);
    assert!(rim(&out) < 0.08, "{}", rim(&out));
    let all = working(
        &edited(|c| {
            set(c);
            c.halos.keep = 0.0;
        }),
        &src,
    );
    assert!(rim(&all) > 0.2, "{}", rim(&all));
    // Each of the two colors on its own, and only beside strong edges.
    let src = image(green);
    assert_eq!(working(&edited(set), &src).at(41, 45), src.at(41, 45));
    let set = |c: &mut Corrector| (c.halos.green, c.halos.size) = (1.0, 0.045);
    let out = working(&edited(set), &src);
    assert!(color(out.at(41, 45), MAST) < 0.35 * color(src.at(41, 45), MAST));
    assert_eq!(out.at(120, 45), src.at(120, 45));
    let weak = working(
        &edited(|c| {
            set(c);
            c.halos.step = 1.0;
        }),
        &src,
    );
    assert_eq!(weak.at(41, 45), src.at(41, 45));
}

#[test]
fn light_stays_the_same_in_a_node_with_its_own_color_space() {
    // Tools that mix light must read it with the curve of the node's space. The picture is
    // smooth, as signals between two pixels do depend on the curve.
    let src = Image::from_fn(96, 54, |x, y| {
        let wave = |v: u32, n: f32| 0.5 - 0.5 * (v as f32 / n * std::f32::consts::TAU).cos();
        let v = 0.2 + 0.5 * wave(x, 32.0);
        [v, 0.5 * v + 0.3 * wave(y, 27.0), 0.3, 1.0]
    });
    type Set = fn(&mut Corrector);
    let tools: [(&str, Set); 4] = [
        ("camera blur", |c| c.camera_blur.zoom = 0.3),
        ("prism", |c| (c.prism.distance, c.prism.smear) = (0.1, 1.0)),
        ("gate", |c| {
            (c.gate.enabled, c.gate.scale, c.gate.soft) = (true, 0.7, 0.2);
            (c.gate.fill, c.gate.fade) = (GateFill::Picture, 0.0);
            c.gate.blur = 0.0;
        }),
        ("camera shake", |c| {
            (c.camera_shake.pan, c.camera_shake.shutter) = (0.3, 1.0);
            c.camera_shake.period = 3.0;
        }),
    ];
    for (name, set) in tools {
        let want = working(&edited(set), &src);
        let got = working(
            &edited(|c| {
                set(c);
                c.color_space = Some(ColorSpace {
                    transfer: Transfer::Srgb,
                    ..ColorSpace::DAVINCI
                });
            }),
            &src,
        );
        assert_ne!(want.pixels, src.pixels, "{name}");
        for (a, b) in got.pixels.iter().zip(&want.pixels) {
            assert!(
                (0..3).all(|c| (a[c] - b[c]).abs() < 3e-3),
                "{name}: {a:?} {b:?}"
            );
        }
    }
}

/// Render a node with another sky over a clip, in the timeline's signal. The clip and the
/// sky hold linear light in the timeline's primaries.
fn with_sky(
    g: &NodeGraph,
    src: &Image,
    sky: Option<&Image>,
    frame: u32,
    stabilizer: Option<&Stabilizer>,
) -> Result<Image, engine::plan::PlanError> {
    let linear = ColorSpace {
        transfer: Transfer::Linear,
        ..ColorSpace::DAVINCI
    };
    let about = |i: &Image| MatteInfo {
        size: [i.width, i.height],
        frames: 1,
        space: linear,
    };
    let mattes = sky
        .map(|i| (g.corrector(1).unwrap().sky.file(), about(i)))
        .into_iter()
        .collect();
    let size = [src.width, src.height];
    let rq = RenderRequest {
        reach: &[],
        graphs: &[g],
        luts: &LutLibrary::default(),
        source_size: size,
        output_size: size,
        source_space: linear,
        timeline: linear,
        output: &OutputTransform::default(),
        output_lut: None,
        dead: &[],
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer,
        blanking: None,
        mattes: &mattes,
        masks: &NoMasks,
        frame,
        frames: 100,
        view: View::Final,
        keep_timeline: true,
    };
    let p = plan(&rq)?;
    let files = p.sources.iter().map(|s| match &s.matte {
        Some(_) => sky.unwrap(),
        None => src,
    });
    let files: Vec<_> = files.collect();
    Ok(cpu::render_with(&p, &files, &mut NoEffects).unwrap())
}

fn picture_of_a_sky(c: &mut Corrector) {
    (c.sky.kind, c.sky.path) = (SkyKind::Picture, "sky".into());
}

/// A window over the upper half, with a hard edge.
fn upper_half() -> Window {
    Window {
        shape: WindowShape::Linear { softness: [0.0; 4] },
        center: [0.5, 0.25],
        size: [4.0, 0.25],
        ..Window::default()
    }
}

#[test]
fn a_picture_takes_the_place_of_a_sky() {
    let src = Image::from_fn(160, 90, |_, y| {
        if y < 45 {
            [0.5, 0.6, 0.9, 1.0]
        } else {
            [0.1, 0.2, 0.05, 1.0]
        }
    });
    // Twice as wide as the frame is shaped, so its sides are cut off: 160 of 320 columns
    // are seen, and the frame begins at column 80.
    let sky = Image::from_fn(320, 90, |x, y| {
        [x as f32 / 320.0, y as f32 / 90.0, 0.25, 1.0]
    });
    let g = edited(|c| {
        picture_of_a_sky(c);
        c.windows = vec![upper_half()];
        c.sky.clean = 0.0;
    });
    let o = with_sky(&g, &src, Some(&sky), 0, None).unwrap();
    for (x, y) in [(10, 5), (80, 20), (150, 40)] {
        let (got, want) = (o.at(x, y), sky.at(x + 80, y));
        assert!(
            (0..3).all(|c| (got[c] - want[c]).abs() < 1e-3),
            "{got:?} {want:?}"
        );
    }
    assert_eq!(o.at(80, 60)[..3], src.at(80, 60)[..3]);

    // A quarter of the frame to the right, and the node's own gain on the sky alone.
    let mut moved = g.clone();
    let c = moved.corrector_mut(1).unwrap();
    c.sky.pan = 0.25;
    c.primaries.gain.master = 2.0;
    let o = with_sky(&moved, &src, Some(&sky), 0, None).unwrap();
    let (got, want) = (o.at(80, 20), sky.at(120, 20));
    assert!(
        (0..3).all(|c| (got[c] - 2.0 * want[c]).abs() < 2e-3),
        "{got:?}"
    );
    assert_eq!(o.at(80, 60)[..3], src.at(80, 60)[..3]);

    // Beyond its edge it is mirrored: 120 columns to the right, the frame's column 10
    // shows 30 columns before the first.
    moved.corrector_mut(1).unwrap().sky.pan = 0.75;
    let o = with_sky(&moved, &src, Some(&sky), 0, None).unwrap();
    let (got, want) = (o.at(10, 20), sky.at(29, 20));
    assert!((got[0] - 2.0 * want[0]).abs() < 3e-3, "{got:?}");

    // A file that is not there is an error.
    let error = with_sky(&g, &src, None, 0, None).unwrap_err();
    assert!(matches!(error, engine::plan::PlanError::MissingMatte(f) if f.path == "sky"));
}

#[test]
fn the_old_sky_does_not_shine_through_edges() {
    // On the left, leaves of light 0.05 cover the old sky by half, and the key knows.
    let (leaf, old, new) = (0.05, 0.8, 0.1);
    let src = Image::from_fn(160, 90, |x, y| {
        let v = match (y, x) {
            (45.., _) => leaf,
            (30..45, ..80) => 0.5 * leaf + 0.5 * old,
            _ => old,
        };
        [v, v, v, 1.0]
    });
    let sky = Image::from_fn(160, 90, |_, _| [new, new, new, 1.0]);
    let mut g = edited(|c| {
        picture_of_a_sky(c);
        // From 0 at the light of leaves to 1 at that of the sky.
        c.qualifier.enabled = true;
        c.qualifier.mode = QualifierMode::Rgb;
        c.qualifier.red.low = 0.5 * (leaf + old);
        c.qualifier.red.low_soft = old - leaf - 0.01;
    });
    let at = |g: &NodeGraph| with_sky(g, &src, Some(&sky), 0, None).unwrap().at(20, 33)[0];
    let clean = at(&g);
    g.corrector_mut(1).unwrap().sky.clean = 0.0;
    let plain = at(&g);
    let k = {
        // The key that the qualifier gives, from the plain mixture.
        let own = 0.5 * (leaf + old);
        (plain - own) / (new - own)
    };
    assert!((0.3..0.7).contains(&k), "{k}");
    let want = (0.5 * (leaf + old) - k * old).max(0.0) + k * new;
    assert!((clean - want).abs() < 2e-3, "{clean} {want} {plain}");
    assert!(clean < plain - 0.1);
}

#[test]
fn what_stands_before_a_sky_changes_as_its_light_does() {
    let src = Image::from_fn(160, 90, |_, y| {
        if y < 45 {
            [0.4, 0.4, 0.4, 1.0]
        } else {
            [0.1, 0.1, 0.1, 1.0]
        }
    });
    // Half as bright, and redder.
    let sky = Image::from_fn(160, 90, |_, _| [0.5, 0.11, 0.2, 1.0]);
    let luma = 0.2126 * 0.5 + 0.7152 * 0.11 + 0.0722 * 0.2;
    let part = |color, light| {
        let g = edited(|c| {
            picture_of_a_sky(c);
            c.windows = vec![upper_half()];
            (c.sky.match_color, c.sky.match_light) = (color, light);
        });
        with_sky(&g, &src, Some(&sky), 0, None).unwrap().at(80, 70)
    };
    let near = |got: [f32; 4], want: [f32; 3]| {
        assert!(
            (0..3).all(|c| (got[c] - want[c]).abs() < 1e-3),
            "{got:?} {want:?}"
        )
    };
    near(part(0.0, 0.0), [0.1; 3]);
    near(part(1.0, 1.0), [0.125, 0.0275, 0.05]);
    near(part(0.0, 1.0), [0.1 * luma / 0.4; 3]);
    near(part(1.0, 0.0), [0.5, 0.11, 0.2].map(|v| 0.1 * v / luma));
}

#[test]
fn gaps_with_the_color_of_the_old_sky_count_as_sky() {
    // A dark tree below the key's edge, with gaps near to it and far away, and water that
    // is a little darker than the sky.
    let gaps = [[40, 50], [60, 55]];
    let src = Image::from_fn(160, 90, |x, y| {
        let gap = gaps
            .iter()
            .any(|[a, b]| x.abs_diff(*a) < 3 && y.abs_diff(*b) < 3);
        let v = match (x, y) {
            (_, 0..45) => 0.5,
            _ if gap => 0.5,
            (0..80, _) => 0.05,
            _ => 0.3,
        };
        [v, v, v, 1.0]
    });
    let sky = Image::from_fn(160, 90, |_, _| [0.1, 0.1, 0.4, 1.0]);
    let render = |gaps| {
        let g = edited(|c| {
            picture_of_a_sky(c);
            c.windows = vec![upper_half()];
            c.sky.gaps = gaps;
        });
        let o = with_sky(&g, &src, Some(&sky), 0, None).unwrap();
        move |x, y| o.at(x, y)[2]
    };
    let is = |got: f32, want: f32| assert!((got - want).abs() < 2e-3, "{got} {want}");
    let off = render(0.0);
    is(off(40, 50), 0.5);
    let near = render(0.1);
    is(near(40, 50), 0.4);
    // Beyond the reach, and where the color differs, all stays.
    is(near(60, 55), 0.5);
    is(near(20, 50), 0.05);
    is(near(120, 50), 0.3);
    is(near(40, 20), 0.4);
    is(render(0.2)(60, 55), 0.4);
}

#[test]
fn light_comes_from_the_sky_close_by() {
    let src = Image::from_fn(320, 180, |_, y| {
        let v = if y < 90 { 0.4 } else { 0.1 };
        [v, v, v, 1.0]
    });
    // Bright and red on the left, dark on the right.
    let sky = Image::from_fn(320, 180, |x, _| match x {
        0..160 => [0.8, 0.4, 0.4, 1.0],
        _ => [0.1, 0.1, 0.1, 1.0],
    });
    let render = |near: f32| {
        let g = edited(|c| {
            picture_of_a_sky(c);
            c.windows = vec![upper_half()];
            (c.sky.match_color, c.sky.match_light) = (1.0, 1.0);
            c.sky.match_near = near;
        });
        with_sky(&g, &src, Some(&sky), 0, None).unwrap()
    };
    let whole = render(0.0);
    assert!((whole.at(5, 100)[1] - whole.at(315, 100)[1]).abs() < 1e-4);
    let near = render(1.0);
    // At both sides the ground is what it would be under that part alone.
    let (left, right) = (near.at(5, 100), near.at(315, 100));
    for (got, want) in [(left, [0.2, 0.1, 0.1]), (right, [0.025; 3])] {
        for c in 0..3 {
            assert!((got[c] / want[c] - 1.0).abs() < 0.1, "{got:?} {want:?}");
        }
    }
    // Between them it changes evenly, and the sky itself stays.
    for x in 1..320 {
        let (a, b) = (near.at(x - 1, 100)[1], near.at(x, 100)[1]);
        assert!(b <= a + 1e-5 && a - b < 0.002, "{x}: {a} {b}");
    }
    assert!((near.at(5, 40)[0] - 0.8).abs() < 1e-3);
    let half = render(0.5).at(315, 100)[1];
    assert!(half > right[1] && half < whole.at(315, 100)[1]);
}

#[test]
fn a_moving_sky_is_made_large_enough() {
    let src = Image::from_fn(160, 90, |_, _| [0.3, 0.3, 0.3, 1.0]);
    let sky = Image::from_fn(160, 90, |x, y| {
        [x as f32 / 160.0, y as f32 / 90.0, 0.0, 1.0]
    });
    // The camera pans by a quarter of the width and tilts a little.
    let path = (0..=10).map(|i| Pose {
        dx: -0.04 * i as f32,
        dy: 0.01 * i as f32,
        ..Pose::STILL
    });
    let steady = Stabilizer {
        enabled: false,
        path: path.collect(),
        ..Stabilizer::default()
    };
    let corners = |fit, angle| {
        let g = edited(|c| {
            picture_of_a_sky(c);
            (c.sky.follow, c.sky.fit, c.sky.rotation) = (SkyFollow::Camera, fit, angle);
        });
        let (mut low, mut high) = ([1.0f32; 2], [0.0f32; 2]);
        // How far the picture moves from one pixel to the next; mirrored it goes back.
        let mut back = 0;
        for frame in 0..=10 {
            let o = with_sky(&g, &src, Some(&sky), frame, Some(&steady)).unwrap();
            for y in [0, 89] {
                for x in 0..160 {
                    for c in 0..2 {
                        low[c] = low[c].min(o.at(x, y)[c]);
                        high[c] = high[c].max(o.at(x, y)[c]);
                    }
                    if x > 0 && o.at(x, y)[0] < o.at(x - 1, y)[0] - 1e-4 {
                        back += 1;
                    }
                }
            }
        }
        (low, high, back)
    };
    assert!(corners(false, 0.0).2 > 100);
    // All of the width is used, and nothing is mirrored.
    let (low, high, back) = corners(true, 0.0);
    assert!(low[0] < 0.01 && high[0] > 0.98, "{low:?} {high:?}");
    assert!(low[1] > 0.02 && high[1] < 0.97, "{low:?} {high:?}");
    assert_eq!(back, 0);
    assert_eq!(corners(true, 15.0).2, 0);
}

#[test]
fn a_sky_moves_with_a_tracked_window_and_with_the_camera() {
    let src = Image::from_fn(160, 90, |_, _| [0.3, 0.3, 0.3, 1.0]);
    let sky = Image::from_fn(160, 90, |x, y| {
        [x as f32 / 160.0, y as f32 / 90.0, 0.0, 1.0]
    });
    let close = |got: [f32; 4], x: f32, y: f32| {
        // Value of a column is that of its left edge.
        let want = [(x - 0.5) / 160.0, (y - 0.5) / 90.0];
        assert!(
            (0..2).all(|c| (got[c] - want[c]).abs() < 2e-3),
            "{got:?} {want:?}"
        );
    };
    // A window that leads, but selects nothing, went 16 pixels to the right and 9 down,
    // and became twice as large about its center, which was at pixel 40, 45.
    let mut g = edited(|c| {
        picture_of_a_sky(c);
        c.sky.follow = SkyFollow::Window;
        c.windows = vec![Window {
            enabled: false,
            center: [0.25, 0.5],
            track: vec![
                TrackSample::still(0),
                TrackSample {
                    dx: 0.1,
                    dy: 0.1,
                    scale: 2.0,
                    ..TrackSample::still(10)
                },
            ],
            ..Window::default()
        }];
    });
    let o = with_sky(&g, &src, Some(&sky), 0, None).unwrap();
    close(o.at(100, 30), 100.5, 30.5);
    let o = with_sky(&g, &src, Some(&sky), 10, None).unwrap();
    close(o.at(56, 54), 40.25, 45.25);
    close(
        o.at(100, 30),
        40.0 + (100.5 - 56.0) / 2.0,
        45.0 + (30.5 - 54.0) / 2.0,
    );

    // The scene went 9 pixels to the left and down.
    let path = vec![
        Pose::STILL,
        Pose {
            dx: -0.1,
            dy: 0.1,
            ..Pose::STILL
        },
    ];
    let mut steady = Stabilizer {
        enabled: false,
        path,
        ..Stabilizer::default()
    };
    g.corrector_mut(1).unwrap().sky.follow = SkyFollow::Camera;
    let o = with_sky(&g, &src, Some(&sky), 1, Some(&steady)).unwrap();
    close(o.at(80, 50), 89.5, 41.5);
    // Held like on a tripod, the picture does not move, and neither does the sky.
    (steady.enabled, steady.mode, steady.fill) = (true, Steadiness::Lock, false);
    let o = with_sky(&g, &src, Some(&sky), 1, Some(&steady)).unwrap();
    close(o.at(80, 50), 80.5, 50.5);
}

#[test]
fn a_sky_is_drawn_with_haze_clouds_and_a_sun() {
    let src = Image::from_fn(160, 90, |_, _| [0.3, 0.3, 0.3, 1.0]);
    let draw = |f: &dyn Fn(&mut Sky), frame| {
        let g = edited(|c| {
            c.sky.kind = SkyKind::Drawn;
            (c.sky.clouds, c.sky.horizon, c.sky.haze) = (0.0, 0.8, 0.2);
            (c.sky.color, c.sky.horizon_color) = ([0.2; 3], [0.6; 3]);
            f(&mut c.sky);
        });
        with_sky(&g, &src, None, frame, None).unwrap()
    };
    // Grey stays grey in every gamut. Row 22.5 is 0.55 picture heights above the horizon.
    let clear = draw(&|_| (), 0);
    let want = 0.2 + 0.4 * (-(0.8f32 - 22.5 / 90.0) / 0.2).exp();
    assert!(
        (clear.at(50, 22)[1] - want).abs() < 2e-3,
        "{:?} {want}",
        clear.at(50, 22)
    );
    assert!((clear.at(50, 85)[1] - 0.6).abs() < 1e-3);

    // A sun of half a picture height across at a quarter of the width.
    let sun = |s: &mut Sky| {
        (s.sun, s.sun_center, s.sun_size) = (5.0, [0.25, 0.25], 0.25);
        (s.sun_color, s.glare) = ([1.0; 3], 0.0);
    };
    let o = draw(&sun, 0);
    assert!((o.at(40, 22)[1] - clear.at(40, 22)[1] - 5.0).abs() < 1e-2);
    assert!((o.at(40, 41)[1] - clear.at(40, 41)[1] - 5.0).abs() < 1e-2);
    assert_eq!(o.at(70, 22), clear.at(70, 22));

    // Clouds cover more and more of the sky, never what is below the horizon.
    let covered = |cover: f32| {
        let o = draw(
            &|s| {
                (s.clouds, s.cover, s.softness) = (1.0, cover, 0.0);
                (s.cloud_color, s.haze) = ([0.0; 3], 0.01);
            },
            0,
        );
        assert!((o.at(50, 80)[1] - 0.6).abs() < 1e-3);
        let dark = (0..160 * 50).filter(|i| o.pixels[*i][1] < 0.15).count();
        dark as f32 / (160.0 * 50.0)
    };
    let all: Vec<f32> = [0.0, 0.3, 0.6, 1.0].map(covered).to_vec();
    assert!(all.is_sorted() && all[0] < 0.05 && all[3] > 0.95, "{all:?}");

    // They drift and change, which is the same again for the same frame.
    let moving = |s: &mut Sky| (s.clouds, s.drift, s.change) = (1.0, 0.1, 0.05);
    assert_ne!(draw(&moving, 0).pixels, draw(&moving, 9).pixels);
    assert_eq!(draw(&moving, 9).pixels, draw(&moving, 9).pixels);
}
