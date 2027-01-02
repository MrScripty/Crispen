//! The shaders must agree with the CPU reference for every tool.
//!
//! Set `CRISPEN_REQUIRE_GPU=1` to fail instead of skipping when no GPU exists.

use crispen_core::color::{
    Aces1Peak, Aces2Limit, CatMethod, ColorSpace, Gamut, LightSource, Transfer,
};
use crispen_core::engine::cpu;
use crispen_core::engine::plan::{NoEffects, plan};
use crispen_core::grade::*;
use crispen_core::*;
use crispen_gpu::{Context, Frame, Pixels, Renderer};

fn renderer() -> Option<Renderer> {
    match Context::headless() {
        Ok(c) => Some(Renderer::new(&c)),
        Err(e) if std::env::var_os("CRISPEN_REQUIRE_GPU").is_some() => panic!("{e}"),
        Err(e) => {
            eprintln!("skipped: {e}");
            None
        }
    }
}

/// Saturated ramps, fine texture and hard edges, in display code values.
fn picture() -> Image {
    Image::from_fn(200, 120, |x, y| {
        let (u, v) = (x as f32 / 199.0, y as f32 / 119.0);
        let t = 0.06 * ((x / 3 + y / 3) % 2) as f32;
        if y < 20 {
            return [u, u, u, 1.0];
        }
        [
            (u + t).min(1.0),
            (v * 0.9 + t).min(1.0),
            (1.0 - u * v).powi(2),
            0.25 + 0.75 * v,
        ]
    })
}

/// A soft disc that moves with the frame.
struct Disc;

impl MaskSource for Disc {
    fn mask(&self, id: &str, frame: u32) -> Option<Mask> {
        let n = mask::MASK_SIZE;
        let values: Vec<f32> = (0..n * n)
            .map(|i| {
                let at = |v: usize| v as f32 / n as f32 - 0.5;
                let (x, y) = (at(i % n) - frame as f32 * 0.02, at(i / n));
                match id {
                    "wide" => (x.abs().max(y.abs()) < 0.492) as u8 as f32,
                    _ => (0.3 - x.hypot(y)) * 40.0 + 0.5,
                }
            })
            .collect();
        (id == "disc" || id == "wide").then(|| Mask::new(&values))
    }

    /// A ball in front of a wall that recedes to the right.
    fn depth(&self, frame: u32) -> Option<Depth> {
        let n = crispen_core::depth::DEPTH_SIZE;
        let values: Vec<f32> = (0..n * n)
            .map(|i| {
                let at = |v: usize| v as f32 / n as f32 - 0.5;
                let (x, y) = (at(i % n), at(i / n));
                let ball = 0.09 - x * x - y * y;
                let wall = 0.3 - 0.4 * x;
                if ball > 0.0 { 0.5 + ball.sqrt() } else { wall }
            })
            .collect();
        (frame < 100).then(|| Depth::new(&values))
    }
}

struct Case {
    name: String,
    graph: NodeGraph,
    source: ColorSpace,
    output: OutputTransform,
    size: Option<[u32; 2]>,
    dead: &'static [DeadPixel],
    lens: Lens,
    sizing: Sizing,
    stabilizer: Option<Stabilizer>,
    blanking: Option<f32>,
    view: View,
    /// Largest allowed difference in display code values.
    tolerance: f32,
}

impl Case {
    fn new(name: impl Into<String>, edit: impl FnOnce(&mut Corrector)) -> Self {
        let mut graph = NodeGraph::default();
        edit(graph.corrector_mut(1).unwrap());
        Self {
            name: name.into(),
            graph,
            source: ColorSpace::SRGB,
            output: OutputTransform::default(),
            size: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            view: View::Final,
            tolerance: 2e-4,
        }
    }
}

fn luts() -> LutLibrary {
    let mut l = LutLibrary::default();
    l.insert(
        "cube",
        Lut::from_fn_3d("cube", 17, |c| [c[0] * c[0], c[1] * 0.8, c[2].sqrt()]),
    );
    let shaper = "LUT_1D_SIZE 3\n0 0 0\n0.7 0.5 0.4\n1 1 1\n";
    l.insert("shaper", Lut::parse_cube(shaper).unwrap());
    l
}

fn compare(r: &mut Renderer, c: &Case, luts: &LutLibrary) -> Option<String> {
    let src = picture();
    let size = [src.width, src.height];
    let matte = Image::from_fn(50, 41, |x, y| {
        [x as f32 / 49.0, y as f32 / 40.0, 0.4, (x + y) as f32 / 89.0]
    });
    let info = MatteInfo {
        size: [matte.width, matte.height],
        frames: 1,
        space: ColorSpace::SRGB,
    };
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&c.graph],
        luts,
        source_size: size,
        output_size: c.size.unwrap_or(size),
        source_space: c.source,
        timeline: ColorSpace::DAVINCI,
        output: &c.output,
        output_lut: None,
        dead: c.dead,
        lens: c.lens,
        sizing: c.sizing,
        stabilizer: c.stabilizer.as_ref(),
        blanking: c.blanking,
        mattes: &[(
            MatteFile {
                path: "matte.png".into(),
                ..MatteFile::default()
            },
            info,
        )]
        .into(),
        masks: &Disc,
        frame: 3,
        view: c.view,
        frames: 1,
        keep_timeline: false,
    };
    let p = plan(&rq).unwrap();
    let images: Vec<&Image> = p
        .sources
        .iter()
        .map(|s| if s.matte.is_some() { &matte } else { &src })
        .collect();
    let want = cpu::render_with(&p, &images, &mut NoEffects).unwrap();
    let sources: Vec<_> = images
        .iter()
        .map(|i| r.upload(i.width, i.height, Pixels::F32(&i.pixels)).unwrap())
        .collect();
    let sources: Vec<_> = sources.iter().collect();
    let frame: Frame = r.render_with(&p, &sources, &mut NoEffects).unwrap();
    let got = r.read(&frame).unwrap();
    let mut worst = (0.0, 0, 0, 0);
    for (i, (a, b)) in want.pixels.iter().zip(&got.pixels).enumerate() {
        for ch in 0..4 {
            // Written so that a NaN on either side counts as a failure.
            // Pure power curves are infinitely steep at zero, where the last bit
            // of a linear value moves the code value visibly in this metric.
            let d = if a[ch].max(b[ch]) < 0.003 {
                0.0
            } else {
                (a[ch] - b[ch]).abs()
            };
            if d.is_nan() || d > worst.0 {
                worst = (
                    if d.is_nan() { f32::INFINITY } else { d },
                    i as u32 % want.width,
                    i as u32 / want.width,
                    ch,
                );
            }
        }
    }
    let (d, x, y, ch) = worst;
    (d > c.tolerance).then(|| {
        format!(
            "{}: {d} at {x},{y} channel {ch}: cpu {:?} gpu {:?}",
            c.name,
            want.at(x, y),
            got.at(x, y)
        )
    })
}

/// Look at what the nodes give, not at how a display shows it.
fn as_it_is(mut c: Case) -> Case {
    c.output.space = ColorSpace::DAVINCI;
    c
}

#[test]
fn every_tool_matches_the_reference() {
    let Some(mut r) = renderer() else { return };
    let curve = |a: f32, b: f32| Curve::new([[0.0, 0.0], [a, b], [1.0, 1.0]]);
    let mut cases = vec![
        Case::new("neutral", |_| {}),
        Case::new("wheels", |c| {
            let p = &mut c.primaries;
            (p.lift.master, p.lift.r, p.gamma.g, p.gain.b, p.offset.r) =
                (0.05, 0.03, 1.2, 0.8, 0.02);
        }),
        Case::new("y wheels", |c| {
            (c.primaries.gain.y, c.primaries.gamma.y) = (1.1, 0.9)
        }),
        Case::new("balance", |c| {
            (c.primaries.temperature, c.primaries.tint) = (900.0, -12.0)
        }),
        Case::new("contrast", |c| {
            (c.primaries.contrast, c.primaries.pivot) = (1.4, 0.4)
        }),
        Case::new("linear contrast", |c| {
            (c.primaries.contrast, c.primaries.contrast_s_curve) = (1.4, false)
        }),
        Case::new("tone", |c| {
            (c.primaries.shadows, c.primaries.highlights) = (0.6, -0.7)
        }),
        Case::new("color", |c| {
            (
                c.primaries.saturation,
                c.primaries.color_boost,
                c.primaries.hue,
            ) = (1.2, 0.4, 15.0)
        }),
        Case::new("log wheels", |c| {
            (c.log_wheels.shadow.b, c.log_wheels.highlight.r) = (0.05, 0.04)
        }),
        Case::new("hdr", |c| {
            c.hdr.dark.exposure = 0.7;
            c.hdr.highlight.exposure = -1.0;
            (c.hdr.light.x, c.hdr.light.saturation) = (0.3, 1.4);
        }),
        Case::new("mixer", |c| c.mixer.red = [0.7, 0.3, 0.0]),
        Case::new("curves", |c| {
            c.curves.master = curve(0.4, 0.5);
            c.curves.y = curve(0.5, 0.45);
            c.curves.b = curve(0.3, 0.35);
        }),
        Case::new("soft clip", |c| {
            c.curves.soft_clip = Some(SoftClip {
                low: 0.1,
                high: 0.5,
                low_soft: 0.1,
                high_soft: 0.2,
            })
        }),
        Case::new("hue curves", |c| {
            c.hue_curves.hue_vs_hue = Curve::new([[0.1, 0.04], [0.6, -0.03]]);
            c.hue_curves.hue_vs_sat = Curve::new([[0.2, 1.4], [0.7, 0.6]]);
            c.hue_curves.hue_vs_lum = Curve::new([[0.2, 1.2], [0.7, 0.8]]);
            c.hue_curves.lum_vs_sat = Curve::new([[0.0, 0.3], [1.0, 1.4]]);
            c.hue_curves.sat_vs_sat = Curve::new([[0.0, 1.2], [1.0, 0.8]]);
            c.hue_curves.sat_vs_lum = Curve::new([[0.0, 1.0], [1.0, 0.8]]);
        }),
        Case::new("slice", |c| {
            (
                c.slice.red.hue,
                c.slice.green.density,
                c.slice.blue.saturation,
            ) = (12.0, 0.4, 1.3)
        }),
        Case::new("slice balance and depth", |c| {
            let s = &mut c.slice;
            (s.saturation, s.density, s.red.saturation) = (0.6, 0.3, 1.8);
            (s.saturation_balance, s.saturation_depth) = (0.4, -0.5);
            s.density_depth = 0.6;
        }),
        Case::new("warper", |c| {
            c.warper.points.push(WarpPoint {
                hue: 11,
                sat: 3,
                dx: 0.1,
                dy: -0.05,
                lum: 0.2,
            })
        }),
        Case::new("warper pins", |c| {
            let pin = |x, y, dx, exposure| WarpPin {
                x,
                y,
                dx,
                exposure,
                low: 0.4,
                ..Default::default()
            };
            c.warper.pins = vec![
                pin(0.2, 0.1, 0.05, 0.3),
                pin(0.1, 0.0, 0.0, 0.0),
                pin(-0.2, 0.1, -0.05, -0.2),
            ];
        }),
        Case::new("windows", |c| {
            c.primaries.gain.master = 1.3;
            c.windows = vec![
                Window {
                    shape: WindowShape::Circle { softness: 0.1 },
                    rotation: 20.0,
                    ..Default::default()
                },
                Window {
                    shape: WindowShape::Linear {
                        softness: [0.02, 0.05, 0.0, 0.1],
                    },
                    mode: WindowMode::Subtract,
                    ..Default::default()
                },
                Window {
                    shape: WindowShape::Polygon {
                        points: vec![[-1.0, -1.0], [1.0, -0.6], [0.3, 0.2], [0.9, 1.0]],
                        softness: 0.03,
                        inside: 0.2,
                    },
                    size: [0.4, 0.4],
                    ..Default::default()
                },
                Window {
                    shape: WindowShape::Gradient { softness: 0.4 },
                    mode: WindowMode::Intersect,
                    ..Default::default()
                },
            ];
        }),
        Case::new("windows in perspective", |c| {
            c.primaries.gain.master = 1.3;
            let bent = |shape, mode, stretch, tilt| Window {
                shape,
                mode,
                rotation: 10.0,
                track: vec![TrackSample {
                    scale: 1.2,
                    rotation: 15.0,
                    stretch,
                    tilt,
                    ..TrackSample::still(0)
                }],
                ..Default::default()
            };
            let round = WindowShape::Circle { softness: 0.0 };
            let soft = [0.02, 0.0, 0.0, 0.1];
            let edges = WindowShape::Linear { softness: soft };
            let corners = vec![[-1.0, -1.0], [1.0, -0.6], [0.3, 0.2], [0.9, 1.0]];
            let outline = WindowShape::Polygon {
                points: corners,
                softness: 0.03,
                inside: 0.0,
            };
            let gradient = WindowShape::Gradient { softness: 0.4 };
            c.windows = vec![
                bent(round, WindowMode::Add, [-0.3, 0.1], [0.8, -0.3]),
                bent(edges, WindowMode::Subtract, [-0.5, 0.0], [1.5, 0.2]),
                bent(outline, WindowMode::Add, [0.1, -0.4], [-0.5, 0.9]),
                // Its horizon crosses the picture.
                bent(gradient, WindowMode::Intersect, [0.2, 0.0], [0.5, 3.0]),
            ];
        }),
        Case::new("qualifier cleanup", |c| {
            c.qualifier.enabled = true;
            (c.qualifier.hue_center, c.qualifier.hue_width) = (0.1, 0.2);
            c.qualifier.saturation.low = 0.1;
            c.qualifier.finesse.blur = 0.01;
            c.qualifier.finesse.shrink_grow = 0.02;
            c.qualifier.finesse.black_clip = 0.1;
            c.primaries.saturation = 0.2;
        }),
        Case::new("all of the matte finesse", |c| {
            c.qualifier.enabled = true;
            c.qualifier.mode = QualifierMode::Luma;
            c.qualifier.luminance.low = 0.5;
            c.qualifier.luminance.low_soft = 0.8;
            let f = &mut c.qualifier.finesse;
            (f.denoise, f.open_close, f.shrink_grow) = (0.2, -0.03, -0.01);
            (f.shadow, f.midtone, f.highlight) = (1.3, 0.9, 1.2);
            (f.clean_black, f.clean_white, f.in_out) = (0.02, 0.4, 0.2);
            c.primaries.saturation = 0.2;
        }),
        Case::new("matte filters", |c| {
            c.qualifier.enabled = true;
            c.qualifier.saturation.low = 0.1;
            c.qualifier.saturation.low_soft = 0.1;
            let f = &mut c.qualifier.finesse;
            (f.pre_filter, f.blur, f.post_filter) = (0.6, 0.02, 0.8);
            f.edge_fit = 0.5;
            c.primaries.saturation = 0.2;
        }),
        Case::new("3d qualifier", |c| {
            c.qualifier.enabled = true;
            c.qualifier.mode = QualifierMode::ThreeD;
            c.qualifier.samples = vec![[0.4, 0.2, 0.1], [0.5, 0.3, 0.0]];
            let stroke = |samples: &[[f32; 3]], subtract| KeyStroke {
                samples: samples.to_vec(),
                subtract,
            };
            let triangle = [[0.3, -0.3, 0.1], [0.4, -0.1, 0.2], [0.35, -0.2, -0.2]];
            c.qualifier.strokes = vec![
                stroke(&triangle, false),
                stroke(&[[0.38, -0.1, 0.0]], true),
                stroke(&[], true),
            ];
            c.qualifier.adaptive = true;
            c.qualifier.grid = true;
            c.qualifier.luma_round = 0.7;
            c.primaries.saturation = 0.2;
        }),
        Case::new("blur", |c| c.blur.blur = [0.03, 0.01, 0.1]),
        Case::new("soft detail", |c| {
            (c.blur.sharpen, c.blur.sharpen_mix) = (0.5, 0.4);
            c.blur.sharpen_radius = 0.01;
        }),
        Case::new("sharpen", |c| {
            (c.blur.sharpen, c.blur.sharpen_radius) = (0.8, 0.01)
        }),
        Case::new("sharpen edges", |c| {
            (c.blur.sharpen, c.blur.sharpen_radius) = (2.0, 0.01);
            c.blur.sharpen_edges = 0.1;
        }),
        Case::new("noise reduction", |c| {
            (c.noise_reduction.luma, c.noise_reduction.chroma) = (0.5, 0.6)
        }),
        Case::new("detail", |c| c.primaries.midtone_detail = 0.6),
        Case::new("skin", |c| (c.skin.amount, c.skin.texture) = (0.8, 0.6)),
        Case::new("dehaze", |c| c.dehaze.amount = 0.8),
        Case::new("dehaze with a color", |c| {
            (c.dehaze.amount, c.dehaze.color) = (0.9, [0.3, 0.4, 0.5]);
        }),
        Case::new("screen", |c| c.screen.enabled = true),
        Case::new("screen of a color", |c| {
            let s = &mut c.screen;
            (s.enabled, s.color, s.invert) = (true, [0.05, 0.4, 0.1], true);
            (s.black, s.white, s.spill, s.spare) = (0.1, 0.8, 0.7, 0.2);
            (s.shrink_grow, s.blur) = (0.01, 0.01);
        }),
        Case::new("more haze", |c| c.dehaze.amount = -0.5),
        Case::new("lens blur", |c| {
            (c.lens_blur.radius, c.lens_blur.blades) = (0.03, 5)
        }),
        Case::new("lens blur with a shape", |c| {
            let l = &mut c.lens_blur;
            (l.radius, l.blades, l.curvature, l.rotation) = (0.03, 6, 0.4, 20.0);
            (l.oval, l.rim, l.mirror) = (1.8, 0.6, 0.3);
        }),
        Case::new("tilted focus", |c| {
            let l = &mut c.lens_blur;
            (l.radius, l.tilt, l.tilt_center) = (0.03, true, [0.45, 0.6]);
            (l.tilt_angle, l.tilt_sharp, l.tilt_fade) = (15.0, 0.08, [0.3, 0.15]);
            l.highlights = 0.7;
        }),
        Case::new("mist", |c| (c.mist.amount, c.mist.radius) = (0.5, 0.04)),
        Case::new("despill", |c| c.despill.amount = 0.9),
        Case::new("steady light", |c| {
            c.primaries.temperature = 600.0;
            c.steady.stops = vec![[0.5, 0.2, -0.3]];
        }),
        Case::new("adaptation", |c| {
            c.adaptation.from.light = LightSource::A;
            c.adaptation.to.light = LightSource::Temperature;
            (c.adaptation.to.kelvin, c.adaptation.to.tint) = (7200.0, 12.0);
            c.adaptation.method = CatMethod::Cat16;
            c.primaries.tint = 8.0;
            c.steady.stops = vec![[0.2, 0.1, -0.1]];
        }),
        Case::new("contrast pop", |c| {
            c.contrast_pop.amount = 0.8;
            c.contrast_pop.low = 0.2;
        }),
        Case::new("contrast pop, soft", |c| {
            c.contrast_pop.amount = -1.0;
            (c.contrast_pop.low, c.contrast_pop.high) = (0.0, 1.0);
            (c.contrast_pop.size, c.contrast_pop.softness) = (0.1, 0.0);
            c.primaries.shadows = 0.4;
        }),
        Case::new("bands", |c| {
            (c.repair.bands, c.noise_reduction.luma) = (0.01, 0.2);
            c.noise_reduction.blend = 0.7;
        }),
        Case::new("texture with color apart", |c| {
            let t = &mut c.texture;
            (t.apart, t.fine, t.medium, t.midtones) = (true, 0.7, -0.5, 0.8);
            (t.color, t.color_strength) = ([-1.0, 0.0, -0.6, 0.0, 0.8, -0.3], 0.3);
        }),
        Case::new("texture", |c| {
            (c.texture.tiny, c.texture.fine) = (0.6, -0.5);
            (c.texture.medium, c.texture.coarse) = (0.8, -1.0);
            c.texture.shadows = 0.3;
        }),
        Case::new("one size of texture", |c| {
            (c.texture.rough, c.texture.strength) = (1.0, 0.6);
            (c.texture.highlights, c.texture.high) = (0.2, 0.5);
        }),
        Case::new("patch", |c| {
            (c.patch.enabled, c.patch.source) = (true, [0.3, -0.7]);
            c.windows.push(Window::default());
        }),
        Case::new("patch without another place", |c| {
            (c.patch.enabled, c.patch.fill) = (true, PatchFill::Smooth);
            c.windows.push(Window::default());
        }),
        Case::new("cloned patch", |c| {
            (c.patch.enabled, c.patch.fill) = (true, PatchFill::Clone);
            c.windows.push(Window::default());
        }),
        Case::new("even out", |c| {
            c.even_out.color = [0.4, 0.2, 0.12];
            (c.even_out.hue, c.even_out.saturation) = (0.7, 0.6);
            c.even_out.luminance = 0.3;
        }),
        Case::new("light rays", |c| {
            (c.rays.amount, c.rays.threshold) = (2.0, 0.0);
            (c.rays.position, c.rays.tint) = ([0.3, 0.2], [1.0, 0.8, 0.5]);
            c.rays.haze = 0.7;
        }),
        Case::new("parallel light rays that shimmer", |c| {
            (c.rays.amount, c.rays.threshold) = (1.0, 1.0);
            (c.rays.parallel, c.rays.angle, c.rays.fade) = (true, 40.0, 0.0);
            (c.rays.shimmer, c.rays.shimmer_size) = (0.8, 0.1);
        }),
        Case::new("light rays from a key", |c| {
            (c.rays.amount, c.rays.threshold) = (3.0, -2.0);
            (c.rays.from_key, c.rays.shimmer) = (true, 0.6);
            c.windows.push(Window::default());
        }),
        Case::new("starburst", |c| {
            (c.starburst.amount, c.starburst.threshold) = (2.0, 1.0);
            (c.starburst.blades, c.starburst.rotation) = (7, 10.0);
        }),
        Case::new("starburst of a curved iris from a key", |c| {
            (c.starburst.amount, c.starburst.threshold) = (30.0, -2.0);
            (c.starburst.curvature, c.starburst.oval) = (0.4, 1.5);
            (c.starburst.faint, c.starburst.from_key) = (0.3, true);
            c.windows.push(Window::default());
        }),
        Case::new("reflections", |c| {
            (c.reflections.amount, c.reflections.threshold) = (1.0, 0.5);
        }),
        Case::new("streaks through an anamorphic lens from a key", |c| {
            c.reflections.elements = Reflections::looks()[3].1.clone();
            (c.reflections.amount, c.reflections.threshold) = (1.0, -1.0);
            (c.reflections.anamorphic, c.reflections.from_key) = (2.0, true);
            c.windows.push(Window::default());
        }),
        Case::new("reflections in the colors of the rainbow", |c| {
            c.reflections.elements = Reflections::looks()[4].1.clone();
            (c.reflections.amount, c.reflections.blades) = (2.0, 0);
            c.reflections.center = [0.3, 0.6];
        }),
        Case::new("camera blur, all at once", |c| {
            c.camera_blur = CameraBlur {
                length: 0.3,
                angle: 30.0,
                zoom: 0.2,
                roll: 15.0,
                center: [0.3, 0.4],
                ..CameraBlur::default()
            };
        }),
        Case::new("a soft straight camera blur from here", |c| {
            (c.camera_blur.length, c.camera_blur.angle) = (0.5, 120.0);
            (c.camera_blur.soft, c.camera_blur.from_here) = (true, true);
        }),
        Case::new("mosaic", |c| c.mosaic.size = 0.11),
        Case::new("mosaic of hexagons", |c| {
            (c.mosaic.size, c.mosaic.cells) = (0.2, MosaicCells::Hexagons);
        }),
        Case::new("lens flare", |c| c.flare.amount = 1.0),
        Case::new("flare of an old lens in the light of the picture", |c| {
            c.flare = Flare::looks()[3].1.clone();
            (c.flare.amount, c.flare.from_light) = (2.0, true);
        }),
        Case::new("anamorphic flare at a window", |c| {
            c.flare = Flare::looks()[2].1.clone();
            (c.flare.amount, c.flare.follow_window) = (1.0, true);
            c.windows.push(Window::default());
        }),
        Case::new("glow", |c| (c.glow.amount, c.glow.threshold) = (0.6, 0.0)),
        Case::new("film look", |c| {
            let f = &mut c.film;
            (f.richness, f.bleach_bypass, f.fade) = (0.7, 0.4, 0.5);
            (f.split_tone, f.vignette, f.flicker, f.skin) = (0.8, 1.5, 1.0, 0.8);
        }),
        Case::new("camera shake", |c| {
            let s = &mut c.camera_shake;
            (s.pan, s.tilt, s.roll, s.zoom) = (0.03, 0.02, 2.0, 0.05);
            (s.period, s.shutter, s.seed) = (6.0, 1.0, 3);
        }),
        Case::new("distort, pins and a bulge", |c| {
            let t = &mut c.distort;
            (t.kind, t.amount, t.size) = (DistortKind::Bulge, -0.9, 0.6);
            t.pins = [([0.4, 0.5], [0.45, 0.4]), ([0.7, 0.6], [0.7, 0.6])]
                .map(|(from, to)| DistortPin {
                    from,
                    to,
                    joined: false,
                })
                .to_vec();
        }),
        Case::new("distort, twirl", |c| {
            let t = &mut c.distort;
            (t.kind, t.amount, t.edge) = (DistortKind::Twirl, 0.4, DistortEdge::Repeat);
        }),
        Case::new("distort, ripples", |c| {
            let t = &mut c.distort;
            (t.kind, t.amount, t.speed) = (DistortKind::Ripples, 0.8, 7.0);
        }),
        Case::new("distort, waves", |c| {
            let t = &mut c.distort;
            (t.kind, t.amount, t.angle) = (DistortKind::Waves, 1.5, 30.0);
            (t.edge, t.length) = (DistortEdge::Black, 0.3);
        }),
        Case::new("distort, a shining star", |c| {
            let t = &mut c.distort;
            (t.kind, t.amount, t.shape) = (DistortKind::Ripples, 0.8, RippleShape::Star);
            (t.parts, t.angle, t.shine) = (5, 20.0, 0.7);
        }),
        Case::new("distort, square ripples", |c| {
            let t = &mut c.distort;
            (t.kind, t.amount, t.shape) = (DistortKind::Ripples, -0.6, RippleShape::Square);
            (t.angle, t.shine) = (30.0, 1.0);
        }),
        Case::new("distort, rays", |c| {
            let t = &mut c.distort;
            (t.kind, t.amount, t.shape) = (DistortKind::Ripples, 0.8, RippleShape::Rays);
            (t.parts, t.shine) = (9, 0.5);
        }),
        Case::new("distort, straight ripples", |c| {
            let t = &mut c.distort;
            (t.kind, t.amount, t.shape) = (DistortKind::Ripples, 0.8, RippleShape::Straight);
            (t.angle, t.shine, t.size) = (70.0, 0.5, 2.0);
        }),
        Case::new("distort, widening ripples", |c| {
            let t = &mut c.distort;
            (t.kind, t.amount, t.shape) = (DistortKind::Ripples, 0.8, RippleShape::Widening);
        }),
        Case::new("distort, mirror", |c| {
            (c.distort.kind, c.distort.angle) = (DistortKind::Mirror, 70.0);
        }),
        Case::new("distort, kaleidoscope", |c| {
            let t = &mut c.distort;
            (t.kind, t.angle, t.edge) = (DistortKind::Kaleidoscope, 20.0, DistortEdge::Stretch);
        }),
        Case::new("drawn sky", |c| {
            let t = &mut c.sky;
            (t.kind, t.drift, t.change, t.rotation) = (SkyKind::Drawn, 0.1, 0.1, 8.0);
            (t.sun, t.sun_size, t.match_color, t.match_light) = (8.0, 0.1, 0.7, 0.4);
            (t.match_near, t.gaps) = (0.8, 0.05);
            c.qualifier.enabled = true;
            c.qualifier.luminance.low = 0.5;
            c.qualifier.luminance.low_soft = 0.3;
        }),
        Case::new("picture of a sky", |c| {
            let t = &mut c.sky;
            (t.kind, t.path) = (SkyKind::Picture, "matte.png".into());
            (t.pan, t.zoom, t.rotation, t.flip) = (0.3, 0.4, 20.0, true);
            t.fit = true;
            c.key.gain = 0.7;
        }),
        Case::new("large picture of a sky, blended", |c| {
            let t = &mut c.sky;
            (t.kind, t.path, t.zoom) = (SkyKind::Picture, "matte.png".into(), 2.5);
            (c.blend, c.key.gain) = (BlendMode::Screen, 0.5);
        }),
        Case::new("prism", |c| {
            let t = &mut c.prism;
            (t.distance, t.smear, t.blur, t.center) = (0.06, 0.6, 0.004, [0.3, 0.6]);
        }),
        Case::new("original detail", |c| {
            (c.noise_reduction.luma, c.primaries.gain.master) = (0.8, 1.4);
            (c.original_detail.amount, c.original_detail.over) = (1.5, 0.01);
        }),
        Case::new("more original detail", |c| {
            c.blur.sharpen = 1.0;
            let t = &mut c.original_detail;
            (t.amount, t.size, t.color, t.keep) = (1.0, 0.02, 0.3, 1.0);
        }),
        Case::new("compression", |c| c.compression.enabled = true),
        Case::new("compression in large squares", |c| {
            let t = &mut c.compression;
            (t.enabled, t.quality, t.size, t.width) = (true, 30.0, 0.15, 1.6);
        }),
        Case::new("old television", |c| {
            let t = &mut c.tv;
            (t.enabled, t.ghost, t.wobble, t.tracking) = (true, 0.4, 0.8, 0.7);
            (t.dropouts, t.lines, t.line_count, t.curve) = (0.6, 0.7, 30, 0.6);
        }),
        Case::new("rolling television", |c| {
            let t = &mut c.tv;
            (t.enabled, t.roll, t.color_softness, t.noise) = (true, 0.3, 1.0, 0.5);
        }),
        Case::new("watercolor", |c| {
            let t = &mut c.stylize;
            (t.kind, t.size, t.outline) = (StylizeKind::Watercolor, 0.03, 0.7);
        }),
        Case::new("halos", |c| {
            (c.halos.purple, c.halos.green) = (1.0, 0.6);
            (c.halos.step, c.halos.keep) = (0.05, 0.3);
        }),
        Case::new("wide halos", |c| {
            (c.halos.purple, c.halos.size, c.halos.step) = (0.8, 0.02, 0.0);
        }),
        Case::new("gate", |c| {
            let t = &mut c.gate;
            (t.enabled, t.ratio, t.scale, t.round) = (true, 1.1, 0.8, 0.3);
            (t.soft, t.color) = (0.02, [0.05, 0.1, 0.2]);
            (t.shadow, t.shadow_distance) = (0.6, 0.05);
        }),
        Case::new("filled bars", |c| {
            let t = &mut c.gate;
            (t.enabled, t.ratio, t.fill) = (true, 1.0, GateFill::Picture);
        }),
        Case::new("paint with outlines", |c| {
            let t = &mut c.stylize;
            (t.kind, t.size, t.steps, t.outline) = (StylizeKind::Paint, 0.03, 8, 0.8);
        }),
        Case::new("colored outlines", |c| {
            let t = &mut c.stylize;
            (t.kind, t.colored, t.amount) = (StylizeKind::Outlines, true, 0.7);
        }),
        Case::new("relief", |c| {
            let t = &mut c.stylize;
            (t.kind, t.angle, t.size) = (StylizeKind::Emboss, 30.0, 0.01);
        }),
        Case::new("sketch", |c| {
            let t = &mut c.stylize;
            (t.kind, t.angle, t.colored) = (StylizeKind::Sketch, 40.0, true);
        }),
        Case::new("scanlines", |c| {
            let t = &mut c.stylize;
            (t.kind, t.angle, t.size) = (StylizeKind::Scanlines, 5.0, 0.01);
        }),
        Case::new("film damage", |c| {
            let d = &mut c.damage;
            (d.dirt, d.size, d.scratches, d.bright) = (1.0, 0.012, 1.0, 0.5);
        }),
        Case::new("gate weave", |c| {
            (c.film.weave, c.film.richness, c.film.skin) = (1.0, -0.6, -1.0)
        }),
        Case::new("grain", |c| (c.grain.amount, c.grain.size) = (0.1, 0.01)),
        Case::new("cube", |c| {
            c.lut = Some(LutRef {
                name: "cube".into(),
                intensity: 0.7,
            })
        }),
        Case::new("shaper", |c| {
            c.lut = Some(LutRef {
                name: "shaper".into(),
                intensity: 1.0,
            })
        }),
        as_it_is(Case::new("transform to film log and a table", |c| {
            c.transform = Some(SpaceTransform {
                to: Some("cineon".parse().unwrap()),
                ..Default::default()
            });
            c.lut = Some(LutRef {
                name: "cube".into(),
                intensity: 0.7,
            });
        })),
        as_it_is(Case::new("transform to a display", |c| {
            c.primaries.gain.master = 1.5;
            c.transform = Some(SpaceTransform {
                from: Some("s-log3".parse().unwrap()),
                to: Some(ColorSpace::SRGB),
                ..Default::default()
            });
        })),
        as_it_is(Case::new("transform with the colors of P3", |c| {
            c.transform = Some(SpaceTransform {
                from: Some(ColorSpace::ACESCG),
                to: Some("rec2100-pq".parse().unwrap()),
                gamut_limit: Some(Gamut::P3D65),
                ..Default::default()
            });
        })),
        as_it_is(Case::new("transform with ACES 2", |c| {
            c.color_space = Some(ColorSpace::ACESCG);
            c.blur.blur = [0.01; 3];
            c.transform = Some(SpaceTransform {
                to: Some("rec2100-pq".parse().unwrap()),
                tone_map: ToneMap::Aces2 {
                    limit: Aces2Limit::P3D65,
                },
                ..Default::default()
            });
        })),
        Case::new("node space", |c| {
            c.color_space = Some(ColorSpace::ACESCG);
            c.primaries.gain.r = 1.2;
        }),
    ];
    // Hard-edged keys can flip on the last bit, so matte cases get more room.
    for c in cases.iter_mut().filter(|c| c.name.contains("qualifier")) {
        c.tolerance = 2e-3;
    }

    let mut mixers = Case::new("mixers", |c| c.primaries.offset.r = 0.05);
    let g = &mut mixers.graph;
    let b = g.add_parallel(1).unwrap();
    g.corrector_mut(b).unwrap().primaries.offset.b = 0.05;
    let after = g.append(Corrector::default());
    let top = g.add_layer(after).unwrap();
    g.corrector_mut(top).unwrap().key.gain = 0.5;
    g.corrector_mut(top).unwrap().primaries.gain.master = 1.2;
    let window = Window {
        shape: WindowShape::Circle { softness: 0.1 },
        ..Default::default()
    };
    g.corrector_mut(after).unwrap().windows.push(window);
    g.add_outside(after).unwrap();
    cases.push(mixers);

    // Every way to join a window, a qualifier and one, two or three connected keys.
    for i in 0..48u32 {
        let (adds, windowed, sources) = (i & 3, i & 4 != 0, i / 8 % 3 + 1);
        let mut joined = Case::new("joined keys", |_| {});
        let g = &mut joined.graph;
        let window = |softness, size| Window {
            shape: WindowShape::Circle { softness },
            size: [size, size],
            ..Default::default()
        };
        for n in 1..=sources {
            if n > 1 {
                g.append(Corrector::default());
            }
            let window = window(0.3, 0.15 * n as f32);
            g.corrector_mut(n).unwrap().windows.push(window);
        }
        let last = g.append(Corrector::default());
        for n in 1..=sources {
            g.add_key(n, last).unwrap();
        }
        let c = g.corrector_mut(last).unwrap();
        c.primaries.gain.master = 1.3;
        if windowed {
            c.windows.push(window(0.5, 0.35));
        }
        if i >= 24 {
            c.qualifier.enabled = true;
            c.qualifier.mode = QualifierMode::Luma;
            (c.qualifier.luminance.low, c.qualifier.luminance.low_soft) = (0.4, 0.6);
            c.qualifier.invert = i & 1 != 0;
        }
        (c.key.input_adds, c.key.qualifier_adds) = (adds & 1 != 0, adds & 2 != 0);
        (c.key.input_gain, c.key.input_offset) = (0.8, 0.1);
        (c.key.qualifier_gain, c.key.gain, c.key.invert) = (0.9, 0.95, i % 5 == 0);
        c.key.input_invert = i % 3 == 0;
        joined.tolerance = 2e-3;
        cases.push(joined);
    }

    let mut sized = Case::new("sizing", |_| {});
    sized.sizing = Sizing {
        pan: 0.05,
        tilt: -0.1,
        zoom: 1.3,
        rotation: 12.0,
        flip_x: true,
        flip_y: false,
    };
    sized.tolerance = 2e-3;
    let object = |c: &mut Corrector| {
        c.primaries.gain.master = 1.4;
        c.object.mask = "disc".into();
    };
    let mut plain = Case::new("object", object);
    plain.tolerance = 2e-3;
    cases.push(plain);
    for turned in [false, true] {
        let mut wide = Case::new(format!("object at the border, turned: {turned}"), |c| {
            object(c);
            c.object.mask = "wide".into();
        });
        if turned {
            wide.sizing = sized.sizing;
        }
        wide.tolerance = 2e-3;
        cases.push(wide);
    }
    // Sizes that what the tools reduce a picture by does not divide.
    for size in [[451, 271], [1001, 613]] {
        for blur in [0.0, 0.3] {
            let mut large = Case::new(format!("object at {size:?}, blur {blur}"), object);
            let c = large.graph.corrector_mut(1).unwrap();
            (c.object.blur, c.object.post_filter) = (blur, 0.8);
            large.size = Some(size);
            large.tolerance = 3e-3;
            cases.push(large);
        }
    }
    for size in [[451, 271], [1001, 613]] {
        let mut hair = Case::new(format!("hair of an object at {size:?}"), object);
        hair.graph.corrector_mut(1).unwrap().object.hair = true;
        hair.size = Some(size);
        // The network calculates in half precision on graphics cards.
        hair.tolerance = 1e-2;
        cases.push(hair);
    }
    for invert in [false, true] {
        let mut curved = Case::new("curve window", |c| {
            c.primaries.gain.master = 1.4;
            c.windows.push(Window {
                shape: WindowShape::Curve {
                    points: vec![
                        [-0.8, -0.6, 0.0, 0.0, 0.7, -0.5],
                        [0.9, -0.2, -0.1, -0.6, 0.1, 0.6],
                        [0.0, 0.9, 0.7, 0.1, 0.0, 0.0],
                    ],
                    softness: 0.08,
                    inside: 0.08,
                },
                size: [0.3, 0.35],
                rotation: 25.0,
                invert,
                ..Default::default()
            });
        });
        curved.tolerance = 2e-3;
        cases.push(curved);
    }
    // An object with a window, a qualifier and a connected key.
    for i in 1..16u32 {
        let mut joined = Case::new("object with others", |c| c.windows.push(Window::default()));
        let first = 1;
        let last = joined.graph.append(Corrector::default());
        if i & 4 != 0 {
            joined.graph.add_key(first, last).unwrap();
        }
        let c = joined.graph.corrector_mut(last).unwrap();
        object(c);
        c.object.blur = 0.05;
        if i & 1 != 0 {
            c.windows.push(Window {
                shape: WindowShape::Circle { softness: 0.4 },
                ..Default::default()
            });
        }
        if i & 2 != 0 {
            c.qualifier.enabled = true;
            c.qualifier.mode = QualifierMode::Luma;
            (c.qualifier.luminance.low, c.qualifier.luminance.low_soft) = (0.4, 0.6);
        }
        (c.key.input_adds, c.key.input_gain) = (i & 8 != 0, 0.9);
        joined.tolerance = 2e-3;
        cases.push(joined);
    }
    let mut cut = Case::new("object cleanup", |c| {
        object(c);
        (c.object.invert, c.object.blur, c.object.shrink_grow) = (true, 0.01, 0.02);
        c.object.post_filter = 0.5;
        c.blur.sharpen = 0.3;
        c.windows.push(Window::default());
    });
    cut.sizing = sized.sizing;
    cut.tolerance = 2e-3;
    cut.size = Some([150, 90]);
    cases.push(cut);
    cases.push(Case::new("object without an outline", |c| {
        object(c);
        c.object.mask = "gone".into();
        c.object.invert = true;
    }));
    cases.push(sized);
    let mut steady = Case::new("stabilizer", object);
    let pose = |i: i32| Pose {
        dx: 0.02 * (i % 3) as f32,
        dy: -0.03 * (i % 2) as f32,
        zoom: 0.01 * i as f32,
        rotation: 2.0 * (i % 2) as f32,
    };
    steady.stabilizer = Some(Stabilizer {
        path: (0..8).map(pose).collect(),
        ..Stabilizer::default()
    });
    steady.tolerance = 2e-3;
    cases.push(steady);
    let mut clear = Case::new("transparent", |c| {
        c.primaries.gain.master = 1.1;
        c.windows.push(Window::default());
    });
    clear.graph.connect_alpha(Some(1)).unwrap();
    clear.tolerance = 2e-3;
    cases.push(clear);
    let mut bars = Case::new("blanking", |_| {});
    bars.blanking = Some(2.39);
    cases.push(bars);
    for (i, channel) in [MatteChannel::Luma, MatteChannel::Green, MatteChannel::Alpha]
        .into_iter()
        .enumerate()
    {
        let mut c = Case::new(format!("matte {channel:?}"), |c| {
            c.primaries.offset.master = 0.1;
            (c.matte.path, c.matte.channel) = ("matte.png".into(), channel);
            c.matte.invert = i == 1;
            if i == 2 {
                object(c);
            }
        });
        c.sizing.zoom = [1.0, 1.3, 1.3][i];
        c.tolerance = 2e-3;
        cases.push(c);
    }
    for i in 0..2 {
        let mut c = Case::new(format!("depth {i}"), |c| {
            c.primaries.offset.master = 0.1;
            c.depth.enabled = true;
            (c.depth.high, c.depth.invert) = ([1.0, 0.6][i], i == 1);
            (c.depth.shrink_grow, c.depth.post_filter) = (0.01, 0.3);
        });
        c.sizing.zoom = [1.0, 1.3][i];
        c.tolerance = 2e-3;
        cases.push(c);
        let mut c = Case::new(format!("lens blur by depth {i}"), |c| {
            (c.lens_blur.radius, c.lens_blur.by_depth) = ([0.02, 0.06][i], true);
            (c.lens_blur.focus, c.lens_blur.sharp) = ([0.8, 0.4][i], 0.05);
            (c.lens_blur.highlights, c.lens_blur.blades) = (0.5, [0, 6][i]);
        });
        c.tolerance = 2e-3;
        cases.push(c);
        let mut c = Case::new(format!("relight {i}"), |c| {
            c.relight.enabled = true;
            c.relight.kind = [LightKind::Sun, LightKind::Lamp][i];
            (c.relight.shine, c.relight.color) = (i as f32, [1.4, 1.0, 0.6]);
            c.relight.smoothness = [0.0, 0.05][i];
        });
        c.sizing.zoom = [1.3, 1.0][i];
        c.tolerance = 2e-3;
        cases.push(c);
    }
    for offset in [0.4, -0.4] {
        cases.push(Case::new(format!("black offset {offset}"), |c| {
            c.hdr.black_offset = offset;
            (c.hdr.contrast, c.hdr.pivot) = ([1.1, 0.6][usize::from(offset < 0.0)], -0.5);
            (c.hdr.shadow.exposure, c.hdr.dark.exposure) = (2.5, 2.0);
        }));
    }
    const DEAD: [&[DeadPixel]; 3] = [
        &[
            DeadPixel {
                at: [60, 50],
                reach: 2,
            },
            DeadPixel {
                at: [70, 50],
                reach: 0,
            },
        ],
        &[DeadPixel {
            at: [0, 0],
            reach: 3,
        }],
        &[DeadPixel {
            at: [64, 64],
            reach: 8,
        }],
    ];
    for dead in DEAD {
        let mut c = Case::new(format!("dead pixels {:?}", dead[0].at), |_| ());
        c.dead = dead;
        cases.push(c);
    }
    for bend in [0.7, -0.7] {
        let mut c = Case::new(format!("lens {bend}"), |c| {
            c.primaries.offset.master = 0.1;
            c.matte.path = "matte.png".into();
        });
        c.lens = Lens {
            distortion: bend,
            red_fringe: 0.8,
            blue_fringe: -0.6,
            red_edge: -0.5,
            blue_edge: 0.9,
            vignette: 0.4,
        };
        c.tolerance = 2e-3;
        cases.push(c);
    }
    for (i, blend) in BlendMode::ALL.into_iter().enumerate() {
        cases.push(Case::new(format!("node blend {blend:?}"), |c| {
            c.primaries.gain.master = 1.2;
            c.blend = blend;
            c.key.gain = 0.7;
            c.channels = [i % 3 != 0, true, i % 2 == 0];
            // Also where the node takes several passes.
            c.blur.blur = [if i % 4 == 0 { 0.01 } else { 0.0 }; 3];
        }));
    }
    cases.push(Case::new("mirrored curves", |c| {
        c.curves.mirror = [0.4, -1.0, 0.0, 0.5];
        c.curves.r.points = vec![[0.0, 0.0], [0.4, 0.6], [1.0, 1.0]];
    }));
    cases.push(Case::new("chroma and luma warp", |c| {
        for (i, w) in c.warper.chroma_luma.iter_mut().enumerate() {
            w.points = vec![
                AxisPoint {
                    chroma: 6,
                    luma: 3,
                    dx: 0.2,
                    dy: 0.1,
                },
                AxisPoint {
                    chroma: 2 + i as u32,
                    luma: 4,
                    dx: -0.1,
                    dy: -0.1,
                },
            ];
        }
    }));
    cases.push(Case::new("extra HDR zones", |c| {
        let zone = HdrZone {
            exposure: 0.8,
            x: 0.3,
            saturation: 0.6,
            ..HdrZone::at(0.5, 0.3)
        };
        c.hdr.extra = [false, true]
            .map(|above| ExtraZone {
                name: String::new(),
                above,
                zone,
            })
            .to_vec();
    }));
    let mut line = Case::new("distort, a round line", |c| {
        let t = &mut c.distort;
        t.round = true;
        t.pins = [0.2, 0.5, 0.8]
            .map(|x| DistortPin {
                from: [x, 0.5],
                to: [x, 0.6 - 0.3 * x],
                joined: x > 0.3,
            })
            .to_vec();
    });
    // Logarithms of graphics cards are less exact, and it adds up dozens of them. A few
    // thousandths of a pixel show at hard edges.
    line.tolerance = 4e-3;
    cases.push(line);
    let mut patch = Case::new("node sizing", |c| {
        (c.sizing.pan, c.sizing.zoom, c.sizing.flip_x) = (0.2, 1.2, true);
        c.primaries.gain.master = 1.1;
        c.windows.push(Window::default());
    });
    patch.tolerance = 2e-3;
    cases.push(patch);
    let mut proxy = Case::new("proxy", |c| c.primaries.gain.master = 1.1);
    proxy.size = Some([77, 46]);
    cases.push(proxy);
    let mut highlight = Case::new("highlight", |c| {
        c.windows.push(Window {
            shape: WindowShape::Circle { softness: 0.1 },
            ..Default::default()
        })
    });
    highlight.view = View::Highlight { graph: 0, node: 1 };
    cases.push(highlight);

    let l = luts();
    let bad: Vec<String> = cases
        .iter()
        .filter_map(|c| compare(&mut r, c, &l))
        .collect();
    assert!(bad.is_empty(), "\n{}", bad.join("\n"));
}

#[test]
fn what_is_kept_between_renders_stays_right() {
    let Some(mut r) = renderer() else { return };
    let star = |blades, gain| {
        Case::new(format!("star of {blades} at {gain}"), move |c| {
            (c.starburst.amount, c.starburst.threshold) = (1.0, 1.0);
            c.starburst.blades = blades;
            c.primaries.gain.master = gain;
        })
    };
    // The same iris in other light, other ones in turn, more than are kept, and a long
    // time without any.
    let mut all = vec![star(6, 1.0), star(6, 0.8)];
    all.extend([3, 4, 5, 6, 7, 8, 6].map(|blades| star(blades, 1.1)));
    all.extend((0..12).map(|i| Case::new(format!("plain {i}"), |_| ())));
    all.push(star(8, 1.1));
    let wrong: Vec<_> = all
        .iter()
        .filter_map(|c| compare(&mut r, c, &luts()))
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn every_encoding_and_rendering_matches_the_reference() {
    let Some(mut r) = renderer() else { return };
    let mut cases = Vec::new();
    for &transfer in Transfer::ALL {
        let space = ColorSpace {
            gamut: Gamut::Rec709,
            transfer,
        };
        let mut from = Case::new(format!("from {transfer:?}"), |_| {});
        from.source = space;
        // PQ keeps fewer significant bits of near-black in 32-bit floats.
        if transfer == Transfer::Pq {
            from.tolerance = 1e-3;
        }
        cases.push(from);
        let mut to = Case::new(format!("to {transfer:?}"), |_| {});
        to.output.space = space;
        // Scene-linear encodings are unbounded, so allow for their scale.
        to.tolerance = if transfer.is_scene_referred() {
            1e-3
        } else {
            3e-4
        };
        cases.push(to);
    }
    for peak in [
        Aces1Peak::SdrVideo,
        Aces1Peak::SdrCinema,
        Aces1Peak::Nits1000,
        Aces1Peak::Nits2000,
        Aces1Peak::Nits4000,
    ] {
        let mut c = Case::new(format!("{peak:?}"), |_| {});
        c.source = ColorSpace::ACESCG;
        c.output.tone_map = ToneMap::Aces1 { peak };
        if !matches!(peak, Aces1Peak::SdrVideo | Aces1Peak::SdrCinema) {
            c.output.space = "rec2100-pq".parse().unwrap();
        }
        c.tolerance = 5e-4;
        cases.push(c);
    }
    for (space, limit) in [
        ("srgb", Aces2Limit::Output),
        ("p3-d65", Aces2Limit::Rec709),
        ("rec2100-pq", Aces2Limit::Output),
        ("rec2100-pq", Aces2Limit::P3D65),
    ] {
        let mut c = Case::new(format!("ACES 2 {space} {limit:?}"), |_| {});
        c.source = ColorSpace::ACESCG;
        c.output.space = space.parse().unwrap();
        c.output.tone_map = ToneMap::Aces2 { limit };
        c.tolerance = 1e-3;
        cases.push(c);
    }
    let l = luts();
    let bad: Vec<String> = cases
        .iter()
        .filter_map(|c| compare(&mut r, c, &l))
        .collect();
    assert!(bad.is_empty(), "\n{}", bad.join("\n"));
}

#[test]
fn scopes_and_quantized_readback_match_the_reference() {
    let Some(mut r) = renderer() else { return };
    let src = picture();
    let bytes: Vec<[u8; 4]> = src
        .pixels
        .iter()
        .map(|p| p.map(|v| (v * 255.0).round() as u8))
        .collect();
    let l = luts();
    let g = NodeGraph::default();
    let size = [src.width, src.height];
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&g],
        luts: &l,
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
        frame: 0,
        view: View::Final,
        frames: 1,
        keep_timeline: false,
    };
    let p = plan(&rq).unwrap();
    let source = r.upload(src.width, src.height, Pixels::U8(&bytes)).unwrap();
    let frame = r.render(&p, &source).unwrap();
    // An ungraded 8-bit picture comes back bit for bit.
    assert_eq!(r.read_rgba8(&frame).unwrap(), bytes.as_flattened());
    let words: Vec<u16> = bytes.iter().flatten().map(|&v| v as u16 * 257).collect();
    let deep = r.read_rgba16(&frame).unwrap();
    assert!(deep.iter().zip(&words).all(|(a, b)| a.abs_diff(*b) <= 12));

    let image = r.read(&frame).unwrap();
    let wide = ColorSpace {
        gamut: Gamut::Rec2020,
        transfer: Transfer::Pq,
    };
    let [want, want_wide] = [ColorSpace::SRGB, wide].map(|s| scopes::measure(&image, s));
    let [got, got_wide] =
        [ColorSpace::SRGB, wide].map(|s| r.read_scopes(&r.measure(&frame, s)).unwrap());
    // A value on a bin edge may round either way.
    let moved = |a: &[u32], b: &[u32]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| a.abs_diff(*b) as u64)
            .sum::<u64>()
    };
    let n = src.pixels.len() as u64;
    assert_eq!(got.cie.iter().sum::<u32>(), want.cie.iter().sum::<u32>());
    assert!(moved(got.histogram.as_flattened(), want.histogram.as_flattened()) < n / 50);
    assert!(moved(got.waveform.as_flattened(), want.waveform.as_flattened()) < n / 50);
    assert!(moved(&got.vectorscope, &want.vectorscope) < n / 50);
    // Luma and color differences follow the output's standard.
    assert!(moved(&got_wide.vectorscope, &want_wide.vectorscope) < n / 50);
    assert!(moved(&got_wide.vectorscope, &want.vectorscope) > n / 10);
    assert!(moved(&got.cie, &want.cie) < n / 50);
}

/// Planes with the two of chroma in one, and ten bits at the top of their words.
fn paired(planes: &[u8], luma: usize, depth: u32) -> Vec<u8> {
    let bytes = if depth > 8 { 2 } else { 1 };
    let samples: Vec<&[u8]> = planes.chunks_exact(bytes).collect();
    let (y, chroma) = samples.split_at(luma);
    let (cb, cr) = chroma.split_at(chroma.len() / 2);
    let both = cb.iter().zip(cr).flat_map(|(b, r)| [*b, *r]);
    let raise = |s: &[u8]| match *s {
        [low, high] => (u16::from_le_bytes([low, high]) << (16 - depth))
            .to_le_bytes()
            .to_vec(),
        _ => s.to_vec(),
    };
    y.iter().copied().chain(both).flat_map(raise).collect()
}

#[test]
fn video_planes_convert_like_the_cpu() {
    use crispen_core::yuv::YuvFormat;
    let Some(mut gpu) = renderer() else { return };
    for format in [
        "yuv420p",
        "yuvj420p",
        "yuv422p10le",
        "yuv420p10le",
        "yuv444p12le",
    ] {
        for location in ["left", "center", "topleft"] {
            let f = YuvFormat::parse(format, "tv", location, [0.2126, 0.0722]).unwrap();
            // Odd sizes leave a half-covered chroma sample at each end.
            let (w, h) = (61u32, 37u32);
            let n = f.bytes(w as usize, h as usize);
            let noise = |i: usize| (i as u32).wrapping_mul(2_654_435_761) >> 13;
            let data: Vec<u8> = if f.depth > 8 {
                let top = (1u32 << f.depth) - 1;
                (0..n / 2)
                    .flat_map(|i| ((noise(i) & top) as u16).to_le_bytes())
                    .collect()
            } else {
                (0..n).map(|i| noise(i) as u8).collect()
            };
            let converted = f.to_image(&data, w, h);
            let rq = RenderRequest {
                reach: &[],
                graphs: &[&NodeGraph::default()],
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
                masks: &NoMasks,
                frame: 0,
                view: View::Final,
                frames: 1,
                keep_timeline: false,
            };
            let p = plan(&rq).unwrap();
            let mut render = |pixels: Pixels| {
                let source = gpu.upload(w, h, pixels).unwrap();
                let frame = gpu.render(&p, &source).unwrap();
                gpu.read(&frame).unwrap()
            };
            let want = render(Pixels::F32(&converted.pixels));
            let mut check = |f: YuvFormat, data: &[u8]| {
                let got = render(Pixels::Yuv(f, data));
                for (i, (a, b)) in got.pixels.iter().zip(&want.pixels).enumerate() {
                    for c in 0..4 {
                        assert!(
                            (a[c] - b[c]).abs() < 5e-5,
                            "{format} {location} {i}: {a:?} {b:?}"
                        );
                    }
                }
            };
            check(f, &data);
            if f.half == [true, true] {
                // The same values as video units of graphics cards hand them out.
                let card = YuvFormat { paired: true, ..f };
                let paired = paired(&data, (w * h) as usize, f.depth);
                assert_eq!(card.to_image(&paired, w, h), converted);
                check(card, &paired);
            }
        }
    }
}

#[test]
fn frames_become_the_same_video_planes_as_on_the_cpu() {
    use crispen_core::yuv::YuvFormat;
    let Some(mut gpu) = renderer() else { return };
    let (w, h) = (64u32, 37u32);
    let noise = |i: u32| (i.wrapping_mul(2_654_435_761) >> 16) as u16;
    let pixel = |i: u32| [noise(i * 3), noise(i * 3 + 1), noise(i * 3 + 2), u16::MAX];
    let px: Vec<[u16; 4]> = (0..w * h).map(pixel).collect();
    let mut p = plan_of_nothing(w, h);
    for (format, half) in [
        ("yuv420p", 8),
        ("yuv422p10le", 4),
        ("yuv420p10le", 4),
        ("p010le", 4),
        ("yuv444p12le", 2),
    ] {
        let parse = |location, weights| {
            let paired = format == "p010le";
            let name = if paired { "yuv420p10le" } else { format };
            let f = YuvFormat::parse(name, "tv", location, weights).unwrap();
            YuvFormat { paired, ..f }
        };
        for location in ["left", "center", "topleft"] {
            let f = parse(location, [0.2627, 0.0593]);
            let source = gpu.upload(w, h, Pixels::U16(&px)).unwrap();
            let frame = gpu.render(&p, &source).unwrap();
            let got = gpu.read_yuv(&frame.source(), &f).unwrap().unwrap();
            let want = f.encode(&gpu.read_rgba16(&frame).unwrap(), w, h);
            assert_eq!(got.len(), want.len());
            let values = |b: &[u8]| -> Vec<u16> {
                if f.depth == 8 {
                    b.iter().map(|&v| v as u16).collect()
                } else {
                    b.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| u16::from_le_bytes(*v))
                        .collect()
                }
            };
            // Exact halves may round either way.
            let off: Vec<u16> = values(&got)
                .iter()
                .zip(values(&want))
                .map(|(a, b)| a.abs_diff(b))
                .collect();
            let apart = off.iter().filter(|&&d| d > 0).count();
            let unit = if f.paired { 1 << (16 - f.depth) } else { 1 };
            assert!(off.iter().all(|&d| d <= unit), "{format} {location}");
            assert!(apart * 100 < off.len(), "{format} {location}: {apart}");
        }
        // Rows that end within a word are left to the CPU.
        let odd = w - half / 2;
        p = plan_of_nothing(odd, h);
        let source = gpu
            .upload(odd, h, Pixels::U16(&px[..(odd * h) as usize]))
            .unwrap();
        let frame = gpu.render(&p, &source).unwrap();
        let f = parse("left", [0.2126, 0.0722]);
        assert_eq!(gpu.read_yuv(&frame.source(), &f).unwrap(), None, "{format}");
        p = plan_of_nothing(w, h);
    }
}

#[test]
fn prores_frames_fit_their_size_and_keep_the_picture() {
    use crispen_core::yuv::YuvFormat;
    let Some(gpu) = renderer() else { return };
    let f = YuvFormat::parse("yuv422p10le", "tv", "left", [0.2126, 0.0722]).unwrap();
    let noise = |i: u32| (i.wrapping_mul(2_654_435_761) >> 16) as f32 / 65535.0 - 0.5;
    for (w, h) in [(1000, 562), (60, 34), (16, 16)] {
        let picture = |grain: f32| {
            let pixel = |i: u32| {
                let (x, y) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
                let l = 0.1 + 0.6 * x + noise(i) * grain;
                [l, l * (0.6 + 0.4 * y), l * 0.7, 1.0].map(|v| (v * 65535.0) as u16)
            };
            let px: Vec<[u16; 4]> = (0..w * h).map(pixel).collect();
            gpu.upload(w, h, Pixels::U16(&px)).unwrap()
        };
        let encode = |s: &_| gpu.encode_prores(s, &f, [1, 1, 1]).unwrap().unwrap();
        let (clean, grainy) = (picture(0.0), picture(0.3));
        let first = [encode(&clean), encode(&grainy)];
        // The step size that is tried first does not change the result.
        assert!(first == [encode(&clean), encode(&grainy)], "{w}x{h}");
        for (source, code, apart) in [(&clean, &first[0], 0.8), (&grainy, &first[1], 25.0)] {
            assert_eq!(code[..4], (code.len() as u32).to_be_bytes());
            let most = crispen_core::prores::budget([w, h].map(|v| v.div_ceil(16)), false);
            assert!(
                code.len() <= most as usize,
                "{w}x{h}: {} of {most}",
                code.len()
            );
            let back = gpu.upload_prores(code, &f).unwrap().unwrap();
            let planes = |s: &_| gpu.read_yuv(s, &f).unwrap().unwrap();
            let (want, got) = (planes(source), planes(&back));
            let value = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]) as f32;
            let luma = (w * h * 2) as usize;
            let pairs = want[..luma].chunks(2).zip(got[..luma].chunks(2));
            let sum: f32 = pairs.map(|(a, b)| (value(a) - value(b)).powi(2)).sum();
            let error = (sum / (w * h) as f32).sqrt();
            assert!(error < apart, "{w}x{h}: {error}");
        }
        // Damage may spoil the picture, but nothing else.
        let mut damaged = first[1].clone();
        for i in (200..damaged.len()).step_by(7) {
            damaged[i] ^= noise(i as u32).to_bits() as u8;
        }
        let _ = gpu.upload_prores(&damaged, &f).unwrap();
        let _ = gpu
            .upload_prores(&first[1][..first[1].len() / 2], &f)
            .unwrap();
        assert!(gpu.upload_prores(&first[1], &f).unwrap().is_some());
    }
}

#[test]
fn transparent_prores_frames_keep_alpha_exactly() {
    use crispen_core::yuv::YuvFormat;
    let Some(mut gpu) = renderer() else { return };
    let f = YuvFormat::parse("yuv444p10le", "tv", "left", [0.2126, 0.0722]).unwrap();
    let noise = |i: u32| (i.wrapping_mul(2_654_435_761) >> 16) as u16;
    for (w, h) in [(1000, 562), (62, 34), (16, 16)] {
        // Opaque, clear, a shape with a soft edge, small steps, and noise, which takes
        // the most space.
        for kind in 0..5 {
            let alpha = |i: u32| match kind {
                0 => u16::MAX,
                1 => 0,
                2 => {
                    let (x, y) = ((i % w) as f32 - w as f32 / 2.0, (i / w) as f32);
                    (((x.hypot(y) - 20.0) / 9.0).clamp(0.0, 1.0) * 65535.0) as u16
                }
                3 => (i / 3 * 31) as u16,
                _ => noise(i),
            };
            let pixel = |i: u32| {
                let (x, y) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
                let [r, g, b] = [0.1 + 0.6 * x, 0.7 * y, 0.5 - 0.3 * x * y];
                let [r, g, b] = [r, g, b].map(|v| (v * 65535.0) as u16);
                [r, g, b, alpha(i)]
            };
            let px: Vec<[u16; 4]> = (0..w * h).map(pixel).collect();
            let source = gpu.upload(w, h, Pixels::U16(&px)).unwrap();
            let code = gpu.encode_prores(&source, &f, [1, 1, 1]).unwrap().unwrap();
            assert_eq!(code[..4], (code.len() as u32).to_be_bytes());
            let back = gpu.upload_prores(&code, &f).unwrap().unwrap();
            let frame = gpu.render(&plan_of_nothing(w, h), &back).unwrap();
            let got = gpu.read_rgba16(&frame).unwrap();
            for (i, (got, want)) in got.as_chunks::<4>().0.iter().zip(&px).enumerate() {
                assert_eq!(got[3], want[3], "{w}x{h}, alpha {kind}, pixel {i}");
                let off = (0..3).map(|c| got[c].abs_diff(want[c])).max().unwrap();
                assert!(
                    off < 700,
                    "{w}x{h}, alpha {kind}, pixel {i}: {got:?} {want:?}"
                );
            }
            // Damage may spoil the picture, but nothing else.
            let mut damaged = code.clone();
            for i in (200..damaged.len()).step_by(7) {
                damaged[i] ^= noise(i as u32) as u8;
            }
            let _ = gpu.upload_prores(&damaged, &f).unwrap();
        }
    }
}

/// Shows a picture as it is.
fn plan_of_nothing(w: u32, h: u32) -> crispen_core::engine::plan::Plan {
    let size = [w, h];
    plan(&RenderRequest {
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
    })
    .unwrap()
}

/// A frame of a noisy pattern that moves, with a speck on one frame.
fn moving(f: u32) -> Image {
    Image::from_fn(200, 120, |x, y| {
        let u = x as f32 + 2.7 * f as f32;
        let v = y as f32;
        let c = 0.45 + 0.12 * (u * 0.31).sin() + 0.1 * (v * 0.23 + u * 0.11).cos();
        let n = ((x * 73 + y * 151 + f * 41) % 17) as f32 / 17.0 - 0.5;
        if f == 4 && x.abs_diff(60) < 3 && y.abs_diff(50) < 4 {
            return [0.95, 0.95, 0.9, 1.0];
        }
        [c + n * 0.03, c * 0.8 - n * 0.02, c * 0.6 + n * 0.02, 1.0]
    })
}

/// How many of 24000 pixels of frame 4 differ between the GPU and the CPU.
fn differing_pixels(
    r: &mut Renderer,
    g: &NodeGraph,
    reach: &[crispen_core::engine::plan::EffectReach],
    effects: &mut impl crispen_gpu::GpuEffects,
) -> usize {
    let rq = RenderRequest {
        reach,
        graphs: &[g],
        luts: &LutLibrary::default(),
        source_size: [200, 120],
        output_size: [200, 120],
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
        frame: 4,
        frames: 6,
        view: View::Final,
        keep_timeline: false,
    };
    let p = plan(&rq).unwrap();
    assert!(p.sources.len() <= 6, "frame 6 does not exist");
    let images: Vec<Image> = p.sources.iter().map(|s| moving(s.frame)).collect();
    let want = cpu::render_with(&p, &images.iter().collect::<Vec<_>>(), effects).unwrap();
    let sources: Vec<_> = images
        .iter()
        .map(|i| r.upload(200, 120, Pixels::F32(&i.pixels)).unwrap())
        .collect();
    let frame = r
        .render_with(&p, &sources.iter().collect::<Vec<_>>(), effects)
        .unwrap();
    let got = r.read(&frame).unwrap();
    // Two motions can fit equally well, and rounding then decides.
    let far = |(a, b): (&[f32; 4], &[f32; 4])| {
        (0..4).any(|c| a[c].is_nan() || (a[c] - b[c]).abs() >= 5e-4)
    };
    want.pixels
        .iter()
        .zip(&got.pixels)
        .filter(|p| far(*p))
        .count()
}

#[test]
fn several_frames_and_effects_match_the_cpu() {
    use crispen_core::engine::plan::{
        EffectCall, EffectError, EffectHost, EffectInput, EffectReach,
    };
    use crispen_core::grade::graph::Effect;
    struct Swap;
    impl crispen_gpu::GpuEffects for Swap {}
    impl EffectHost for Swap {
        fn run(&mut self, _: &EffectCall, i: EffectInput) -> Result<Image, EffectError> {
            let EffectInput {
                picture: mut i,
                key,
                others,
            } = i;
            i.pixels.iter_mut().for_each(|p| p.swap(0, 2));
            // What else the node gets shows in the result.
            assert_eq!(others.iter().map(|o| o.0).collect::<Vec<_>>(), [3, 5]);
            let key = key.expect("a key is connected");
            for (n, p) in i.pixels.iter_mut().enumerate() {
                p[1] = (p[1] + others[0].1.pixels[n][1] + others[1].1.pixels[n][0]) / 3.0;
                p[3] = key.pixels[n][3];
            }
            Ok(i)
        }
    }
    let Some(mut r) = renderer() else { return };
    let mut g = NodeGraph::default();
    let nr = &mut g.corrector_mut(1).unwrap().noise_reduction;
    (nr.temporal_frames, nr.luma) = (2, 0.1);
    let repair = &mut g.corrector_mut(1).unwrap().repair;
    (repair.dirt, repair.flicker) = (0.7, 0.8);
    g.corrector_mut(1).unwrap().motion_blur.shutter = 1.0;
    let effect = g.insert_effect(1, Effect::default()).unwrap();
    g.corrector_mut(1).unwrap().qualifier.enabled = true;
    g.corrector_mut(1).unwrap().qualifier.luminance.high = 0.5;
    g.connect_key(Some(1), effect).unwrap();
    g.connect_alpha(Some(effect)).unwrap();
    let reach = [EffectReach {
        effect: Effect::default(),
        frames: vec![3, 5],
    }];
    let differing = differing_pixels(&mut r, &g, &reach, &mut Swap);
    assert!(differing < 240, "{differing} of 24000 pixels differ");
}

#[test]
fn effects_across_time_match_the_cpu() {
    struct None;
    impl crispen_gpu::GpuEffects for None {}
    impl crispen_core::engine::plan::EffectHost for None {
        fn run(
            &mut self,
            _: &crispen_core::engine::plan::EffectCall,
            _: crispen_core::engine::plan::EffectInput,
        ) -> Result<Image, crispen_core::engine::plan::EffectError> {
            unreachable!("there are no effects")
        }
    }
    let Some(mut r) = renderer() else { return };
    let moved = Trails {
        frames: 3,
        pan: 0.05,
        pan_angle: 30.0,
        zoom: 1.1,
        turn: 12.0,
        ..Trails::default()
    };
    for kind in TrailKind::ALL {
        for blend in TrailBlend::ALL {
            for least in [0.0, 0.35] {
                let mut g = NodeGraph::default();
                g.corrector_mut(1).unwrap().trails = Trails {
                    kind,
                    blend,
                    brighter: least,
                    colorful: least,
                    ..moved
                };
                let differing = differing_pixels(&mut r, &g, &[], &mut None);
                assert!(differing < 10, "{kind:?} {blend:?} {least}: {differing}");
            }
        }
    }
}
