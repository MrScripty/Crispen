//! Crispen's controls against what DaVinci Resolve made of the same colors,
//! and its ACES 2.0 rendering against OpenColorIO's.
//!
//! `data/resolve.json` and `data/hdr_wheels.json` hold the colors that went in
//! and came out, and how close each control has to be; `data/matte.json` holds
//! pixels of cleaned mattes, `data/window.json` pixels of windows,
//! `data/order.json` several tools in one node, `data/blend.json` two layers and
//! what every blend mode makes of them, `data/key_joins.json` pixels of keys made of
//! several selections, `data/key_strokes.json` colors and what 3D keys make of them.

use crispen_core::color::{Aces2Limit, ColorSpace};
use crispen_core::engine::{cpu, plan::plan, point};
use crispen_core::grade::{
    BlendMode, Corrector, KeyOutput, MatteFinesse, Primaries, Qualifier, QualifierMode, Window,
};
use crispen_core::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    colors: Vec<[f32; 3]>,
    greys: Vec<[f32; 3]>,
    cases: Vec<Case>,
    grey_cases: Vec<Case>,
    /// For the HDR wheels and soft clip.
    tone_colors: Vec<[f32; 3]>,
    tone_cases: Vec<Case>,
    /// For curves, qualifier and color slice, in Rec.709.
    tool_colors: Vec<[f32; 3]>,
    tool_cases: Vec<Case>,
    /// Around a sampled green, for the 3D qualifier.
    key_colors: Vec<[f32; 3]>,
    key_cases: Vec<Case>,
    /// For the finesse of a matte that rises with the grey.
    matte_greys: Vec<[f32; 3]>,
    matte_cases: Vec<Case>,
    codes: Vec<[f32; 3]>,
    spaces: Vec<Space>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    node: Corrector,
    out: Vec<[f32; 3]>,
    within: f32,
}

#[derive(Deserialize)]
struct Sets {
    sets: Vec<Set>,
}

#[derive(Deserialize)]
struct Set {
    colors: Vec<[f32; 3]>,
    cases: Vec<SpaceCase>,
}

#[derive(Deserialize)]
struct SpaceCase {
    space: ColorSpace,
    #[serde(flatten)]
    case: Case,
}

#[derive(Deserialize)]
struct Space {
    space: ColorSpace,
    out: Vec<[f32; 3]>,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("data/resolve.json")).unwrap()
}

/// `output`: what to render for; the timeline's own colors without.
fn render(
    node: Corrector,
    colors: &[[f32; 3]],
    from: ColorSpace,
    to: ColorSpace,
    output: Option<&OutputTransform>,
) -> Image {
    let source = Image::from_fn(colors.len() as u32, 1, |x, _| {
        let [r, g, b] = colors[x as usize];
        [r, g, b, 1.0]
    });
    render_view(node, &source, from, to, output, View::Final)
}

fn render_view(
    node: Corrector,
    source: &Image,
    from: ColorSpace,
    to: ColorSpace,
    output: Option<&OutputTransform>,
    view: View,
) -> Image {
    let mut graph = NodeGraph::default();
    *graph.corrector_mut(1).unwrap() = node;
    render_graph(&graph, source, from, to, output, view)
}

fn render_graph(
    graph: &NodeGraph,
    source: &Image,
    from: ColorSpace,
    to: ColorSpace,
    output: Option<&OutputTransform>,
    view: View,
) -> Image {
    let size = [source.width, source.height];
    let unused = OutputTransform::default();
    let rq = RenderRequest {
        reach: &[],
        graphs: &[graph],
        luts: &LutLibrary::default(),
        source_size: size,
        output_size: size,
        source_space: from,
        timeline: to,
        output: output.unwrap_or(&unused),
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
        keep_timeline: output.is_none(),
    };
    cpu::render(&plan(&rq).unwrap(), source)
}

#[test]
fn controls_match_resolve() {
    let r = reference();
    let wide = ColorSpace::DAVINCI;
    let video = "rec709".parse().unwrap();
    let sets = [
        (wide, &r.colors, &r.cases),
        (wide, &r.greys, &r.grey_cases),
        (wide, &r.tone_colors, &r.tone_cases),
        (video, &r.tool_colors, &r.tool_cases),
        (video, &r.key_colors, &r.key_cases),
        (video, &r.matte_greys, &r.matte_cases),
    ];
    for (space, colors, cases) in sets {
        for case in cases {
            check(case, colors, space);
        }
    }
}

fn check(case: &Case, colors: &[[f32; 3]], space: ColorSpace) {
    // The colors lie side by side, but were areas of their own in Resolve.
    let mut node = case.node.clone();
    node.primaries.tone_reach = 0.0;
    let out = render(node, colors, space, space, None);
    assert_eq!(case.out.len(), colors.len());
    for (a, b) in out.pixels.iter().zip(&case.out) {
        let off = (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);
        assert!(off <= case.within, "{}: {a:?}, Resolve {b:?}", case.name);
    }
}

fn check_sets(json: &str) {
    let r: Sets = serde_json::from_str(json).unwrap();
    for set in &r.sets {
        for c in &set.cases {
            check(&c.case, &set.colors, c.space);
        }
    }
}

/// Strong balances, camera color spaces, and what the wheels do together, down
/// to black.
#[test]
fn hdr_wheels_match_resolve() {
    check_sets(include_str!("data/hdr_wheels.json"));
}

/// Up to nine tools in one node, and signals from -0.5 to 2.
#[test]
fn order_and_range_match_resolve() {
    check_sets(include_str!("data/order.json"));
}

#[test]
fn keys_match_resolve() {
    #[derive(Deserialize)]
    struct Keys {
        colors: Vec<[f32; 3]>,
        cases: Vec<Key>,
    }
    #[derive(Deserialize)]
    struct Key {
        name: String,
        qualifier: Qualifier,
        out: Vec<f32>,
    }
    let r: Keys = serde_json::from_str(include_str!("data/key.json")).unwrap();
    let chart = Image::from_fn(r.colors.len() as u32, 1, |x, _| {
        let [r, g, b] = r.colors[x as usize];
        [r, g, b, 1.0]
    });
    for case in r.cases {
        let mut node = Corrector {
            qualifier: case.qualifier,
            ..Default::default()
        };
        node.qualifier.enabled = true;
        let view = View::Matte { graph: 0, node: 1 };
        let out = render_view(
            node,
            &chart,
            ColorSpace::DAVINCI,
            ColorSpace::DAVINCI,
            None,
            view,
        );
        for (x, k) in case.out.iter().enumerate() {
            let a = out.at(x as u32, 0)[0];
            assert!((a - k).abs() < 0.0003, "{} at {x}: {a} {k}", case.name);
        }
    }
}

#[derive(Deserialize)]
struct Layers {
    base: Vec<[f32; 3]>,
    top: Vec<[f32; 3]>,
    modes: Vec<(BlendMode, Vec<[f32; 3]>)>,
    /// Two grades of `base` side by side, and with another after the second.
    parallel: Vec<[f32; 3]>,
    parallel_in_a_row: Vec<[f32; 3]>,
}

fn layers() -> Layers {
    serde_json::from_str(include_str!("data/blend.json")).unwrap()
}

#[test]
fn blend_modes_match_resolve() {
    let r = layers();
    assert_eq!(r.modes.len(), BlendMode::ALL.len());
    for (mode, out) in &r.modes {
        for ((&base, &top), want) in r.base.iter().zip(&r.top).zip(out) {
            let got = point::blend(mode.index(), base, top);
            for c in 0..3 {
                let off = (got[c] - want[c]).abs() / want[c].abs().max(1.0);
                assert!(off < 3e-5, "{mode:?} {base:?} {top:?}: {got:?} {want:?}");
            }
        }
    }
}

#[test]
fn parallel_nodes_match_resolve() {
    let r = layers();
    let cdl = |g: &mut NodeGraph, n, slope: [f32; 3], offset, power: [f32; 3], saturation| {
        let p = &mut g.corrector_mut(n).unwrap().primaries;
        ([p.gain.r, p.gain.g, p.gain.b], p.lum_mix) = (slope, 0.0);
        [p.offset.r, p.offset.g, p.offset.b] = offset;
        [p.gamma.r, p.gamma.g, p.gamma.b] =
            power.map(|v: f32| if v > 1.0 { 2.0 - v } else { 1.0 / v });
        p.saturation = saturation;
    };
    let mut g = NodeGraph::default();
    cdl(
        &mut g,
        1,
        [1.2, 0.8, 0.7],
        [0.0, 0.05, 0.1],
        [0.9, 1.3, 1.0],
        1.3,
    );
    let other = g.add_parallel(1).unwrap();
    cdl(
        &mut g,
        other,
        [0.7, 1.1, 0.9],
        [0.1, 0.0, 0.05],
        [1.0; 3],
        1.0,
    );
    let source = Image::from_fn(r.base.len() as u32, 1, |x, _| {
        let [r, g, b] = r.base[x as usize];
        [r, g, b, 1.0]
    });
    let check = |g: &NodeGraph, want: &[[f32; 3]]| {
        let space = ColorSpace::DAVINCI;
        let out = render_graph(g, &source, space, space, None, View::Final);
        for (x, want) in want.iter().enumerate() {
            let got = out.at(x as u32, 0);
            for c in 0..3 {
                assert!((got[c] - want[c]).abs() < 1e-4, "{x}: {got:?} {want:?}");
            }
        }
    };
    check(&g, &r.parallel);
    let last = g.insert_after(other, Corrector::default()).unwrap();
    g.corrector_mut(last).unwrap().primaries.saturation = 0.4;
    check(&g, &r.parallel_in_a_row);
}

#[test]
fn windows_match_resolve() {
    #[derive(Deserialize)]
    struct Windows {
        name: String,
        windows: Vec<Window>,
        /// Column, row and matte.
        out: Vec<(u32, u32, f32)>,
    }
    let cases: Vec<Windows> = serde_json::from_str(include_str!("data/window.json")).unwrap();
    let grey = Image::from_fn(960, 540, |_, _| [0.3, 0.3, 0.3, 1.0]);
    for case in cases {
        let node = Corrector {
            windows: case.windows,
            ..Default::default()
        };
        let out = render_view(
            node,
            &grey,
            ColorSpace::DAVINCI,
            ColorSpace::DAVINCI,
            None,
            View::Matte { graph: 0, node: 1 },
        );
        for (x, y, k) in case.out {
            let a = out.at(x, y)[0];
            assert!((a - k).abs() < 0.0003, "{} at {x} {y}: {a} {k}", case.name);
        }
    }
}

#[test]
fn joined_keys_match_resolve() {
    #[derive(Deserialize)]
    struct Joins {
        circle: Window,
        polygon: Window,
        cases: Vec<Join>,
    }
    #[derive(Deserialize)]
    struct Join {
        name: String,
        /// Mode of the qualifier, whose matte rises with the grey.
        qualifier: Option<String>,
        windows: Vec<Window>,
        /// 1: the key of a node with a circle is connected; 2: with that of one with
        /// a polygon.
        connected: u32,
        key: KeyOutput,
        /// Column, row, grey and key.
        out: Vec<(u32, u32, f32, f32)>,
    }
    let r: Joins = serde_json::from_str(include_str!("data/key_joins.json")).unwrap();
    for case in r.cases {
        let mut picture = Image::from_fn(960, 540, |_, _| [0.3, 0.3, 0.3, 1.0]);
        for &(x, y, v, _) in &case.out {
            picture.pixels[(y * 960 + x) as usize] = [v, v, v, 1.0];
        }
        let mut graph = NodeGraph::empty();
        let window = |w: &Window| Corrector {
            windows: vec![w.clone()],
            ..Default::default()
        };
        let sources: Vec<_> = [&r.circle, &r.polygon][..case.connected as usize]
            .iter()
            .map(|w| graph.append(window(w)))
            .collect();
        let mut node = Corrector {
            windows: case.windows,
            key: case.key,
            ..Default::default()
        };
        if let Some(mode) = case.qualifier {
            let q = &mut node.qualifier;
            q.enabled = true;
            q.invert = mode.ends_with("-inverted");
            if mode.starts_with("luma") {
                q.mode = QualifierMode::Luma;
                (q.luminance.low, q.luminance.low_soft) = (0.5, 1.0);
            } else {
                q.mode = QualifierMode::Rgb;
                (q.red.low, q.red.low_soft) = (0.5, 1.0);
            }
        }
        let node = graph.append(node);
        for from in sources {
            graph.add_key(from, node).unwrap();
        }
        let space = ColorSpace::DAVINCI;
        let view = View::Matte { graph: 0, node };
        let out = render_graph(&graph, &picture, space, space, None, view);
        for (x, y, _, k) in case.out {
            let a = out.at(x, y)[0];
            assert!((a - k).abs() < 0.0001, "{} at {x} {y}: {a} {k}", case.name);
        }
    }
}

/// Strokes of a 3D key, whose outlines are those that Resolve made of them.
#[test]
fn key_strokes_match_resolve() {
    #[derive(Deserialize)]
    struct Case {
        name: String,
        qualifier: Qualifier,
        /// Luminance, blue and red difference, and matte.
        out: Vec<[f32; 4]>,
    }
    let cases: Vec<Case> = serde_json::from_str(include_str!("data/key_strokes.json")).unwrap();
    for case in cases {
        let color = |[y, b, r, _]: &[f32; 4]| {
            let (r, b) = (y + 0.701 * r, y + 0.886 * b);
            [r, (y - 0.299 * r - 0.114 * b) / 0.587, b, 1.0]
        };
        let colors: Vec<_> = case.out.iter().map(color).collect();
        let picture = Image::from_fn(colors.len() as u32, 1, |x, _| colors[x as usize]);
        let mut graph = NodeGraph::default();
        graph.corrector_mut(1).unwrap().qualifier = case.qualifier;
        let space = ColorSpace::DAVINCI;
        let view = View::Matte { graph: 0, node: 1 };
        let out = render_graph(&graph, &picture, space, space, None, view);
        for (x, [.., k]) in case.out.iter().enumerate() {
            let a = out.at(x as u32, 0)[0];
            // Tight fades over a single step, where rounding the picture counts. The
            // outlines lie across the steps instead of around them.
            let limit = match &*case.name {
                "tight" => 0.04,
                "a wide outline" | "a triangle" => 0.025,
                _ => 0.007,
            };
            assert!((a - k).abs() < limit, "{} {x}: {a} {k}", case.name);
        }
    }
}

#[test]
fn matte_finesse_matches_resolve() {
    #[derive(Deserialize)]
    struct Mattes {
        at: Vec<[u32; 2]>,
        cases: Vec<Matte>,
    }
    #[derive(Deserialize)]
    struct Matte {
        name: String,
        finesse: MatteFinesse,
        out: Vec<f32>,
        within: f32,
    }
    let r: Mattes = serde_json::from_str(include_str!("data/matte.json")).unwrap();
    // Even areas and noise of two strengths, with a dot every 40 by 30 pixels.
    let chart = Image::from_fn(960, 540, |x, y| {
        let level = ((x / 120 * 3 + y / 90 * 5) % 8) as f32 / 7.0;
        let noise = ((x * 7919 + y * 104_729) % 97) as f32 / 96.0 - 0.5;
        let v = if x % 40 == 20 && y % 30 == 15 {
            1.0 - level
        } else {
            (level + [0.0, 0.1, 0.3][(y / 90 % 3) as usize] * noise).clamp(0.0, 1.0)
        };
        [v, v, v, 1.0]
    });
    for case in &r.cases {
        let mut node = Corrector::default();
        node.qualifier.enabled = true;
        node.qualifier.mode = QualifierMode::Rgb;
        (node.qualifier.red.low, node.qualifier.red.low_soft) = (0.5, 1.0);
        node.qualifier.finesse = case.finesse.clone();
        let view = View::Matte { graph: 0, node: 1 };
        let out = render_view(
            node,
            &chart,
            ColorSpace::DAVINCI,
            ColorSpace::DAVINCI,
            None,
            view,
        );
        for (&[x, y], b) in r.at.iter().zip(&case.out) {
            let a = out.at(x, y)[0];
            assert!(
                (a - b).abs() < case.within,
                "{} at {x}, {y}: {a} {b}",
                case.name
            );
        }
    }
}

/// Even areas with strong edges, and noise.
fn noisy_areas(w: u32, h: u32) -> Image {
    Image::from_fn(w, h, |x, y| {
        let (a, b) = (x * 8 / w, y * 6 / h);
        let noise = ((x * 7919 + y * 104_729) % 97) as f32 / 96.0 - 0.5;
        let tint = ((x * 31 + y * 17) % 89) as f32 / 88.0 - 0.5;
        let v = |i, k, d| 0.1 + 0.7 * ((a * i + b * k) % d) as f32 / (d - 1) as f32;
        let [r, g, b] = [
            v(3, 5, 8),
            v(1, 2, 5) + 0.03 * tint,
            v(2, 1, 6) - 0.03 * tint,
        ];
        [r + 0.1 * noise, g + 0.1 * noise, b + 0.1 * noise, 1.0]
    })
}

/// The pre- and post-filter of a matte, also with the other tools for it.
#[test]
fn key_filters_match_resolve() {
    #[derive(Deserialize)]
    struct Filters {
        at: Vec<[u32; 2]>,
        cases: Vec<Filter>,
    }
    #[derive(Deserialize)]
    struct Filter {
        name: String,
        finesse: MatteFinesse,
        out: Vec<f32>,
    }
    let r: Filters = serde_json::from_str(include_str!("data/key_filters.json")).unwrap();
    let chart = noisy_areas(960, 540);
    for case in &r.cases {
        let mut node = Corrector::default();
        node.qualifier.enabled = true;
        node.qualifier.mode = QualifierMode::Rgb;
        (node.qualifier.red.low, node.qualifier.red.low_soft) = (0.5, 1.0);
        node.qualifier.finesse = case.finesse.clone();
        let space = ColorSpace::DAVINCI;
        let view = View::Matte { graph: 0, node: 1 };
        let out = render_view(node, &chart, space, space, None, view);
        let off = r.at.iter().zip(&case.out);
        let off = off.map(|(&[x, y], b)| (out.at(x, y)[0].min(1.0) - b.clamp(0.0, 1.0)).abs());
        let worst = off.fold(0.0, f32::max);
        // Clipping makes the small difference of a blur larger.
        let within = if case.finesse.blur > 0.0 {
            0.0035
        } else {
            0.0003
        };
        assert!(worst < within, "{}: {worst}", case.name);
    }
}

/// Shadows, highlights and midtone detail, which go by the area around a pixel.
#[test]
fn areas_match_resolve() {
    #[derive(Deserialize)]
    struct Areas {
        cases: Vec<Area>,
    }
    #[derive(Deserialize)]
    struct Area {
        size: [u32; 2],
        primaries: Primaries,
        at: Vec<[u32; 2]>,
        out: Vec<[f32; 3]>,
    }
    let r: Areas = serde_json::from_str(include_str!("data/areas.json")).unwrap();
    for case in r.cases {
        let [w, h] = case.size;
        let chart = noisy_areas(w, h);
        let node = Corrector {
            primaries: case.primaries,
            ..Corrector::default()
        };
        let space = ColorSpace::DAVINCI;
        let out = render_view(node.clone(), &chart, space, space, None, View::Final);
        let off: Vec<f32> = case
            .at
            .iter()
            .zip(&case.out)
            .flat_map(|(&[x, y], b)| {
                let a = out.at(x, y);
                (0..3).map(move |c| (a[c] - b[c]).abs())
            })
            .collect();
        let worst = off.iter().copied().fold(0.0, f32::max);
        let mean = off.iter().sum::<f32>() / off.len() as f32;
        // Resolve reads the curves from a table, up to 0.001 off in dark areas. The
        // steep part of shadows and contrast add to that.
        let p = &node.primaries;
        let case = format!(
            "{w}x{h}, {} {} {} {}: {worst}, on average {mean}",
            p.midtone_detail, p.shadows, p.highlights, p.contrast
        );
        assert!(worst < 0.005 && mean < 0.0015, "{case}");
    }
}

#[test]
fn color_spaces_match_resolve() {
    let r = reference();
    let to: ColorSpace = "davinci-wg/linear".parse().unwrap();
    for s in &r.spaces {
        let out = render(Corrector::default(), &r.codes, s.space, to, None);
        for (a, b) in out.pixels.iter().zip(&s.out) {
            for c in 0..3 {
                let within = 2e-5 + 1e-4 * b[c].abs();
                assert!((a[c] - b[c]).abs() < within, "{}: {a:?} {b:?}", s.space);
            }
        }
    }
}

#[test]
fn aces2_matches_opencolorio() {
    #[derive(Deserialize)]
    struct Aces2 {
        colors: Vec<[f32; 3]>,
        cases: Vec<Display>,
    }
    #[derive(Deserialize)]
    struct Display {
        output: ColorSpace,
        peak: f32,
        out: Vec<[f32; 3]>,
    }
    let r: Aces2 = serde_json::from_str(include_str!("data/aces2.json")).unwrap();
    let cct = "acescct".parse().unwrap();
    for d in &r.cases {
        let output = OutputTransform {
            space: d.output,
            tone_map: ToneMap::Aces2 {
                limit: Aces2Limit::Output,
            },
            peak_nits: d.peak,
            ..Default::default()
        };
        let out = render(Corrector::default(), &r.colors, cct, cct, Some(&output));
        for (a, b) in out.pixels.iter().zip(&d.out) {
            let off = (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);
            assert!(off < 2e-4, "{} {}: {a:?} {b:?}", d.output, d.peak);
        }
    }
}

/// Contrast pop of a ramp with stripes: the whole range, a part of it, and its upper half.
#[test]
fn contrast_pop_matches_resolve() {
    const AT: [u32; 9] = [100, 160, 220, 300, 480, 660, 740, 800, 860];
    // Below and above the ramp, in rows 270 and 272.
    #[rustfmt::skip]
    let cases = [
        ([0.0, 1.0], [
            [0.0619, 0.1308, 0.1996, 0.2914, 0.4978, 0.7043, 0.7960, 0.8649, 0.9337],
            [0.0674, 0.1363, 0.2051, 0.2968, 0.5033, 0.7098, 0.8015, 0.8703, 0.9392],
        ]),
        ([0.3, 0.7], [
            [0.0447, 0.1135, 0.1915, 0.2912, 0.4978, 0.7043, 0.7911, 0.8476, 0.9164],
            [0.0847, 0.1535, 0.2100, 0.2968, 0.5033, 0.7100, 0.8097, 0.8876, 0.9564],
        ]),
        ([0.5, 1.0], [
            [0.0447, 0.1135, 0.1823, 0.2792, 0.4978, 0.7043, 0.7960, 0.8649, 0.9337],
            [0.0847, 0.1535, 0.2223, 0.3063, 0.5033, 0.7098, 0.8015, 0.8703, 0.9392],
        ]),
    ];
    let chart = Image::from_fn(960, 540, |x, y| {
        let stripe = if y / 2 % 2 == 0 { 0.02 } else { -0.02 };
        let v = x as f32 / 959.0 * 1.1 - 0.05 + stripe;
        [v, v, v, 1.0]
    });
    for ([low, high], rows) in cases {
        let mut node = Corrector::default();
        let p = &mut node.contrast_pop;
        (p.amount, p.low, p.high) = (-1.0, low, high);
        let space = ColorSpace::DAVINCI;
        let out = render_view(node, &chart, space, space, None, View::Final);
        for (y, row) in [270, 272].into_iter().zip(rows) {
            for (x, expected) in AT.into_iter().zip(row) {
                let v = out.at(x, y)[1];
                let case = format!("{low} to {high} at {x}, {y}: {v} {expected}");
                assert!((v - expected).abs() < 2e-4, "{case}");
            }
        }
    }
}
