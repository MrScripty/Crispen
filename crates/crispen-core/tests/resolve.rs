//! Crispen's controls against what DaVinci Resolve made of the same colors,
//! and its ACES 2.0 rendering against OpenColorIO's.
//!
//! `data/resolve.json` and `data/hdr_wheels.json` hold the colors that went in
//! and came out, and how close each control has to be; `data/matte.json` holds
//! pixels of cleaned mattes, `data/window.json` pixels of windows,
//! `data/order.json` several tools in one node.

use crispen_core::color::{Aces2Limit, ColorSpace};
use crispen_core::engine::{cpu, plan::plan};
use crispen_core::grade::{Corrector, MatteFinesse, Qualifier, QualifierMode, Window};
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
    let size = [source.width, source.height];
    let unused = OutputTransform::default();
    let rq = RenderRequest {
        graphs: &[&graph],
        luts: &LutLibrary::default(),
        source_size: size,
        output_size: size,
        source_space: from,
        timeline: to,
        output: output.unwrap_or(&unused),
        output_lut: None,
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
    let out = render(case.node.clone(), colors, space, space, None);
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
