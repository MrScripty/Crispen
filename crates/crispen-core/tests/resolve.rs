//! Crispen's controls against what DaVinci Resolve made of the same colors,
//! and its ACES 2.0 rendering against OpenColorIO's.
//!
//! `data/resolve.json` and `data/hdr_wheels.json` hold the colors that went in
//! and came out, and how close each control has to be.

use crispen_core::color::{Aces2Limit, ColorSpace};
use crispen_core::engine::{cpu, plan::plan};
use crispen_core::grade::Corrector;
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

/// The HDR wheels: strong balances, camera color spaces, and what the wheels do
/// together, down to black.
#[derive(Deserialize)]
struct HdrWheels {
    sets: Vec<HdrSet>,
}

#[derive(Deserialize)]
struct HdrSet {
    colors: Vec<[f32; 3]>,
    cases: Vec<HdrCase>,
}

#[derive(Deserialize)]
struct HdrCase {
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
    let mut graph = NodeGraph::default();
    *graph.corrector_mut(1).unwrap() = node;
    let size = [colors.len() as u32, 1];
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
        view: View::Final,
        frames: 1,
        keep_timeline: output.is_none(),
    };
    let source = Image::from_fn(size[0], 1, |x, _| {
        let [r, g, b] = colors[x as usize];
        [r, g, b, 1.0]
    });
    cpu::render(&plan(&rq).unwrap(), &source)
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

#[test]
fn hdr_wheels_match_resolve() {
    let r: HdrWheels = serde_json::from_str(include_str!("data/hdr_wheels.json")).unwrap();
    for set in &r.sets {
        for c in &set.cases {
            check(&c.case, &set.colors, c.space);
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
