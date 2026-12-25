//! Automatic adjustments derived from an image in the timeline's space.

use crate::color::space::ColorSpace;
use crate::color::transfer::decode_rgb;
use crate::color::white;
use crate::engine::cpu;
use crate::engine::plan::plan;
use crate::engine::point::LUMA;
use crate::grade::tools::Primaries;
use crate::image::Image;
use crate::math::dot;
use crate::{Lens, LutLibrary, NoMasks, NodeGraph, OutputTransform, RenderRequest, Sizing, View};

/// Value below which `fraction` of the samples lie.
fn percentile(values: &mut [f32], fraction: f32) -> f32 {
    let i = ((values.len() - 1) as f32 * fraction) as usize;
    *values.select_nth_unstable_by(i, f32::total_cmp).1
}

fn channel(image: &Image, f: impl Fn([f32; 3]) -> f32) -> Vec<f32> {
    image.pixels.iter().map(|p| f([p[0], p[1], p[2]])).collect()
}

/// Per-channel slope and offset as gain and offset wheels, with each channel
/// mapped from `from` to `to` (low, high) pairs.
fn set_levels(p: &mut Primaries, from: [[f32; 2]; 3], to: [f32; 2]) {
    let mut gain = [1.0; 3];
    let mut offset = [0.0; 3];
    for c in 0..3 {
        let [lo, hi] = from[c];
        gain[c] = ((to[1] - to[0]) / (hi - lo).max(0.02)).clamp(0.25, 4.0);
        offset[c] = to[0] - gain[c] * lo;
    }
    let d = Primaries::default();
    (p.lift, p.gamma, p.gain, p.offset) = (d.lift, d.gamma, d.gain, d.offset);
    [p.gain.r, p.gain.g, p.gain.b] = gain;
    [p.offset.r, p.offset.g, p.offset.b] = offset;
    p.lum_mix = 0.0;
}

/// Neutralize the average of the least saturated half of the picture.
pub fn auto_balance(image: &Image, space: ColorSpace, p: &mut Primaries) {
    let tf = space.transfer.params();
    let spread = |c: [f32; 3]| c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]);
    let mut spreads = channel(image, spread);
    let limit = percentile(&mut spreads, 0.5) + 1e-6;
    // Averaged in the log signal so highlights do not dominate.
    let (mut sum, mut n) = ([0.0f64; 3], 0.0f64);
    for px in &image.pixels {
        let c = [px[0], px[1], px[2]];
        if spread(c) <= limit {
            for k in 0..3 {
                sum[k] += c[k] as f64;
            }
            n += 1.0;
        }
    }
    let mean = decode_rgb(&tf, sum.map(|s| (s / n.max(1.0)) as f32));
    if let Some((t, tint)) = white::neutralize(space.gamut, mean.map(f64::from)) {
        p.temperature = t as f32;
        p.tint = tint as f32;
    }
}

/// Make a picked color neutral with temperature and tint.
pub fn balance_from_sample(rgb: [f32; 3], space: ColorSpace, p: &mut Primaries) -> bool {
    let lin = decode_rgb(&space.transfer.params(), rgb);
    let found = white::neutralize(space.gamut, lin.map(f64::from));
    if let Some((t, tint)) = found {
        p.temperature = t as f32;
        p.tint = tint as f32;
    }
    found.is_some()
}

/// Signal of deep black and of diffuse white in a normally exposed scene.
fn ends(space: ColorSpace) -> [f32; 2] {
    [0.004, 0.9].map(|v| space.transfer.encode(v))
}

/// What a node with only these primaries makes of a color.
fn graded(rgb: [f32; 3], space: ColorSpace, p: &Primaries) -> [f32; 3] {
    let mut graph = NodeGraph::default();
    graph
        .corrector_mut(1)
        .expect("a new graph has node 1")
        .primaries = p.clone();
    let rq = RenderRequest {
        graphs: &[&graph],
        luts: &LutLibrary::default(),
        source_size: [1, 1],
        output_size: [1, 1],
        source_space: space,
        timeline: space,
        output: &OutputTransform::default(),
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
        keep_timeline: true,
    };
    let source = Image::from_fn(1, 1, |_, _| [rgb[0], rgb[1], rgb[2], 1.0]);
    let plan = plan(&rq).expect("primaries need no files");
    let [r, g, b, _] = cpu::render(&plan, &source).pixels[0];
    [r, g, b]
}

/// The value between two others at which a rising function reaches a goal.
fn reach([mut low, mut high]: [f32; 2], goal: f32, mut f: impl FnMut(f32) -> f32) -> f32 {
    for _ in 0..24 {
        let middle = (low + high) * 0.5;
        if f(middle) < goal {
            low = middle;
        } else {
            high = middle;
        }
    }
    (low + high) * 0.5
}

/// Turn a picked color into neutral black, or neutral white, with lift and
/// gain. What was white, or black, stays so. `false` when the color is too far
/// away from that.
pub fn level_from_sample(rgb: [f32; 3], space: ColorSpace, white: bool, p: &mut Primaries) -> bool {
    let goals = ends(space);
    let mut next = p.clone();
    next.lum_mix = 0.0;
    // The color that now comes out at the other end.
    let mut held = [goals[!white as usize]; 3];
    // Saturation ties the channels together, so go around until they agree.
    for _ in 0..4 {
        for c in 0..3 {
            held[c] = reach([-0.5, 2.0], goals[!white as usize], |v| {
                let mut at = held;
                at[c] = v;
                graded(at, space, &next)[c]
            });
        }
    }
    let [dark, bright] = if white { [held, rgb] } else { [rgb, held] };
    for _ in 0..10 {
        for c in 0..3 {
            let lift = reach([-1.0, 1.0], goals[0], |v| {
                let l = &mut next.lift;
                *[&mut l.r, &mut l.g, &mut l.b][c] = v;
                graded(dark, space, &next)[c]
            });
            let l = &mut next.lift;
            *[&mut l.r, &mut l.g, &mut l.b][c] = lift;
            let gain = reach([0.1, 8.0], goals[1], |v| {
                let g = &mut next.gain;
                *[&mut g.r, &mut g.g, &mut g.b][c] = v;
                graded(bright, space, &next)[c]
            });
            let g = &mut next.gain;
            *[&mut g.r, &mut g.g, &mut g.b][c] = gain;
        }
    }
    let near = |color, goal: f32| {
        let o = graded(color, space, &next);
        o.iter().all(|v| (v - goal).abs() < 0.01)
    };
    let found = near(dark, goals[0]) && near(bright, goals[1]);
    if found {
        *p = next;
    }
    found
}

/// Remove casts from the shadows and highlights and spread the picture between
/// the levels that a normally exposed scene occupies in the timeline's space.
pub fn auto_color(image: &Image, space: ColorSpace, p: &mut Primaries) {
    let from = std::array::from_fn(|c| {
        let mut v = channel(image, |p| p[c]);
        [percentile(&mut v, 0.005), percentile(&mut v, 0.995)]
    });
    set_levels(p, from, ends(space));
}

/// Match the tonal balance of a reference picture channel by channel.
pub fn match_reference(image: &Image, reference: &Image, p: &mut Primaries) {
    let spread = |i: &Image, c: usize| {
        let mut v = channel(i, |p| p[c]);
        [percentile(&mut v, 0.05), percentile(&mut v, 0.95)]
    };
    let d = Primaries::default();
    (p.lift, p.gamma, p.gain, p.offset) = (d.lift, d.gamma, d.gain, d.offset);
    p.lum_mix = 0.0;
    let mut gain = [1.0; 3];
    let mut offset = [0.0; 3];
    for c in 0..3 {
        let ([a, b], [x, y]) = (spread(image, c), spread(reference, c));
        gain[c] = ((y - x) / (b - a).max(0.02)).clamp(0.25, 4.0);
        offset[c] = x - gain[c] * a;
    }
    [p.gain.r, p.gain.g, p.gain.b] = gain;
    [p.offset.r, p.offset.g, p.offset.b] = offset;
    let chroma = |i: &Image, gain: [f32; 3], offset: [f32; 3]| {
        let mut v = channel(i, |p| {
            let c: [f32; 3] = std::array::from_fn(|k| p[k] * gain[k] + offset[k]);
            let y = dot(LUMA, c);
            (c[0] - y).hypot(c[2] - y)
        });
        percentile(&mut v, 0.8)
    };
    let (have, want) = (
        chroma(image, gain, offset),
        chroma(reference, [1.0; 3], [0.0; 3]),
    );
    p.saturation = if have > 1e-3 {
        (want / have).clamp(0.3, 2.0)
    } else {
        1.0
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picked_levels_become_neutral_black_and_white() {
        let space = ColorSpace::DAVINCI;
        let mut p = Primaries {
            contrast: 1.2,
            saturation: 1.3,
            ..Primaries::default()
        };
        let (dark, bright) = ([0.12, 0.10, 0.15], [0.47, 0.44, 0.40]);
        assert!(level_from_sample(dark, space, false, &mut p));
        assert!(level_from_sample(bright, space, true, &mut p));
        // The first pick is still black after the second one.
        let black = graded(dark, space, &p);
        for v in black {
            assert!((v - space.transfer.encode(0.004)).abs() < 3e-3, "{black:?}");
        }
        let white = graded(bright, space, &p);
        for v in white {
            assert!((v - space.transfer.encode(0.9)).abs() < 1e-3, "{white:?}");
        }
        let before = p.clone();
        assert!(!level_from_sample([0.01; 3], space, true, &mut p));
        assert_eq!(p, before);
    }

    #[test]
    fn matching_an_image_to_itself_changes_nothing() {
        let img = Image::from_fn(64, 64, |x, y| [x as f32 / 90.0, y as f32 / 80.0, 0.4, 1.0]);
        let mut p = Primaries::default();
        match_reference(&img, &img, &mut p);
        assert!((p.gain.r - 1.0).abs() < 1e-3 && p.offset.g.abs() < 1e-3);
        assert!((p.saturation - 1.0).abs() < 1e-3);
    }
}
