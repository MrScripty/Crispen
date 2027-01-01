//! Automatic adjustments derived from an image in the timeline's space.

use rayon::prelude::*;

use crate::color::space::ColorSpace;
use crate::color::transfer::decode_rgb;
use crate::color::white;
use crate::engine::cpu;
use crate::engine::plan::plan;
use crate::engine::point::LUMA;
use crate::grade::tools::Primaries;
use crate::image::Image;
use crate::matching::{USUAL_VARIETY, meaning_of};
use crate::math::dot;
use crate::{Lens, LutLibrary, NoMasks, NodeGraph, OutputTransform, RenderRequest, Sizing, View};

/// Value below which `fraction` of the samples lie.
pub(crate) fn percentile(values: &mut [f32], fraction: f32) -> f32 {
    let i = ((values.len() - 1) as f32 * fraction) as usize;
    *values.select_nth_unstable_by(i, f32::total_cmp).1
}

pub(crate) fn channel(image: &Image, f: impl Fn([f32; 3]) -> f32) -> Vec<f32> {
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

/// Neutralize the average of the least saturated half of the picture. Where colors vary
/// much from place to place, as under stage lights, that says less of the camera, and
/// less is changed.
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
    let (y, part) = (
        dot(LUMA, mean).max(1e-6),
        meaning_of(image, space, USUAL_VARIETY),
    );
    let mean = mean.map(|v| y * (v.max(1e-6) / y).powf(part));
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
        reach: &[],
        graphs: &[&graph],
        luts: &LutLibrary::default(),
        source_size: [1, 1],
        output_size: [1, 1],
        source_space: space,
        timeline: space,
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

/// Remove casts from the shadows and highlights, and bring levels toward those of a well
/// exposed picture. Many levels are right, as in fog or at night, so what is plausible
/// stays, and the rest goes part of the way. Where colors vary much from place to place,
/// less of them is changed, as in [`auto_balance`].
pub fn auto_color(image: &Image, space: ColorSpace, p: &mut Primaries) {
    // In linear light, and how far to go. Measured on shots of seven shoots whose exposure,
    // contrast and balance had been changed.
    const SCENE: [[f32; 2]; 2] = [[0.004, 0.03], [0.9, 6.0]];
    const DISPLAY: [[f32; 2]; 2] = [[0.0005, 0.015], [0.5, 6.0]];
    const PART: f32 = 0.6;
    const VARIETY: f32 = 0.04;
    let ends = |f: &dyn Fn([f32; 3]) -> f32| {
        let mut v = channel(image, f);
        [0.005, 0.995].map(|at| percentile(&mut v, at))
    };
    let all = ends(&|c| dot(LUMA, c));
    let part = meaning_of(image, space, VARIETY);
    let from = std::array::from_fn(|c| {
        let one = ends(&|p| p[c]);
        [0, 1].map(|i| all[i] + part * (one[i] - all[i]))
    });
    let goal = |v: f32, range: [f32; 2]| {
        let [low, high] = range.map(|v| space.transfer.encode(v));
        v + PART * (v.clamp(low, high) - v)
    };
    let [black, white] = match space.transfer.is_scene_referred() {
        true => SCENE,
        false => DISPLAY,
    };
    set_levels(p, from, [goal(all[0], black), goal(all[1], white)]);
}

/// How strong the neural noise reduction should be to remove the noise of a picture, from 0
/// to 1. `others` are the frames next to it: what changes from one to the next where
/// nothing moves is noise. Without any, the calmest places tell, which fine texture
/// everywhere deceives. `over_time` is for the network that sees other frames. `None` if
/// there is no noise, as in drawn pictures.
pub fn noise_strength(image: &Image, others: &[&Image], over_time: bool) -> Option<f32> {
    /// Blocks where things move differ more, so the calmest tell.
    const CALMEST: f32 = 0.1;
    const CALMEST_ALONE: f32 = 0.02;
    /// From the noise of those to the strength that came closest to the clean picture, for
    /// five shots with fine, coarse and compressed noise, each weak and strong.
    const OVER_TIME: f32 = 18.1;
    const ONE_FRAME: f32 = 23.2;
    const ONE_FRAME_ALONE: f32 = 40.9;
    /// Bars around a picture, and what compression left as it was.
    const NOTHING: f32 = 2e-5;
    let light = |i: &Image, n: usize| {
        let [r, g, b, _] = i.pixels[n];
        dot(LUMA, [r, g, b])
    };
    let alike = |o: &&&Image| (o.width, o.height) == (image.width, image.height);
    let others: Vec<&Image> = others.iter().filter(alike).copied().collect();
    let block = if others.is_empty() { 8 } else { 16 };
    let (columns, rows) = (image.width as usize / block, image.height as usize / block);
    let spread = |i: usize| {
        let corner = (i / columns * image.width as usize + i % columns) * block;
        let at = |x: usize, y: usize| corner + y * image.width as usize + x;
        if others.is_empty() {
            return rough(block, |x, y| light(image, at(x, y)));
        }
        let change = |o: &&Image| {
            let [mut sum, mut squares] = [0.0; 2];
            for (y, x) in (0..block).flat_map(|y| (0..block).map(move |x| (y, x))) {
                let d = light(image, at(x, y)) - light(o, at(x, y));
                sum += d;
                squares += d * d;
            }
            let n = (block * block) as f32;
            // Both frames have noise.
            ((squares / n - (sum / n).powi(2)).max(0.0) / 2.0).sqrt()
        };
        others.iter().map(change).fold(f32::INFINITY, f32::min)
    };
    let spreads = (0..columns * rows).into_par_iter().map(spread);
    let mut spreads: Vec<f32> = spreads.filter(|v| *v > NOTHING).collect();
    if spreads.len() * 20 < columns * rows || spreads.is_empty() {
        return None;
    }
    let (calmest, factor) = match (others.is_empty(), over_time) {
        (true, _) => (CALMEST_ALONE, ONE_FRAME_ALONE),
        (false, false) => (CALMEST, ONE_FRAME),
        (false, true) => (CALMEST, OVER_TIME),
    };
    Some((percentile(&mut spreads, calmest) * factor).min(1.0))
}

/// How much a square block differs from an even slope.
fn rough(block: usize, value: impl Fn(usize, usize) -> f32) -> f32 {
    let n = (block * block) as f32;
    let middle = (block as f32 - 1.0) / 2.0;
    let [mut sum, mut squares, mut across, mut down] = [0.0; 4];
    // Small differences of large numbers would be lost.
    let base = value(0, 0);
    for (y, x) in (0..block).flat_map(|y| (0..block).map(move |x| (y, x))) {
        let v = value(x, y) - base;
        sum += v;
        squares += v * v;
        across += v * (x as f32 - middle);
        down += v * (y as f32 - middle);
    }
    let slopes = n * (n - 1.0) / 12.0;
    let left = squares - sum * sum / n - (across * across + down * down) / slopes;
    (left.max(0.0) / (n - 3.0)).sqrt()
}

/// Where to take a patch from for what a key selects, as the way there in parts of the
/// picture's size: a place that looks the same around its edge, has as much texture and
/// nothing standing out inside. `key` has one value for each pixel. `None` if there is no such place, or
/// nothing to cover. Meant for small pictures, about [`PATCH_SEARCH`] wide.
pub fn patch_source(image: &Image, key: &[f32]) -> Option<[f32; 2]> {
    const AROUND: i32 = 3;
    /// Up to where the texture beside the hole tells what belongs into it.
    const WIDER: i32 = 8;
    const SAMPLES: usize = 160;
    /// Without this, calm places would win: next to leaves they differ less than other
    /// leaves do. Found by covering clean places in real shots.
    const TEXTURE: f32 = 16.0;
    let (w, h) = (image.width as i32, image.height as i32);
    let inside = |x: i32, y: i32| (0..w).contains(&x) && (0..h).contains(&y);
    let hidden = |x: i32, y: i32| inside(x, y) && key[(y * w + x) as usize] > 0.02;
    let all = || (0..h).flat_map(|y| (0..w).map(move |x| (x, y)));
    let near = |x: i32, y: i32, reach: i32| {
        (-reach..=reach).any(|j| (-reach..=reach).any(|i| hidden(x + i, y + j)))
    };
    let hole: Vec<_> = all().filter(|&(x, y)| hidden(x, y)).collect();
    let edge: Vec<_> = all()
        .filter(|&(x, y)| !hidden(x, y) && near(x, y, AROUND))
        .collect();
    if hole.is_empty() || edge.is_empty() {
        return None;
    }
    let thin = |v: Vec<(i32, i32)>| {
        let step = v.len().div_ceil(SAMPLES);
        v.into_iter().step_by(step).collect::<Vec<_>>()
    };
    let bounds = |of: fn(&(i32, i32)) -> i32| {
        let v = || hole.iter().chain(&edge).map(of);
        (v().min().unwrap_or(0), v().max().unwrap_or(0))
    };
    let ((left, right), (top, bottom)) = (bounds(|p| p.0), bounds(|p| p.1));
    let at = |x: i32, y: i32| {
        let [r, g, b, _] = image.at(x as u32, y as u32);
        [r, g, b]
    };
    // How much each pixel differs from those around it that can be seen, squared.
    let light = |x: i32, y: i32| dot(LUMA, at(x, y));
    let texture: Vec<f32> = all()
        .map(|(x, y)| {
            if hidden(x, y) {
                return 0.0;
            }
            let around = (-2..=2).flat_map(|j| (-2..=2).map(move |i| (x + i, y + j)));
            let seen = around.filter(|&(x, y)| inside(x, y) && !hidden(x, y));
            let (sum, n) = seen.fold((0.0, 0.0), |(s, n), (x, y)| (s + light(x, y), n + 1.0));
            (light(x, y) - sum / n).powi(2)
        })
        .collect();
    let strength = |v: &[(i32, i32)], dx: i32, dy: i32| {
        let sum: f32 = (v.iter())
            .map(|(x, y)| texture[((y + dy) * w + x + dx) as usize])
            .sum();
        (sum / v.len() as f32).sqrt()
    };
    let beside: Vec<_> = (top - WIDER..=bottom + WIDER)
        .flat_map(|y| (left - WIDER..=right + WIDER).map(move |x| (x, y)))
        .filter(|&(x, y)| inside(x, y) && !hidden(x, y) && near(x, y, WIDER))
        .collect();
    let wanted = strength(&beside, 0, 0);
    let (hole, edge) = (thin(hole), thin(edge));
    let spread =
        |sum: [f32; 3], squares: f32, n: f32| (squares / n - dot(sum, sum) / (n * n)).max(0.0);

    let cost = |dx: i32, dy: i32| -> Option<f32> {
        // What must be covered is no place to take a patch from.
        if hole.iter().any(|&(x, y)| hidden(x + dx, y + dy)) {
            return None;
        }
        let (mut gap, mut squares) = ([0.0; 3], 0.0);
        let (mut there, mut light) = ([0.0; 3], 0.0);
        for &(x, y) in &edge {
            let (a, b) = (at(x, y), at(x + dx, y + dy));
            let d: [f32; 3] = std::array::from_fn(|c| a[c] - b[c]);
            gap = std::array::from_fn(|c| gap[c] + d[c]);
            there = std::array::from_fn(|c| there[c] + b[c]);
            squares += dot(d, d);
            light += dot(b, b);
        }
        let n = edge.len() as f32;
        // An even difference is only another light, which blending removes.
        let uneven = spread(gap, squares, n);
        let shift = dot(gap, gap) / (n * n);
        let calm = spread(there, light, n);
        let mean = there.map(|v| v / n);
        let mut busy = 0.0;
        for &(x, y) in &hole {
            let b = at(x + dx, y + dy);
            let d: [f32; 3] = std::array::from_fn(|c| b[c] - mean[c]);
            busy += dot(d, d);
        }
        let busy = (busy / hole.len() as f32 - calm).max(0.0);
        let far = (dx as f32).hypot(dy as f32) / w as f32;
        let rough = (strength(&hole, dx, dy) - wanted).powi(2);
        Some(uneven + 0.1 * shift + 0.5 * busy + TEXTURE * rough + 1e-5 * far)
    };
    let best = |xs: (i32, i32), ys: (i32, i32), step: usize| {
        let xs = xs.0.max(-left)..=xs.1.min(w - 1 - right);
        let ys = ys.0.max(-top)..=ys.1.min(h - 1 - bottom);
        ys.step_by(step)
            .flat_map(|dy| xs.clone().step_by(step).map(move |dx| (dx, dy)))
            .filter_map(|(dx, dy)| Some((cost(dx, dy)?, dx, dy)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    };
    let (_, dx, dy) = best((-w, w), (-h, h), 3)?;
    let (_, dx, dy) = best((dx - 2, dx + 2), (dy - 2, dy + 2), 1)?;
    Some([dx as f32 / w as f32, dy as f32 / h as f32])
}

/// A good width of the picture for [`patch_source`].
pub const PATCH_SEARCH: u32 = 320;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_color_removes_casts_but_keeps_plausible_levels_and_stage_lights() {
        let space = ColorSpace::DAVINCI;
        let result = |f: &dyn Fn(f32, u32) -> [f32; 3]| {
            let image = Image::from_fn(320, 180, |x, y| {
                let [r, g, b] = f(x as f32 / 319.0, y);
                [r, g, b, 1.0]
            });
            let mut p = Primaries::default();
            auto_color(&image, space, &mut p);
            move |c| graded(c, space, &p)
        };
        let [low, high] = [0.01, 2.0].map(|v| space.transfer.encode(v));
        let grey = |t: f32| low + t * (high - low);
        let far =
            |a: [f32; 3], b: [f32; 3]| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);

        let good = result(&|t, _| [grey(t); 3]);
        assert!(far(good([0.4; 3]), [0.4; 3]) < 0.003);
        let cast = |v: f32| [v + 0.03, v, v - 0.02];
        let neutral = result(&|t, _| cast(grey(t)))(cast(0.4));
        assert!(far(neutral, [neutral[1]; 3]) < 0.003, "{neutral:?}");
        // Flat and dark: brighter, with more contrast.
        let flat = result(&|t, _| [0.2 + 0.1 * t; 3]);
        assert!(flat([0.3; 3])[1] > 0.38 && flat([0.2; 3])[1] < 0.2);
        // A dim picture for a display is plausible too.
        let night = Image::from_fn(320, 180, |x, _| {
            let v = ColorSpace::SRGB
                .transfer
                .encode(0.001 + 0.6 * x as f32 / 319.0);
            [v, v, v, 1.0]
        });
        let mut p = Primaries::default();
        auto_color(&night, ColorSpace::SRGB, &mut p);
        assert!(far(graded([0.5; 3], ColorSpace::SRGB, &p), [0.5; 3]) < 0.003);
        // Red light on one side, blue light on the other.
        let lit = |t: f32, y: u32| match y {
            0..110 => [grey(t), grey(t) * 0.5, grey(t) * 0.5],
            _ => [grey(t) * 0.5, grey(t) * 0.5, grey(t)],
        };
        let stage = result(&lit);
        let [red, blue] = [0, 170].map(|y| stage(lit(0.7, y)));
        let was = lit(0.7, 0)[0] - lit(0.7, 0)[2];
        assert!(red[0] - red[2] > 0.95 * was && blue[2] - blue[0] > 0.95 * was);
    }

    #[test]
    fn noise_is_measured_in_spite_of_movement_and_bars() {
        // A texture that moves to the right in the middle, calm ground around it, and bars.
        let frame = |t: u32, level: f32| {
            Image::from_fn(640, 360, |x, y| {
                if !(40..320).contains(&y) {
                    return [0.0, 0.0, 0.0, 1.0];
                }
                let seed = (x + 640 * y + 230_400 * t).wrapping_mul(2_654_435_761);
                let seed = (seed ^ (seed >> 15)).wrapping_mul(2_246_822_519);
                let noise = ((seed ^ (seed >> 13)) >> 8) as f32 / (1 << 24) as f32 - 0.5;
                let inside = (160..480).contains(&x) && (80..280).contains(&y);
                let wave = ((x + 640 - 7 * t) as f32 * 0.9).sin() * 0.2;
                let v = 0.4 + x as f32 * 2e-4 + if inside { wave } else { 0.0 };
                // Evenly spread numbers have a deviation of 1/√12.
                let v = v + noise * level * 12f32.sqrt();
                [v, v, v, 1.0]
            })
        };
        for level in [0.005f32, 0.03] {
            let [a, b, c] = [1, 2, 3].map(|t| frame(t, level));
            let moving = noise_strength(&b, &[&a, &c], true).unwrap();
            assert!((moving / (level * 18.1) - 0.95).abs() < 0.06, "{moving}");
            let alone = noise_strength(&b, &[], false).unwrap();
            assert!((alone / (level * 40.9) - 0.85).abs() < 0.1, "{alone}");
        }
        let clean = frame(2, 0.0);
        assert_eq!(noise_strength(&clean, &[&clean], true), None);
    }

    #[test]
    fn a_patch_comes_from_a_place_that_looks_alike() {
        // Sky over grass, with a spot in each; and a tree in the sky.
        let picture = |x: u32, y: u32| {
            let [r, g, b] = match (x, y) {
                (200..240, 10..60) => [0.2, 0.25, 0.1],
                (_, 0..70) => [0.3, 0.4 + x as f32 * 2e-4, 0.6],
                _ => [0.25, 0.4 + 0.1 * ((x / 4 + y / 4) % 2) as f32, 0.2],
            };
            [r, g, b, 1.0]
        };
        let image = Image::from_fn(320, 180, picture);
        let of = |cx: f32, cy: f32| {
            let key: Vec<f32> = (0..180 * 320)
                .map(|i| {
                    let (x, y) = ((i % 320) as f32, (i / 320) as f32);
                    ((x - cx).hypot(y - cy) < 12.0) as u32 as f32
                })
                .collect();
            let [dx, dy] = patch_source(&image, &key).unwrap();
            let away = (dx * 320.0).hypot(dy * 180.0);
            assert!(away > 23.0, "overlaps: {dx} {dy}");
            (cx + dx * 320.0, cy + dy * 180.0)
        };
        let (x, y) = of(180.0, 40.0);
        assert!((12.0..56.0).contains(&y) && !(186.0..254.0).contains(&x));
        let (x, y) = of(100.0, 130.0);
        assert!(y > 82.0, "{x} {y}");
        // The checks of the grass fall into place, two either way.
        let off = |v: f32| (v / 8.0 - (v / 8.0).round()).abs();
        let (dx, dy) = (x - 100.0, y - 130.0);
        assert!(off(dx) + off(dy) < 0.01 || off(dx + 4.0) + off(dy + 4.0) < 0.01);

        assert_eq!(patch_source(&image, &[0.0; 320 * 180]), None);
        assert_eq!(patch_source(&image, &[1.0; 320 * 180]), None);
    }

    #[test]
    fn a_patch_among_leaves_is_not_taken_from_a_calm_place() {
        // Random leaves on the left, and a wall of their average color on the right.
        let image = Image::from_fn(320, 180, |x, y| {
            let n = (x / 2).wrapping_mul(374_761_393) ^ (y / 2).wrapping_mul(668_265_263);
            let n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
            let leaf = ((n >> 16) & 255) as f32 / 255.0;
            let v = if x < 160 { 0.2 + 0.3 * leaf } else { 0.35 };
            [v * 0.6, v, v * 0.4, 1.0]
        });
        let key: Vec<f32> = (0..180 * 320)
            .map(|i| {
                (((i % 320) as f32 - 80.0).hypot((i / 320) as f32 - 90.0) < 11.0) as u32 as f32
            })
            .collect();
        let [dx, _] = patch_source(&image, &key).unwrap();
        assert!(80.0 + dx * 320.0 < 150.0, "{dx}");
    }

    #[test]
    fn balance_removes_a_cast_but_not_stage_lights() {
        let space = ColorSpace::DAVINCI;
        let wanted = |colors: [[f32; 3]; 4]| {
            let img = Image::from_fn(80, 40, |x, y| {
                let [r, g, b] = colors[(x / 20) as usize].map(|v| v + y as f32 * 0.002);
                [r, g, b, 1.0]
            });
            let mut p = Primaries::default();
            auto_balance(&img, space, &mut p);
            let grey = graded([0.36, 0.33, 0.31], space, &p);
            grey.iter().fold(f32::MIN, |a, v| a.max(*v))
                - grey.iter().fold(f32::MAX, |a, v| a.min(*v))
        };
        let grey = [0.36, 0.33, 0.31];
        assert!(wanted([grey, grey.map(|v| v - 0.05), grey.map(|v| v + 0.05), grey]) < 2e-3);
        // Red, blue and green lights, and a wall that shows no more than a mixture.
        let lights = [
            [0.55, 0.30, 0.31],
            [0.30, 0.30, 0.55],
            [0.25, 0.50, 0.30],
            grey,
        ];
        assert!((wanted(lights) - 0.05).abs() < 0.02, "{}", wanted(lights));
    }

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
}
