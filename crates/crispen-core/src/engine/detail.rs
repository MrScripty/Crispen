//! Fine detail of the picture as it came into the grade, for one that has lost it. It gets
//! the contrast that the grade has in the same place.

use super::plan::Pass;
use super::point::LUMA;
use crate::image::Image;
use crate::math::{dot, mix, ramp};

/// Steps of brightness below this, squared, say nothing about contrast.
const EVEN: f32 = 1e-6;
const LEAST: f32 = 1e-9;
/// More contrast than this is not a grade but an edge that only one picture has.
const MOST: f32 = 4.0;

fn around(whole: &Image, small: &Image, x: u32, y: u32) -> [f32; 4] {
    small.bilinear(
        (x as f32 + 0.5) * small.width as f32 / whole.width as f32,
        (y as f32 + 0.5) * small.height as f32 / whole.height as f32,
    )
}

/// Averages over squares of pixels that tell the contrast. Inputs: picture and original.
/// `u = [what: picture, original, their product or the original's square; pixels along a
/// square, pixels from one sample to the next]`.
pub(super) fn stat(src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let [what, size, step] = [p.u[0], p.u[1], p.u[2]];
    let count = size.div_ceil(step);
    let mut sum = [0.0f32; 3];
    for j in 0..count {
        for i in 0..count {
            let at = |v: u32, i: u32| (v * size + i * step) as i32;
            let [a, b] = [0, 1].map(|n| src[n].clamped(at(x, i), at(y, j)));
            for c in 0..3 {
                sum[c] += match what {
                    0 => a[c],
                    1 => b[c],
                    2 => a[c] * b[c],
                    _ => b[c] * b[c],
                };
            }
        }
    }
    let [r, g, b] = sum.map(|v| v / (count * count) as f32);
    [r, g, b, 1.0]
}

/// How many times the contrast of the original the picture has, and how much there is in the
/// original to tell it from. Inputs: the four kinds of [`stat`].
pub(super) fn fit(src: [&Image; 4], x: u32, y: u32) -> [f32; 4] {
    let [a, b, both, own] = src.map(|i| i.at(x, y));
    let spread = [0, 1, 2].map(|c| (own[c] - b[c] * b[c]).max(0.0));
    let k = |c: usize| {
        let steep = (both[c] - a[c] * b[c] + LEAST) / (spread[c] + LEAST);
        steep.clamp(0.0, MOST)
    };
    let all = dot(LUMA, spread);
    [k(0), k(1), k(2), all / (all + EVEN)]
}

/// The contrast to go by. Inputs: [`fit`] of what is larger than the detail, nearby and over
/// a wide area, and of everything, which is right where no detail was lost and low where
/// some was.
pub(super) fn best(src: [&Image; 4], x: u32, y: u32) -> [f32; 4] {
    let near = src[0].at(x, y);
    let [wide, full] = [1, 2].map(|i| around(src[0], src[i], x, y));
    let k = |c: usize| {
        let large = mix(mix(1.0, wide[c], wide[3]), near[c], near[3]);
        // Less than about half of it means that detail is missing.
        let whole = full[3] * ramp(0.45, 0.7, full[c] / large.max(1e-3));
        mix(large, full[c], whole)
    };
    [k(0), k(1), k(2), 1.0]
}

/// The original's detail. Inputs: original, the same soft, [`best`].
pub(super) fn from(src: [&Image; 4], x: u32, y: u32) -> [f32; 4] {
    let own = src[0].at(x, y);
    let [soft, k] = [1, 2].map(|i| around(src[0], src[i], x, y));
    let d = |c: usize| (own[c] - soft[c]) * k[c];
    [d(0), d(1), d(2), 1.0]
}

/// What the picture lacks of it, and how strong that is. Inputs: picture, the same soft,
/// [`from`]. `f = [how much of the picture's own detail stays besides]`.
pub(super) fn lack(src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let (own, other) = (src[0].at(x, y), src[2].at(x, y));
    let soft = around(src[0], src[1], x, y);
    let d = [0, 1, 2].map(|c| other[c] - (1.0 - p.f[0]) * (own[c] - soft[c]));
    [d[0], d[1], d[2], dot(LUMA, d).powi(2)]
}

/// The picture with it. Inputs: picture, [`lack`], its average. `f = [amount, color, the
/// strength from which on detail counts]`.
pub(super) fn add(src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let [amount, color, over] = [p.f[0], p.f[1], p.f[2] * p.f[2]];
    let own = src[0].at(x, y);
    let d = src[1].at(x, y);
    let light = dot(LUMA, [d[0], d[1], d[2]]);
    let strong = around(src[0], src[2], x, y)[3].max(0.0);
    let k = amount * (strong + 1e-12) / (strong + over + 1e-12);
    let add = |c: usize| own[c] + k * (light + color * (d[c] - light));
    [add(0), add(1), add(2), own[3]]
}
