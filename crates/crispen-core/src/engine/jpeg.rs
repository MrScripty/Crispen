//! What strong JPEG compression leaves of a picture (ITU-T T.81): squares of 8 × 8 samples
//! become waves whose strengths are rounded, and color has half as many samples.

use std::f32::consts::PI;

use super::plan::Pass;
use crate::grade::Compression;
use crate::image::Image;

/// Samples along a square.
const SIDE: usize = 8;
/// Two tables of [`tables`].
pub const TABLES: usize = 2 * SIDE * SIDE;

/// The example tables of the standard (Annex K), row by row, for brightness and color.
const BRIGHTNESS: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const COLOR: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// The steps to which each wave is rounded, scaled by quality as most encoders do.
pub fn tables(quality: f32) -> [f32; TABLES] {
    let q = quality.clamp(1.0, 100.0);
    let scale = if q < 50.0 { 50.0 / q } else { 2.0 - q / 50.0 };
    std::array::from_fn(|i| {
        let all = if i < SIDE * SIDE { &BRIGHTNESS } else { &COLOR };
        (f32::from(all[i % (SIDE * SIDE)]) * scale + 0.5)
            .floor()
            .clamp(1.0, 255.0)
    })
}

/// Samples of the picture that is compressed. It has whole squares, and an even number of
/// them so that those of color are whole as well.
pub fn samples(t: &Compression, size: [u32; 2]) -> [u32; 2] {
    let side = (t.size * size[1] as f32).max(SIDE as f32);
    let sides = [side * t.width.max(0.1), side];
    std::array::from_fn(|i| {
        let most = (size[i] / (2 * SIDE as u32)).max(1);
        let pairs = (size[i] as f32 / (2.0 * sides[i])).round() as u32;
        pairs.clamp(1, most) * 2 * SIDE as u32
    })
}

/// A wave's value at a sample, such that the transform is its own inverse turned over.
fn wave(k: usize, n: usize) -> f32 {
    let scale = if k == 0 { 0.125f32 } else { 0.25 }.sqrt();
    scale * ((2 * n + 1) as f32 * k as f32 * PI / 16.0).cos()
}

/// From samples to waves or back, along rows or columns. `u = [along columns, back, whether
/// the samples are still a signal]`, `f = [black, white]` of it.
pub(super) fn waves(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let along = if p.u[0] == 0 { x } else { y } as usize;
    let (start, here) = (along - along % SIDE, along % SIDE);
    let mut sum = [0.0f32; 3];
    for i in 0..SIDE {
        let at = (start + i) as u32;
        let (x, y) = if p.u[0] == 0 { (at, y) } else { (x, at) };
        let c = src.clamped(x as i32, y as i32);
        let c = if p.u[2] == 0 {
            [c[0], c[1], c[2]]
        } else {
            levels(c, p.f[0], p.f[1])
        };
        let w = if p.u[1] == 0 {
            wave(here, i)
        } else {
            wave(i, here)
        };
        (0..3).for_each(|k| sum[k] += w * c[k]);
    }
    [sum[0], sum[1], sum[2], 1.0]
}

/// Brightness, blue and red in the levels of a file, all around 0. What is brighter than
/// white stays so.
fn levels(c: [f32; 4], black: f32, white: f32) -> [f32; 3] {
    let [r, g, b] = [0, 1, 2].map(|i| (c[i] - black) / (white - black) * 255.0);
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    [y - 128.0, (b - y) / 1.772, (r - y) / 1.402]
}

/// The strength of each wave as a file holds it. `table` is [`tables`].
pub(super) fn round(src: &Image, table: &[f32], x: u32, y: u32) -> [f32; 4] {
    let at = (y as usize % SIDE) * SIDE + x as usize % SIDE;
    let c = src.at(x, y);
    let near = |v: f32, step: f32| {
        // Halfway between two steps the way is short but not a jump, so that noise far
        // below what can be seen does not decide.
        let v = v / step;
        let low = v.floor();
        (low + ((v - low - 0.5) * 50.0 + 0.5).clamp(0.0, 1.0)) * step
    };
    let color = table[SIDE * SIDE + at];
    [
        near(c[0], table[at]),
        near(c[1], color),
        near(c[2], color),
        1.0,
    ]
}

/// The picture again. Inputs: picture, samples of brightness, samples of color. `f = [black,
/// white]`.
pub(super) fn join(src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let own = src[0].at(x, y);
    let [a, b] = [src[1], src[2]].map(|i| {
        i.bilinear(
            (x as f32 + 0.5) * i.width as f32 / src[0].width as f32,
            (y as f32 + 0.5) * i.height as f32 / src[0].height as f32,
        )
    });
    let light = a[0] + 128.0;
    let (r, b) = (light + 1.402 * b[2], light + 1.772 * b[1]);
    let g = (light - 0.299 * r - 0.114 * b) / 0.587;
    let out = |v: f32| p.f[0] + v / 255.0 * (p.f[1] - p.f[0]);
    [out(r), out(g), out(b), own[3]]
}
