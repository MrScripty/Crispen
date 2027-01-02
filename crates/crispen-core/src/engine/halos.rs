//! Purple and green halos, which lenses leave beside bright things that are out of focus.
//! Their color goes, and that of the surroundings takes its place.

use super::plan::Pass;
use super::point;
use crate::image::Image;
use crate::math::{dot, ramp};

const LUMA: [f32; 3] = point::LUMA;

/// Luma, and blue and red above it.
fn parts(c: [f32; 4]) -> [f32; 3] {
    let y = dot(LUMA, [c[0], c[1], c[2]]);
    [y, c[2] - y, c[0] - y]
}

/// How much a color is like that of a halo, purple and green times `amounts`. Purple here
/// goes from blue violet to magenta.
fn like(blue: f32, red: f32, amounts: [f32; 2]) -> f32 {
    const PURPLE: [f32; 2] = [0.866_025_4, 0.5];
    const GREEN: f32 = -std::f32::consts::FRAC_1_SQRT_2;
    let strong = blue.hypot(red);
    let along = |a: f32, b: f32| ramp(0.643, 0.906, (blue * a + red * b) / strong.max(1e-6));
    let purple = along(PURPLE[0], PURPLE[1]) * amounts[0];
    let green = along(GREEN, GREEN) * amounts[1];
    purple.max(green) * ramp(0.01, 0.05, strong)
}

/// What the surroundings are like: blue and red above luma where there is no halo, how much
/// of that there is, and luma. `f = [whether purple counts, whether green does]`.
pub(super) fn pack(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let [luma, blue, red] = parts(src.at(x, y));
    let clean = 1.0 - like(blue, red, [p.f[0], p.f[1]]);
    [blue * clean, red * clean, clean, luma]
}

/// How far luma is from that around it. Inputs: picture, averages of [`pack`].
pub(super) fn edge(src: [&Image; 4], x: u32, y: u32) -> [f32; 4] {
    let off = (parts(src[0].at(x, y))[0] - around(src, 1, x, y)[3]).abs();
    [off, off, off, 1.0]
}

/// A smaller picture at a pixel of the first.
fn around(src: [&Image; 4], n: usize, x: u32, y: u32) -> [f32; 4] {
    let (whole, small) = (src[0], src[n]);
    small.bilinear(
        (x as f32 + 0.5) * small.width as f32 / whole.width as f32,
        (y as f32 + 0.5) * small.height as f32 / whole.height as f32,
    )
}

/// Inputs: picture, averages of [`pack`] and of [`edge`]. `f = [purple, green, least step
/// in luma, how much large areas are kept]`.
pub(super) fn mend(src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let own = src[0].at(x, y);
    let [luma, blue, red] = parts(own);
    let near = around(src, 1, x, y);
    let step = p.f[2];
    // Next to an edge, luma is off by a quarter of its step on average.
    let by_edge = ramp(0.125 * step, 0.25 * step, around(src, 2, x, y)[0]);
    let area = p.f[3] * ramp(0.4, 0.65, 1.0 - near[2]);
    let k = like(blue, red, [p.f[0], p.f[1]]) * by_edge * (1.0 - area);
    let mean = [0, 1].map(|i| near[i] / near[2].max(1e-3));
    // Nothing gets more color than it had.
    let less = (blue.hypot(red) / mean[0].hypot(mean[1]).max(1e-6)).min(1.0);
    let b = luma + blue + (mean[0] * less - blue) * k;
    let r = luma + red + (mean[1] * less - red) * k;
    let g = (luma - LUMA[0] * r - LUMA[2] * b) / LUMA[1];
    [r, g, b, own[3]]
}
