//! The local Laplacian filter of Paris, Hasinoff and Kautz (2011), which
//! [`Texture`](crate::grade::Texture) uses: every pixel sees the picture with small
//! differences from itself made larger or smaller, and takes one band of a pyramid
//! of that. Edges are higher than texture and stay as they are, without halos.
//!
//! The curve and the bands are those that DaVinci Resolve's Texture Pop shows from
//! outside. It works the curve out for 20 levels of brightness and mixes them, so
//! faint structure comes out up to four times as strong on some levels as on
//! others; here every pixel has its own.

use super::point::LUMA;
use crate::image::Image;
use crate::math::dot;

/// How far a band reaches in the finest picture it looks at.
pub const REACH: usize = 22;
const SIDE: usize = 2 * REACH + 1;
/// Length of [`weights`].
pub const WEIGHTS: usize = 4 * SIDE;
/// The most levels between a band and the picture it looks at.
pub const STEPS: usize = 2;

/// Halving and doubling use this kernel (Burt and Adelson, 1983).
const KERNEL: [f32; 5] = [1.0 / 16.0, 0.25, 0.375, 0.25, 1.0 / 16.0];

/// What halving `steps` times makes of the pixels around one.
fn halved(steps: usize) -> [f32; SIDE] {
    let mut k = [0.0; SIDE];
    k[REACH] = 1.0;
    for step in 0..steps {
        let from = k;
        k = std::array::from_fn(|i| {
            let place = |j: usize| (i + (j << step)).checked_sub(2 << step);
            let part = |j| place(j).and_then(|p| from.get(p)).unwrap_or(&0.0);
            (0..5).map(|j| KERNEL[j] * part(j)).sum()
        });
    }
    k
}

/// For pixels at even and then at odd places of a level: pairs of what the level
/// itself and what the next one, doubled, takes from each pixel of the picture
/// `steps` levels finer. The band is the difference of the two.
pub fn weights(steps: usize) -> [f32; WEIGHTS] {
    let own = halved(steps);
    let next = halved(steps + 1);
    let mut out = [0.0; WEIGHTS];
    for (i, w) in out.chunks_mut(2).enumerate() {
        let (odd, i) = (i / SIDE, i % SIDE);
        let part = |shift: isize| {
            let place = i.checked_add_signed(shift * (1 << steps));
            place.and_then(|p| next.get(p)).unwrap_or(&0.0)
        };
        w[0] = own[i];
        w[1] = match odd {
            0 => 0.125 * (part(-2) + part(2)) + 0.75 * part(0),
            _ => 0.5 * (part(-1) + part(1)),
        };
    }
    out
}

/// How a difference of `d` between two pixels changes. `reach` is the difference
/// from which on it counts as an edge.
fn change(d: f32, amount: f32, reach: f32) -> f32 {
    let u = (d.abs() / reach).max(1e-6);
    if u >= 1.0 {
        return 0.0;
    }
    if amount <= 0.0 {
        return d * (u.powf(-4.0 * amount) - 1.0);
    }
    // The faintest differences are noise.
    let t = (4.0 * u).min(1.0);
    d * (u.powf(-0.9 * amount.powf(0.6)) - 1.0) * (t * (t - 2.0)).powi(2)
}

/// What a band adds at one pixel. `fine` is `steps` levels finer than `own`. With amount
/// and reach for `color`, the channels are those of [`opponent`].
pub fn band(
    own: [f32; 4],
    fine: &Image,
    weights: &[f32],
    steps: u32,
    [amount, reach]: [f32; 2],
    color: Option<[f32; 2]>,
    [x, y]: [u32; 2],
) -> [f32; 3] {
    let changes = |d: [f32; 3]| {
        let Some([amount_of_color, reach_of_color]) = color else {
            return d.map(|d| change(d, amount, reach));
        };
        // Both differences in color change by the same share, which keeps hues.
        let far = (d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
        let share = change(far, amount_of_color, reach_of_color) / far;
        [change(d[0], amount, reach), d[1] * share, d[2] * share]
    };
    let side = |p: u32| &weights[(p as usize % 2) * 2 * SIDE..][..2 * SIDE];
    let (across, down) = (side(x), side(y));
    let [x, y] = [x, y].map(|p| (p << steps) as i32 - REACH as i32);
    let mut sum = [0.0; 3];
    for (j, v) in down.chunks(2).enumerate() {
        for (i, u) in across.chunks(2).enumerate() {
            let w = u[0] * v[0] - u[1] * v[1];
            if w != 0.0 {
                let p = fine.clamped(x + i as i32, y + j as i32);
                let more = changes([0, 1, 2].map(|c| p[c] - own[c]));
                sum = [0, 1, 2].map(|c| sum[c] + w * more[c]);
            }
        }
    }
    sum
}

/// What Cr and Cb of Rec.709 are, as shares of red and blue less the brightness.
const SPREAD: [f32; 2] = [1.5748, 1.8556];

/// Brightness, and differences in color whose size is about as easy to see.
pub fn opponent([r, g, b, _]: [f32; 4]) -> [f32; 3] {
    let y = dot(LUMA, [r, g, b]);
    [y, (r - y) / SPREAD[0], (b - y) / SPREAD[1]]
}

/// And back.
pub fn rgb_of([y, red, blue]: [f32; 3]) -> [f32; 3] {
    let (r, b) = (red * SPREAD[0], blue * SPREAD[1]);
    let g = -(LUMA[0] * r + LUMA[2] * b) / LUMA[1];
    [y + r, y + g, y + b]
}

/// The next coarser level of a pyramid.
pub fn halve(src: &Image, x: u32, y: u32) -> [f32; 4] {
    let mut sum = [0.0; 4];
    for (j, v) in KERNEL.iter().enumerate() {
        for (i, u) in KERNEL.iter().enumerate() {
            let p = src.clamped((2 * x + i as u32) as i32 - 2, (2 * y + j as u32) as i32 - 2);
            sum = std::array::from_fn(|c| sum[c] + u * v * p[c]);
        }
    }
    sum
}

/// A coarser level at a place of the next finer one.
pub fn double(src: &Image, x: u32, y: u32) -> [f32; 3] {
    let side = |p: u32| match p % 2 {
        0 => [0.125, 0.75, 0.125],
        _ => [0.0, 0.5, 0.5],
    };
    let (across, down) = (side(x), side(y));
    let mut sum = [0.0; 3];
    for (j, v) in down.iter().enumerate() {
        for (i, u) in across.iter().enumerate() {
            let p = src.clamped((x / 2 + i as u32) as i32 - 1, (y / 2 + j as u32) as i32 - 1);
            for c in 0..3 {
                sum[c] += u * v * p[c];
            }
        }
    }
    sum
}

/// How much of the effect falls on a brightness.
pub fn tone(y: f32, [shadows, midtones, highlights, low, high]: [f32; 5]) -> f32 {
    let above = |limit: f32| {
        let t = ((y - limit) * 5.0 + 0.5).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let (a, b) = (above(low), above(high));
    shadows * (1.0 - a) + midtones * a * (1.0 - b) + highlights * a * b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weights_of_a_band_cancel_out() {
        for steps in 0..=STEPS {
            for side in weights(steps).chunks(2 * SIDE) {
                for k in 0..2 {
                    let sum: f32 = side.iter().skip(k).step_by(2).sum();
                    assert!((sum - 1.0).abs() < 1e-6, "{steps} {k} {sum}");
                }
            }
        }
        // The line that Resolve's finest band shows, at an even place.
        let w = weights(0);
        let line: Vec<f32> = (0..5).map(|d| w[2 * (REACH + d) + 1]).collect();
        for (got, want) in line.iter().zip([0.297, 0.219, 0.094, 0.031, 0.008]) {
            assert!((got - want).abs() < 6e-4, "{line:?}");
        }
    }

    #[test]
    fn differences_change_as_in_resolve() {
        // Measured with a chart of 1,900 steps, for reaches of 0.05, 0.1 and 0.25.
        for (amount, u, share) in [
            (-1.0, 0.4, -0.9744),
            (-1.0, 0.8, -0.5904),
            (-0.5, 0.6, -0.64),
            (-0.25, 0.3, -0.7),
            (0.25, 0.4, 0.4318),
            (0.5, 0.5, 0.5092),
            (1.0, 0.1, 2.842),
            (1.0, 0.2, 3.0),
            (1.0, 0.4, 1.281),
            (1.0, 0.8, 0.2224),
        ] {
            for reach in [0.05, 0.1, 0.25] {
                for d in [u * reach, -u * reach] {
                    let got = change(d, amount, reach) / d;
                    assert!((got - share).abs() < 0.004, "{amount} {u}: {got}");
                }
            }
        }
        assert_eq!(change(0.1, 1.0, 0.1), 0.0);
        assert_eq!(change(0.0, 1.0, 0.1), 0.0);
    }
}
