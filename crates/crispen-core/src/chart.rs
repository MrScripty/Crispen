//! Matching a 24-patch color chart.

use crate::color::gamut::{Gamut, adaptation, xy_to_xyz};
use crate::image::Image;
use crate::math::{Mat3, inverse, mul_vec, to_f32};

pub const COLUMNS: usize = 6;
pub const ROWS: usize = 4;
pub const PATCHES: usize = COLUMNS * ROWS;

/// CIELAB (D50, 2°) of the ColorChecker Classic made since November 2014, row
/// by row from dark skin to black.
const LAB: [[f64; 3]; PATCHES] = [
    [37.54, 14.37, 14.92],
    [64.66, 19.27, 17.50],
    [49.32, -3.82, -22.54],
    [43.46, -12.74, 22.72],
    [54.94, 9.61, -24.79],
    [70.48, -32.26, -0.37],
    [62.73, 35.83, 56.50],
    [39.43, 10.75, -45.17],
    [50.57, 48.64, 16.67],
    [30.10, 22.54, -20.87],
    [71.77, -24.13, 58.19],
    [71.51, 18.24, 67.37],
    [28.37, 15.42, -49.80],
    [54.38, -39.72, 32.27],
    [42.43, 51.05, 28.62],
    [81.80, 2.67, 80.41],
    [50.63, 51.28, -14.12],
    [49.57, -29.71, -28.32],
    [95.19, -1.03, 2.93],
    [81.29, -0.57, 0.44],
    [66.89, -0.75, -0.06],
    [50.76, -0.13, 0.14],
    [35.63, -0.46, -0.48],
    [20.64, 0.07, -0.46],
];

const D50: [f64; 3] = [0.964_22, 1.0, 0.825_21];
const D65: [f64; 2] = [0.3127, 0.3290];

/// Linear light of each patch in a gamut, 1.0 being a perfect white.
pub fn reference(gamut: Gamut) -> [[f64; 3]; PATCHES] {
    let to_d65 = adaptation(D50, xy_to_xyz(D65));
    let to_rgb = inverse(&gamut.to_xyz_d65());
    LAB.map(|[l, a, b]| {
        let y = (l + 16.0) / 116.0;
        let f = |t: f64| {
            let cube = t * t * t;
            if cube > 216.0 / 24389.0 {
                cube
            } else {
                (116.0 * t - 16.0) / (24389.0 / 27.0)
            }
        };
        let xyz = [f(y + a / 500.0) * D50[0], f(y), f(y - b / 200.0) * D50[2]];
        mul_vec(&to_rgb, mul_vec(&to_d65, xyz))
    })
}

fn lab(gamut: Gamut, rgb: [f64; 3]) -> [f64; 3] {
    let xyz = mul_vec(&gamut.to_xyz_d65(), rgb);
    let white = xy_to_xyz(D65);
    let f = |t: f64| {
        if t > 216.0 / 24389.0 {
            t.cbrt()
        } else {
            (24389.0 / 27.0 * t + 16.0) / 116.0
        }
    };
    let [x, y, z] = [0, 1, 2].map(|i| f(xyz[i] / white[i]));
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

/// Mean color difference (CIE76) from the reference after a matrix.
fn error(gamut: Gamut, m: &Mat3, seen: &[[f64; 3]; PATCHES]) -> f64 {
    let sum: f64 = reference(gamut)
        .iter()
        .zip(seen)
        .map(|(want, seen)| {
            let (a, b) = (lab(gamut, *want), lab(gamut, mul_vec(m, *seen)));
            (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
        })
        .sum();
    sum / PATCHES as f64
}

/// Where a position on the chart (0 to 1 both ways) lies in the picture, for
/// corners given clockwise from the dark skin patch.
fn projection(c: &[[f32; 2]; 4]) -> impl Fn(f64, f64) -> [f64; 2] {
    let [p0, p1, p2, p3] = c.map(|p| p.map(f64::from));
    let d = |a: [f64; 2], b: [f64; 2]| [a[0] - b[0], a[1] - b[1]];
    let (e1, e2) = (d(p1, p2), d(p3, p2));
    let s = [p0[0] - p1[0] + p2[0] - p3[0], p0[1] - p1[1] + p2[1] - p3[1]];
    let det = e1[0] * e2[1] - e2[0] * e1[1];
    let g = (s[0] * e2[1] - e2[0] * s[1]) / det;
    let h = (e1[0] * s[1] - s[0] * e1[1]) / det;
    move |u, v| {
        let w = g * u + h * v + 1.0;
        [0, 1].map(|i| {
            let (a, b) = (p1[i] - p0[i] + g * p1[i], p3[i] - p0[i] + h * p3[i]);
            (a * u + b * v + p0[i]) / w
        })
    }
}

/// The corners go once around a shape without dents.
pub fn is_convex(c: &[[f32; 2]; 4]) -> bool {
    let turn = |i: usize| {
        let [a, b, c] = [0, 1, 2].map(|k| c[(i + k) % 4]);
        (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
    };
    let turns = [0, 1, 2, 3].map(turn);
    turns.iter().all(|t| *t > 1e-6) || turns.iter().all(|t| *t < -1e-6)
}

/// Mean of the middle of every patch. `corners` are fractions of the picture,
/// clockwise from the dark skin patch, and [`is_convex`].
pub fn read(image: &Image, corners: &[[f32; 2]; 4]) -> [[f64; 3]; PATCHES] {
    const N: usize = 12;
    let place = projection(corners);
    std::array::from_fn(|i| {
        let (column, row) = (i % COLUMNS, i / COLUMNS);
        let mut sum = [0.0; 3];
        for k in 0..N * N {
            let inner = |k: usize| 0.3 + 0.4 * (k as f64 + 0.5) / N as f64;
            let u = (column as f64 + inner(k % N)) / COLUMNS as f64;
            let v = (row as f64 + inner(k / N)) / ROWS as f64;
            let [x, y] = place(u, v);
            let (x, y) = (x * image.width as f64, y * image.height as f64);
            let p = image.clamped(x as i32, y as i32);
            (0..3).for_each(|c| sum[c] += p[c] as f64);
        }
        sum.map(|s| s / (N * N) as f64)
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match {
    /// Row-major matrix for linear light.
    pub matrix: [f32; 9],
    /// Mean CIE76 difference with only exposure matched, and with the matrix.
    pub before: f64,
    pub after: f64,
}

/// The matrix that brings linear patch readings closest to the reference.
/// `None` if the readings do not span three dimensions.
pub fn solve(gamut: Gamut, seen: &[[f64; 3]; PATCHES]) -> Option<Match> {
    let want = reference(gamut);
    // Differences are seen relative to brightness, so dark patches count more.
    let weight = |w: &[f64; 3]| 1.0 / ((w[0] + w[1] + w[2]) / 3.0 + 0.03).powi(2);
    let mut normal = [[0.0; 3]; 3];
    let mut right = [[0.0; 3]; 3];
    let (mut a, mut b) = (0.0, 0.0);
    for (s, w) in seen.iter().zip(&want) {
        let k = weight(w);
        for i in 0..3 {
            for j in 0..3 {
                normal[i][j] += k * s[i] * s[j];
                right[i][j] += k * w[i] * s[j];
            }
            a += k * s[i] * w[i];
            b += k * s[i] * s[i];
        }
    }
    // Compared with the mean of its diagonal, so exposure does not matter.
    let [x, y, z] = normal;
    let volume = x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0])
        + x[2] * (y[0] * z[1] - y[1] * z[0]);
    if volume.is_nan() || volume <= 1e-7 * ((x[0] + y[1] + z[2]) / 3.0).powi(3) {
        return None;
    }
    let m = crate::math::mul(&right, &inverse(&normal));
    let exposure = a / b;
    if !exposure.is_finite()
        || m.iter()
            .flatten()
            .any(|v| !v.is_finite() || v.abs() > 100.0)
    {
        return None;
    }
    Some(Match {
        matrix: to_f32(&m),
        before: error(gamut, &crate::math::diag([exposure; 3]), seen),
        after: error(gamut, &m, seen),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Transfer;

    /// The widely published 8-bit sRGB values describe the chart made before
    /// 2014 under another light, so they are only close. Different patches are
    /// further apart than the limit, so this catches a wrong row.
    #[test]
    fn reference_agrees_with_published_srgb_values() {
        let published: [[i32; 3]; PATCHES] = [
            [115, 82, 68],
            [194, 150, 130],
            [98, 122, 157],
            [87, 108, 67],
            [133, 128, 177],
            [103, 189, 170],
            [214, 126, 44],
            [80, 91, 166],
            [193, 90, 99],
            [94, 60, 108],
            [157, 188, 64],
            [224, 163, 46],
            [56, 61, 150],
            [70, 148, 73],
            [175, 54, 60],
            [231, 199, 31],
            [187, 86, 149],
            [8, 133, 161],
            [243, 243, 242],
            [200, 200, 200],
            [160, 160, 160],
            [122, 122, 121],
            [85, 85, 85],
            [52, 52, 52],
        ];
        for (i, (rgb, want)) in reference(Gamut::Rec709).iter().zip(published).enumerate() {
            let old = want.map(|v| Transfer::Srgb.decode(v as f32 / 255.0) as f64);
            let (a, b) = (lab(Gamut::Rec709, *rgb), lab(Gamut::Rec709, old));
            let distance = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
            assert!(distance < 12.0, "{i}: {a:?} {b:?}");
        }
    }

    #[test]
    fn a_slanted_chart_under_a_cast_is_solved() {
        let cast = [[0.7, 0.2, 0.0], [0.05, 0.5, 0.1], [0.0, 0.1, 0.25]];
        let corners = [[0.2, 0.15], [0.85, 0.25], [0.75, 0.8], [0.25, 0.9]];
        let place = projection(&corners);
        for (k, (u, v)) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .into_iter()
            .enumerate()
        {
            let p = place(u, v);
            assert!((p[0] - corners[k][0] as f64).abs() < 1e-6, "{p:?}");
            assert!((p[1] - corners[k][1] as f64).abs() < 1e-6, "{p:?}");
        }
        // Paint by looking up the nearest patch of a dense grid.
        let mut image = Image::from_fn(600, 400, |_, _| [0.02, 0.02, 0.02, 1.0]);
        let patches = reference(Gamut::Rec709).map(|p| mul_vec(&cast, p));
        for i in 0..1200 {
            for j in 0..1000 {
                let (u, v) = (i as f64 / 1200.0, j as f64 / 1000.0);
                let [x, y] = place(u, v);
                let at = (y * 400.0) as usize * 600 + (x * 600.0) as usize;
                let n = (v * 4.0) as usize * 6 + (u * 6.0) as usize;
                let [r, g, b] = patches[n].map(|v| v as f32);
                image.pixels[at] = [r, g, b, 1.0];
            }
        }
        let m = solve(Gamut::Rec709, &read(&image, &corners)).unwrap();
        assert!(m.before > 15.0 && m.after < 0.1, "{m:?}");
        assert!(solve(Gamut::Rec709, &[[0.2; 3]; PATCHES]).is_none());
    }
}
