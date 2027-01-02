//! Pictures that look painted, drawn or shown on an old screen.

use std::f32::consts::{FRAC_1_SQRT_2, TAU};

use super::plan::Pass;
use super::point::LUMA;
use crate::grade::StylizeKind;
use crate::image::Image;
use crate::math::dot;

/// Samples from the middle of a brush to its edge.
pub const BRUSH: u32 = 8;

fn smoothstep(from: f32, to: f32, v: f32) -> f32 {
    let t = ((v - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Pools of color with clear borders: the average of whichever of eight sectors around a
/// pixel is the most even (Kyprianidis, Semmo, Kang and Döllner, 2010).
/// `u = [samples to the edge, pixels between them]`.
pub fn paint(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let (reach, step) = (p.u[0] as i32, p.u[1] as i32);
    let size = reach as f32;
    let zeta = 2.0 / size;
    let (sin, cos) = (TAU / 16.0).sin_cos();
    let eta = (zeta + cos) / (sin * sin);
    let mut sums = [[0.0f32; 4]; 8];
    let mut squares = [[0.0f32; 3]; 8];
    for j in -reach..=reach {
        for i in -reach..=reach {
            let (a, b) = (i as f32 / size, j as f32 / size);
            let far = a * a + b * b;
            if far > 1.0 {
                continue;
            }
            let c = src.clamped(x as i32 + i * step, y as i32 + j * step);
            let mut w = [0.0; 8];
            let (ta, tb) = ((a - b) * FRAC_1_SQRT_2, (a + b) * FRAC_1_SQRT_2);
            for (k, (a, b)) in [(a, b), (ta, tb)].into_iter().enumerate() {
                let (va, vb) = (zeta - eta * a * a, zeta - eta * b * b);
                for (n, z) in [b + va, vb - a, va - b, a + vb].into_iter().enumerate() {
                    w[2 * n + k] = z.max(0.0).powi(2);
                }
            }
            let all: f32 = w.iter().sum();
            let even = (-3.125 * far).exp() / all.max(1e-9);
            for (k, w) in w.into_iter().enumerate() {
                let w = w * even;
                for i in 0..3 {
                    sums[k][i] += c[i] * w;
                    squares[k][i] += c[i] * c[i] * w;
                }
                sums[k][3] += w;
            }
        }
    }
    let mut out = [0.0; 4];
    for (sum, square) in sums.iter().zip(&squares) {
        let w = sum[3].max(1e-9);
        let uneven: f32 = (0..3)
            .map(|i| (square[i] / w - (sum[i] / w).powi(2)).abs())
            .sum();
        let share = 1.0 / (1.0 + (2000.0 * uneven).powi(4));
        for i in 0..3 {
            out[i] += share * sum[i] / w;
        }
        out[3] += share;
    }
    let all = out[3].max(1e-20);
    [out[0] / all, out[1] / all, out[2] / all, 1.0]
}

/// `inputs = [before, painted or the same, soft]`, `u = [kind, colored, steps]`,
/// `f = [amount, size, strength, outline, angle, black, mid grey, white]`. Sizes are in
/// pixels.
pub fn stylize(src: &[&Image], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let [amount, size, strength, outline, angle, black, grey, white] = p.f;
    let before = src[0].clamped(x as i32, y as i32);
    let base = src[1].clamped(x as i32, y as i32);
    let at = [x as f32 + 0.5, y as f32 + 0.5];
    let apart = size.max(1.0);
    let soft = |dx: f32, dy: f32| src[2].bilinear(at[0] + dx * apart, at[1] + dy * apart);
    let (sin, cos) = angle.sin_cos();
    let range = white - black;
    let (l, r, u, d) = (
        soft(-1.0, 0.0),
        soft(1.0, 0.0),
        soft(0.0, -1.0),
        soft(0.0, 1.0),
    );
    let kind = StylizeKind::ALL.get(p.u[0] as usize).copied();
    let kind = kind.unwrap_or_default();
    // For watercolor it is the grain of the paper.
    let faint = match kind {
        StylizeKind::Watercolor => 0.5,
        _ => strength,
    };
    let least = 0.2 * (1.0 - faint).powi(2) + 0.01;
    let edges = [0, 1, 2].map(|c| {
        let steep = (r[c] - l[c]).hypot(d[c] - u[c]);
        smoothstep(least, 2.5 * least, steep)
    });
    let edge = edges[0].max(edges[1]).max(edges[2]);
    let colored = p.u[1] != 0;
    let rgb = [base[0], base[1], base[2]];
    let light = dot(LUMA, rgb);
    let out = match kind {
        StylizeKind::None => rgb,
        StylizeKind::Paint => {
            let mut by = 0.0;
            if p.u[2] > 1 {
                // Steps of brightness, with a short way from one to the next.
                let n = p.u[2] as f32;
                let v = ((light - black) / range).max(0.0) * n;
                let t = smoothstep(0.35, 0.65, v.fract());
                by = (v.floor() + t) / n * range + black - light.max(black);
            }
            let keep = 1.0 - outline * edge;
            rgb.map(|v| black + (v + by - black) * keep)
        }
        StylizeKind::Outlines => match colored {
            true => edges.map(|e| black + range * e),
            false => [black + range * edge; 3],
        },
        StylizeKind::Emboss => {
            let (a, b) = (soft(-cos, sin), soft(cos, -sin));
            let gain = 1.0 + 7.0 * strength;
            let by = [0, 1, 2].map(|c| gain * (b[c] - a[c]));
            match colored {
                true => [0, 1, 2].map(|c| rgb[c] + by[c]),
                false => [grey + dot(LUMA, by); 3],
            }
        }
        StylizeKind::Sketch => {
            let dark = 1.0 - ((light - black) / range).clamp(0.0, 1.0);
            let mut paper = 1.0 - edge;
            // Hatching in up to three directions, the darker the more.
            for k in 0..3 {
                let (sin, cos) = (angle + k as f32 * 1.0).sin_cos();
                let along = (at[0] * cos + at[1] * sin) / (4.0 * apart);
                let line = 0.5 + 0.5 * (TAU * along.fract()).cos();
                let from = 0.35 + 0.18 * k as f32;
                paper *= 1.0 - 0.6 * line * smoothstep(from, from + 0.3, dark);
            }
            let tone = black + range * paper;
            match colored {
                // Pigment only takes light from the paper.
                true => rgb.map(|v| tone + (v - rgb[0].max(rgb[1]).max(rgb[2])) * 0.8),
                false => [tone; 3],
            }
        }
        StylizeKind::Watercolor => {
            // Thin pigment on white paper, which gathers at borders and in hollows.
            let [x, y] = at.map(|v| v / (0.5 * apart).max(1.5));
            let hollow = super::tv::cloud(x, y, 77)[0] + super::tv::cloud(x / 3.1, y / 3.1, 78)[1];
            let thick = (0.78 * (1.0 + 0.5 * strength * hollow + 0.6 * outline * edge)).min(0.95);
            rgb.map(|v| black + range * (1.0 - (1.0 - (v - black) / range) * thick))
        }
        StylizeKind::Scanlines => {
            let across = (at[1] * cos - at[0] * sin) / (2.0 * apart);
            let line = 0.5 + 0.5 * (TAU * across.fract()).cos();
            let hard = 0.5 * (1.0 - strength) + 0.02;
            let dark = smoothstep(0.5 - hard, 0.5 + hard, line);
            rgb.map(|v| black + (v - black) * (1.0 - dark))
        }
    };
    let mix = |c: usize| before[c] + (out[c] - before[c]) * amount;
    [mix(0), mix(1), mix(2), 1.0]
}
