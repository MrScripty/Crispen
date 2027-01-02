//! Where a warped picture takes its pixels from. Places are in picture heights.

use std::f32::consts::{PI, TAU};

use super::plan::Pass;
use crate::grade::{Distort, DistortEdge, DistortKind, DistortPin, RippleShape};
use crate::image::Image;

/// Numbers before the points of a spline: two rows of a constant and a slope each way.
pub const AFFINE: usize = 6;
/// Place and two weights.
pub const POINT: usize = 4;
/// The most samples along one side of a pixel.
const MOST: u32 = 8;

/// The thin plate spline (Duchon, 1977) that moves each place by what is next to it, and
/// what lies between as smoothly as a thin sheet bends. `None` if there is no such one.
pub fn spline(points: &[([f32; 2], [f32; 2])]) -> Option<Vec<f32>> {
    let n = points.len();
    let size = n + 3;
    // Each row ends with the two sums to reach.
    let mut rows = vec![vec![0.0f64; size + 2]; size];
    for (i, (p, by)) in points.iter().enumerate() {
        let [x, y] = p.map(f64::from);
        for (j, (q, _)) in points.iter().enumerate() {
            let d = (x - f64::from(q[0])).powi(2) + (y - f64::from(q[1])).powi(2);
            rows[i][j] = if d > 0.0 { d * d.ln() } else { 0.0 };
        }
        for (k, v) in [1.0, x, y].into_iter().enumerate() {
            rows[i][n + k] = v;
            rows[n + k][i] = v;
        }
        (rows[i][size], rows[i][size + 1]) = (by[0].into(), by[1].into());
    }
    for c in 0..size {
        let best = (c..size).max_by(|&a, &b| rows[a][c].abs().total_cmp(&rows[b][c].abs()))?;
        if rows[best][c].abs() < 1e-9 {
            return None;
        }
        rows.swap(c, best);
        let pivot = rows[c].clone();
        for (r, row) in rows.iter_mut().enumerate() {
            let share = row[c] / pivot[c];
            if r != c && share != 0.0 {
                for (v, p) in row.iter_mut().zip(&pivot) {
                    *v -= share * p;
                }
            }
        }
    }
    let solved = |r: usize, k: usize| (rows[r][size + k] / rows[r][r]) as f32;
    let mut out = Vec::with_capacity(AFFINE + POINT * n);
    out.extend(
        (0..2)
            .flat_map(|k| (0..3).map(move |r| (k, r)))
            .map(|(k, r)| solved(n + r, k)),
    );
    for (i, (p, _)) in points.iter().enumerate() {
        out.extend([p[0], p[1], solved(i, 0), solved(i, 1)]);
    }
    Some(out)
}

/// `n - 1` evenly spaced pins on the line from the pin before to pin `i`.
pub fn between(pins: &[DistortPin], i: usize, round: bool, n: u32) -> Vec<DistortPin> {
    let (b, c) = (&pins[i - 1], &pins[i]);
    let a = (i >= 2 && b.joined).then(|| &pins[i - 2]);
    let d = pins.get(i + 1).filter(|d| d.joined);
    let at = |t: f32, of: fn(&DistortPin) -> [f32; 2]| -> [f32; 2] {
        let (p, q) = (of(b), of(c));
        std::array::from_fn(|k| {
            if !round {
                return p[k] + (q[k] - p[k]) * t;
            }
            // Catmull–Rom. Beyond its ends a line goes on as its last piece.
            let before = a.map_or(2.0 * p[k] - q[k], |a| of(a)[k]);
            let after = d.map_or(2.0 * q[k] - p[k], |d| of(d)[k]);
            let (start, end) = (0.5 * (q[k] - before), 0.5 * (after - p[k]));
            let (t2, t3) = (t * t, t * t * t);
            (2.0 * t3 - 3.0 * t2 + 1.0) * p[k]
                + (t3 - 2.0 * t2 + t) * start
                + (3.0 * t2 - 2.0 * t3) * q[k]
                + (t3 - t2) * end
        })
    };
    (1..n)
        .map(|j| j as f32 / n as f32)
        .map(|t| DistortPin {
            from: at(t, |p| p.from),
            to: at(t, |p| p.to),
            joined: false,
        })
        .collect()
}

/// Pins on all lines, close enough to act as one.
fn along_lines(pins: &[DistortPin], round: bool, wide: f32) -> Vec<DistortPin> {
    const MOST: f32 = 64.0;
    const APART: f32 = 0.03;
    let lines = || (1..pins.len()).filter(|&i| pins[i].joined);
    let long = |i: usize| {
        let (a, b) = (&pins[i - 1], &pins[i]);
        let far = |p: [f32; 2], q: [f32; 2]| ((p[0] - q[0]) * wide).hypot(p[1] - q[1]);
        far(a.from, b.from).max(far(a.to, b.to))
    };
    let apart = (lines().map(long).sum::<f32>() / MOST).max(APART);
    lines()
        .flat_map(|i| between(pins, i, round, (long(i) / apart).ceil() as u32))
        .collect()
}

/// The sheet that a distortion's pins pull, for a picture `wide` times as wide as high.
/// Empty if none of them does.
pub fn sheet(d: &Distort, wide: f32) -> Vec<f32> {
    if d.pins.iter().all(|p| p.from == p.to) {
        return Vec::new();
    }
    let corners = [[0.0; 2], [1.0, 0.0], [0.0, 1.0], [1.0; 2]];
    let corners = corners.map(|at| DistortPin {
        from: at,
        to: at,
        joined: false,
    });
    let pins = &d.pins[..d.pins.len().min(Distort::MAX_PINS)];
    let along = along_lines(pins, d.round, wide);
    let mut points: Vec<([f32; 2], [f32; 2])> = Vec::new();
    for p in pins.iter().chain(&along).chain(&corners) {
        let to = [p.to[0] * wide, p.to[1]];
        let by = [(p.from[0] - p.to[0]) * wide, p.from[1] - p.to[1]];
        // One place can only come from one other.
        let taken = |q: &[f32; 2]| (q[0] - to[0]).hypot(q[1] - to[1]) < 2e-3;
        if !points.iter().any(|(q, _)| taken(q)) {
            points.push((to, by));
        }
    }
    spline(&points).unwrap_or_default()
}

/// Where the sheet takes a place from.
pub fn pulled(sheet: &[f32], [x, y]: [f32; 2]) -> [f32; 2] {
    let Some((flat, points)) = sheet.split_at_checked(AFFINE) else {
        return [x, y];
    };
    let mut by = [0, 3].map(|k| flat[k] + flat[k + 1] * x + flat[k + 2] * y);
    for q in points.as_chunks::<POINT>().0 {
        let d = (x - q[0]).powi(2) + (y - q[1]).powi(2);
        let bend = d * d.max(1e-12).ln();
        by = [by[0] + q[2] * bend, by[1] + q[3] * bend];
    }
    [x + by[0], y + by[1]]
}

/// Which way ripples push at a place, given from their middle, how far, and how steep
/// they are there: -1 to 1.
fn ripple(p: &Pass, [dx, dy]: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let [_, _, amount, size, angle, length, phase, _] = p.f;
    let far = dx.hypot(dy);
    let out = [dx / far.max(1e-6), dy / far.max(1e-6)];
    let near = (1.0 - (far / size).powi(2)).max(0.0).powi(2);
    let (sin, cos) = angle.sin_cos();
    let (along, across) = (dx * cos + dy * sin, dy * cos - dx * sin);
    let parts = p.u[2].max(2) as f32;
    let turn = parts * across.atan2(along);
    let wave = |at: f32| (TAU * (at - phase).rem_euclid(1.0)).sin();
    // None of the distances grows faster than the place itself, or the picture would fold.
    let shape = RippleShape::ALL.get(p.u[5] as usize).copied();
    let at = match shape.unwrap_or_default() {
        RippleShape::Round => far,
        RippleShape::Widening => length * (1.0 + far / length).ln(),
        RippleShape::Square => along.abs().max(across.abs()),
        RippleShape::Star => far * (0.75 + 0.25 * turn.cos()),
        RippleShape::Rays => {
            let steep = wave(turn / TAU) * near;
            return ([-out[1], out[0]], [amount * far / parts * steep, steep]);
        }
        RippleShape::Straight => {
            let steep = wave(along / length) * near;
            return ([cos, sin], [amount * length / TAU * steep, steep]);
        }
    };
    let steep = wave(at / length) * near * (2.0 * far / length).min(1.0);
    (out, [amount * length / TAU * steep, steep])
}

/// How much white light the slope of a ripple throws back.
fn shine(p: &Pass, sheet: &[f32], place: [f32; 2]) -> f32 {
    /// Toward the light: from above, a little from the left.
    const LIGHT: [f32; 2] = [-0.5, -0.866];
    let kind = DistortKind::ALL.get(p.u[0] as usize);
    if p.f[7] <= 0.0 || kind != Some(&DistortKind::Ripples) {
        return 0.0;
    }
    let [x, y] = pulled(sheet, place);
    let ([i, j], [_, steep]) = ripple(p, [x - p.f[0], y - p.f[1]]);
    let toward = (i * LIGHT[0] + j * LIGHT[1]) * steep * (2.0 * p.f[2]).clamp(-1.0, 1.0);
    p.f[7] * toward.max(0.0).powi(4)
}

/// The place that the pixel at `p` shows.
pub fn source(p: &Pass, sheet: &[f32], place: [f32; 2]) -> [f32; 2] {
    let [x, y] = pulled(sheet, place);
    let [cx, cy, amount, size, angle, length, phase, _] = p.f;
    let (dx, dy) = (x - cx, y - cy);
    let far = dx.hypot(dy);
    let (sin, cos) = angle.sin_cos();
    // 1 in the middle and 0 from the edge of the circle on, without a bend at either.
    let near = (1.0 - (far / size).powi(2)).max(0.0).powi(2);
    // A wave of this height is just short of folding the picture over.
    let wave =
        |at: f32| amount * length / TAU * (TAU * (at / length - phase).rem_euclid(1.0)).sin();
    let kind = DistortKind::ALL.get(p.u[0] as usize);
    let (dx, dy) = match kind.copied().unwrap_or_default() {
        DistortKind::None => return [x, y],
        DistortKind::Bulge => {
            let k = 1.0 - amount.clamp(-1.0, 0.95) * near;
            (dx * k, dy * k)
        }
        DistortKind::Twirl => {
            let (s, c) = (amount * TAU * near).sin_cos();
            (dx * c + dy * s, dy * c - dx * s)
        }
        DistortKind::Ripples => {
            let ([i, j], by) = ripple(p, [dx, dy]);
            (dx + i * by[0], dy + j * by[0])
        }
        DistortKind::Waves => {
            let by = wave(dx * cos + dy * sin);
            (dx - sin * by, dy + cos * by)
        }
        DistortKind::Mirror => {
            let across = (dy * cos - dx * sin).max(0.0) * 2.0;
            (dx + sin * across, dy - cos * across)
        }
        DistortKind::Kaleidoscope => {
            let wedge = TAU / p.u[2].max(1) as f32;
            let turn = (dy.atan2(dx) - angle + 2.0 * PI).rem_euclid(wedge);
            let (s, c) = (turn.min(wedge - turn) + angle).sin_cos();
            (far * c, far * s)
        }
    };
    [cx + dx, cy + dy]
}

pub fn distort(src: &Image, p: &Pass, sheet: &[f32], [x, y]: [f32; 2]) -> [f32; 4] {
    let h = src.height as f32;
    let [r, g, b, a] = bent(src, p, sheet, [x, y]);
    let (k, white) = (shine(p, sheet, [x / h, y / h]), f32::from_bits(p.u[6]));
    let [r, g, b] = [r, g, b].map(|v| v + (white - v) * k);
    [r, g, b, a]
}

fn bent(src: &Image, p: &Pass, sheet: &[f32], [x, y]: [f32; 2]) -> [f32; 4] {
    let (w, h) = (src.width as f32, src.height as f32);
    let edge = DistortEdge::ALL.get(p.u[1] as usize).copied();
    let edge = edge.unwrap_or_default();
    let from = |x: f32, y: f32| source(p, sheet, [x / h, y / h]).map(|v| v * h);
    let fetch = |[x, y]: [f32; 2], sharp: bool| {
        let inside = |v: f32, size: f32| match edge {
            DistortEdge::Mirror => {
                let v = v.abs() % (2.0 * size);
                size - (size - v).abs()
            }
            DistortEdge::Repeat => v.rem_euclid(size),
            DistortEdge::Stretch | DistortEdge::Black => v.clamp(0.0, size),
        };
        let (u, v) = (inside(x, w), inside(y, h));
        if edge == DistortEdge::Black && (u != x || v != y) {
            return [0.0; 4];
        }
        match sharp {
            true => super::cpu::sharp(src, u, v),
            false => src.bilinear(u, v),
        }
    };
    // How many pixels this one covers, so that what gets smaller does not flicker.
    let at = from(x, y);
    let side = |to: [f32; 2]| (to[0] - at[0]).hypot(to[1] - at[1]);
    let reach = side(from(x + 1.0, y)).max(side(from(x, y + 1.0)));
    let n = ((reach - 0.1).ceil().max(1.0) as u32).min(MOST);
    if n == 1 {
        return fetch(at, true);
    }
    let mut sum = [0.0; 4];
    for j in 0..n {
        for i in 0..n {
            let o = |k: u32| (k as f32 + 0.5) / n as f32 - 0.5;
            let v = fetch(from(x + o(i), y + o(j)), false);
            sum = std::array::from_fn(|c| sum[c] + v[c]);
        }
    }
    sum.map(|v| v / (n * n) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::plan::Op;

    fn pass(kind: DistortKind, f: [f32; 8], count: u32) -> Pass {
        let kind = DistortKind::ALL.iter().position(|k| *k == kind).unwrap() as u32;
        Pass {
            op: Op::Distort,
            inputs: [Some(0), None, None, None],
            output: 1,
            u: [kind, 0, count, 0, 0, 0, 0, 0],
            f,
        }
    }

    #[test]
    fn a_sheet_goes_through_its_points_and_bends_evenly() {
        let points = [
            ([0.0, 0.0], [0.0, 0.0]),
            ([1.7, 0.0], [0.0, 0.0]),
            ([0.0, 1.0], [0.0, 0.0]),
            ([1.7, 1.0], [0.0, 0.0]),
            ([0.6, 0.4], [0.1, -0.05]),
            ([1.2, 0.7], [0.0, 0.0]),
        ];
        let sheet = spline(&points).unwrap();
        let p = pass(DistortKind::None, [0.0; 8], 0);
        let by = |at: [f32; 2]| {
            let to = source(&p, &sheet, at);
            [to[0] - at[0], to[1] - at[1]]
        };
        for (at, want) in points {
            let got = by(at);
            assert!((got[0] - want[0]).hypot(got[1] - want[1]) < 1e-4, "{got:?}");
        }
        // The same movement everywhere needs no bending.
        let even = points.map(|(p, _)| (p, [0.02, 0.03]));
        let sheet = spline(&even).unwrap();
        let to = source(&p, &sheet, [0.31, 0.87]);
        assert!((to[0] - 0.33).abs() < 1e-5 && (to[1] - 0.9).abs() < 1e-5);
        // Two different wishes for one place, and points on one line, have no answer.
        assert!(spline(&[points[0], points[1], points[2], points[0]]).is_none());
        assert!(spline(&[0.0, 0.5, 1.0].map(|x| ([x, 0.5], [0.0; 2]))).is_none());
    }

    #[test]
    fn nothing_folds_the_picture_over() {
        let f = |amount| [0.5, 0.5, amount, 0.4, 0.3, 0.1, 0.2, 0.0];
        const STEP: f32 = 0.0002;
        for (kind, amounts) in [
            (DistortKind::Bulge, [1.0, -1.0]),
            (DistortKind::Twirl, [1.5, -1.5]),
            (DistortKind::Ripples, [1.0, -1.0]),
            (DistortKind::Waves, [3.0, -3.0]),
        ] {
            for amount in amounts {
                let p = pass(kind, f(amount), 0);
                does_not_fold(&p, &format!("{kind:?} {amount}"));
            }
        }
        for shape in 0..RippleShape::ALL.len() as u32 {
            for amount in [1.0, -1.0] {
                let mut p = pass(DistortKind::Ripples, f(amount), 5);
                p.u[5] = shape;
                does_not_fold(&p, &format!("shape {shape} {amount}"));
            }
        }
        fn does_not_fold(p: &Pass, name: &str) {
            {
                for i in 0..10_000 {
                    let at = [(i % 100) as f32 / 100.0, (i / 100) as f32 / 100.0];
                    let a = source(p, &[], at);
                    let b = source(p, &[], [at[0] + STEP, at[1]]);
                    let c = source(p, &[], [at[0], at[1] + STEP]);
                    let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                    assert!(area > -0.02 * STEP * STEP, "{name} {at:?}");
                }
            }
        }
    }

    #[test]
    fn a_kaleidoscope_repeats_its_wedge() {
        let p = pass(
            DistortKind::Kaleidoscope,
            [0.5, 0.5, 0.0, 1.0, 0.4, 1.0, 0.0, 0.0],
            6,
        );
        let at = |turn: f32| source(&p, &[], [0.5 + 0.3 * turn.cos(), 0.5 + 0.3 * turn.sin()]);
        let same = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-5;
        for t in [0.45f32, 0.7, 0.9] {
            assert!(
                same(at(t), at(t + TAU / 6.0)) && same(at(t), at(0.8 - t)),
                "{t}"
            );
        }
    }
}
