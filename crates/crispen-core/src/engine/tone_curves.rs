//! The curves behind the contrast control and the log wheels. Both are drawn
//! through the same points as in DaVinci Resolve.

use super::block::CURVE_SIZE;

/// One cubic between two points with the slopes `from` and `to`.
fn cubic([x0, y0]: [f64; 2], [x1, y1]: [f64; 2], from: f64, to: f64, x: f64) -> f64 {
    let (w, rise) = (x1 - x0, y1 - y0);
    let u = (x - x0) / w;
    let (a, b) = (from * w, to * w);
    y0 + u * (a + u * (3.0 * rise - 2.0 * a - b + u * (a + b - 2.0 * rise)))
}

/// The contrast curve for a contrast `k` from 1 to 2, from the pivot at 0 to an end
/// of the range at 1. It is drawn through `(0, 0)`, `(t, h)`, `(t + 0.25, h + 0.25)`
/// and `(1, 1)`, and leaves the pivot with a slope of `1 / (2 - k)`.
///
/// Returns `t`, `h`, the slopes at the last three points, and those of the straight
/// lines below 0 and above 1.
pub fn contrast(k: f32, pivot: f32) -> [f32; 7] {
    let [k, pivot] = [k, pivot].map(f64::from);
    let h = 0.375 * k;
    let t = h * (2.0 - k);
    let slopes = [
        (h + 0.25) / (t + 0.25),
        (1.0 - h) / (1.0 - t),
        (0.75 - h) / (0.75 - t),
    ];
    let curve = |d: f64| {
        let y = if d < t {
            cubic([0.0; 2], [t, h], 1.0 / (2.0 - k), slopes[0], d)
        } else if d < t + 0.25 {
            cubic([t, h], [t + 0.25, h + 0.25], slopes[0], slopes[1], d)
        } else {
            cubic([t + 0.25, h + 0.25], [1.0; 2], slopes[1], slopes[2], d)
        };
        y.min(1.0)
    };
    let at = |x: f64| {
        let end = if x < pivot { -pivot } else { 1.0 - pivot };
        pivot + end * curve((x - pivot) / end)
    };
    // The lines have the average slope of the outer eighths, which Resolve reads
    // from these places in its table of 1024 values.
    let below = at(126.5 / 1023.0) / 0.125;
    let above = (1.0 - at(894.5 / 1023.0)) / 0.125;
    [t, h, slopes[0], slopes[1], slopes[2], below, above].map(|v| v as f32)
}

/// Slope between two stretches of a curve that never overshoots (Butland).
fn slope_between(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        return 0.0;
    }
    let (low, high) = (a.abs().min(b.abs()), a.abs().max(b.abs()));
    3.0 * low * high / (high + 2.0 * low) * a.signum()
}

/// Bend the line from 0 to 1 upward or downward by `amount` (-1..1): a Bézier
/// whose handles slide along the edges of the square into one of its corners.
fn midtone(x: f64, amount: f64) -> f64 {
    let a = amount.abs();
    let (mut low, mut high) = (0.0, 1.0);
    let along = |t: f64| {
        let s = 1.0 - t;
        let slow = 3.0 * t * t * s * (1.0 - a) + t * t * t;
        let fast = 3.0 * t * s * (s * a + t) + t * t * t;
        if amount > 0.0 {
            [slow, fast]
        } else {
            [fast, slow]
        }
    };
    for _ in 0..40 {
        let t = 0.5 * (low + high);
        if along(t)[0] < x {
            low = t;
        } else {
            high = t;
        }
    }
    along(low)[1]
}

/// Table of what the log wheels make of a channel. Between the limits the midtone
/// wheel acts; beyond them the shadow and highlight wheels turn the line around the
/// limit, upward by a share of what lies beyond and downward by their full value.
pub fn log_wheels([shadow, mid, highlight]: [f32; 3], [low, high]: [f32; 2]) -> Vec<f32> {
    /// Distance between points, in steps of the table.
    const STRIDE: usize = 50;
    let last = CURVE_SIZE - 1;
    let [shadow, mid, highlight, low, high] =
        [shadow, mid.clamp(-1.0, 1.0), highlight, low, high].map(f64::from);
    let limits = [low, high].map(|v| (v * last as f64).round() as usize);
    let value = |x: f64| {
        if x < low {
            x + shadow * (low - x) / if shadow > 0.0 { 1.0 } else { low }
        } else if x > high {
            x + highlight * (x - high) / if highlight > 0.0 { 1.0 - high } else { 1.0 }
        } else {
            low + (high - low) * midtone((x - low) / (high - low), mid)
        }
    };
    // Each limit has one point above it in place of those that lie close.
    let mut at: Vec<usize> = (0..last)
        .step_by(STRIDE)
        .filter(|i| limits.iter().all(|l| i + STRIDE <= *l || *i > l + STRIDE))
        .chain(limits.map(|l| (l + STRIDE).min(last)))
        .chain([0, last])
        .collect();
    at.sort_unstable();
    at.dedup();
    let points: Vec<[f64; 2]> = at
        .iter()
        .map(|i| *i as f64 / last as f64)
        .map(|x| [x, value(x)])
        .collect();
    let rise: Vec<f64> = points
        .windows(2)
        .map(|p| (p[1][1] - p[0][1]) / (p[1][0] - p[0][0]))
        .collect();
    let slope = |i: usize| match i {
        0 => rise[0],
        i if i == rise.len() => rise[i - 1],
        i => slope_between(rise[i - 1], rise[i]),
    };
    (0..CURVE_SIZE)
        .map(|i| {
            let k = at.partition_point(|a| *a <= i).clamp(1, rise.len()) - 1;
            let x = i as f64 / last as f64;
            cubic(points[k], points[k + 1], slope(k), slope(k + 1), x) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheels_at_rest_give_the_line_and_any_setting_is_finite() {
        let line = log_wheels([0.0; 3], [0.333, 0.55]);
        for (i, v) in line.iter().enumerate() {
            assert!((v - i as f32 / 1023.0).abs() < 1e-6, "{i}: {v}");
        }
        for limits in [[0.01, 0.02], [0.4, 0.41], [0.98, 0.99], [0.02, 0.98]] {
            for v in [-4.0, -1.0, 0.3, 1.0, 4.0] {
                let table = log_wheels([v, -v, v], limits);
                assert!(table.iter().all(|v| v.is_finite()), "{v} at {limits:?}");
            }
        }
    }

    #[test]
    fn the_midtone_wheel_keeps_the_order_of_tones() {
        for v in [-1.0, -0.4, 0.4, 1.0] {
            let table = log_wheels([0.0, v, 0.0], [0.333, 0.55]);
            assert!(table.windows(2).all(|w| w[1] >= w[0] - 1e-6), "{v}");
        }
    }
}
