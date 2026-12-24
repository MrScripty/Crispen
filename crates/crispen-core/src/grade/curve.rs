//! Monotone-preserving curves defined by control points.

use serde::{Deserialize, Serialize};

/// Control points sorted by x. An empty curve is the tool's neutral setting.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Curve {
    pub points: Vec<[f32; 2]>,
}

/// How a curve behaves at the ends of its `0..1` domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    /// Holds the end values.
    Open,
    /// Wraps around, for curves over hue.
    Periodic,
}

impl Curve {
    pub fn new(points: impl Into<Vec<[f32; 2]>>) -> Self {
        let mut c = Self {
            points: points.into(),
        };
        c.sort();
        c
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub fn sort(&mut self) {
        self.points.sort_by(|a, b| a[0].total_cmp(&b[0]));
    }

    /// Whether the curve is empty or every point sits on `f`.
    pub fn is_neutral(&self, f: impl Fn(f32) -> f32) -> bool {
        self.points.iter().all(|p| (p[1] - f(p[0])).abs() < 1e-6)
    }

    /// Sample at `n` evenly spaced positions over `0..=1`.
    pub fn sample(&self, n: usize, domain: Domain) -> Vec<f32> {
        let spline = Spline::new(&self.points, domain);
        (0..n)
            .map(|i| spline.eval(i as f64 / (n - 1) as f64) as f32)
            .collect()
    }

    pub fn eval(&self, x: f32, domain: Domain) -> f32 {
        Spline::new(&self.points, domain).eval(x as f64) as f32
    }
}

/// Fritsch–Carlson monotone cubic: smooth, and never overshoots its points.
struct Spline {
    x: Vec<f64>,
    y: Vec<f64>,
    m: Vec<f64>,
}

impl Spline {
    fn new(points: &[[f32; 2]], domain: Domain) -> Self {
        let mut pts: Vec<(f64, f64)> = points.iter().map(|p| (p[0] as f64, p[1] as f64)).collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);
        if domain == Domain::Periodic && !pts.is_empty() {
            // Two wrapped neighbours on each side fix the tangents at the seam.
            let n = pts.len();
            let take = n.min(2);
            let head: Vec<_> = pts[n - take..].iter().map(|p| (p.0 - 1.0, p.1)).collect();
            let tail: Vec<_> = pts[..take].iter().map(|p| (p.0 + 1.0, p.1)).collect();
            pts = head.into_iter().chain(pts).chain(tail).collect();
            pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);
        }
        let n = pts.len();
        let (x, y): (Vec<_>, Vec<_>) = pts.into_iter().unzip();
        let d: Vec<f64> = (1..n)
            .map(|i| (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
            .collect();
        let m = (0..n)
            .map(|i| match (i.checked_sub(1).map(|j| d[j]), d.get(i)) {
                (Some(a), Some(&b)) if a * b > 0.0 => {
                    let (h0, h1) = (x[i] - x[i - 1], x[i + 1] - x[i]);
                    let (w1, w2) = (2.0 * h1 + h0, h1 + 2.0 * h0);
                    (w1 + w2) / (w1 / a + w2 / b)
                }
                (Some(_), Some(_)) => 0.0,
                (Some(a), None) => a,
                (None, Some(&b)) => b,
                (None, None) => 0.0,
            })
            .collect();
        Self { x, y, m }
    }

    fn eval(&self, x: f64) -> f64 {
        let n = self.x.len();
        if n == 0 {
            return x;
        }
        if x <= self.x[0] {
            return self.y[0];
        }
        if x >= self.x[n - 1] {
            return self.y[n - 1];
        }
        let i = self.x.partition_point(|&k| k <= x) - 1;
        let h = self.x[i + 1] - self.x[i];
        let t = (x - self.x[i]) / h;
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * self.y[i]
            + (t3 - 2.0 * t2 + t) * h * self.m[i]
            + (3.0 * t2 - 2.0 * t3) * self.y[i + 1]
            + (t3 - t2) * h * self.m[i + 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_through_points_without_overshoot() {
        let c = Curve::new([[0.0, 0.0], [0.3, 0.1], [0.4, 0.8], [1.0, 1.0]]);
        for p in &c.points {
            assert!((c.eval(p[0], Domain::Open) - p[1]).abs() < 1e-6);
        }
        let s = c.sample(512, Domain::Open);
        assert!(s.windows(2).all(|w| w[1] >= w[0] - 1e-6));
    }

    #[test]
    fn periodic_curve_matches_across_the_seam() {
        let c = Curve::new([[0.1, 0.5], [0.5, -0.5], [0.9, 0.2]]);
        let (a, b) = (c.eval(0.0, Domain::Periodic), c.eval(1.0, Domain::Periodic));
        assert!((a - b).abs() < 1e-5, "{a} {b}");
    }
}
