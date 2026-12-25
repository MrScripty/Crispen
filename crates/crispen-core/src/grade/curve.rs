//! Smooth curves through control points, shaped like those of DaVinci Resolve.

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
    /// Continues straight past the end points, so that nothing is clipped.
    Straight,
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

    pub fn eval_all(&self, x: &[f32], domain: Domain) -> Vec<f32> {
        let spline = Spline::new(&self.points, domain);
        x.iter().map(|x| spline.eval(*x as f64) as f32).collect()
    }

    pub fn eval(&self, x: f32, domain: Domain) -> f32 {
        Spline::new(&self.points, domain).eval(x as f64) as f32
    }
}

/// Cubic Béziers from point to point. A point's handles run parallel to the line
/// between its neighbours, or level where the curve turns, and are a third as long
/// as the way to the next point. They are shortened in steps of a thirtieth until
/// they stay between the two points, so the curve never overshoots.
struct Spline {
    points: Vec<[f64; 2]>,
    /// The two handles between each pair of points.
    handles: Vec<[[f64; 2]; 2]>,
    straight: bool,
}

fn handle(toward: [f64; 2], way: [f64; 2]) -> [f64; 2] {
    let length = way[0].hypot(way[1]) / 3.0 / toward[0].hypot(toward[1]);
    let step = |k: u32| toward.map(|v| v * length * f64::from(k) / 30.0);
    let fits = |h: &[f64; 2]| (0..2).all(|i| h[i].abs() <= way[i].abs() + 1e-12);
    (1..=30).rev().map(step).find(fits).unwrap_or([0.0; 2])
}

impl Spline {
    fn new(points: &[[f32; 2]], domain: Domain) -> Self {
        let mut p: Vec<[f64; 2]> = points.iter().map(|p| p.map(f64::from)).collect();
        p.sort_by(|a, b| a[0].total_cmp(&b[0]));
        p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6);
        if domain == Domain::Periodic && !p.is_empty() {
            // Two wrapped neighbours on each side fix the handles at the seam.
            let n = p.len();
            let take = n.min(2);
            let head: Vec<_> = p[n - take..].iter().map(|p| [p[0] - 1.0, p[1]]).collect();
            let tail: Vec<_> = p[..take].iter().map(|p| [p[0] + 1.0, p[1]]).collect();
            p = head.into_iter().chain(p).chain(tail).collect();
            p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6);
        }
        let way = |i: usize| [p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]];
        let last = p.len().saturating_sub(1);
        let toward = |i: usize| {
            if i == 0 {
                way(0)
            } else if i == last {
                way(last - 1)
            } else {
                let (a, b) = (way(i - 1), way(i));
                let turns = a[1] * b[1] <= 0.0;
                [a[0] + b[0], if turns { 0.0 } else { a[1] + b[1] }]
            }
        };
        let handles = (0..last)
            .map(|i| {
                let (out, back) = (handle(toward(i), way(i)), handle(toward(i + 1), way(i)));
                [
                    [p[i][0] + out[0], p[i][1] + out[1]],
                    [p[i + 1][0] - back[0], p[i + 1][1] - back[1]],
                ]
            })
            .collect();
        Self {
            points: p,
            handles,
            straight: domain == Domain::Straight,
        }
    }

    fn eval(&self, x: f64) -> f64 {
        let p = &self.points;
        let (Some(first), Some(end)) = (p.first(), p.last()) else {
            return x;
        };
        for (at, beside) in [(first, p.get(1)), (end, p.iter().rev().nth(1))] {
            let outside = if std::ptr::eq(at, end) && p.len() > 1 {
                x >= at[0]
            } else {
                x <= at[0]
            };
            if outside || p.len() == 1 {
                let slope = beside
                    .filter(|_| self.straight)
                    .map_or(0.0, |b| (b[1] - at[1]) / (b[0] - at[0]));
                return at[1] + (x - at[0]) * slope;
            }
        }
        let i = p.partition_point(|k| k[0] <= x) - 1;
        let ([a, b], (from, to)) = (self.handles[i], (p[i], p[i + 1]));
        let along = |t: f64, k: usize| {
            let s = 1.0 - t;
            let ends = s * s * s * from[k] + t * t * t * to[k];
            ends + 3.0 * s * t * (s * a[k] + t * b[k])
        };
        // Handles never leave their span, so x only grows along the curve.
        let (mut low, mut high) = (0.0, 1.0);
        let mut t = (x - from[0]) / (to[0] - from[0]);
        for _ in 0..60 {
            let miss = along(t, 0) - x;
            if miss.abs() < 1e-12 {
                break;
            }
            if miss > 0.0 {
                high = t;
            } else {
                low = t;
            }
            let s = 1.0 - t;
            let speed = 3.0
                * (s * s * (a[0] - from[0]) + 2.0 * s * t * (b[0] - a[0]) + t * t * (to[0] - b[0]));
            let next = t - miss / speed;
            t = if next > low && next < high {
                next
            } else {
                (low + high) / 2.0
            };
        }
        along(t, 1)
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
    fn handles_are_those_of_resolve() {
        // Read from grades made with the mouse in DaVinci Resolve 20.3.2, in
        // its units of 1023.
        let points = [[0.0, 0.0], [515.11, 786.24], [803.96, 696.89], [1023.0; 2]];
        let c = points.map(|p| p.map(|v: f32| v / 1023.0));
        let s = Spline::new(&c, Domain::Straight);
        let expected = [
            [[171.704, 262.079], [201.794, 786.236]],
            [[615.894, 786.236], [703.174, 696.891]],
            [[934.906, 696.891], [949.986, 914.297]],
        ];
        let near = |a: f64, b: f64| (a * 1023.0 - b).abs() < 0.02;
        for (h, e) in s.handles.iter().flatten().zip(expected.iter().flatten()) {
            assert!(near(h[0], e[0]) && near(h[1], e[1]), "{h:?} {e:?}");
        }
        // A steep point, where handles are shortened to 14 and 14 thirtieths.
        let steep = Curve::new([[0.0, 0.0], [105.9 / 1023.0, 920.3 / 1023.0], [1.0, 1.0]]);
        let s = Spline::new(&steep.points, Domain::Straight);
        let (p, [_, back], [out, _]) = (s.points[1], s.handles[0], s.handles[1]);
        let share = |h: [f64; 2], q: [f64; 2]| {
            3.0 * (h[0] - p[0]).hypot(h[1] - p[1]) / (q[0] - p[0]).hypot(q[1] - p[1])
        };
        assert!((share(back, [0.0; 2]) - 14.0 / 30.0).abs() < 1e-6);
        assert!((share(out, [1.0; 2]) - 14.0 / 30.0).abs() < 1e-6);
    }

    #[test]
    fn straight_ends_go_on() {
        let c = Curve::new([[0.25, 0.0], [0.75, 1.0]]);
        assert!((c.eval(1.0, Domain::Straight) - 1.5).abs() < 1e-6);
        assert!((c.eval(0.0, Domain::Straight) + 0.5).abs() < 1e-6);
        assert_eq!(c.eval(1.0, Domain::Open), 1.0);
    }

    #[test]
    fn periodic_curve_matches_across_the_seam() {
        let c = Curve::new([[0.1, 0.5], [0.5, -0.5], [0.9, 0.2]]);
        let (a, b) = (c.eval(0.0, Domain::Periodic), c.eval(1.0, Domain::Periodic));
        assert!((a - b).abs() < 1e-5, "{a} {b}");
    }
}
