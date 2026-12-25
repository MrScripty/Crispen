//! Steadies a shaky shot by moving each frame against the camera's movement.

use serde::{Deserialize, Serialize};

use crate::track::Motion;

/// A move, turn and enlargement of the picture about its center.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    /// Fractions of the picture's height.
    pub dx: f32,
    pub dy: f32,
    /// Natural logarithm of the enlargement.
    pub zoom: f32,
    /// Degrees, clockwise.
    pub rotation: f32,
}

impl Pose {
    pub const STILL: Self = Self {
        dx: 0.0,
        dy: 0.0,
        zoom: 0.0,
        rotation: 0.0,
    };

    /// `x' = a·x − b·y`, `y' = b·x + a·y`, without the move.
    fn turn(&self) -> [f32; 2] {
        let (s, c) = self.rotation.to_radians().sin_cos();
        [c, s].map(|v| v * self.zoom.exp())
    }

    /// This pose followed by `next`.
    pub fn then(&self, next: &Self) -> Self {
        let [a, b] = next.turn();
        Self {
            dx: a * self.dx - b * self.dy + next.dx,
            dy: b * self.dx + a * self.dy + next.dy,
            zoom: self.zoom + next.zoom,
            rotation: self.rotation + next.rotation,
        }
    }

    pub fn inverse(&self) -> Self {
        let back = Self {
            zoom: -self.zoom,
            rotation: -self.rotation,
            ..Self::STILL
        };
        let [a, b] = back.turn();
        Self {
            dx: b * self.dy - a * self.dx,
            dy: -b * self.dx - a * self.dy,
            ..back
        }
    }

    /// Affine map in pixels of a picture of this size, as two rows.
    pub fn matrix(&self, [w, h]: [f32; 2]) -> [f32; 6] {
        let [a, b] = self.turn();
        let (x, y) = (w * 0.5, h * 0.5);
        [
            a,
            -b,
            x - a * x + b * y + self.dx * h,
            b,
            a,
            y - b * x - a * y + self.dy * h,
        ]
    }

    fn values(&self) -> [f32; 4] {
        [self.dx, self.dy, self.zoom, self.rotation]
    }

    fn from_values([dx, dy, zoom, rotation]: [f32; 4]) -> Self {
        Self {
            dx,
            dy,
            zoom,
            rotation,
        }
    }

    fn is_usable(&self) -> bool {
        self.values().iter().all(|v| v.is_finite()) && self.zoom.abs() < 3.0
    }

    /// The movement about the center of a picture `height` pixels high.
    pub fn from_motion(m: &Motion, height: f32) -> Self {
        let p = Self {
            dx: m.dx / height,
            dy: m.dy / height,
            zoom: m.scale.max(1e-3).ln(),
            rotation: m.rotation,
        };
        if p.is_usable() { p } else { Self::STILL }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Steadiness {
    /// Keep the camera's moves but take the shake out of them.
    #[default]
    Smooth,
    /// Hold the first frame's view as if on a tripod.
    Lock,
}

/// Steadying of a clip. It acts once the clip's movement has been analyzed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Stabilizer {
    pub enabled: bool,
    pub mode: Steadiness,
    /// Moves shorter than about this many frames are taken out, 1..250.
    pub smoothing: f32,
    /// 0..1, how much of the shake to remove.
    pub strength: f32,
    /// Enlarge the picture just enough that its edges never show.
    pub fill: bool,
    /// Where the scene is at each frame, relative to the first.
    pub path: Vec<Pose>,
}

impl Default for Stabilizer {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: Steadiness::Smooth,
            smoothing: 25.0,
            strength: 1.0,
            fill: true,
            path: Vec::new(),
        }
    }
}

/// Most that `fill` enlarges.
const MAX_FILL: f32 = 2.0;

impl Stabilizer {
    pub fn is_active(&self) -> bool {
        self.enabled && self.strength > 0.0 && self.path.len() > 1
    }

    /// The adjustment of every analyzed frame, for a picture of this width to
    /// height ratio.
    pub fn corrections(&self, aspect: f32) -> Vec<Pose> {
        if !self.is_active() {
            return Vec::new();
        }
        let strength = self.strength.clamp(0.0, 1.0);
        let steady = match self.mode {
            Steadiness::Lock => vec![self.path[0]; self.path.len()],
            Steadiness::Smooth => smooth(&self.path, self.smoothing.clamp(1.0, 250.0)),
        };
        let mut out: Vec<Pose> = self
            .path
            .iter()
            .zip(&steady)
            .map(|(at, to)| {
                let (a, b) = (at.values(), to.values());
                let to = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * strength);
                at.inverse().then(&Pose::from_values(to))
            })
            .collect();
        if self.fill {
            let shrink = out
                .iter()
                .map(|p| visible(p, aspect))
                .fold(1.0, f32::min)
                .max(1.0 / MAX_FILL);
            let enlarge = Pose {
                zoom: -shrink.ln(),
                ..Pose::STILL
            };
            out.iter_mut().for_each(|p| *p = p.then(&enlarge));
        }
        out
    }
}

/// How large a centered frame can be, up to 1, so that the adjusted picture
/// covers all of it.
fn visible(p: &Pose, aspect: f32) -> f32 {
    let back = p.inverse();
    let [a, b] = back.turn();
    let half = [aspect * 0.5, 0.5];
    let mut size = 1.0f32;
    for (x, y) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        let (x, y) = (x * half[0], y * half[1]);
        let corner = [a * x - b * y, b * x + a * y];
        for ((c, moved), limit) in corner.into_iter().zip([back.dx, back.dy]).zip(half) {
            if c.abs() > 1e-6 {
                size = size.min((limit - moved * c.signum()) / c.abs());
            }
        }
    }
    size
}

/// Three running averages, which come close to a Gaussian. The ends of the
/// path are held.
fn smooth(path: &[Pose], frames: f32) -> Vec<Pose> {
    let reach = (frames * 0.5).round().max(1.0) as isize;
    let last = path.len() as isize - 1;
    let mut v: Vec<[f32; 4]> = path.iter().map(Pose::values).collect();
    for _ in 0..3 {
        let get = |i: isize| v[i.clamp(0, last) as usize].map(f64::from);
        let mut sum = [0.0f64; 4];
        for i in -reach..=reach {
            let p = get(i);
            (0..4).for_each(|c| sum[c] += p[c]);
        }
        let mut next = Vec::with_capacity(v.len());
        for i in 0..=last {
            next.push(sum.map(|s| (s / (2 * reach + 1) as f64) as f32));
            let (new, old) = (get(i + reach + 1), get(i - reach));
            (0..4).for_each(|c| sum[c] += new[c] - old[c]);
        }
        v = next;
    }
    v.into_iter().map(Pose::from_values).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shaky(n: usize) -> Vec<Pose> {
        let wave = |i: usize, k: f32| (i as f32 * k).sin();
        (0..n)
            .map(|i| Pose {
                dx: i as f32 * 0.002 + 0.01 * wave(i, 2.1),
                dy: 0.012 * wave(i, 1.7),
                zoom: 0.01 * wave(i, 1.3),
                rotation: 0.8 * wave(i, 2.6),
            })
            .collect()
    }

    fn apply(m: [f32; 6], [x, y]: [f32; 2]) -> [f32; 2] {
        [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]]
    }

    #[test]
    fn poses_combine_and_reverse() {
        let (a, b) = (shaky(9)[7], shaky(9)[4]);
        let size = [1920.0, 1080.0];
        let p = [300.0, 900.0];
        let one = apply(b.matrix(size), apply(a.matrix(size), p));
        let both = apply(a.then(&b).matrix(size), p);
        let back = apply(a.inverse().matrix(size), apply(a.matrix(size), p));
        for (x, y) in one.into_iter().zip(both).chain(back.into_iter().zip(p)) {
            assert!((x - y).abs() < 0.01, "{one:?} {both:?} {back:?}");
        }
    }

    #[test]
    fn a_locked_shot_does_not_move() {
        let s = Stabilizer {
            mode: Steadiness::Lock,
            fill: false,
            path: shaky(40),
            ..Stabilizer::default()
        };
        let size = [1600.0, 900.0];
        let start = apply(s.path[0].matrix(size), [500.0, 300.0]);
        for (at, fix) in s.path.iter().zip(s.corrections(16.0 / 9.0)) {
            let seen = apply(at.matrix(size), [500.0, 300.0]);
            let held = apply(fix.matrix(size), seen);
            assert!((held[0] - start[0]).hypot(held[1] - start[1]) < 0.02);
        }
    }

    #[test]
    fn smoothing_keeps_the_pan_and_removes_the_shake() {
        let s = Stabilizer {
            fill: false,
            path: shaky(200),
            ..Stabilizer::default()
        };
        let fixed: Vec<f32> = s
            .path
            .iter()
            .zip(s.corrections(1.78))
            .map(|(a, b)| a.then(&b).dx)
            .collect();
        for w in fixed[40..160].windows(2) {
            assert!((w[1] - w[0] - 0.002).abs() < 2e-4, "{}", w[1] - w[0]);
        }
    }

    #[test]
    fn filling_hides_the_edges_and_no_more() {
        let s = Stabilizer {
            path: shaky(100),
            ..Stabilizer::default()
        };
        let size = [1600.0f32, 900.0];
        let mut nearest = f32::MAX;
        for p in s.corrections(size[0] / size[1]) {
            let back = p.inverse().matrix(size);
            for corner in [[0.0, 0.0], [1600.0, 0.0], [0.0, 900.0], [1600.0, 900.0]] {
                let [x, y] = apply(back, corner);
                nearest = nearest.min(x).min(y).min(size[0] - x).min(size[1] - y);
            }
        }
        assert!((-0.05..0.5).contains(&nearest), "{nearest}");
    }

    #[test]
    fn nothing_happens_before_analysis() {
        assert!(Stabilizer::default().corrections(1.5).is_empty());
    }
}
