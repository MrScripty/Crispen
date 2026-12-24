//! Follows the content under a power window from one frame to the next.
//!
//! Corner features inside the window are tracked with pyramidal Lucas–Kanade,
//! then a similarity transform is fitted while discarding outliers. Smooth
//! content without corners is followed by aligning the region as a whole.

use rayon::prelude::*;

use crate::engine::point::LUMA;
use crate::image::Image;
use crate::math::dot;

const LEVELS: usize = 4;
const PATCH: i32 = 7;
const MAX_FEATURES: usize = 80;

/// Movement between two frames. Lengths are in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    pub dx: f32,
    pub dy: f32,
    pub scale: f32,
    /// Degrees, clockwise on screen.
    pub rotation: f32,
    /// Fraction of features that agree with the motion.
    pub confidence: f32,
}

/// A luma image with successively halved copies.
pub struct Pyramid {
    levels: Vec<Plane>,
}

struct Plane {
    w: i32,
    h: i32,
    v: Vec<f32>,
}

impl Plane {
    fn at(&self, x: i32, y: i32) -> f32 {
        self.v[(y.clamp(0, self.h - 1) * self.w + x.clamp(0, self.w - 1)) as usize]
    }
    fn sample(&self, x: f32, y: f32) -> f32 {
        let (ix, iy) = (x.floor(), y.floor());
        let (tx, ty) = (x - ix, y - iy);
        let (i, j) = (ix as i32, iy as i32);
        let top = self.at(i, j) * (1.0 - tx) + self.at(i + 1, j) * tx;
        let low = self.at(i, j + 1) * (1.0 - tx) + self.at(i + 1, j + 1) * tx;
        top * (1.0 - ty) + low * ty
    }
    fn gradient(&self, x: f32, y: f32) -> [f32; 2] {
        [
            (self.sample(x + 1.0, y) - self.sample(x - 1.0, y)) * 0.5,
            (self.sample(x, y + 1.0) - self.sample(x, y - 1.0)) * 0.5,
        ]
    }
    fn half(&self) -> Plane {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let v = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                (self.at(2 * x, 2 * y)
                    + self.at(2 * x + 1, 2 * y)
                    + self.at(2 * x, 2 * y + 1)
                    + self.at(2 * x + 1, 2 * y + 1))
                    / 4.0
            })
            .collect();
        Plane { w, h, v }
    }
}

impl Pyramid {
    pub fn new(image: &Image) -> Self {
        let base = Plane {
            w: image.width as i32,
            h: image.height as i32,
            v: image
                .pixels
                .iter()
                .map(|p| dot(LUMA, [p[0], p[1], p[2]]))
                .collect(),
        };
        let mut levels = vec![base];
        while levels.len() < LEVELS && levels.last().is_some_and(|l| l.w.min(l.h) > 32) {
            levels.push(levels[levels.len() - 1].half());
        }
        Self { levels }
    }
}

/// Estimate how the region selected by `inside` moved from `a` to `b`.
/// `None` when it has too little texture to follow.
pub fn estimate(
    a: &Pyramid,
    b: &Pyramid,
    center: [f32; 2],
    inside: impl Fn(f32, f32) -> bool + Sync,
) -> Option<Motion> {
    by_features(a, b, center, &inside)
        .filter(|m| m.confidence > 0.3)
        .or_else(|| by_region(a, b, &inside))
}

/// Shift that best aligns the whole region, from coarse to fine.
fn by_region(a: &Pyramid, b: &Pyramid, inside: &impl Fn(f32, f32) -> bool) -> Option<Motion> {
    let mut shift = [0.0f32; 2];
    let (mut contrast, mut residual) = (0.0, f32::MAX);
    for level in (0..a.levels.len()).rev() {
        let (p, q) = (&a.levels[level], &b.levels[level]);
        let k = (1u32 << level) as f32;
        let to_base = |v: i32| (v as f32 + 0.5) * k - 0.5;
        let stride = ((p.w * p.h) as f32 / 60_000.0).sqrt().ceil().max(1.0) as i32;
        let region: Vec<(f32, f32, f32, [f32; 2])> = (0..p.h)
            .step_by(stride as usize)
            .flat_map(|y| (0..p.w).step_by(stride as usize).map(move |x| (x, y)))
            .filter(|&(x, y)| inside(to_base(x), to_base(y)))
            .map(|(x, y)| {
                (
                    x as f32,
                    y as f32,
                    p.at(x, y),
                    p.gradient(x as f32, y as f32),
                )
            })
            .collect();
        if region.len() < 25 {
            continue;
        }
        let mean = region.iter().map(|r| r.2).sum::<f32>() / region.len() as f32;
        contrast =
            (region.iter().map(|r| (r.2 - mean).powi(2)).sum::<f32>() / region.len() as f32).sqrt();
        let (mut xx, mut xy, mut yy) = (0.0f32, 0.0, 0.0);
        for (.., [gx, gy]) in &region {
            (xx, xy, yy) = (xx + gx * gx, xy + gx * gy, yy + gy * gy);
        }
        let det = xx * yy - xy * xy;
        // An even slope looks the same after sliding along it.
        if det <= 0.002 * (xx + yy).powi(2) || det <= 1e-12 {
            return None;
        }
        let mut d = shift.map(|v| v / k);
        for _ in 0..12 {
            let (mut ex, mut ey, mut sum) = (0.0f32, 0.0, 0.0);
            for (x, y, v, [gx, gy]) in &region {
                let e = v - q.sample(x + d[0], y + d[1]);
                (ex, ey, sum) = (ex + e * gx, ey + e * gy, sum + e * e);
            }
            residual = (sum / region.len() as f32).sqrt();
            let step = [(yy * ex - xy * ey) / det, (xx * ey - xy * ex) / det];
            d = [d[0] + step[0], d[1] + step[1]];
            if step[0].hypot(step[1]) < 0.01 {
                break;
            }
        }
        shift = d.map(|v| v * k);
    }
    let confidence = 1.0 - residual / contrast.max(1e-6);
    (confidence > 0.5 && shift.iter().all(|v| v.is_finite())).then_some(Motion {
        dx: shift[0],
        dy: shift[1],
        scale: 1.0,
        rotation: 0.0,
        confidence,
    })
}

fn by_features(
    a: &Pyramid,
    b: &Pyramid,
    center: [f32; 2],
    inside: &(impl Fn(f32, f32) -> bool + Sync),
) -> Option<Motion> {
    let features = corners(&a.levels[0], inside);
    let mut pairs: Vec<([f32; 2], [f32; 2])> = features
        .into_par_iter()
        .filter_map(|p| {
            let q = follow(a, b, p)?;
            // A feature that does not track back to its origin is unreliable.
            let r = follow(b, a, q)?;
            ((r[0] - p[0]).hypot(r[1] - p[1]) < 1.0).then_some((p, q))
        })
        .collect();
    let found = pairs.len();
    if found < 3 {
        return None;
    }
    let mut fit = similarity(&pairs)?;
    for _ in 0..5 {
        let error = |f: &[f32; 4], (p, q): &([f32; 2], [f32; 2])| {
            let x = f[0] * p[0] - f[1] * p[1] + f[2];
            let y = f[1] * p[0] + f[0] * p[1] + f[3];
            (x - q[0]).hypot(y - q[1])
        };
        let mut e: Vec<f32> = pairs.iter().map(|p| error(&fit, p)).collect();
        let mid = e.len() / 2;
        let median = *e.select_nth_unstable_by(mid, f32::total_cmp).1;
        let limit = (median * 2.5).max(0.3);
        let kept: Vec<_> = pairs
            .iter()
            .filter(|p| error(&fit, p) <= limit)
            .copied()
            .collect();
        if kept.len() == pairs.len() || kept.len() < 3 {
            break;
        }
        pairs = kept;
        fit = similarity(&pairs)?;
    }
    let [c, s, tx, ty] = fit;
    let [x, y] = center;
    Some(Motion {
        dx: c * x - s * y + tx - x,
        dy: s * x + c * y + ty - y,
        scale: c.hypot(s),
        rotation: s.atan2(c).to_degrees(),
        confidence: pairs.len() as f32 / found as f32,
    })
}

/// Shi–Tomasi corners, spread out so one busy spot cannot dominate.
fn corners(p: &Plane, inside: impl Fn(f32, f32) -> bool + Sync) -> Vec<[f32; 2]> {
    let stride = ((p.w * p.h) as f32 / 40_000.0).sqrt().ceil().max(1.0) as i32;
    // The gradient on whole pixels, which is all that a rating needs.
    let slope = |x: i32, y: i32| {
        [
            (p.at(x + 1, y) - p.at(x - 1, y)) * 0.5,
            (p.at(x, y + 1) - p.at(x, y - 1)) * 0.5,
        ]
    };
    let rate = |x: i32, y: i32| {
        let (mut xx, mut xy, mut yy) = (0.0f32, 0.0f32, 0.0f32);
        for j in -3..=3 {
            for i in -3..=3 {
                let [gx, gy] = slope(x + i, y + j);
                xx += gx * gx;
                xy += gx * gy;
                yy += gy * gy;
            }
        }
        0.5 * (xx + yy - ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt())
    };
    let places = |from: i32, to: i32| (from..to).step_by(stride as usize);
    let rows: Vec<i32> = places(PATCH, p.h - PATCH).collect();
    let mut found: Vec<(f32, [f32; 2])> = rows
        .par_iter()
        .flat_map_iter(|&y| places(PATCH, p.w - PATCH).map(move |x| (x, y)))
        .filter(|&(x, y)| inside(x as f32 + 0.5, y as f32 + 0.5))
        .map(|(x, y)| (rate(x, y), [x as f32, y as f32]))
        .filter(|(rating, _)| *rating > 1e-4)
        .collect();
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let gap = 8.0;
    let mut kept: Vec<[f32; 2]> = Vec::new();
    for (_, c) in found {
        if kept.iter().all(|k| (k[0] - c[0]).hypot(k[1] - c[1]) >= gap) {
            kept.push(c);
            if kept.len() == MAX_FEATURES {
                break;
            }
        }
    }
    kept
}

fn follow(a: &Pyramid, b: &Pyramid, p: [f32; 2]) -> Option<[f32; 2]> {
    let mut d = [0.0f32; 2];
    for level in (0..a.levels.len().min(b.levels.len())).rev() {
        let (pa, pb) = (&a.levels[level], &b.levels[level]);
        let k = 1.0 / (1 << level) as f32;
        let c = [(p[0] + 0.5) * k - 0.5, (p[1] + 0.5) * k - 0.5];
        d = d.map(|v| v * 2.0);
        let (mut xx, mut xy, mut yy) = (1e-9f32, 0.0f32, 1e-9f32);
        let mut patch = Vec::with_capacity(((2 * PATCH + 1) * (2 * PATCH + 1)) as usize);
        for j in -PATCH..=PATCH {
            for i in -PATCH..=PATCH {
                let (x, y) = (c[0] + i as f32, c[1] + j as f32);
                let g = pa.gradient(x, y);
                xx += g[0] * g[0];
                xy += g[0] * g[1];
                yy += g[1] * g[1];
                patch.push((i as f32, j as f32, pa.sample(x, y), g));
            }
        }
        let det = xx * yy - xy * xy;
        if det < 1e-12 {
            return None;
        }
        for _ in 0..20 {
            let (mut ex, mut ey) = (0.0, 0.0);
            for &(i, j, v, g) in &patch {
                let e = v - pb.sample(c[0] + d[0] + i, c[1] + d[1] + j);
                ex += e * g[0];
                ey += e * g[1];
            }
            let step = [(yy * ex - xy * ey) / det, (xx * ey - xy * ex) / det];
            d = [d[0] + step[0], d[1] + step[1]];
            if step[0].hypot(step[1]) < 0.01 {
                break;
            }
        }
    }
    let q = [p[0] + d[0], p[1] + d[1]];
    let base = &b.levels[0];
    let visible = q[0] >= 0.0 && q[1] >= 0.0 && q[0] < base.w as f32 && q[1] < base.h as f32;
    visible.then_some(q)
}

/// Least-squares `[c, s, tx, ty]` with `q = [[c, −s], [s, c]]·p + t`.
fn similarity(pairs: &[([f32; 2], [f32; 2])]) -> Option<[f32; 4]> {
    let n = pairs.len() as f32;
    let mean = |f: &dyn Fn(&([f32; 2], [f32; 2])) -> f32| pairs.iter().map(f).sum::<f32>() / n;
    let (px, py) = (mean(&|p| p.0[0]), mean(&|p| p.0[1]));
    let (qx, qy) = (mean(&|p| p.1[0]), mean(&|p| p.1[1]));
    let (mut a, mut b, mut v) = (0.0, 0.0, 0.0);
    for (p, q) in pairs {
        let (x, y, u, w) = (p[0] - px, p[1] - py, q[0] - qx, q[1] - qy);
        a += x * u + y * w;
        b += x * w - y * u;
        v += x * x + y * y;
    }
    if v < 1e-6 {
        return None;
    }
    let (c, s) = (a / v, b / v);
    Some([c, s, qx - c * px + s * py, qy - s * px - c * py])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(x: f32, y: f32) -> f32 {
        0.5 + 0.2 * (x * 0.21).sin() * (y * 0.17).cos() + 0.2 * (x * 0.07 + y * 0.11).sin()
    }

    #[test]
    fn recovers_translation_scale_and_rotation() {
        let (w, h, c) = (320, 240, [160.0f32, 120.0f32]);
        let (scale, angle, dx, dy) = (1.03f32, 2.0f32, 6.5f32, -4.0f32);
        let make = |f: &(dyn Fn(f32, f32) -> f32 + Sync)| {
            Image::from_fn(w, h, |x, y| {
                let v = f(x as f32, y as f32);
                [v, v, v, 1.0]
            })
        };
        let a = make(&texture);
        let (sn, cs) = angle.to_radians().sin_cos();
        let b = make(&|x, y| {
            let (u, v) = (x - c[0] - dx, y - c[1] - dy);
            texture(
                (u * cs + v * sn) / scale + c[0],
                (v * cs - u * sn) / scale + c[1],
            )
        });
        let m = estimate(&Pyramid::new(&a), &Pyramid::new(&b), c, |x, y| {
            (x - c[0]).hypot(y - c[1]) < 80.0
        })
        .unwrap();
        assert!((m.dx - dx).abs() < 0.2 && (m.dy - dy).abs() < 0.2, "{m:?}");
        assert!(
            (m.scale - scale).abs() < 0.004 && (m.rotation - angle).abs() < 0.2,
            "{m:?}"
        );
    }

    #[test]
    fn flat_regions_report_no_motion_estimate() {
        let flat = Pyramid::new(&Image::new(64, 64));
        assert!(estimate(&flat, &flat, [32.0; 2], |_, _| true).is_none());
    }

    #[test]
    fn follows_smooth_content() {
        let ball = |shift: f32| {
            let px = (0..120 * 160).map(|i| {
                let (x, y) = (
                    (i % 160) as f32 - 60.0 - shift,
                    (i / 160) as f32 - 55.0 - shift * 0.5,
                );
                let v = (-(x * x + y * y * 1.4) / 900.0).exp();
                [v, v, v, 1.0]
            });
            Pyramid::new(&Image {
                width: 160,
                height: 120,
                pixels: px.collect(),
            })
        };
        let inside = |x: f32, y: f32| (x - 60.0).hypot(y - 55.0) < 30.0;
        let m = estimate(&ball(0.0), &ball(6.0), [60.0, 55.0], inside).unwrap();
        assert!(
            (m.dx - 6.0).abs() < 0.1 && (m.dy - 3.0).abs() < 0.1,
            "{m:?}"
        );
    }
}
