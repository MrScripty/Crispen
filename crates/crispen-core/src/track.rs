//! Follows the content under a power window through a shot.
//!
//! Corner features inside the window are tracked with pyramidal Lucas–Kanade, then
//! the movement of a plane in space is fitted while discarding outliers. That predicts
//! where the features of the first frame are now, and they are looked for there, seen
//! in perspective. So errors do not add up from frame to frame. Smooth content without
//! corners is followed by aligning the region as a whole.

use rayon::prelude::*;

use crate::engine::point::LUMA;
use crate::image::Image;
use crate::math::{IDENTITY, Mat3, dot, inverse, mul, mul_vec};

const LEVELS: usize = 4;
const PATCH: i32 = 7;
const MAX_FEATURES: usize = 120;
/// Fewer features do not tell a movement reliably.
const FEW: usize = 4;

/// A luma image with successively halved copies.
#[derive(Clone)]
pub struct Pyramid {
    levels: Vec<Plane>,
}

#[derive(Clone)]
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

/// Estimate how the region selected by `inside` moved from `a` to `b`, without
/// perspective. `None` when it has too little texture to follow.
pub fn estimate(
    a: &Pyramid,
    b: &Pyramid,
    [x, y]: [f32; 2],
    inside: impl Fn(f32, f32) -> bool + Sync,
) -> Option<Motion> {
    let (m, confidence) = by_features(a, b, &inside, false)
        .filter(|m| m.1 > 0.3)
        .or_else(|| by_region(a, b, &inside))?;
    let to = map(&m, [x, y])?;
    let [c, s] = [m[0][0], m[1][0]];
    Some(Motion {
        dx: to[0] - x,
        dy: to[1] - y,
        scale: c.hypot(s) as f32,
        rotation: s.atan2(c).to_degrees() as f32,
        confidence,
    })
}

/// Whether a position on the first frame belongs to what is followed.
type Region = Box<dyn Fn(f32, f32) -> bool + Send + Sync>;

/// Follows a part of the first frame through the frames after it.
pub struct Follower {
    region: Region,
    perspective: bool,
    /// The first frame, and one that looks more like the last frame if that has changed
    /// too much since.
    first: Reference,
    newer: Option<Reference>,
    last: Pyramid,
    /// From the first frame to the last one.
    plane: Mat3,
}

/// A frame whose features are looked for in others.
struct Reference {
    picture: Pyramid,
    features: Vec<[f32; 2]>,
    /// From the first frame to this one.
    base: Mat3,
}

/// Where the followed part is now.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Found {
    /// From positions in pixels on the first frame to positions on this one.
    pub plane: Mat3,
    /// Fraction of features that agree with the movement.
    pub confidence: f32,
}

impl Follower {
    /// `region` tells which pixels of `first` to follow. Without `perspective` they
    /// only shift, turn and grow.
    pub fn new(
        first: &Image,
        region: impl Fn(f32, f32) -> bool + Send + Sync + 'static,
        perspective: bool,
    ) -> Self {
        let picture = Pyramid::new(first);
        Self {
            last: picture.clone(),
            first: Reference {
                features: corners(&picture.levels[0], &region),
                picture,
                base: IDENTITY,
            },
            region: Box::new(region),
            perspective,
            newer: None,
            plane: IDENTITY,
        }
    }

    /// Find the part on the next frame. `None` when it has too little texture to
    /// follow, or is gone.
    pub fn follow(&mut self, next: &Image) -> Option<Found> {
        let next = Pyramid::new(next);
        let back = inverse(&self.plane);
        let inside = |x: f32, y: f32| map(&back, [x, y]).is_some_and(|[x, y]| (self.region)(x, y));
        let (step, mut confidence) = by_features(&self.last, &next, &inside, self.perspective)
            .filter(|m| m.1 > 0.3)
            .or_else(|| by_region(&self.last, &next, &inside))?;
        let mut plane = mul(&step, &self.plane);
        let mut close = false;
        // The newer frame has more in common with this one, the first one no errors.
        for reference in self.newer.iter().chain([&self.first]) {
            if let Some((better, share)) = reference.find_in(&next, &plane, self.perspective) {
                (plane, confidence) = (better, share);
                close = share > 0.6 && (0.6..1.7).contains(&reference.growth(&plane));
            }
        }
        if !plane.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        if !close && self.first.features.len() >= FEW {
            let back = inverse(&plane);
            let inside =
                |x: f32, y: f32| map(&back, [x, y]).is_some_and(|[x, y]| (self.region)(x, y));
            let features = corners(&next.levels[0], inside);
            if features.len() >= FEW {
                self.newer = Some(Reference {
                    picture: next.clone(),
                    features,
                    base: plane,
                });
            }
        }
        (self.last, self.plane) = (next, plane);
        Some(Found { plane, confidence })
    }
}

impl Reference {
    /// The movement since the first frame that the features here tell, and how many
    /// of those in sight agree. `guess` is about right.
    fn find_in(&self, next: &Pyramid, guess: &Mat3, perspective: bool) -> Option<(Mat3, f32)> {
        if self.features.len() < FEW {
            return None;
        }
        let size = [next.levels[0].w as f32, next.levels[0].h as f32];
        let mut along = mul(guess, &inverse(&self.base));
        let mut share = 0.0;
        // Once from afar, once more from close by.
        for levels in [3, 1] {
            let seen: Vec<([f32; 2], [f32; 2])> = (self.features.iter())
                .filter_map(|p| Some((*p, map(&along, *p)?)))
                .filter(|(_, q)| (0..2).all(|k| q[k] >= 0.0 && q[k] < size[k]))
                .collect();
            let pairs: Vec<_> = (seen.par_iter())
                .filter_map(|&(p, q)| Some((q, find(&self.picture, next, &along, p, q, levels)?)))
                .collect();
            let (change, agree) = plane_between(&pairs, perspective)?;
            share = agree as f32 / seen.len() as f32;
            if agree < FEW || share < 0.35 {
                return None;
            }
            along = mul(&change, &along);
        }
        Some((mul(&along, &self.base), share))
    }

    /// How much larger the features have become.
    fn growth(&self, plane: &Mat3) -> f32 {
        let along = mul(plane, &inverse(&self.base));
        let n = self.features.len() as f32;
        let sum = |k: usize| self.features.iter().map(|p| p[k]).sum::<f32>();
        let j = slopes(&along, [sum(0) / n, sum(1) / n]);
        (j[0] * j[3] - j[1] * j[2]).abs().sqrt()
    }
}

/// Shift, growth and turn, stretch along and across, and perspective.
fn plane_of(v: &[f64; 8]) -> Mat3 {
    [
        [v[2] + v[4], v[5] - v[3], v[0]],
        [v[3] + v[5], v[2] - v[4], v[1]],
        [v[6], v[7], 1.0],
    ]
}

/// `None` behind the horizon.
fn map(m: &Mat3, p: [f32; 2]) -> Option<[f32; 2]> {
    let [x, y, w] = mul_vec(m, [p[0] as f64, p[1] as f64, 1.0]);
    (w > 1e-6).then_some([(x / w) as f32, (y / w) as f32])
}

/// What a step in x and y at a position becomes: `[xx, xy, yx, yy]`.
fn slopes(m: &Mat3, p: [f32; 2]) -> [f32; 4] {
    let p = [p[0] as f64, p[1] as f64, 1.0];
    let [x, y, w] = mul_vec(m, p);
    let at = |v: f64, row: usize, k: usize| ((m[row][k] - v / w * m[2][k]) / w) as f32;
    [at(x, 0, 0), at(x, 0, 1), at(y, 1, 0), at(y, 1, 1)]
}

/// Look for feature `p` of `a` around `q` in `b`, seen as `guess` tells: over larger
/// distances with more levels. Brightness may have changed.
fn find(
    a: &Pyramid,
    b: &Pyramid,
    guess: &Mat3,
    p: [f32; 2],
    q: [f32; 2],
    levels: usize,
) -> Option<[f32; 2]> {
    const N: usize = (2 * PATCH + 3) as usize;
    let back = inverse(guess);
    let j = slopes(&back, q);
    let mut d = [0.0f32; 2];
    let mut likeness = 0.0;
    for level in (0..a.levels.len().min(levels)).rev() {
        let (pa, pb) = (&a.levels[level], &b.levels[level]);
        let k = 1.0 / (1 << level) as f32;
        let on = |v: f32| (v + 0.5) * k - 0.5;
        let grid: [[f32; N]; N] = std::array::from_fn(|y| {
            std::array::from_fn(|x| {
                let (u, v) = (x as f32 - (PATCH + 1) as f32, y as f32 - (PATCH + 1) as f32);
                pa.sample(
                    on(p[0]) + j[0] * u + j[1] * v,
                    on(p[1]) + j[2] * u + j[3] * v,
                )
            })
        });
        let mut patch = Vec::with_capacity((N - 2) * (N - 2));
        for y in 1..N - 1 {
            for x in 1..N - 1 {
                let g = [
                    (grid[y][x + 1] - grid[y][x - 1]) * 0.5,
                    (grid[y + 1][x] - grid[y - 1][x]) * 0.5,
                ];
                let at = [x, y].map(|v| v as f32 - (PATCH + 1) as f32);
                patch.push((at, grid[y][x], g));
            }
        }
        let n = patch.len() as f32;
        let mean = patch.iter().map(|c| c.1).sum::<f32>() / n;
        let slope: [f32; 2] = [0, 1].map(|k| patch.iter().map(|c| c.2[k]).sum::<f32>() / n);
        let (mut xx, mut xy, mut yy, mut own) = (1e-9f32, 0.0f32, 1e-9f32, 1e-12f32);
        for (_, v, g) in &mut patch {
            *v -= mean;
            *g = [g[0] - slope[0], g[1] - slope[1]];
            xx += g[0] * g[0];
            xy += g[0] * g[1];
            yy += g[1] * g[1];
            own += *v * *v;
        }
        let det = xx * yy - xy * xy;
        if det < 1e-12 {
            return None;
        }
        d = d.map(|v| v * k);
        let to = [on(q[0]), on(q[1])];
        let mut there = vec![0.0f32; patch.len()];
        for _ in 0..12 {
            for (t, (at, ..)) in there.iter_mut().zip(&patch) {
                *t = pb.sample(to[0] + d[0] + at[0], to[1] + d[1] + at[1]);
            }
            let mean = there.iter().sum::<f32>() / n;
            let (mut both, mut other) = (0.0f32, 1e-12f32);
            for (t, (_, v, _)) in there.iter_mut().zip(&patch) {
                *t -= mean;
                both += *t * v;
                other += *t * *t;
            }
            likeness = both / (own * other).sqrt();
            let gain = (both / own).clamp(0.3, 3.0);
            let (mut ex, mut ey) = (0.0f32, 0.0f32);
            for (t, (_, v, g)) in there.iter().zip(&patch) {
                let e = v - t / gain;
                ex += e * g[0];
                ey += e * g[1];
            }
            let step = [(yy * ex - xy * ey) / det, (xx * ey - xy * ex) / det];
            d = [d[0] + step[0], d[1] + step[1]];
            if step[0].hypot(step[1]) < 0.005 {
                break;
            }
        }
        d = d.map(|v| v / k);
    }
    let limit = 6.0 * (1 << (levels - 1)) as f32;
    (d[0].hypot(d[1]) < limit && likeness > 0.7).then(|| [q[0] + d[0], q[1] + d[1]])
}

/// Shift that best aligns the whole region, from coarse to fine.
fn by_region(a: &Pyramid, b: &Pyramid, inside: &impl Fn(f32, f32) -> bool) -> Option<(Mat3, f32)> {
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
    (confidence > 0.5 && shift.iter().all(|v| v.is_finite())).then(|| {
        let [x, y] = shift.map(f64::from);
        ([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]], confidence)
    })
}

/// The movement between two frames, and the fraction of features that agree with it.
fn by_features(
    a: &Pyramid,
    b: &Pyramid,
    inside: &(impl Fn(f32, f32) -> bool + Sync),
    perspective: bool,
) -> Option<(Mat3, f32)> {
    let pairs: Vec<([f32; 2], [f32; 2])> = corners(&a.levels[0], inside)
        .into_par_iter()
        .filter_map(|p| {
            let q = follow(a, b, p)?;
            // A feature that does not track back to its origin is unreliable.
            let r = follow(b, a, q)?;
            ((r[0] - p[0]).hypot(r[1] - p[1]) < 1.0).then_some((p, q))
        })
        .collect();
    let (m, agree) = plane_between(&pairs, perspective)?;
    Some((m, agree as f32 / pairs.len() as f32))
}

/// The small movement of a plane that takes the first positions to the second ones,
/// and how many pairs agree with it.
fn plane_between(pairs: &[([f32; 2], [f32; 2])], perspective: bool) -> Option<(Mat3, usize)> {
    // How much a plane is expected to stretch and to tilt from frame to frame, at one
    // radius from its middle. Only few, crowded or blurred features are held back.
    const STRETCH: f64 = 0.02;
    const TILT: f64 = 0.004;
    // Pixels by which good features are off, at least.
    const NOISE: f32 = 0.06;
    let mut kept = pairs.to_vec();
    let mut fit = similarity(&kept)?;
    for _ in 0..5 {
        let error = |f: &[f32; 4], (p, q): &([f32; 2], [f32; 2])| {
            let x = f[0] * p[0] - f[1] * p[1] + f[2];
            let y = f[1] * p[0] + f[0] * p[1] + f[3];
            (x - q[0]).hypot(y - q[1])
        };
        let mut e: Vec<f32> = kept.iter().map(|p| error(&fit, p)).collect();
        let mid = e.len() / 2;
        let median = *e.select_nth_unstable_by(mid, f32::total_cmp).1;
        let limit = (median * 2.5).max(0.3);
        let next: Vec<_> = (kept.iter().copied())
            .filter(|p| error(&fit, p) <= limit)
            .collect();
        if next.len() == kept.len() || next.len() < 3 {
            break;
        }
        kept = next;
        fit = similarity(&kept)?;
    }
    if kept.len() < 3 {
        return None;
    }
    let [c, s, tx, ty] = fit.map(f64::from);
    let plain = [[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]];
    if !perspective || kept.len() < 8 {
        return Some((plain, kept.len()));
    }
    // Positions around the middle, in radii.
    let n = kept.len() as f64;
    let middle: [f64; 2] = [0, 1].map(|k| kept.iter().map(|p| p.0[k] as f64).sum::<f64>() / n);
    let spread = kept
        .iter()
        .map(|(p, _)| (p[0] as f64 - middle[0]).powi(2) + (p[1] as f64 - middle[1]).powi(2));
    let radius = (spread.sum::<f64>() / n).sqrt().max(1.0);
    let norm = [
        [1.0 / radius, 0.0, -middle[0] / radius],
        [0.0, 1.0 / radius, -middle[1] / radius],
        [0.0, 0.0, 1.0],
    ];
    let whole = inverse(&norm);
    let start = mul(&norm, &mul(&plain, &whole));
    let mut v = [
        start[0][2],
        start[1][2],
        start[0][0],
        start[1][0],
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let mut noise = NOISE as f64 * 3.0 / radius;
    let normal = |p: [f32; 2]| [0, 1].map(|k| (p[k] as f64 - middle[k]) / radius);
    // Every pair again: those far from the middle fit a similarity worst.
    let all: Vec<_> = pairs
        .iter()
        .map(|(p, q)| (normal(*p), normal(*q)))
        .collect();
    let off = |m: &Mat3, (p, q): &([f64; 2], [f64; 2])| {
        let [x, y, w] = mul_vec(m, [p[0], p[1], 1.0]);
        [q[0] - x / w, q[1] - y / w]
    };
    for _ in 0..12 {
        let m = plane_of(&v);
        let mut a = [[0.0f64; 9]; 8];
        for pair in &all {
            let ([x, y], e) = (pair.0, off(&m, pair));
            // Tukey's weight: pairs far off do not count at all.
            let r = (e[0] * e[0] + e[1] * e[1]) / (noise * 4.7).powi(2);
            if r >= 1.0 {
                continue;
            }
            let weight = (1.0 - r).powi(2);
            let [px, py, w] = mul_vec(&m, [x, y, 1.0]);
            let (px, py) = (px / w, py / w);
            let rows = [
                [1.0, 0.0, x, -y, x, y, -px * x, -px * y].map(|d| d / w),
                [0.0, 1.0, y, x, -y, x, -py * x, -py * y].map(|d| d / w),
            ];
            for (row, e) in rows.iter().zip(e) {
                for i in 0..8 {
                    for j in 0..8 {
                        a[i][j] += weight * row[i] * row[j];
                    }
                    a[i][8] += weight * row[i] * e;
                }
            }
        }
        for i in 4..8 {
            let hold = (noise / if i < 6 { STRETCH } else { TILT }).powi(2);
            a[i][i] += hold;
            a[i][8] -= hold * v[i];
        }
        let step = solve(a)?;
        (0..8).for_each(|i| v[i] += step[i]);
        let m = plane_of(&v);
        let mut e: Vec<f64> = (all.iter())
            .map(|p| off(&m, p))
            .map(|e| e[0].hypot(e[1]))
            .collect();
        let mid = e.len() / 2;
        let median = *e.select_nth_unstable_by(mid, f64::total_cmp).1;
        noise = (median * 1.2).clamp(NOISE as f64 / radius, 1.0 / radius);
        if step.iter().all(|s| s.abs() < 1e-7) {
            break;
        }
    }
    let m = plane_of(&v);
    let agree = (all.iter())
        .map(|p| off(&m, p))
        .filter(|e| e[0].hypot(e[1]) < noise * 4.7)
        .count();
    let bend = v[4..].iter().fold(0.0f64, |a, b| a.max(b.abs()));
    if agree < 8 || bend.is_nan() || bend >= 0.5 {
        return Some((plain, kept.len()));
    }
    Some((mul(&whole, &mul(&m, &norm)), agree))
}

/// Eight equations by elimination, the right side in the last column.
fn solve(mut a: [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for i in 0..8 {
        let best = (i..8).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs()))?;
        a.swap(i, best);
        if a[i][i].abs() < 1e-14 {
            return None;
        }
        let top = a[i];
        for (k, row) in a.iter_mut().enumerate() {
            if k != i {
                let f = row[i] / top[i];
                (i..9).for_each(|j| row[j] -= f * top[j]);
            }
        }
    }
    Some(std::array::from_fn(|i| a[i][8] / a[i][i]))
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

    /// A textured plane that turns away from the camera while it moves, comes closer
    /// and gets darker: the features of the first frame must stay in place.
    #[test]
    fn follows_a_plane_in_perspective() {
        let (w, h) = (480, 320);
        let fine = |x: f32, y: f32| {
            texture(x * 1.7, y * 1.7) + 0.12 * (x * 0.9 + 0.4 * y).sin() * (y * 0.8 - 0.3 * x).cos()
        };
        // Camera at a distance of 500 pixels.
        let plane = |t: f32| -> Mat3 {
            let turn = |a: f32| (a as f64).to_radians().sin_cos();
            let ((sy, cy), (sx, cx)) = (turn(55.0 * t), turn(-20.0 * t));
            let far = 500.0;
            let near = 1.0 - 0.15 * t as f64;
            let m = [
                [cy * far, 0.0, 30.0 * t as f64 * far],
                [sx * sy * far, cx * far, -12.0 * t as f64 * far],
                [-cx * sy, sx, far * near],
            ];
            let shift = |x: f64, y: f64| [[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]];
            let m = mul(&shift(240.0, 160.0), &mul(&m, &shift(-240.0, -160.0)));
            m.map(|r| r.map(|v| v / m[2][2]))
        };
        let frame = |t: f32| {
            let back = inverse(&plane(t));
            Image::from_fn(w, h, |x, y| {
                let [u, v] = map(&back, [x as f32, y as f32]).unwrap_or([1e4; 2]);
                // The plane ends, and something else is behind it.
                let v = if (u - 240.0).abs() < 110.0 && (v - 160.0).abs() < 90.0 {
                    fine(u, v) * (1.0 - 0.3 * t)
                } else {
                    texture(x as f32 * 0.8 + 40.0, y as f32 * 1.1)
                };
                [v, v, v, 1.0]
            })
        };
        let region = |x: f32, y: f32| (x - 240.0).abs() < 100.0 && (y - 160.0).abs() < 80.0;
        let steps = 50;
        let worst = |perspective: bool| {
            let mut f = Follower::new(&frame(0.0), region, perspective);
            let mut worst = 0.0f32;
            for i in 1..=steps {
                let t = i as f32 / steps as f32;
                let found = f.follow(&frame(t)).unwrap();
                for p in [[140.0, 80.0], [340.0, 80.0], [340.0, 240.0], [140.0, 240.0]] {
                    let [a, b] = [&found.plane, &plane(t)].map(|m| map(m, p).unwrap());
                    worst = worst.max((a[0] - b[0]).hypot(a[1] - b[1]));
                }
            }
            worst
        };
        let (with, without) = (worst(true), worst(false));
        assert!(with < 1.0, "off by {with} pixels");
        assert!(without > 20.0, "{without}");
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
