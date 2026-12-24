//! Light from all around, prepared for surfaces of every roughness.

use std::f32::consts::{PI, TAU};

use crispen_core::Image;
use glam::{Vec2, Vec3};
use rayon::prelude::*;

/// Size of the sharpest level. Each further one is half as large and belongs to a
/// surface that much rougher.
const SIZE: [usize; 2] = [1024, 512];
pub(crate) const LEVELS: usize = 6;
const SAMPLES: usize = 64;
/// Side of the table of [`mirror_shares`].
pub(crate) const SHARES: usize = 64;

/// Equirectangular color in linear Rec.709.
#[derive(Clone)]
struct Level {
    size: [usize; 2],
    pixels: Vec<Vec3>,
}

pub(crate) struct Surroundings {
    levels: Vec<Level>,
    /// Light that a matte surface returns, by direction: factors of 1, y, z, x,
    /// xy, yz, 3z²−1, xz and x²−y².
    pub matte: [Vec3; 9],
}

fn direction(uv: Vec2) -> Vec3 {
    let (sin, cos) = ((uv.x - 0.5) * TAU).sin_cos();
    let (down, up) = (uv.y * PI).sin_cos();
    Vec3::new(sin * down, up, -cos * down)
}

fn position(d: Vec3) -> Vec2 {
    Vec2::new(
        d.x.atan2(-d.z) / TAU + 0.5,
        d.y.clamp(-1.0, 1.0).acos() / PI,
    )
}

impl Level {
    fn from_fn(size: [usize; 2], f: impl Fn(Vec2) -> Vec3 + Sync) -> Self {
        let [w, h] = size;
        let at = |i: usize| {
            Vec2::new(
                ((i % w) as f32 + 0.5) / w as f32,
                ((i / w) as f32 + 0.5) / h as f32,
            )
        };
        let pixels = (0..w * h).into_par_iter().map(|i| f(at(i))).collect();
        Self { size, pixels }
    }

    fn get(&self, uv: Vec2) -> Vec3 {
        let [w, h] = self.size;
        let p = uv * Vec2::new(w as f32, h as f32) - 0.5;
        let (i, f) = (p.floor(), p - p.floor());
        let load = |dx: i32, dy: i32| {
            let x = (i.x as i32 + dx).rem_euclid(w as i32) as usize;
            let y = (i.y as i32 + dy).clamp(0, h as i32 - 1) as usize;
            self.pixels[y * w + x]
        };
        let row = |dy| load(0, dy).lerp(load(1, dy), f.x);
        row(0).lerp(row(1), f.y)
    }

    fn halved(&self) -> Self {
        let size = self.size.map(|s| (s / 2).max(1));
        Self::from_fn(size, |uv| self.get(uv))
    }
}

impl Surroundings {
    /// A grey studio: bright above, dim below, with two large soft lights.
    pub fn studio() -> Self {
        Self::new(Level::from_fn(SIZE, |uv| {
            let d = direction(uv);
            let sky = if d.y > 0.0 {
                0.45 + 0.35 * d.y
            } else {
                0.45 + 0.25 * d.y.max(-1.0)
            };
            let soft = |toward: Vec3, size: f32| {
                let near = d.dot(toward.normalize());
                ((near - size) / (1.0 - size) * 3.0).clamp(0.0, 1.0)
            };
            let left = soft(Vec3::new(-1.0, 0.8, 0.6), 0.93) * 3.0;
            let right = soft(Vec3::new(1.0, 0.35, 0.5), 0.96) * 1.5;
            Vec3::splat(sky + left + right)
        }))
    }

    /// From an equirectangular picture in linear Rec.709.
    pub fn from_picture(i: &Image) -> Self {
        let mut picture = Level {
            size: [i.width as usize, i.height as usize],
            pixels: i
                .pixels
                .iter()
                .map(|p| {
                    let v = Vec3::new(p[0], p[1], p[2]);
                    if v.is_finite() {
                        v.clamp(Vec3::ZERO, Vec3::splat(1e4))
                    } else {
                        Vec3::ZERO
                    }
                })
                .collect(),
        };
        while picture.size[0] >= SIZE[0] * 2 {
            picture = picture.halved();
        }
        Self::new(Level::from_fn(SIZE, |uv| picture.get(uv)))
    }

    fn new(sharp: Level) -> Self {
        let mut smaller = vec![sharp];
        while smaller.last().is_some_and(|l| l.size[1] > 4) {
            let next = smaller.last().expect("not empty").halved();
            smaller.push(next);
        }
        let matte = matte(&smaller[3]);
        let mut levels = vec![smaller[0].clone()];
        for i in 1..LEVELS {
            let size = SIZE.map(|s| s >> i);
            let rough = i as f32 / (LEVELS - 1) as f32;
            levels.push(blurred(&smaller, size, rough));
        }
        Self { levels, matte }
    }

    /// Size and half-float RGBA pixels of each level.
    pub fn levels(&self) -> impl Iterator<Item = ([usize; 2], Vec<[half::f16; 4]>)> + '_ {
        self.levels.iter().map(|l| {
            let pack = |v: &Vec3| [v.x, v.y, v.z, 1.0].map(half::f16::from_f32);
            (l.size, l.pixels.iter().map(pack).collect())
        })
    }
}

/// What a surface of this roughness mirrors when seen from straight above.
fn blurred(smaller: &[Level], size: [usize; 2], rough: f32) -> Level {
    let a2 = (rough * rough).powi(2);
    let texel = 4.0 * PI / (SIZE[0] * SIZE[1]) as f32;
    // Directions around +Z with their weight and the level to read them from.
    let samples: Vec<(Vec3, usize)> = (0..SAMPLES)
        .filter_map(|i| {
            let u = (i as f32 + 0.5) / SAMPLES as f32;
            let turn = i as f32 * 2.399_963;
            let cos = ((1.0 - u) / (1.0 + (a2 - 1.0) * u)).sqrt();
            let sin = (1.0 - cos * cos).max(0.0).sqrt();
            let half = Vec3::new(sin * turn.cos(), sin * turn.sin(), cos);
            let light = half * 2.0 * cos - Vec3::Z;
            let density = a2 / (PI * (cos * cos * (a2 - 1.0) + 1.0).powi(2)) / 4.0;
            let covers = 1.0 / (SAMPLES as f32 * density.max(1e-9));
            let level = (0.5 * (covers / texel).log2() + 1.0).max(0.0) as usize;
            (light.z > 0.0).then_some((light, level.min(smaller.len() - 1)))
        })
        .collect();
    Level::from_fn(size, |uv| {
        let n = direction(uv);
        let (t, b) = n.any_orthonormal_pair();
        let (mut sum, mut total) = (Vec3::ZERO, 0.0);
        for (l, level) in &samples {
            let d = t * l.x + b * l.y + n * l.z;
            sum += smaller[*level].get(position(d)) * l.z;
            total += l.z;
        }
        sum / total
    })
}

/// How much of the light from all around a surface mirrors, by the cosine of the
/// view (across) and the roughness (down): a factor for F0, and what is added.
pub(crate) fn mirror_shares() -> Vec<[half::f16; 2]> {
    const COUNT: u32 = 1024;
    let last = (SHARES - 1) as f32;
    let share = |i: usize| {
        let nv = ((i % SHARES) as f32 / last).max(1e-3);
        let rough = ((i / SHARES) as f32 / last).max(0.045);
        let v = Vec3::new((1.0 - nv * nv).sqrt(), 0.0, nv);
        let a = rough * rough;
        let a2 = a * a;
        let slope = |c: f32| (c * c * (1.0 - a2) + a2).sqrt();
        let mut sum = Vec2::ZERO;
        for n in 0..COUNT {
            let turn = n.reverse_bits() as f32 / (u32::MAX as f32 + 1.0) * TAU;
            let u = (n as f32 + 0.5) / COUNT as f32;
            let nh = ((1.0 - u) / (1.0 + (a2 - 1.0) * u)).sqrt();
            let side = (1.0 - nh * nh).max(0.0).sqrt();
            let h = Vec3::new(side * turn.cos(), side * turn.sin(), nh);
            let vh = v.dot(h).max(0.0);
            let nl = 2.0 * vh * h.z - v.z;
            if nl > 0.0 {
                let hides = 0.5 / (nl * slope(nv) + nv * slope(nl));
                let w = 4.0 * hides * nl * vh / nh;
                let edge = (1.0 - vh).powi(5);
                sum += Vec2::new(1.0 - edge, edge) * w;
            }
        }
        (sum / COUNT as f32).to_array().map(half::f16::from_f32)
    };
    (0..SHARES * SHARES).into_par_iter().map(share).collect()
}

/// Spherical harmonics of the light, folded with the cosine law, over π.
fn matte(l: &Level) -> [Vec3; 9] {
    let [w, h] = l.size;
    let mut sum = [Vec3::ZERO; 9];
    for (i, c) in l.pixels.iter().enumerate() {
        let v = ((i / w) as f32 + 0.5) / h as f32;
        let d = direction(Vec2::new(((i % w) as f32 + 0.5) / w as f32, v));
        let area = (v * PI).sin() * (TAU / w as f32) * (PI / h as f32);
        for (s, b) in sum.iter_mut().zip(basis(d)) {
            *s += *c * b * area;
        }
    }
    // Squares of the basis' constants, times the cosine lobe's 1, 2/3 and 1/4.
    let k = [
        0.079_577_47,
        0.238_732_41 * 2.0 / 3.0,
        0.238_732_41 * 2.0 / 3.0,
        0.238_732_41 * 2.0 / 3.0,
        1.193_662_1 / 4.0,
        1.193_662_1 / 4.0,
        0.099_471_84 / 4.0,
        1.193_662_1 / 4.0,
        0.298_415_52 / 4.0,
    ];
    std::array::from_fn(|i| sum[i] * k[i])
}

fn basis(d: Vec3) -> [f32; 9] {
    [
        1.0,
        d.y,
        d.z,
        d.x,
        d.x * d.y,
        d.y * d.z,
        3.0 * d.z * d.z - 1.0,
        d.x * d.z,
        d.x * d.x - d.y * d.y,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_light_stays_even() {
        let s = Surroundings::from_picture(&Image::from_fn(64, 32, |_, _| [0.5, 1.0, 2.0, 1.0]));
        let want = Vec3::new(0.5, 1.0, 2.0);
        for l in &s.levels {
            assert!(l.pixels.iter().all(|p| p.distance(want) < 0.01));
        }
        for d in [Vec3::X, -Vec3::Y, Vec3::new(0.6, 0.0, -0.8)] {
            let got: Vec3 = s.matte.iter().zip(basis(d)).map(|(c, b)| *c * b).sum();
            assert!(got.distance(want) < 0.01, "{d}: {got}");
        }
    }

    #[test]
    fn a_matte_surface_gathers_light_by_the_cosine() {
        // Light only from above: a surface facing it gets all of it, one facing
        // sideways half, one facing down none.
        let sky = |_, y| if y < 16 { [1.0; 4] } else { [0.0; 4] };
        let s = Surroundings::from_picture(&Image::from_fn(64, 32, sky));
        for (d, want) in [(Vec3::Y, 1.0), (Vec3::X, 0.5), (-Vec3::Y, 0.0)] {
            let got: Vec3 = s.matte.iter().zip(basis(d)).map(|(c, b)| *c * b).sum();
            assert!((got.x - want).abs() < 0.07, "{d}: {got}");
        }
    }

    #[test]
    fn directions_and_positions_agree() {
        for uv in [
            Vec2::new(0.1, 0.3),
            Vec2::new(0.5, 0.5),
            Vec2::new(0.9, 0.8),
        ] {
            assert!(position(direction(uv)).distance(uv) < 1e-5);
        }
        assert!(direction(Vec2::splat(0.5)).distance(-Vec3::Z) < 1e-6);
    }
}
