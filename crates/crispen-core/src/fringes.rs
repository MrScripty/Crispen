//! Measures how far a lens spreads red and blue apart from green towards the corners.
//!
//! In many small blocks it is measured how far red, or blue, has to move along the line from
//! the middle of the picture to fit green best, whatever the color of things. The lens is then
//! what most blocks agree on.

use rayon::prelude::*;

use crate::Lens;
use crate::image::Image;

/// How far an amount of 1 moves a color, as a share of the distance from the middle.
pub(crate) const REACH: f32 = 0.005;
/// Blocks along the height of the picture.
const ROWS: u32 = 30;
/// Each size of the picture starts from what the smaller one has shown.
const SHRINK: [u32; 3] = [4, 2, 1];
/// No block is trusted to be more exact than this, in pixels.
const FINEST: f64 = 0.05;

#[derive(Clone, Copy)]
struct Block {
    /// From the middle outward.
    way: [f64; 2],
    far: f64,
    /// Measured movement in pixels, and how sure it is.
    by: f64,
    error: f64,
}

/// What moves a color, in units of [`REACH`]: evenly, towards the corners, and the whole plane
/// by pixels.
#[derive(Clone, Copy, Default)]
struct Fit {
    amount: f64,
    edge: f64,
    shift: [f64; 2],
}

/// Collects what one or more pictures of a lens show.
#[derive(Default)]
pub struct Search {
    size: [u32; 2],
    blocks: [Vec<Block>; 2],
}

/// `[amount, edge]` for red and blue, as in [`Lens`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Found {
    pub red: [f32; 2],
    pub blue: [f32; 2],
    /// How many pixels the worst of them moves in the corners.
    pub pixels: f32,
}

impl Found {
    pub fn apply(&self, lens: &mut Lens) {
        [lens.red_fringe, lens.red_edge] = self.red;
        [lens.blue_fringe, lens.blue_edge] = self.blue;
    }
}

/// Green, and red or blue, of a smaller picture, slightly softened against noise.
struct Planes {
    size: [usize; 2],
    values: Vec<[f32; 3]>,
}

impl Planes {
    fn new(src: &Image, shrink: u32) -> Self {
        let (w, h) = (
            (src.width / shrink) as usize,
            (src.height / shrink) as usize,
        );
        let small: Vec<[f32; 3]> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let mut sum = [0.0; 3];
                for k in 0..shrink * shrink {
                    let x = (i % w) as u32 * shrink + k % shrink;
                    let p = src.at(x, (i / w) as u32 * shrink + k / shrink);
                    (0..3).for_each(|c| sum[c] += p[c]);
                }
                sum.map(|v| v / (shrink * shrink) as f32)
            })
            .collect();
        let values = (0..w * h).into_par_iter().map(|i| {
            let (x, y) = (i % w, i / w);
            let mut sum = [0.0; 3];
            for (b, v) in [y.saturating_sub(1), y, (y + 1).min(h - 1)]
                .into_iter()
                .zip([1.0, 2.0, 1.0])
            {
                for (a, u) in [x.saturating_sub(1), x, (x + 1).min(w - 1)]
                    .into_iter()
                    .zip([1.0, 2.0, 1.0])
                {
                    let p = small[b * w + a];
                    (0..3).for_each(|c| sum[c] += p[c] * u * v / 16.0);
                }
            }
            sum
        });
        Self {
            size: [w, h],
            values: values.collect(),
        }
    }

    /// Between pixels, whose centers are at whole numbers here.
    fn at(&self, channel: usize, x: f64, y: f64) -> f64 {
        let [w, h] = self.size;
        let x = x.clamp(0.0, (w - 1) as f64);
        let y = y.clamp(0.0, (h - 1) as f64);
        let (i, j) = ((x as usize).min(w - 2), (y as usize).min(h - 2));
        let (u, v) = (x - i as f64, y - j as f64);
        let p = |a: usize, b: usize| f64::from(self.values[(j + b) * w + i + a][channel]);
        (p(0, 0) * (1.0 - u) + p(1, 0) * u) * (1.0 - v) + (p(0, 1) * (1.0 - u) + p(1, 1) * u) * v
    }

    /// How far `channel` has to move in the block around `center` to fit green.
    fn measure(
        &self,
        channel: usize,
        center: [f64; 2],
        half: i32,
        from: &Fit,
        shrink: f64,
    ) -> Option<Block> {
        let middle = self.size.map(|s| (s as f64 - 1.0) / 2.0);
        let out = [center[0] - middle[0], center[1] - middle[1]];
        let distance = out[0].hypot(out[1]);
        let corner = middle[0].hypot(middle[1]);
        if distance < 0.15 * corner {
            return None;
        }
        let way = out.map(|v| v / distance);
        let far = (distance / corner).powi(2);
        // Large blocks are seen in full by every second pixel, in turns.
        let skip = if half > 12 { 2 } else { 1 };
        let places = (-half..=half).flat_map(|j| {
            let first = -half + j.rem_euclid(skip);
            (first..=half).step_by(skip as usize).map(move |i| (i, j))
        });
        let green: Vec<f64> = places
            .clone()
            .map(|(i, j)| self.at(1, center[0] + f64::from(i), center[1] + f64::from(j)))
            .collect();
        let n = green.len() as f64;
        let mean = green.iter().sum::<f64>() / n;
        let gg: f64 = green.iter().map(|g| (g - mean).powi(2)).sum();
        if gg / n < 1e-4 {
            return None;
        }
        let start = from.at(way, distance, far, shrink);
        let mut by = start;
        let mut error = f64::INFINITY;
        for _ in 0..8 {
            let (mut r, mut d) = (
                Vec::with_capacity(green.len()),
                Vec::with_capacity(green.len()),
            );
            for (i, j) in places.clone() {
                let at = |by: f64| {
                    self.at(
                        channel,
                        center[0] + f64::from(i) + way[0] * by,
                        center[1] + f64::from(j) + way[1] * by,
                    )
                };
                r.push(at(by));
                d.push(at(by + 0.5) - at(by - 0.5));
            }
            let [mr, md] = [&r, &d].map(|v| v.iter().sum::<f64>() / n);
            let (mut rr, mut dd, mut rd, mut rg, mut dg) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for ((r, d), g) in r.iter().zip(&d).zip(&green) {
                let (r, d, g) = (r - mr, d - md, g - mean);
                rr += r * r;
                dd += d * d;
                rd += r * d;
                rg += r * g;
                dg += d * g;
            }
            // Least squares of r + step·d = gain·g.
            let own = dd - dg * dg / gg;
            if own < 1e-3 * dd || rr <= 0.0 || rg <= 0.0 {
                return None;
            }
            let step = (rg * dg / gg - rd) / own;
            let rest = rr - rg * rg / gg - own * step * step;
            if rest > 0.15 * rr {
                // Things of another color, whose edges do not match.
                error = f64::INFINITY;
            } else {
                error = (rest.max(0.0) / n / own).sqrt();
            }
            by += step.clamp(-1.0, 1.0);
            if (by - start).abs() > 4.0 {
                return None;
            }
            if step.abs() < 5e-3 {
                break;
            }
        }
        error.is_finite().then(|| Block {
            way,
            far,
            by: by * shrink,
            error: (error * shrink).hypot(FINEST),
        })
    }
}

impl Fit {
    /// The movement of a block in pixels of a picture that is `shrink` times smaller.
    fn at(&self, way: [f64; 2], distance: f64, far: f64, shrink: f64) -> f64 {
        let whole = self.shift[0] * way[0] + self.shift[1] * way[1];
        whole / shrink - distance * f64::from(REACH) * (self.amount + self.edge * far)
    }
}

/// Solves four equations; those without an answer give 0.
fn solve(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> [f64; 4] {
    for i in 0..4 {
        let best = (i..4)
            .max_by(|&p, &q| a[p][i].abs().total_cmp(&a[q][i].abs()))
            .unwrap_or(i);
        a.swap(i, best);
        b.swap(i, best);
        if a[i][i].abs() < 1e-12 {
            return [0.0; 4];
        }
        for j in 0..4 {
            if j != i {
                let k = a[j][i] / a[i][i];
                for c in i..4 {
                    a[j][c] -= k * a[i][c];
                }
                b[j] -= k * b[i];
            }
        }
    }
    std::array::from_fn(|i| b[i] / a[i][i])
}

/// What most blocks agree on, and how unsure the movement in the corners is, in pixels.
fn agree(blocks: &[Block], corner: f64, edges: bool) -> (Fit, f64) {
    let row = |b: &Block| {
        let k = -b.far.sqrt() * corner * f64::from(REACH);
        [k, if edges { k * b.far } else { 0.0 }, b.way[0], b.way[1]]
    };
    let mut x = [0.0; 4];
    let mut spread = f64::INFINITY;
    let mut inverse = [0.0; 4];
    let last = -corner * f64::from(REACH);
    let ends = [last, if edges { last } else { 0.0 }, 0.0, 0.0];
    for _ in 0..25 {
        let off = |b: &Block| {
            let r = row(b);
            (b.by - (0..4).map(|i| r[i] * x[i]).sum::<f64>()) / b.error
        };
        let mut a = [[0.0; 4]; 4];
        let mut y = [0.0; 4];
        for b in blocks {
            let t = off(b) / (4.7 * spread);
            let w = if t.abs() < 1.0 {
                (1.0 - t * t).powi(2)
            } else {
                0.0
            } / (b.error * b.error);
            let r = row(b);
            for i in 0..4 {
                for j in 0..4 {
                    a[i][j] += w * r[i] * r[j];
                }
                y[i] += w * r[i] * b.by;
            }
        }
        // Few blocks say little about a shift of the whole plane, which is rare.
        a[2][2] += 1.0;
        a[3][3] += 1.0;
        if !edges {
            a[1][1] += 1.0;
        }
        x = solve(a, y);
        inverse = solve(a, ends);
        let mut all: Vec<f64> = blocks.iter().map(|b| off_by(b, row(b), &x)).collect();
        all.sort_by(f64::total_cmp);
        spread = (1.48 * all[all.len() / 2]).max(1.0);
    }
    let variance: f64 = (0..4).map(|i| ends[i] * inverse[i]).sum();
    let fit = Fit {
        amount: x[0],
        edge: x[1],
        shift: [x[2], x[3]],
    };
    (fit, spread * variance.max(0.0).sqrt())
}

fn off_by(b: &Block, row: [f64; 4], x: &[f64; 4]) -> f64 {
    ((b.by - (0..4).map(|i| row[i] * x[i]).sum::<f64>()) / b.error).abs()
}

impl Search {
    /// Look at a picture as the camera recorded it, encoded so that equal steps look about
    /// equal. All have to be of the same size.
    pub fn add(&mut self, picture: &Image) {
        let size = [picture.width, picture.height];
        if size.iter().any(|&s| s < 128) || self.size != [0; 2] && self.size != size {
            return;
        }
        self.size = size;
        let corner = f64::from(size[0]).hypot(f64::from(size[1])) / 2.0;
        let mut fits = [Fit::default(); 2];
        for shrink in SHRINK {
            let planes = Planes::new(picture, shrink);
            let [w, h] = planes.size;
            let step = (size[1] / ROWS / shrink).max(8) as usize;
            let centers: Vec<[f64; 2]> = (step / 2..h)
                .step_by(step)
                .flat_map(|y| {
                    (step / 2..w)
                        .step_by(step)
                        .map(move |x| [x as f64, y as f64])
                })
                .collect();
            for (c, fit) in [0, 2].into_iter().zip(0..2) {
                let from = fits[fit];
                let half = (step / 2) as i32;
                let found = centers
                    .par_iter()
                    .filter_map(|&at| planes.measure(c, at, half, &from, f64::from(shrink)));
                let blocks: Vec<Block> = found.collect();
                if blocks.len() >= 12 {
                    fits[fit] = agree(&blocks, corner, false).0;
                }
                if shrink == 1 {
                    self.blocks[fit].extend(blocks);
                }
            }
        }
    }

    /// The correction, or `None` if the pictures do not show enough.
    pub fn found(&self) -> Option<Found> {
        let corner = f64::from(self.size[0]).hypot(f64::from(self.size[1])) / 2.0;
        let mut pixels = 0.0f64;
        let mut one = |blocks: &[Block]| {
            if blocks.len() < 30 {
                return None;
            }
            let (mut fit, mut unsure) = agree(blocks, corner, false);
            let (curved, more) = agree(blocks, corner, true);
            // Only a lens that clearly needs it gets the second number.
            let cost = |f: &Fit| -> f64 {
                let off =
                    |b: &Block| (b.by - f.at(b.way, b.far.sqrt() * corner, b.far, 1.0)) / b.error;
                blocks.iter().map(|b| off(b).powi(2).min(9.0)).sum()
            };
            if more < 0.5 && cost(&curved) < 0.97 * cost(&fit) - 10.0 {
                (fit, unsure) = (curved, more);
            }
            if unsure > 0.5 {
                return None;
            }
            let ends = (fit.amount + fit.edge) * corner * f64::from(REACH);
            let most = ends
                .abs()
                .max((fit.amount * corner * f64::from(REACH)).abs() * 0.5);
            if most < (3.0 * unsure).max(0.05) {
                return Some([0.0; 2]);
            }
            pixels = pixels.max(most);
            Some([fit.amount, fit.edge].map(|v| (v as f32).clamp(-1.0, 1.0)))
        };
        let (red, blue) = (one(&self.blocks[0])?, one(&self.blocks[1])?);
        Some(Found {
            red,
            blue,
            pixels: pixels as f32,
        })
    }
}
