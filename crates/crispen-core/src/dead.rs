//! Finding the pixels of a camera's sensor that always show the same.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::Image;

/// A place where the sensor shows nothing useful, in pixels of the recorded picture.
/// Written as `[x, y, reach]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "[u32; 3]", into = "[u32; 3]")]
pub struct DeadPixel {
    pub at: [u32; 2],
    /// How many pixels around it are wrong as well. Cameras spread the error when they
    /// work out colors, sharpen and compress.
    pub reach: u32,
}

impl From<[u32; 3]> for DeadPixel {
    fn from([x, y, reach]: [u32; 3]) -> Self {
        Self { at: [x, y], reach }
    }
}

impl From<DeadPixel> for [u32; 3] {
    fn from(p: DeadPixel) -> Self {
        [p.at[0], p.at[1], p.reach]
    }
}

impl DeadPixel {
    /// The farthest that an error reaches.
    pub const MOST: u32 = 8;
    /// As many are repaired in a clip.
    pub const COUNT: usize = 1000;

    /// Whether the places of two overlap or nearly touch.
    pub fn meets(&self, other: &Self) -> bool {
        let far = [0, 1].map(|k| self.at[k].abs_diff(other.at[k]));
        far[0].max(far[1]) <= self.reach + other.reach + 1
    }
}

/// What a search found.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Found {
    pub pixels: Vec<DeadPixel>,
    /// The camera saw something else from frame to frame. If not, small things in the
    /// scene look the same as dead pixels.
    pub moves: bool,
}

/// Errors reach this far at most; what is larger is something else.
const LARGEST: i32 = 6;
/// Half of the side of the pictures that are cut out around each candidate.
const AROUND: i32 = 12;
/// More than this is no broken sensor but a wrong guess.
const CANDIDATES: usize = 4000;

/// Compares frames from all over a clip, one at a time. They have to be as large as they
/// were recorded, and encoded as people see them, not linear.
pub struct Search {
    frames: usize,
    seen: usize,
    size: [u32; 2],
    /// How often each pixel was clearly brighter and darker than its surroundings.
    votes: Vec<[u8; 2]>,
    small: Vec<Vec<f32>>,
    /// What is suspected after all frames were seen once, and how it looked in each of
    /// them when seen again.
    places: Vec<[u32; 2]>,
    cuts: Vec<Vec<Vec<[f32; 3]>>>,
}

impl Search {
    /// Up to 255 frames are compared.
    pub fn new(frames: usize) -> Self {
        Self {
            frames: frames.min(255),
            seen: 0,
            size: [0; 2],
            votes: Vec::new(),
            small: Vec::new(),
            places: Vec::new(),
            cuts: Vec::new(),
        }
    }

    /// Which of the frames is needed next, or `None` when the search is done.
    pub fn next(&self) -> Option<usize> {
        let again = if self.places.is_empty() { 1 } else { 2 };
        (self.seen < again * self.frames).then(|| self.seen % self.frames)
    }

    /// Look at the frame that [`Search::next`] named.
    pub fn add(&mut self, picture: &Image) {
        let size = [picture.width, picture.height];
        if self.seen == 0 {
            self.size = size;
            self.votes = vec![[0; 2]; picture.pixels.len()];
        }
        let fits = size == self.size && !picture.pixels.is_empty();
        if self.seen < self.frames && fits {
            self.vote(picture);
        } else if fits {
            for (c, at) in self.cuts.iter_mut().zip(&self.places) {
                c.push(cut(picture, *at));
            }
        }
        self.seen += 1;
        if self.seen == self.frames {
            self.suspect();
        }
    }

    fn vote(&mut self, picture: &Image) {
        let rows = self.votes.par_chunks_mut(self.size[0] as usize);
        rows.enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                let d = stands_out(picture, x as i32, y as i32);
                v[0] += u8::from(d > 0.0);
                v[1] += u8::from(d < 0.0);
            }
        });
        self.small.push(outline(picture));
    }

    fn suspect(&mut self) {
        let votes = std::mem::take(&mut self.votes);
        let (most, few) = (
            (self.frames * 3).div_ceil(5) as u8,
            (self.frames / 10) as u8,
        );
        let marked = |v: &[u8; 2]| v[0].max(v[1]) >= most.max(1) && v[0].min(v[1]) <= few;
        self.places = groups(&votes, self.size, marked);
        if self.places.len() > CANDIDATES {
            self.places.clear();
        }
        self.cuts = vec![Vec::new(); self.places.len()];
    }

    pub fn found(&self) -> Found {
        let pixels = self.places.iter().zip(&self.cuts);
        let pixels = pixels
            .filter(|(_, c)| !c.is_empty() && !belongs_to_scene(c))
            .filter_map(|(at, c)| {
                let reach = reach(c, 0.1)?;
                Some(DeadPixel { at: *at, reach })
            })
            .take(DeadPixel::COUNT)
            .collect();
        Found {
            pixels,
            moves: moves(&self.small),
        }
    }
}

/// What stands out most within `radius` pixels of a place, in one frame.
pub fn near(picture: &Image, at: [f32; 2], radius: u32) -> Option<DeadPixel> {
    let (r, [x, y]) = (radius as i32, at.map(|v| v.floor() as i32));
    let all = (-r..=r).flat_map(|j| (-r..=r).map(move |i| (x + i, y + j)));
    let (x, y, _) = all
        .filter(|&(x, y)| x >= 0 && y >= 0 && x < picture.width as i32 && y < picture.height as i32)
        .map(|(x, y)| (x, y, stands_out(picture, x, y).abs()))
        .filter(|f| f.2 > 0.0)
        .max_by(|a, b| a.2.total_cmp(&b.2))?;
    let at = [x as u32, y as u32];
    // One frame does not tell well what belongs to the scene.
    let reach = reach(&[cut(picture, at)], 0.3).unwrap_or(2);
    Some(DeadPixel { at, reach })
}

/// How far a pixel is brighter (above 0) or darker than everything around it, or 0 if it
/// is not clearly so.
fn stands_out(i: &Image, x: i32, y: i32) -> f32 {
    let v = i.clamped(x, y);
    let mut best = 0.0f32;
    for far in [3, 6] {
        let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
        for (dx, dy) in [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
        ] {
            let Some(o) = inside(i, x + dx * far, y + dy * far) else {
                continue;
            };
            for c in 0..3 {
                low[c] = low[c].min(o[c]);
                high[c] = high[c].max(o[c]);
            }
        }
        for c in 0..3 {
            let margin = 0.5 * (high[c] - low[c]) + 0.012;
            let d = (v[c] - high[c] - margin).max(0.0) + (v[c] - low[c] + margin).min(0.0);
            if d.abs() > best.abs() {
                best = d;
            }
        }
    }
    best
}

/// Places where pixels are marked: the middle of each group of them that is small and has
/// no other near it. Letters and logos are larger, or stand close together.
fn groups(votes: &[[u8; 2]], [w, h]: [u32; 2], marked: impl Fn(&[u8; 2]) -> bool) -> Vec<[u32; 2]> {
    const GAP: i32 = 2;
    const ALONE: i32 = 12;
    let (w, h) = (w as i32, h as i32);
    let mut left: std::collections::BTreeSet<(i32, i32)> = votes
        .iter()
        .enumerate()
        .filter(|(_, v)| marked(v))
        .map(|(i, _)| (i as i32 / w, i as i32 % w))
        .collect();
    // Much of the picture is no dead pixel.
    if left.len() > (w as usize * h as usize / 200).max(64) {
        return Vec::new();
    }
    let mut boxes: Vec<[i32; 4]> = Vec::new();
    while let Some(first) = left.pop_first() {
        let mut open = vec![first];
        let mut b = [first.1, first.0, first.1, first.0];
        while let Some((y, x)) = open.pop() {
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            for j in -GAP..=GAP {
                for i in -GAP..=GAP {
                    if left.remove(&(y + j, x + i)) {
                        open.push((y + j, x + i));
                    }
                }
            }
        }
        boxes.push(b);
    }
    // In order of their tops, so that only some have to be compared.
    boxes.sort_by_key(|b| b[1]);
    let mut crowded = vec![false; boxes.len()];
    let tallest = boxes.iter().map(|b| b[3] - b[1]).max().unwrap_or(0);
    for (i, a) in boxes.iter().enumerate() {
        for (j, b) in boxes.iter().enumerate().skip(i + 1) {
            if b[1] > a[1] + tallest + ALONE {
                break;
            }
            let apart = |k: usize| (a[k] - b[k + 2]).max(b[k] - a[k + 2]);
            if apart(0) <= ALONE && apart(1) <= ALONE {
                (crowded[i], crowded[j]) = (true, true);
            }
        }
    }
    let small = |b: &[i32; 4]| (b[2] - b[0]).max(b[3] - b[1]) <= 2 * LARGEST;
    let alone = boxes.iter().zip(crowded).filter(|(b, c)| !c && small(b));
    alone
        .map(|(b, _)| [(b[0] + b[2]) as u32 / 2, (b[1] + b[3]) as u32 / 2])
        .collect()
}

fn inside(i: &Image, x: i32, y: i32) -> Option<[f32; 4]> {
    let is = x >= 0 && y >= 0 && x < i.width as i32 && y < i.height as i32;
    is.then(|| i.at(x as u32, y as u32))
}

/// The surroundings of a place, not a number beyond the edges of the picture.
fn cut(i: &Image, at: [u32; 2]) -> Vec<[f32; 3]> {
    let [x, y] = at.map(|v| v as i32);
    let all = (-AROUND..=AROUND).flat_map(|j| (-AROUND..=AROUND).map(move |i| (i, j)));
    all.map(|(a, b)| inside(i, x + a, y + b).map_or([f32::NAN; 3], |v| [v[0], v[1], v[2]]))
        .collect()
}

/// Distance of each pixel in a cut from its middle.
fn distances() -> impl Iterator<Item = i32> {
    (-AROUND..=AROUND).flat_map(|j| (-AROUND..=AROUND).map(move |i: i32| i.abs().max(j.abs())))
}

/// How far the error reaches that all cuts of a place have in common. `None` if it does
/// not end, where it would be weaker than this part of its peak.
fn reach(cuts: &[Vec<[f32; 3]>], least: f64) -> Option<u32> {
    let mut rings = [[0.0f64; 3]; AROUND as usize + 1];
    for cut in cuts {
        let mut sums = [[0.0f64; 4]; AROUND as usize + 1];
        for (v, d) in cut.iter().zip(distances()).filter(|(v, _)| !v[0].is_nan()) {
            let s = &mut sums[d as usize];
            for c in 0..3 {
                s[c] += f64::from(v[c]);
            }
            s[3] += 1.0;
        }
        let outer = &sums[LARGEST as usize + 2..];
        let count: f64 = outer.iter().map(|s| s[3]).sum();
        for c in 0..3 {
            let around = outer.iter().map(|s| s[c]).sum::<f64>() / count;
            for (r, s) in rings.iter_mut().zip(&sums) {
                if s[3] > 0.0 {
                    r[c] += (s[c] / s[3] - around) / cuts.len() as f64;
                }
            }
        }
    }
    let level = |r: &[f64; 3]| r.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let peak = rings[..2].iter().map(level).fold(0.0, f64::max);
    let wrong = |r: &[f64; 3]| level(r) > least * peak;
    let end = rings.iter().position(|r| !wrong(r))?;
    (1..=LARGEST as usize + 1)
        .contains(&end)
        // Compressed color reaches a little farther, but only to one side.
        .then_some(end as u32)
}

/// Whether the surroundings of a place stay the same, like those of a thing in the scene
/// that the camera rests on.
fn belongs_to_scene(cuts: &[Vec<[f32; 3]>]) -> bool {
    /// Below this, in parts of white, there is nothing to recognize.
    const FAINT: f32 = 0.004;
    let around: Vec<Vec<f32>> = cuts.iter().map(|c| details(c)).collect();
    let pairs = around.windows(2);
    let same = pairs.filter(|p| alike(&p[0], &p[1], FAINT) > 0.7).count();
    2 * same > around.len() - 1
}

/// The light around the middle of a cut without its slope. A clear sky has the same one
/// wherever the camera looks.
fn details(cut: &[[f32; 3]]) -> Vec<f32> {
    let places = (-AROUND..=AROUND).flat_map(|j| (-AROUND..=AROUND).map(move |i| (i, j)));
    let ring = cut
        .iter()
        .zip(places)
        .filter(|(v, (i, j))| i.abs().max(j.abs()) > LARGEST + 1 && !v[0].is_nan());
    let mut all: Vec<[f32; 3]> = ring
        .map(|(v, (i, j))| [i as f32, j as f32, (v[0] + 2.0 * v[1] + v[2]) / 4.0])
        .collect();
    let n = all.len().max(1) as f32;
    let mean = [0, 1, 2].map(|k| all.iter().map(|p| p[k]).sum::<f32>() / n);
    for p in &mut all {
        *p = std::array::from_fn(|k| p[k] - mean[k]);
    }
    let sum = |a: usize, b: usize| all.iter().map(|p| p[a] * p[b]).sum::<f32>();
    let (xx, yy, xy, xv, yv) = (sum(0, 0), sum(1, 1), sum(0, 1), sum(0, 2), sum(1, 2));
    let det = (xx * yy - xy * xy).max(1e-6);
    let (a, b) = ((xv * yy - yv * xy) / det, (yv * xx - xv * xy) / det);
    all.iter().map(|p| p[2] - a * p[0] - b * p[1]).collect()
}

/// Correlation of two pictures, 0 if one of them has less contrast than `faint`.
fn alike(a: &[f32], b: &[f32], faint: f32) -> f32 {
    let n = a.len().max(1) as f32;
    let mean = |v: &[f32]| v.iter().sum::<f32>() / n;
    let (ma, mb) = (mean(a), mean(b));
    let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (x - ma, y - mb);
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    if (aa / n).min(bb / n) < faint * faint {
        return 0.0;
    }
    ab / (aa * bb).sqrt()
}

/// The details of a picture about 100 pixels wide.
fn outline(i: &Image) -> Vec<f32> {
    let block = (i.width.max(i.height) / 100).max(1);
    let [w, h] = [i.width / block, i.height / block].map(|v| v.max(1) as usize);
    let small: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|p| {
            let (x, y) = ((p % w) as u32 * block, (p / w) as u32 * block);
            let all = (0..block).flat_map(|b| (0..block).map(move |a| (x + a, y + b)));
            let light = all.map(|(x, y)| {
                let v = i.clamped(x as i32, y as i32);
                (v[0] + 2.0 * v[1] + v[2]).clamp(-4.0, 16.0)
            });
            light.sum::<f32>() / (block * block) as f32
        })
        .collect();
    let at = |x: i32, y: i32| {
        small[y.clamp(0, h as i32 - 1) as usize * w + x.clamp(0, w as i32 - 1) as usize]
    };
    let detail = |p: usize| {
        let (x, y) = ((p % w) as i32, (p / w) as i32);
        let near = (-3..=3).flat_map(|b| (-3..=3).map(move |a| (a, b)));
        small[p] - near.map(|(a, b)| at(x + a, y + b)).sum::<f32>() / 49.0
    };
    (0..w * h).map(detail).collect()
}

fn moves(small: &[Vec<f32>]) -> bool {
    const FAINT: f32 = 1e-3;
    let seen = |v: &&[Vec<f32>]| alike(&v[0], &v[1], FAINT) != 0.0;
    let pairs = small.windows(2).filter(seen);
    let mut same: Vec<f32> = pairs.map(|p| alike(&p[0], &p[1], FAINT)).collect();
    same.sort_by(f32::total_cmp);
    same.get(same.len() / 2).is_some_and(|m| *m < 0.6)
}
