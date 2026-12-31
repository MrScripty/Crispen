//! The network that finds hair and other fine edges of an object. It was trained for
//! Crispen with hair drawn in Blender, whose exact transparency is known, and with
//! generated pictures of people in front of a green or blue screen, cut out with
//! [`ScreenKey`](crate::grade::ScreenKey). `docs/hair-network.md` tells how.
//!
//! It sees the picture, how much of the area around each pixel lies within the object's
//! rough outline, and the matte that follows from the colors nearby, and tells what to add
//! to that matte. It works at five sizes: on the way down every size keeps its values,
//! which are added when it is reached again on the way up.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::tiles::{Span, cut};
use crate::image::Image;
use crate::mask::MASK_SIZE;

/// What goes in for a pixel: red, green, blue, how much is within the outline, and
/// the matte.
pub const INPUTS: usize = 5;
/// Subtracted from everything that goes in.
pub const MIDDLE: f32 = 0.5;
/// Results up to the first are empty and from the second on solid, so that faint marks
/// and holes go.
pub const LIMITS: [f32; 2] = [0.05, 0.97];
/// Both sides of what the network works on are multiples of this.
pub const STEP: usize = 1 << (CHANNELS.len() - 1);
/// Parts of a picture that are worked out apart overlap by twice this. What lies farther
/// away hardly matters.
pub const MARGIN: usize = 64;

/// Channels at each size, and layers that work there on the way down and up.
const CHANNELS: [usize; 5] = [8, 32, 64, 64, 128];
const LAYERS: [usize; 5] = [1, 1, 2, 2, 3];

/// Weights in half precision, layer after layer.
const WEIGHTS: &[u8] = include_bytes!("../../data/edges.bin");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// 3×3 weights.
    Same,
    /// 2×2 weights, to half the size. The size before keeps its values.
    Shrink,
    /// 2×2 weights, to twice the size, where the kept values are added.
    Enlarge,
}

/// Results below 0 are cut, except after [`Kind::Enlarge`] and in the last layer.
pub struct Layer {
    pub kind: Kind,
    pub from: usize,
    pub to: usize,
    /// How often the size of the result was halved.
    pub level: usize,
    pub cut: bool,
    /// By result, input and place in the kernel.
    weights: Vec<f32>,
    /// Added to each result.
    pub offsets: Vec<f32>,
}

impl Layer {
    pub fn taps(&self) -> usize {
        if self.kind == Kind::Same { 9 } else { 4 }
    }

    /// The weight from an input to a result for a place in the kernel.
    pub fn weight(&self, input: usize, result: usize, tap: usize) -> f32 {
        self.weights[(result * self.from + input) * self.taps() + tap]
    }
}

/// The layers in order.
pub fn layers() -> &'static [Layer] {
    static ALL: OnceLock<Vec<Layer>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut numbers = WEIGHTS.as_chunks().0.iter().map(|b| half(*b));
        let mut all = Vec::new();
        let mut add = |kind, from: usize, to: usize, level, cut| {
            let taps = if kind == Kind::Same { 9 } else { 4 };
            let mut take = |n| -> Vec<f32> { numbers.by_ref().take(n).collect() };
            let (weights, offsets) = (take(from * to * taps), take(to));
            all.push(Layer {
                kind,
                from,
                to,
                level,
                cut,
                weights,
                offsets,
            });
        };
        let deepest = CHANNELS.len() - 1;
        add(Kind::Same, INPUTS, CHANNELS[0], 0, true);
        for level in 0..=deepest {
            let c = CHANNELS[level];
            if level > 0 {
                add(Kind::Shrink, CHANNELS[level - 1], c, level, true);
            }
            (0..LAYERS[level]).for_each(|_| add(Kind::Same, c, c, level, true));
        }
        for level in (0..deepest).rev() {
            let c = CHANNELS[level];
            add(Kind::Enlarge, CHANNELS[level + 1], c, level, false);
            (0..LAYERS[level]).for_each(|_| add(Kind::Same, c, c, level, true));
        }
        add(Kind::Same, CHANNELS[0], 1, 0, false);
        assert!(numbers.next().is_none(), "the file fits the layers");
        all
    })
}

/// A number in half precision. The weights have no infinite ones.
fn half(bytes: [u8; 2]) -> f32 {
    let bits = u16::from_le_bytes(bytes) as u32;
    let (exponent, fraction) = (bits >> 10 & 31, (bits & 1023) as f32);
    let size = match exponent {
        0 => fraction * 2f32.powi(-24),
        e => (1024.0 + fraction) * 2f32.powi(e as i32 - 25),
    };
    if bits >> 15 == 1 { -size } else { size }
}

/// Values of all channels, one channel after the other.
struct Values {
    size: [usize; 2],
    numbers: Vec<f32>,
}

impl Values {
    fn channel(&self, c: usize) -> &[f32] {
        let pixels = self.size[0] * self.size[1];
        &self.numbers[c * pixels..][..pixels]
    }
}

fn run_layer(layer: &Layer, from: &Values, kept: Option<Values>) -> Values {
    let [w, h] = from.size;
    let size = match layer.kind {
        Kind::Same => [w, h],
        Kind::Shrink => [w / 2, h / 2],
        Kind::Enlarge => [w * 2, h * 2],
    };
    let pixels = size[0] * size[1];
    let mut numbers = kept.map_or_else(|| vec![0.0; pixels * layer.to], |k| k.numbers);
    let results = numbers.par_chunks_mut(pixels).enumerate();
    results.for_each(|(result, out)| {
        out.iter_mut().for_each(|v| *v += layer.offsets[result]);
        for input in 0..layer.from {
            let values = from.channel(input);
            for tap in 0..layer.taps() {
                let weight = layer.weight(input, result, tap);
                for y in 0..size[1] {
                    let to = &mut out[y * size[0]..][..size[0]];
                    match layer.kind {
                        Kind::Same => {
                            // What lies outside counts as 0.
                            let (dx, dy) = (tap % 3, tap / 3);
                            let Some(row) = (y + dy).checked_sub(1).filter(|r| *r < h) else {
                                continue;
                            };
                            let row = &values[row * w..][..w];
                            let (to, row) = match dx {
                                0 => (&mut to[1..], &row[..w - 1]),
                                1 => (to, row),
                                _ => (&mut to[..w - 1], &row[1..]),
                            };
                            to.iter_mut().zip(row).for_each(|(t, v)| *t += weight * v);
                        }
                        Kind::Shrink => {
                            let row = &values[(2 * y + tap / 2) * w..][..w];
                            let row = row.iter().skip(tap % 2).step_by(2);
                            to.iter_mut().zip(row).for_each(|(t, v)| *t += weight * v);
                        }
                        Kind::Enlarge if y % 2 == tap / 2 => {
                            let to = to.iter_mut().skip(tap % 2).step_by(2);
                            let row = &values[y / 2 * w..][..w];
                            to.zip(row).for_each(|(t, v)| *t += weight * v);
                        }
                        Kind::Enlarge => {}
                    }
                }
            }
        }
        if layer.cut {
            out.iter_mut().for_each(|v| *v = v.max(0.0));
        }
    });
    Values { size, numbers }
}

/// The finer matte of a part of the picture. `at` gives what goes in for a pixel.
fn run_part(size: [usize; 2], at: impl Fn(usize, usize) -> [f32; INPUTS] + Sync) -> Vec<f32> {
    let pixels: Vec<_> = (0..size[0] * size[1])
        .into_par_iter()
        .map(|i| at(i % size[0], i / size[0]))
        .collect();
    let channels = (0..INPUTS).flat_map(|c| pixels.iter().map(move |p| p[c] - MIDDLE));
    let mut now = Values {
        size,
        numbers: channels.collect(),
    };
    let mut kept = Vec::new();
    for layer in layers() {
        let next = match layer.kind {
            Kind::Enlarge => run_layer(layer, &now, kept.pop()),
            _ => run_layer(layer, &now, None),
        };
        let last = std::mem::replace(&mut now, next);
        if layer.kind == Kind::Shrink {
            kept.push(last);
        }
    }
    let matte = pixels.iter().map(|p| p[INPUTS - 1]);
    let sums = matte
        .zip(&now.numbers)
        .map(|(k, v)| ((k + v - LIMITS[0]) / (LIMITS[1] - LIMITS[0])).clamp(0.0, 1.0));
    sums.collect()
}

/// Part of a picture that the network goes over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tile {
    pub column: Span,
    pub row: Span,
}

/// Widest part that is worked out at once.
const WIDEST: usize = 2048;
/// Hair is looked for up to this many cells of the outline away from where it passes.
/// Farther strands were left out in training, as nobody could tell whose they are.
const REACH: usize = 8;

/// The parts of a picture near an object's outline, as strips that do not cover each other.
/// `on_map` gives the cell of the mask for a pixel.
pub(crate) fn near(
    mask: &[f32],
    [w, h]: [usize; 2],
    cell: f32,
    on_map: impl Fn(f32, f32) -> [f32; 2],
) -> Vec<Tile> {
    let near = near_outline(mask);
    let is_near = |x: usize, y: usize| {
        let at = on_map(x as f32 + 0.5, y as f32 + 0.5).map(|v| v.floor() as i64);
        let [x, y] = at.map(|v| v.clamp(0, MASK_SIZE as i64 - 1) as usize);
        near[y * MASK_SIZE + x]
    };
    // Finer than anything that is near.
    let step = ((cell * 4.0) as usize).clamp(1, STEP);
    let tall = (h / 3 + 2 * MARGIN).clamp(512, 1088);
    let mut tiles = Vec::new();
    for row in cut(h, tall, MARGIN, STEP) {
        let ends = row.keep.clone().step_by(step).chain([row.keep.end - 1]);
        let mut first = w;
        let mut last = 0;
        for y in ends {
            let found = |x: &usize| is_near(*x, y);
            if let Some(x) = (0..w).step_by(step).find(found) {
                first = first.min(x.saturating_sub(step));
                let right = (0..w).step_by(step).rev().find(found);
                last = last.max((right.unwrap_or(x) + step).min(w));
            }
        }
        if first >= last {
            continue;
        }
        let start = first.saturating_sub(MARGIN) / STEP * STEP;
        let end = (last + MARGIN).min(w);
        for mut column in cut(end - start, WIDEST, MARGIN, STEP) {
            column.start += start;
            column.keep =
                (column.keep.start + start).max(first)..(column.keep.end + start).min(last);
            tiles.push(Tile {
                column,
                row: row.clone(),
            });
        }
    }
    tiles
}

/// Cells of a mask from which its outline is not far.
fn near_outline(mask: &[f32]) -> Vec<bool> {
    const N: usize = MASK_SIZE;
    let on = |i: usize| mask[i] > 0.5;
    let passes = |i: usize| {
        let (x, y) = (i % N, i / N);
        (x + 1 < N && on(i) != on(i + 1)) || (y + 1 < N && on(i) != on(i + N))
    };
    let mut near: Vec<bool> = (0..N * N).map(passes).collect();
    // First along rows, then along columns.
    for stride in [1, N] {
        let line = if stride == 1 { N } else { 1 };
        let old = near.clone();
        for l in 0..N {
            let at = |i: usize| l * line + i * stride;
            for i in (0..N).filter(|i| old[at(*i)]) {
                for j in i.saturating_sub(REACH)..=(i + REACH).min(N - 1) {
                    near[at(j)] = true;
                }
            }
        }
    }
    near
}

/// The finer matte, which stays as it is outside the tiles. `within` may be smaller than
/// the picture.
pub(crate) fn refine(tiles: &[Tile], picture: &Image, within: &Image, matte: &Image) -> Image {
    let [w, h] = [picture.width as usize, picture.height as usize];
    let mut out = matte.clone();
    for Tile { column, row } in tiles {
        let part = run_part([column.size, row.size], |x, y| {
            let x = (column.start + x).min(w - 1);
            let y = (row.start + y).min(h - 1);
            let color = picture.at(x as u32, y as u32).map(|v| v.clamp(0.0, 1.0));
            let within = within.bilinear(
                (x as f32 + 0.5) * within.width as f32 / w as f32,
                (y as f32 + 0.5) * within.height as f32 / h as f32,
            );
            let matte = matte.at(x as u32, y as u32)[0].clamp(0.0, 1.0);
            [color[0], color[1], color[2], within[0], matte]
        });
        for y in row.keep.clone() {
            for x in column.keep.clone() {
                let k = part[(y - row.start) * column.size + x - column.start];
                out.pixels[y * w + x] = [k; 4];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What PyTorch makes of the same weights and picture.
    #[test]
    fn results_are_those_of_the_trained_network() {
        let wave = |x: usize, y: usize, c: usize| {
            let (x, y, c) = (x as f32, y as f32, c as f32);
            0.5 + 0.45 * (x * (0.11 + 0.05 * c) + y * (0.23 - 0.04 * c) + c).sin()
        };
        let matte = run_part([64, 48], |x, y| std::array::from_fn(|c| wave(x, y, c)));
        for ([x, y], expected) in EXPECTED {
            let got = matte[y * 64 + x];
            assert!(
                (got - expected).abs() < 1e-3,
                "{got} at {x},{y}, not {expected}"
            );
        }
    }

    const EXPECTED: [([usize; 2], f32); 10] = [
        ([6, 2], 0.6695),
        ([61, 5], 0.1279),
        ([51, 11], 0.8777),
        ([1, 20], 0.3665),
        ([1, 26], 0.3546),
        ([6, 32], 0.7898),
        ([26, 38], 0.7569),
        ([21, 44], 0.7945),
        ([0, 0], 0.1390),
        ([63, 47], 0.8738),
    ];

    #[test]
    fn tiles_cover_all_that_is_near_the_outline_once() {
        let n = MASK_SIZE;
        let mask: Vec<f32> = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as f32 - 90.0, (i / n) as f32 - 120.0);
                (x.hypot(y) < 40.0) as u8 as f32
            })
            .collect();
        let near_it = near_outline(&mask);
        for [w, h] in [[256, 256], [451, 271], [1920, 1080], [8192, 4320]] {
            let on_map = |x: f32, y: f32| [x / w as f32 * n as f32, y / h as f32 * n as f32];
            let cell = ((w * h) as f32).sqrt() / n as f32;
            let tiles = near(&mask, [w, h], cell, on_map);
            let mut done = vec![0u8; w * h];
            for t in &tiles {
                for (span, length) in [(&t.column, w), (&t.row, h)] {
                    assert!(span.start % STEP == 0 && span.size % STEP == 0, "{span:?}");
                    let end = span.start + span.size;
                    assert!(span.start == 0 || span.keep.start >= span.start + MARGIN);
                    assert!(end >= length || span.keep.end + MARGIN <= end);
                }
                for y in t.row.keep.clone() {
                    t.column.keep.clone().for_each(|x| done[y * w + x] += 1);
                }
            }
            assert!(done.iter().all(|n| *n < 2), "{w}×{h}");
            for (i, done) in done.iter().enumerate() {
                let [x, y] = on_map((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                let wanted = near_it[y as usize * n + x as usize];
                assert!(!wanted || *done == 1, "{w}×{h} at {},{}", i % w, i / w);
            }
            assert!(done.iter().filter(|n| **n == 1).count() < w * h * 2 / 3);
        }
        assert!(near(&vec![1.0; n * n], [640, 360], 2.0, |x, y| [x, y]).is_empty());
    }
}
