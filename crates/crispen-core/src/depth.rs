//! How near each part of a frame is, which nodes can select or relight by.

use std::io::{Read as _, Write as _};
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;

/// Rows and columns of a [`Depth`], which always spans the whole source frame.
pub const DEPTH_SIZE: usize = 512;

const CELLS: usize = DEPTH_SIZE * DEPTH_SIZE;
/// Rows and columns that older projects have.
const OLD_SIZE: usize = DEPTH_SIZE / 2;
const STEPS: f32 = 1023.0;

/// Nearness of each cell of a frame, from 0 (farthest) to 1. Kept packed, since
/// clips have many frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Depth {
    packed: Arc<[u8]>,
}

impl Depth {
    /// `values` holds [`DEPTH_SIZE`]² numbers in reading order.
    pub fn new(values: &[f32]) -> Self {
        assert_eq!(values.len(), CELLS, "a depth map has a fixed size");
        Self {
            packed: pack(values).into(),
        }
    }

    pub fn values(&self) -> Vec<f32> {
        unpack(&self.packed).expect("checked when it was made")
    }

    pub fn to_text(&self) -> String {
        STANDARD.encode(&self.packed)
    }

    /// `None` when the text is not a depth map.
    pub fn from_text(text: &str) -> Option<Self> {
        let packed = STANDARD.decode(text).ok()?;
        let values = unpack(&packed)?;
        if values.len() == OLD_SIZE * OLD_SIZE {
            return Some(Self::new(&finer(&values)));
        }
        Some(Self {
            packed: packed.into(),
        })
    }
}

/// Neighbours differ little, so each value is stored as its difference from another:
/// the one above, or in older maps the one before.
fn neighbour(i: usize, cells: usize) -> Option<usize> {
    i.checked_sub(if cells == CELLS { DEPTH_SIZE } else { 1 })
}

fn pack(values: &[f32]) -> Vec<u8> {
    let cells = values.len();
    let mut planes = vec![0u8; cells * 2];
    let level = |i: usize| (values[i].clamp(0.0, 1.0) * STEPS).round() as i16;
    for i in 0..cells {
        let step = level(i) - neighbour(i, cells).map_or(0, level);
        let folded = ((step << 1) ^ (step >> 15)) as u16;
        [planes[i], planes[cells + i]] = folded.to_le_bytes();
    }
    let mut packer = DeflateEncoder::new(Vec::new(), Compression::new(3));
    packer.write_all(&planes).expect("memory takes any data");
    packer.finish().expect("memory takes any data")
}

fn unpack(packed: &[u8]) -> Option<Vec<f32>> {
    let mut planes = Vec::with_capacity(CELLS * 2 + 1);
    // One byte more than allowed is enough to notice too much.
    let mut data = DeflateDecoder::new(packed).take(CELLS as u64 * 2 + 1);
    data.read_to_end(&mut planes).ok()?;
    let cells = planes.len() / 2;
    if !planes.len().is_multiple_of(2) || ![CELLS, OLD_SIZE * OLD_SIZE].contains(&cells) {
        return None;
    }
    let mut levels: Vec<i32> = Vec::with_capacity(cells);
    for i in 0..cells {
        let folded = i32::from(u16::from_le_bytes([planes[i], planes[cells + i]]));
        let step = (folded >> 1) ^ -(folded & 1);
        let level = neighbour(i, cells).map_or(0, |n| levels[n]) + step;
        if !(0..=STEPS as i32).contains(&level) {
            return None;
        }
        levels.push(level);
    }
    Some(levels.iter().map(|l| *l as f32 / STEPS).collect())
}

/// Four cells for each one of an older map.
fn finer(old: &[f32]) -> Vec<f32> {
    let part = |i: usize| {
        let p = ((i as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (OLD_SIZE - 1) as f32);
        let first = (p as usize).min(OLD_SIZE - 2);
        (first, p - first as f32)
    };
    (0..CELLS)
        .map(|i| {
            let ((x, u), (y, v)) = (part(i % DEPTH_SIZE), part(i / DEPTH_SIZE));
            let row = |y: usize| {
                let at = y * OLD_SIZE + x;
                old[at] * (1.0 - u) + old[at + 1] * u
            };
            row(y) * (1.0 - v) + row(y + 1) * v
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_keeps_the_depth_and_damage_is_refused() {
        let values: Vec<f32> = (0..CELLS)
            .map(|i| {
                if i % 7 == 0 {
                    1.0
                } else {
                    i as f32 / CELLS as f32
                }
            })
            .collect();
        let d = Depth::new(&values);
        let back = Depth::from_text(&d.to_text()).unwrap();
        assert_eq!(back, d);
        for (a, b) in back.values().iter().zip(&values) {
            assert!((a - b).abs() <= 0.5 / STEPS + 1e-6);
        }
        // A slope from an older project stays the same slope.
        let slope = |size: usize| -> Vec<f32> {
            let at = |i: usize| ((i % size) as f32 + 0.5) / size as f32;
            (0..size * size).map(at).collect()
        };
        let old = Depth {
            packed: pack(&slope(OLD_SIZE)).into(),
        };
        let read = Depth::from_text(&old.to_text()).unwrap().values();
        for (a, b) in read.iter().zip(slope(DEPTH_SIZE)) {
            assert!((a - b).abs() < 2.0 / STEPS, "{a} {b}");
        }
        let text = d.to_text();
        for bad in ["", "!!", "AAE=", &text[..text.len() / 8 * 4]] {
            assert!(Depth::from_text(bad).is_none(), "{bad:.8}");
        }
    }
}
