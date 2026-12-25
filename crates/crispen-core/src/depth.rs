//! How near each part of a frame is, which nodes can select or relight by.

use std::io::{Read as _, Write as _};
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;

use crate::mask::MASK_SIZE;

const CELLS: usize = MASK_SIZE * MASK_SIZE;
const STEPS: f32 = 1023.0;

/// Nearness of each cell of a frame, from 0 (farthest) to 1. It has the rows and
/// columns of a [`crate::Mask`]. Kept packed, since clips have many frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Depth {
    packed: Arc<[u8]>,
}

impl Depth {
    /// `values` holds [`MASK_SIZE`]² numbers in reading order.
    pub fn new(values: &[f32]) -> Self {
        assert_eq!(values.len(), CELLS, "a depth map has a fixed size");
        // Differences between neighbours are small and pack well.
        let mut planes = vec![0u8; CELLS * 2];
        let mut last = 0i16;
        for (i, v) in values.iter().enumerate() {
            let v = (v.clamp(0.0, 1.0) * STEPS).round() as i16;
            let step = v - last;
            let folded = ((step << 1) ^ (step >> 15)) as u16;
            [planes[i], planes[CELLS + i]] = folded.to_le_bytes();
            last = v;
        }
        let mut packer = DeflateEncoder::new(Vec::new(), Compression::fast());
        packer.write_all(&planes).expect("memory takes any data");
        let packed = packer.finish().expect("memory takes any data");
        Self {
            packed: packed.into(),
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
        unpack(&packed)?;
        Some(Self {
            packed: packed.into(),
        })
    }
}

fn unpack(packed: &[u8]) -> Option<Vec<f32>> {
    let mut planes = Vec::with_capacity(CELLS * 2 + 1);
    // One byte more than allowed is enough to notice too much.
    let mut data = DeflateDecoder::new(packed).take(CELLS as u64 * 2 + 1);
    data.read_to_end(&mut planes).ok()?;
    if planes.len() != CELLS * 2 {
        return None;
    }
    let mut last = 0i32;
    (0..CELLS)
        .map(|i| {
            let folded = u16::from_le_bytes([planes[i], planes[CELLS + i]]) as i32;
            last += (folded >> 1) ^ -(folded & 1);
            (0..=STEPS as i32)
                .contains(&last)
                .then_some(last as f32 / STEPS)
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
        let text = d.to_text();
        for bad in ["", "!!", "AAE=", &text[..text.len() / 8 * 4]] {
            assert!(Depth::from_text(bad).is_none(), "{bad:.8}");
        }
    }
}
