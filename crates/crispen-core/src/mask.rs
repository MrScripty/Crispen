//! Outlines of objects, one per frame, that limit a node to an object.

use std::sync::Arc;

use crate::depth::Depth;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;

/// Rows and columns of a [`Mask`], which always spans the whole source frame.
pub const MASK_SIZE: usize = 256;

const CELLS: usize = MASK_SIZE * MASK_SIZE;
/// Strengths are stored in this many steps, so that edges stay compact.
const STEPS: f32 = 31.0;

/// How strongly each cell of a frame belongs to an object, 0 to 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask {
    /// Pairs of strength and count, in reading order.
    runs: Arc<[[u8; 2]]>,
}

/// Where a renderer finds the masks that nodes refer to.
pub trait MaskSource {
    fn mask(&self, id: &str, frame: u32) -> Option<Mask>;
    /// How near the parts of a frame are, if that has been worked out.
    fn depth(&self, _frame: u32) -> Option<Depth> {
        None
    }
}

/// Has no masks.
pub struct NoMasks;

impl MaskSource for NoMasks {
    fn mask(&self, _: &str, _: u32) -> Option<Mask> {
        None
    }
}

impl Mask {
    /// `values` holds [`MASK_SIZE`]² strengths in reading order.
    pub fn new(values: &[f32]) -> Self {
        assert_eq!(values.len(), CELLS, "a mask has a fixed size");
        let mut runs: Vec<[u8; 2]> = Vec::new();
        for v in values {
            let v = (v.clamp(0.0, 1.0) * STEPS).round() as u8;
            match runs.last_mut() {
                Some([last, n]) if *last == v && *n < u8::MAX => *n += 1,
                _ => runs.push([v, 1]),
            }
        }
        Self { runs: runs.into() }
    }

    pub fn values(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(CELLS);
        for [v, n] in self.runs.iter() {
            out.resize(out.len() + *n as usize, *v as f32 / STEPS);
        }
        out
    }

    /// Part of the frame that is covered.
    pub fn coverage(&self) -> f32 {
        let sum: f32 = self.runs.iter().map(|[v, n]| *v as f32 * *n as f32).sum();
        sum / STEPS / CELLS as f32
    }

    pub fn to_text(&self) -> String {
        STANDARD.encode(self.runs.as_flattened())
    }

    /// `None` when the text is not a mask.
    pub fn from_text(text: &str) -> Option<Self> {
        let bytes = STANDARD.decode(text).ok()?;
        let (runs, rest) = bytes.as_chunks::<2>();
        let cells: usize = runs.iter().map(|[_, n]| *n as usize).sum();
        let valid = rest.is_empty()
            && cells == CELLS
            && runs.iter().all(|[v, n]| *v as f32 <= STEPS && *n > 0);
        valid.then(|| Self { runs: runs.into() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_keeps_the_mask_and_damage_is_refused() {
        let values: Vec<f32> = (0..CELLS)
            .map(|i| ((i % MASK_SIZE) as f32 / 100.0 - 0.5).clamp(0.0, 1.0))
            .collect();
        let m = Mask::new(&values);
        let back = Mask::from_text(&m.to_text()).unwrap();
        assert_eq!(back, m);
        for (a, b) in back.values().iter().zip(&values) {
            assert!((a - b).abs() <= 0.5 / STEPS + 1e-6);
        }
        let mean = values.iter().sum::<f32>() / CELLS as f32;
        assert!((m.coverage() - mean).abs() < 1e-3);

        for bad in ["", "!!", "AAE=", &m.to_text()[4..]] {
            assert!(Mask::from_text(bad).is_none(), "{bad:.8}");
        }
    }
}
