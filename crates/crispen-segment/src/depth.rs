//! Runs Depth Anything V2 (small).

use std::path::Path;

use rayon::prelude::*;
use tract_linalg::multithread::multithread_tract_scope;
use tract_onnx::prelude::*;

use crate::model::{Runnable, load, read, share};
use crate::{DEPTH_GRID, Encode, SegmentError};

const FILE: (&str, &str) = (
    "depth_anything_v2_small.onnx",
    "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
);

/// Rows and columns of the pictures the model looks at on the CPU, a multiple of 14.
const DEPTH_SIDE: usize = 392;
/// Average and spread of the pictures it was trained with.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];

/// Something that judges distance, like [`DepthModel`].
pub trait SeeDepth: Send + Sync {
    /// Rows and columns of the pictures that it looks at.
    fn side(&self) -> usize;

    /// How near each of [`DEPTH_GRID`]² cells of a picture is, in reading order.
    /// Higher is nearer; the scale is arbitrary and may differ a little between
    /// pictures. The picture is a function of column and row (up to
    /// [`side`](Self::side)) that returns display code values. `sharing` is the
    /// number of pictures being judged at the same time, which divide the cores.
    fn depth(
        &self,
        sharing: usize,
        pixel: &(dyn Fn(usize, usize) -> [f32; 3] + Sync),
    ) -> Result<Vec<f32>, SegmentError>;
}

pub struct DepthModel(Way);

enum Way {
    Cpu(Runnable),
    /// The side of its pictures comes first.
    Other(usize, Encode),
}

impl DepthModel {
    pub fn open(folder: &Path) -> Result<Self, SegmentError> {
        Self::open_with(folder, |_| None)
    }

    /// Open the model and run it with what `other` makes of its file, for pictures
    /// with the rows and columns that it names. `None` runs it on the CPU.
    pub fn open_with(
        folder: &Path,
        other: impl FnOnce(&[u8]) -> Option<(usize, Encode)>,
    ) -> Result<Self, SegmentError> {
        let file = read(folder, FILE)?;
        if let Some((side, run)) = other(&file) {
            return Ok(Self(Way::Other(side, run)));
        }
        let input = f32::fact([1, 3, DEPTH_SIDE, DEPTH_SIDE]).into();
        Ok(Self(Way::Cpu(load(file, vec![input])?)))
    }
}

fn on_cpu(
    model: &Runnable,
    sharing: usize,
    picture: &[[f32; 4]],
) -> Result<Vec<f32>, SegmentError> {
    const N: usize = DEPTH_SIDE;
    let planes: Vec<f32> = (0..3)
        .flat_map(|k| picture.iter().map(move |p| p[k]))
        .collect();
    let input = Tensor::from_shape(&[1, 3, N, N], &planes)?;
    let out = multithread_tract_scope(share(sharing), || model.run(tvec!(input.into_tvalue())))?;
    let view = out[0].to_plain_array_view::<f32>()?;
    Ok(view.iter().copied().collect())
}

impl SeeDepth for DepthModel {
    fn side(&self) -> usize {
        match &self.0 {
            Way::Cpu(_) => DEPTH_SIDE,
            Way::Other(side, _) => *side,
        }
    }

    fn depth(
        &self,
        sharing: usize,
        pixel: &(dyn Fn(usize, usize) -> [f32; 3] + Sync),
    ) -> Result<Vec<f32>, SegmentError> {
        let n = self.side();
        let picture: Vec<[f32; 4]> = (0..n * n)
            .into_par_iter()
            .map(|i| {
                let c = pixel(i % n, i / n);
                let scaled = |k: usize| (c[k].clamp(0.0, 1.0) - MEAN[k]) / SPREAD[k];
                [scaled(0), scaled(1), scaled(2), 0.0]
            })
            .collect();
        let near = match &self.0 {
            Way::Cpu(model) => on_cpu(model, sharing, &picture)?,
            Way::Other(_, run) => run(&picture).map_err(SegmentError::Model)?,
        };
        if near.len() != n * n || near.iter().any(|v| !v.is_finite()) {
            return Err(SegmentError::Model("unexpected output".into()));
        }
        // In the middle of each cell, which is about as large as a pixel.
        let place = |i: usize| {
            let p = (i as f32 + 0.5) * n as f32 / DEPTH_GRID as f32 - 0.5;
            let p = p.clamp(0.0, (n - 1) as f32);
            let first = (p as usize).min(n - 2);
            (first, p - first as f32)
        };
        let cell = |i: usize| {
            let ((x, u), (y, v)) = (place(i % DEPTH_GRID), place(i / DEPTH_GRID));
            let row = |y: usize| near[y * n + x] * (1.0 - u) + near[y * n + x + 1] * u;
            row(y) * (1.0 - v) + row(y + 1) * v
        };
        Ok((0..DEPTH_GRID * DEPTH_GRID).map(cell).collect())
    }
}
