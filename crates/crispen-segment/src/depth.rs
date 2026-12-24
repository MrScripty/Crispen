//! Runs Depth Anything V2 (small).

use std::path::Path;

use tract_linalg::multithread::multithread_tract_scope;
use tract_onnx::prelude::*;

use crate::model::{Runnable, load, read, share};
use crate::{GRID, SegmentError};

const FILE: (&str, &str) = (
    "depth_anything_v2_small.onnx",
    "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
);

/// Rows and columns of the pictures the model looks at, a multiple of 14.
pub const DEPTH_SIDE: usize = 392;
/// Average and spread of the pictures it was trained with.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];

/// Something that judges distance, like [`DepthModel`].
pub trait SeeDepth: Send + Sync {
    /// How near each of [`GRID`]² cells of a picture is, in reading order. Higher
    /// is nearer; the scale is arbitrary and may differ a little between
    /// pictures. The picture is a function of column and row (up to
    /// [`DEPTH_SIDE`]) that returns display code values. `sharing` is the number
    /// of pictures being judged at the same time, which divide the cores.
    fn depth(
        &self,
        sharing: usize,
        pixel: &dyn Fn(usize, usize) -> [f32; 3],
    ) -> Result<Vec<f32>, SegmentError>;
}

pub struct DepthModel(Runnable);

impl DepthModel {
    pub fn open(folder: &Path) -> Result<Self, SegmentError> {
        let input = f32::fact([1, 3, DEPTH_SIDE, DEPTH_SIDE]).into();
        Ok(Self(load(read(folder, FILE)?, vec![input])?))
    }
}

impl SeeDepth for DepthModel {
    fn depth(
        &self,
        sharing: usize,
        pixel: &dyn Fn(usize, usize) -> [f32; 3],
    ) -> Result<Vec<f32>, SegmentError> {
        const N: usize = DEPTH_SIDE;
        let mut planes = vec![0.0f32; N * N * 3];
        for i in 0..N * N {
            let c = pixel(i % N, i / N);
            for k in 0..3 {
                planes[k * N * N + i] = (c[k].clamp(0.0, 1.0) - MEAN[k]) / SPREAD[k];
            }
        }
        let input = Tensor::from_shape(&[1, 3, N, N], &planes)?;
        let out =
            multithread_tract_scope(share(sharing), || self.0.run(tvec!(input.into_tvalue())))?;
        let view = out[0].to_plain_array_view::<f32>()?;
        let near: Vec<f32> = view.iter().copied().collect();
        if near.len() != N * N || near.iter().any(|v| !v.is_finite()) {
            return Err(SegmentError::Model("unexpected output".into()));
        }
        let at = |x: usize, y: usize| near[y.min(N - 1) * N + x.min(N - 1)];
        // Average over the cell, which is about one and a half pixels wide.
        let step = N as f32 / GRID as f32;
        let read = |x: f32, y: f32| {
            let (x, y) = ((x - 0.5).max(0.0), (y - 0.5).max(0.0));
            let (i, j) = (x as usize, y as usize);
            let (u, v) = (x - i as f32, y - j as f32);
            let row = |j| at(i, j) * (1.0 - u) + at(i + 1, j) * u;
            row(j) * (1.0 - v) + row(j + 1) * v
        };
        let cell = |i: usize| {
            let (x, y) = ((i % GRID) as f32, (i / GRID) as f32);
            let part = |a: f32, b: f32| read((x + a) * step, (y + b) * step);
            (part(0.25, 0.25) + part(0.75, 0.25) + part(0.25, 0.75) + part(0.75, 0.75)) * 0.25
        };
        Ok((0..GRID * GRID).map(cell).collect())
    }
}
