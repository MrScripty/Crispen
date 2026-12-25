//! Runs the two halves of EfficientSAM.

use std::path::Path;

use sha2::{Digest, Sha256};
use tract_linalg::multithread::{Executor, multithread_tract_scope};
use tract_onnx::prelude::*;

use crate::{GRID, SIDE, SegmentError};

const ENCODER: (&str, &str) = (
    "efficient_sam_vitt_encoder.onnx",
    "84ed466ffcc5c1f8d08409bc34a23bb364ab2c15e402cb12d4335a42be0e0951",
);
const DECODER: (&str, &str) = (
    "efficient_sam_vitt_decoder.onnx",
    "a62f8fa5ea080447c0689418d69e58f1e83e0b7adf9c142e2bd9bcc8045c0b11",
);

const STEEPNESS: f32 = 4.0;

/// Prompt points the decoder takes; unused ones are marked as such.
const POINTS: usize = 6;
const UNUSED: f32 = -1.0;
const ON_OBJECT: f32 = 1.0;
const TOP_LEFT: f32 = 2.0;
const BOTTOM_RIGHT: f32 = 3.0;

/// Shape of a [`View`].
const VIEW: [usize; 4] = [1, 256, 64, 64];

pub(crate) type Runnable = std::sync::Arc<TypedRunnableModel>;

pub struct Model {
    encoder: Runnable,
    decoder: Runnable,
    threads: Executor,
}

/// What the model made of a picture. Outlines of any object in it are quick to
/// get from here.
#[derive(Debug, Clone)]
pub struct View(pub Vec<f32>);

/// Something that suggests outlines, like [`Model`].
pub trait Segment: Send + Sync {
    /// Study a picture, given as a function of column and row (up to [`SIDE`])
    /// that returns display code values. Takes seconds. `sharing` is the number
    /// of pictures being studied at the same time, which divide the cores.
    fn view(
        &self,
        sharing: usize,
        pixel: &dyn Fn(usize, usize) -> [f32; 3],
    ) -> Result<View, SegmentError>;

    /// Possible outlines of the object that the prompt points at.
    fn outlines(&self, view: &View, prompt: &Prompt) -> Result<Vec<Candidate>, SegmentError>;
}

/// Where the object is, in fractions of the picture's width and height.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Prompt {
    /// At most four are used together with an area, six without.
    pub points: Vec<[f32; 2]>,
    /// Left, top, right and bottom.
    pub area: Option<[f32; 4]>,
}

/// One reading of a prompt: a shirt, or the person wearing it.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// [`GRID`]² strengths from 0 to 1, in reading order.
    pub outline: Vec<f32>,
    /// The model's own estimate of its quality, about 0 to 1.
    pub score: f32,
}

impl From<TractError> for SegmentError {
    fn from(e: TractError) -> Self {
        Self::Model(format!("{e:#}"))
    }
}

pub(crate) fn read(folder: &Path, (name, hash): (&str, &str)) -> Result<Vec<u8>, SegmentError> {
    let path = folder.join(name);
    let Ok(bytes) = std::fs::read(&path) else {
        return Err(SegmentError::Missing(path));
    };
    let found = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    if found != hash {
        return Err(SegmentError::WrongFile(path));
    }
    Ok(bytes)
}

pub(crate) fn load(bytes: Vec<u8>, inputs: Vec<InferenceFact>) -> TractResult<Runnable> {
    let mut model = tract_onnx::onnx()
        // Some files name sizes that are fixed here.
        .with_ignore_value_info(true)
        .with_ignore_output_shapes(true)
        .model_for_read(&mut bytes.as_slice())?;
    for (i, fact) in inputs.into_iter().enumerate() {
        model = model.with_input_fact(i, fact)?;
    }
    model.into_optimized()?.into_runnable()
}

/// The decoder reports outlines at its own resolution for this picture size.
fn frame_size() -> Tensor {
    tensor1(&[GRID as i64, GRID as i64])
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Half the cores, divided between this many pictures.
pub(crate) fn share(sharing: usize) -> Executor {
    match cores().div_ceil(2) / sharing.max(1) {
        0 | 1 => Executor::SingleThread,
        n => Executor::multithread(n),
    }
}

impl Model {
    pub fn open(folder: &Path) -> Result<Self, SegmentError> {
        let (encoder, decoder) = (read(folder, ENCODER)?, read(folder, DECODER)?);
        let fact = |shape: &[usize]| f32::fact(shape).into();
        let encoder = load(encoder, vec![fact(&[1, 3, SIDE, SIDE])])?;
        let decoder = load(
            decoder,
            vec![
                fact(&VIEW),
                fact(&[1, 1, POINTS, 2]),
                fact(&[1, 1, POINTS]),
                InferenceFact::from(frame_size()),
            ],
        )?;
        Ok(Self {
            encoder,
            decoder,
            threads: Executor::multithread(cores().div_ceil(2)),
        })
    }
}

impl Segment for Model {
    fn view(
        &self,
        sharing: usize,
        pixel: &dyn Fn(usize, usize) -> [f32; 3],
    ) -> Result<View, SegmentError> {
        let plane = SIDE * SIDE;
        let mut planes = vec![0.0f32; plane * 3];
        for i in 0..plane {
            let c = pixel(i % SIDE, i / SIDE);
            for k in 0..3 {
                planes[k * plane + i] = c[k].clamp(0.0, 1.0);
            }
        }
        let input = Tensor::from_shape(&[1, 3, SIDE, SIDE], &planes)?;
        let out = multithread_tract_scope(share(sharing), || {
            self.encoder.run(tvec!(input.into_tvalue()))
        })?;
        Ok(View(
            out[0]
                .to_plain_array_view::<f32>()?
                .iter()
                .copied()
                .collect(),
        ))
    }

    fn outlines(&self, view: &View, prompt: &Prompt) -> Result<Vec<Candidate>, SegmentError> {
        let mut points = [[UNUSED; 2]; POINTS];
        let mut labels = [UNUSED; POINTS];
        let corners = prompt
            .area
            .map(|[l, t, r, b]| [([l, t], TOP_LEFT), ([r, b], BOTTOM_RIGHT)]);
        let all = corners
            .into_iter()
            .flatten()
            .chain(prompt.points.iter().map(|p| (*p, ON_OBJECT)));
        for (i, (p, label)) in all.take(POINTS).enumerate() {
            points[i] = p.map(|v| v.clamp(0.0, 1.0) * GRID as f32);
            labels[i] = label;
        }
        let out = multithread_tract_scope(self.threads.clone(), || -> TractResult<_> {
            self.decoder.run(tvec!(
                Tensor::from_shape(&VIEW, &view.0)?.into_tvalue(),
                Tensor::from_shape(&[1, 1, POINTS, 2], points.as_flattened())?.into_tvalue(),
                Tensor::from_shape(&[1, 1, POINTS], &labels)?.into_tvalue(),
                frame_size().into_tvalue(),
            ))
        })?;
        let (outlines, scores) = (
            out[0].to_plain_array_view::<f32>()?,
            out[1].to_plain_array_view::<f32>()?,
        );
        // Steeper than the model's own probabilities, which leave faint traces of
        // things it was unsure about.
        let strength = |v: &f32| 1.0 / (1.0 + (-STEEPNESS * v).exp());
        let values: Vec<f32> = outlines.iter().map(strength).collect();
        if values.len() != scores.len() * GRID * GRID || values.iter().any(|v| v.is_nan()) {
            return Err(SegmentError::Model("unexpected output".into()));
        }
        let candidates = values.chunks(GRID * GRID).zip(scores.iter());
        Ok(candidates
            .map(|(outline, score)| Candidate {
                outline: outline.to_vec(),
                score: *score,
            })
            .collect())
    }
}
