//! Runs the two halves of SAM 2.1.

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use sha2::{Digest, Sha256};
use tract_linalg::multithread::{Executor, multithread_tract_scope};
use tract_onnx::prelude::*;

use crate::{GRID, Looks, Memory, Recall, SIDE, SegmentError};

/// For the CPU. Each half is a file with its structure, which names the one with its
/// numbers.
const ENCODER: [(&str, &str); 2] = [
    (
        "sam2.1_small/vision_encoder.onnx",
        "aacf1f7137bb6fffcf6bf166abcfabe28f57a76059254f3fb611c4a64a208119",
    ),
    (
        "sam2.1_small/vision_encoder.onnx_data",
        "260fd1f0a34e72a3dc79a739e563b4facc0ba75504818b433a1f808e66637456",
    ),
];
const DECODER: [(&str, &str); 2] = [
    (
        "sam2.1_small/prompt_encoder_mask_decoder.onnx",
        "079c59b261f723ff5c6a125e69b0170a957b21c58738c28d2b0394ecd0587d7f",
    ),
    (
        "sam2.1_small/prompt_encoder_mask_decoder.onnx_data",
        "f9e59a584ab8ced21fa812c211bc01084204db1c9e92a5ef4fb3a49972b4e864",
    ),
];

/// The sizes of the network.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Network {
    #[default]
    Small,
    /// Slower, outlines more things correctly, and needs a GPU.
    Large,
}

impl Network {
    /// How many pictures are remembered besides the first one. Both were trained with six.
    /// The small one finds hidden people as well with three, and is quicker then.
    fn pictures(self) -> usize {
        match self {
            Self::Small => 3,
            Self::Large => 6,
        }
    }

    /// The file with the whole network, for the GPU.
    fn file(self) -> (&'static str, &'static str) {
        match self {
            Self::Small => (
                "sam2.1_small/model.safetensors",
                "0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60",
            ),
            Self::Large => (
                "sam2.1_large/model.safetensors",
                "dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230",
            ),
        }
    }
}

const STEEPNESS: f32 = 4.0;

/// Mean and spread of the colors that the encoder expects.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];

const ON_OBJECT: u32 = 1;
const TOP_LEFT: u32 = 2;
const BOTTOM_RIGHT: u32 = 3;

/// Shapes of the parts of a [`View`] made on the CPU, from fine to coarse.
const VIEW: [[usize; 4]; 3] = [[1, 32, 256, 256], [1, 64, 128, 128], [1, 256, 64, 64]];

pub(crate) type Runnable = std::sync::Arc<TypedRunnableModel>;

/// Another way to run a network, or its part that takes nearly all of the time. It
/// gets the picture row by row, already scaled as the network expects, and returns
/// all results one after the other. The parts of a [`View`] go from fine to coarse, each
/// place by place with all its channels.
pub type Encode = Box<dyn Fn(&[[f32; 4]]) -> Result<Vec<f32>, String> + Send + Sync>;

/// The same for a result that only [`Elsewhere`] can read.
pub type Study = Box<dyn Fn(&[[f32; 4]]) -> Result<View, String> + Send + Sync>;

/// Answers a question about a picture that was studied: points in it, up to [`SIDE`],
/// and their kinds, as SAM numbers them.
pub type Outline = Box<dyn Fn(&View, &[([f32; 2], u32)]) -> Result<Drawn, String> + Send + Sync>;

/// Answers to a question about a picture.
#[derive(Debug, Clone, Default)]
pub struct Drawn {
    /// How good each outline is.
    pub scores: Vec<f32>,
    /// The [`GRID`]² numbers of the outlines one after the other, positive on the object.
    pub outlines: Vec<f32>,
    /// What the network says about whether something is there, and about each outline, for
    /// its memory. Empty without one.
    pub notes: Vec<f32>,
}

/// Both halves of the model, run in another way, and its memory.
pub struct Elsewhere {
    pub study: Study,
    pub outline: Outline,
    pub memory: Option<Box<dyn Memory>>,
}

enum Way {
    Cpu {
        encoder: Runnable,
        decoder: Runnable,
        threads: Executor,
    },
    Other(Network, Elsewhere),
}

pub struct Model(Way);

/// What the model made of a picture. Outlines of any object in it are quick to
/// get from here.
#[derive(Debug, Clone)]
pub enum View {
    Here(Vec<f32>),
    /// It stayed where it was made, such as on a GPU.
    There(Arc<dyn Any + Send + Sync>),
}

impl View {
    pub fn here(&self) -> Option<&[f32]> {
        match self {
            Self::Here(v) => Some(v),
            Self::There(_) => None,
        }
    }
}

/// Something that suggests outlines, like [`Model`].
pub trait Segment: Send + Sync {
    /// Study a picture, given as a function of column and row (up to [`SIDE`])
    /// that returns display code values. Can take seconds. `sharing` is the number
    /// of pictures being studied at the same time, which divide the cores.
    fn view(
        &self,
        sharing: usize,
        pixel: &(dyn Fn(usize, usize) -> [f32; 3] + Sync),
    ) -> Result<View, SegmentError>;

    /// Possible outlines of the object that the prompt points at.
    fn outlines(&self, view: &View, prompt: &Prompt) -> Result<Vec<Candidate>, SegmentError>;

    /// What each place of a picture looks like, to find an object again that was out of
    /// sight. `None` if this cannot tell; such objects are lost.
    fn looks(&self, _: &View) -> Option<Looks> {
        None
    }

    /// Run `follow` with the model's own memory, which is better at this. `false` if it
    /// has none.
    fn recall(&self, _follow: &mut dyn FnMut(Recall)) -> bool {
        false
    }
}

/// How strongly a place belongs to an object.
///
/// Steeper than the model's own probabilities, which leave faint traces of things it was
/// unsure about.
pub(crate) fn strength(v: &f32) -> f32 {
    1.0 / (1.0 + (-STEEPNESS * v).exp())
}

/// Where the object is, in fractions of the picture's width and height.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Prompt {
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
    prepare(reader().model_for_read(&mut bytes.as_slice())?, inputs)
}

fn reader() -> tract_onnx::Onnx {
    // Some files name sizes that are fixed here.
    tract_onnx::onnx()
        .with_ignore_value_info(true)
        .with_ignore_output_shapes(true)
}

fn prepare(mut model: InferenceModel, inputs: Vec<InferenceFact>) -> TractResult<Runnable> {
    for (i, fact) in inputs.into_iter().enumerate() {
        model = model.with_input_fact(i, fact)?;
    }
    model.into_optimized()?.into_runnable()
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
    /// Open the small network and run it on the CPU, without its memory.
    pub fn open(folder: &Path) -> Result<Self, SegmentError> {
        let files = [ENCODER[0], ENCODER[1], DECODER[0], DECODER[1]];
        let files: Vec<_> = files.into_par_iter().map(|n| read(folder, n)).collect();
        // Of several problems, the first in this order is reported.
        files.into_iter().collect::<Result<Vec<_>, _>>()?;
        let model = |half: [(&str, &str); 2]| reader().model_for_path(folder.join(half[0].0));
        let fact = |shape: &[usize]| f32::fact(shape).into();
        let decoder = model(DECODER)?;
        let points: TDim = decoder.symbols.sym("points").into();
        let mut inputs = vec![
            f32::fact([1.into(), 1.into(), points.clone(), 2.into()]).into(),
            i64::fact([1.into(), 1.into(), points]).into(),
            // Areas are given as corner points instead.
            fact(&[1, 0, 4]),
        ];
        inputs.extend(VIEW.iter().map(|shape| fact(shape)));
        Ok(Self(Way::Cpu {
            encoder: prepare(model(ENCODER)?, vec![fact(&[1, 3, SIDE, SIDE])])?,
            decoder: prepare(decoder, inputs)?,
            threads: Executor::multithread(cores().div_ceil(2)),
        }))
    }

    /// Open a network and run it with `run`, which gets its safetensors file. If that is
    /// impossible, the small one runs on the CPU.
    pub fn open_with(
        folder: &Path,
        network: Network,
        run: impl FnOnce(&[u8]) -> Option<Elsewhere>,
    ) -> Result<Self, SegmentError> {
        match (run(&read(folder, network.file())?), network) {
            (Some(o), _) => Ok(Self(Way::Other(network, o))),
            (None, Network::Small) => Self::open(folder),
            (None, Network::Large) => Err(SegmentError::NoRoom),
        }
    }
}

/// The same outlines from the CPU.
fn outline(
    decoder: &Runnable,
    threads: &Executor,
    view: &View,
    points: &[([f32; 2], u32)],
) -> Result<Drawn, SegmentError> {
    let n = points.len();
    let places: Vec<f32> = points.iter().flat_map(|p| p.0).collect();
    let kinds: Vec<i64> = points.iter().map(|p| p.1.into()).collect();
    let mut inputs = tvec!(
        Tensor::from_shape(&[1, 1, n, 2], &places)?.into_tvalue(),
        Tensor::from_shape(&[1, 1, n], &kinds)?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 0, 4])?.into_tvalue(),
    );
    let other = || SegmentError::Model("not a view of this model".into());
    let mut rest = view.here().ok_or_else(other)?;
    for shape in VIEW {
        let part = rest.split_off(..shape.iter().product());
        let part = part.ok_or_else(other)?;
        inputs.push(Tensor::from_shape(&shape, part)?.into_tvalue());
    }
    let out = multithread_tract_scope(threads.clone(), || decoder.run(inputs))?;
    let numbers = |i: usize| Ok::<_, TractError>(out[i].to_plain_array_view::<f32>()?.to_owned());
    Ok(Drawn {
        scores: numbers(0)?.into_iter().collect(),
        outlines: numbers(1)?.into_iter().collect(),
        notes: Vec::new(),
    })
}

impl Model {
    fn draw(&self, view: &View, prompt: &Prompt) -> Result<Drawn, SegmentError> {
        let corners = prompt
            .area
            .map(|[l, t, r, b]| [([l, t], TOP_LEFT), ([r, b], BOTTOM_RIGHT)]);
        let points: Vec<_> = corners
            .into_iter()
            .flatten()
            .chain(prompt.points.iter().map(|p| (*p, ON_OBJECT)))
            .map(|(p, kind)| (p.map(|v| v.clamp(0.0, 1.0) * SIDE as f32), kind))
            .collect();
        let drawn = match &self.0 {
            Way::Cpu {
                decoder, threads, ..
            } => outline(decoder, threads, view, &points)?,
            Way::Other(_, other) => (other.outline)(view, &points).map_err(SegmentError::Model)?,
        };
        let fits = drawn.outlines.len() == drawn.scores.len() * GRID * GRID;
        if !fits || drawn.outlines.iter().any(|v| v.is_nan()) {
            return Err(SegmentError::Model("unexpected output".into()));
        }
        Ok(drawn)
    }
}

impl Segment for Model {
    fn recall(&self, follow: &mut dyn FnMut(Recall)) -> bool {
        let Way::Other(
            network,
            Elsewhere {
                memory: Some(memory),
                ..
            },
        ) = &self.0
        else {
            return false;
        };
        follow(Recall {
            memory: &**memory,
            pictures: network.pictures(),
            draw: &|view, prompt| self.draw(view, prompt),
        });
        true
    }

    fn view(
        &self,
        sharing: usize,
        pixel: &(dyn Fn(usize, usize) -> [f32; 3] + Sync),
    ) -> Result<View, SegmentError> {
        let plane = SIDE * SIDE;
        let scaled = |i: usize| {
            let c = pixel(i % SIDE, i / SIDE);
            std::array::from_fn::<_, 3, _>(|k| (c[k].clamp(0.0, 1.0) - MEAN[k]) / SPREAD[k])
        };
        let encoder = match &self.0 {
            Way::Cpu { encoder, .. } => encoder,
            Way::Other(_, other) => {
                let picture: Vec<[f32; 4]> = (0..plane)
                    .into_par_iter()
                    .map(|i| {
                        let [r, g, b] = scaled(i);
                        [r, g, b, 0.0]
                    })
                    .collect();
                return (other.study)(&picture).map_err(SegmentError::Model);
            }
        };
        let mut planes = vec![0.0f32; plane * 3];
        for i in 0..plane {
            for (k, v) in scaled(i).into_iter().enumerate() {
                planes[k * plane + i] = v;
            }
        }
        let input = Tensor::from_shape(&[1, 3, SIDE, SIDE], &planes)?;
        let out =
            multithread_tract_scope(share(sharing), || encoder.run(tvec!(input.into_tvalue())))?;
        let mut view = Vec::new();
        for part in out.iter() {
            view.extend(part.to_plain_array_view::<f32>()?.iter());
        }
        Ok(View::Here(view))
    }

    fn looks(&self, view: &View) -> Option<Looks> {
        // The coarsest part has seen most of the picture around each place.
        let [_, channels, side, _] = VIEW[2];
        let part = view
            .here()?
            .last_chunk::<{ VIEW[2][1] * VIEW[2][2] * VIEW[2][3] }>()?;
        let places = side * side;
        let at = |i: usize| part[i % channels * places + i / channels];
        Looks::new(side, (0..part.len()).map(at).collect())
    }

    fn outlines(&self, view: &View, prompt: &Prompt) -> Result<Vec<Candidate>, SegmentError> {
        let drawn = self.draw(view, prompt)?;
        let values: Vec<f32> = drawn.outlines.par_iter().map(strength).collect();
        let candidates = values.chunks(GRID * GRID).zip(&drawn.scores);
        Ok(candidates
            .map(|(outline, score)| Candidate {
                outline: outline.to_vec(),
                score: *score,
            })
            .collect())
    }
}
