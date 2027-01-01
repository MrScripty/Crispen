//! Color science, grade model and reference renderer for Crispen.
//!
//! A grade is a [`grade::NodeGraph`] of corrector nodes. [`engine::plan`]
//! turns it into a list of image passes; [`engine::cpu`] executes the passes
//! here, and `crispen-gpu` executes the same passes in compute shaders.
//!
//! This crate knows nothing of GPUs, windows or media files.

pub mod analyze;
pub mod bands;
pub mod cdl;
pub mod chart;
pub mod color;
pub mod cuts;
pub mod dead;
pub mod depth;
pub mod edit;
pub mod edl;
pub mod engine;
pub mod fringes;
pub mod grade;
pub mod image;
pub mod light;
pub mod lut;
pub mod mask;
pub mod matching;
pub mod math;
pub mod prores;
pub mod scopes;
pub mod script;
pub mod spare;
pub mod stabilize;
pub mod track;
pub mod yuv;

pub use color::{ColorSpace, Gamut, OutputTransform, ToneMap, Transfer};
pub use dead::DeadPixel;
pub use depth::Depth;
pub use engine::plan::{Framing, Lens, MatteInfo, Plan, RenderRequest, Sizing, View};
pub use grade::{Corrector, NodeGraph, NodeId};
pub use image::Image;
pub use lut::{Lut, LutLibrary};
pub use mask::{Mask, MaskSource, NoMasks};
pub use stabilize::{Pose, Stabilizer, Steadiness};
