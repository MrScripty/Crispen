//! Finds the outline of an object from a click and follows it between frames,
//! judges how near everything in a picture is, and finds faces and their parts.
//!
//! The work is done by small published models that run on the CPU. Those for objects and
//! depth can run elsewhere ([`Model::open_with`], [`DepthModel::open_with`]):
//! SAM 2.1, Depth Anything V2 and YuNet. Their files are not part of this crate:
//! [`Model::open`], [`DepthModel::open`] and [`FaceModel::open`] read them from a folder and accept
//! only the exact files they were written for.

mod choose;
mod depth;
mod face;
mod memory;
mod model;
mod recall;

use std::path::PathBuf;

pub use choose::{Point, select};
pub use depth::{DepthModel, SeeDepth};
pub use face::{FACE_SIDE, Face, FaceModel, FacePart, FindFaces};
pub use memory::{Follower, Looks};
pub use model::{
    Candidate, Drawn, Elsewhere, Encode, Model, Network, Outline, Prompt, Segment, Study, View,
};
pub use recall::{Kept, Memory, Recall, Tracker};

/// Rows and columns of an outline. It spans the whole picture, whatever its shape.
pub const GRID: usize = 256;
/// Rows and columns of a depth map, which spans the whole picture too.
pub const DEPTH_GRID: usize = 512;
/// Rows and columns of the pictures a model looks at.
pub const SIDE: usize = 1024;

#[derive(Debug, thiserror::Error)]
pub enum SegmentError {
    #[error("this needs the file {} (see \"Objects, faces and depth\" in the README)", .0.display())]
    Missing(PathBuf),
    #[error("{} is not the expected model file", .0.display())]
    WrongFile(PathBuf),
    #[error("the larger network needs a graphics card with room for it")]
    NoRoom,
    #[error("the model failed: {0}")]
    Model(String),
}
