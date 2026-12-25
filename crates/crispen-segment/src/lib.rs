//! Finds the outline of an object from a click and follows it between frames,
//! judges how near everything in a picture is, and finds faces and their parts.
//!
//! The work is done by small published models that run on the CPU,
//! EfficientSAM, Depth Anything V2 and YuNet. Their files are not part of this crate:
//! [`Model::open`], [`DepthModel::open`] and [`FaceModel::open`] read them from a folder and accept
//! only the exact files they were written for.

mod choose;
mod depth;
mod face;
mod model;

use std::path::PathBuf;

pub use choose::{Point, follow, select};
pub use depth::{DEPTH_SIDE, DepthModel, SeeDepth};
pub use face::{FACE_SIDE, Face, FaceModel, FacePart, FindFaces};
pub use model::{Candidate, Model, Prompt, Segment, View};

/// Rows and columns of an outline or depth map. It spans the whole picture, whatever its shape.
pub const GRID: usize = 256;
/// Rows and columns of the pictures a model looks at.
pub const SIDE: usize = 1024;

#[derive(Debug, thiserror::Error)]
pub enum SegmentError {
    #[error("this needs the file {} (see \"Objects, faces and depth\" in the README)", .0.display())]
    Missing(PathBuf),
    #[error("{} is not the expected model file", .0.display())]
    WrongFile(PathBuf),
    #[error("the model failed: {0}")]
    Model(String),
}

/// The folder models are read from: `CRISPEN_MODELS`, or a per-user default.
pub fn model_folder() -> PathBuf {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(folder) = var("CRISPEN_MODELS") {
        return folder.into();
    }
    let data = var("XDG_DATA_HOME")
        .or_else(|| var("LOCALAPPDATA"))
        .map(PathBuf::from)
        .or_else(|| var("HOME").map(|h| PathBuf::from(h).join(".local/share")));
    data.unwrap_or_default().join("crispen/models")
}
