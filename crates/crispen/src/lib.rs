//! Color grading as a library.
//!
//! [`Session`] holds a [`Project`] and does everything the application can do:
//! import media, edit node graphs with undo, analyze, render and export. The
//! RPC server and the desktop application are both thin layers over it.
//!
//! ```no_run
//! use crispen::{FrameOptions, Session, Target};
//!
//! let mut s = Session::new();
//! let clip = s.import("shot.exr".as_ref(), None)?;
//! let target = Target::clip(clip);
//! s.set_params(target, 1, &serde_json::json!({"primaries": {"contrast": 1.2}}), None)?;
//! let frame = s.render(clip, 0, &FrameOptions::fit(1920, 1080))?;
//! let rgba8 = s.read_rgba8(&frame)?;
//! # Ok::<(), crispen::Error>(())
//! ```

mod analysis;
mod burn;
mod conform;
mod cuts;
mod dead_pixels;
mod effect_nodes;
mod effects;
mod engine;
mod export;
mod film;
mod fringes;
mod grades;
mod live;
mod marks;
mod masks;
#[cfg(feature = "objects")]
mod objects;
#[cfg(feature = "ocio")]
mod ocio;
mod plots;
mod project;
mod recovery;
mod scene;
mod session;
mod shared;
mod stabilize;
mod timeline;

pub use analysis::{ChartMatch, Level, Sample, TrackMotions, WindowTracker};
pub use burn::{BurnIn, BurnPicture, BurnText, FIELDS, FONT, Facts, Place};
pub use conform::{Conformed, Traced};
pub use crispen_core as core;
pub use crispen_core::edit::Between;
pub use crispen_core::engine::plan::Eyes;
#[cfg(feature = "gpu")]
pub use crispen_gpu as gpu;
pub use crispen_io as io;
#[cfg(feature = "ofx")]
pub use crispen_ofx as openfx;
pub use crispen_scene as scene3d;
#[cfg(feature = "objects")]
pub use crispen_segment as segment;
pub use cuts::{CUT_THRESHOLD, Cuts};
pub use dead_pixels::DeadPixelSearch;
pub use effect_nodes::EffectInfo;
pub use engine::{Engine, FrameOptions, FrameView, Rendered};
pub use export::{ExportFormat, ExportJob, ExportRequest, ExportStatus, JobState, LightInfo};
pub use film::Film;
pub use grades::{
    GRADE_EXTENSION, GradeSource, grade_path, grade_picture, grades_folder, saved_grades,
};
pub use live::{LiveColor, LiveObjects, LivePicture};
pub use marks::{ClipFilter, MOST_MARKERS, MarkColor, Marker};
pub use masks::MaskLibrary;
#[cfg(feature = "objects")]
pub use objects::{ObjectJob, ObjectStatus, Search};
#[cfg(feature = "ocio")]
pub use ocio::ocio_views;
pub use plots::{ScopeKind, plot};
pub use project::{
    Clip, ClipId, ColorSettings, Grade, Group, PROJECT_VERSION, Project, Scope, Stereo, Still,
    StillId, Target, Version,
};
pub use recovery::{Keeper, Lost, recovery_folder};
pub use session::{NodePlacement, Session};
pub use stabilize::{Analyzed, LightMeter, known};
pub use timeline::Placement;

use std::path::PathBuf;

use crispen_core::cdl::CdlError;
use crispen_core::engine::plan::PlanError;
use crispen_core::grade::animate::ParamError;
use crispen_core::grade::{GraphError, TooMany};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("there is no {kind} `{name}`")]
    NotFound { kind: &'static str, name: String },
    #[error("{0}")]
    Invalid(String),
    #[error("{0} already exists; allow overwriting to replace it")]
    Exists(String),
    #[error(transparent)]
    Io(#[from] crispen_io::IoError),
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error(transparent)]
    Param(#[from] ParamError),
    #[error(transparent)]
    TooMany(#[from] TooMany),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Cdl(#[from] CdlError),
    #[error("{0}")]
    Lut(String),
    #[error(transparent)]
    Script(#[from] crispen_core::script::ScriptError),
    #[error(transparent)]
    Setting(#[from] crispen_core::grade::settings::SettingError),
    #[error(transparent)]
    Effect(#[from] crispen_core::engine::plan::EffectError),
    #[cfg(feature = "ofx")]
    #[error(transparent)]
    OpenFx(#[from] crispen_ofx::OfxError),
    #[cfg(feature = "objects")]
    #[error(transparent)]
    Segment(#[from] crispen_segment::SegmentError),
    #[error("{path}: {message}")]
    Project { path: String, message: String },
    #[error(transparent)]
    Scene(#[from] crispen_scene::SceneError),
    #[cfg(feature = "gpu")]
    #[error(transparent)]
    Gpu(#[from] crispen_gpu::GpuError),
}

pub type Result<T> = std::result::Result<T, Error>;

/// The folder that neural networks are read from: `CRISPEN_MODELS`, or a per-user default.
pub fn model_folder() -> PathBuf {
    data_folder("CRISPEN_MODELS", "models")
}

/// The folder that a variable names, or else one for the user's data.
fn data_folder(variable: &str, name: &str) -> PathBuf {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(folder) = var(variable) {
        return folder.into();
    }
    let data = var("XDG_DATA_HOME")
        .or_else(|| var("LOCALAPPDATA"))
        .map(PathBuf::from)
        .or_else(|| var("HOME").map(|h| PathBuf::from(h).join(".local/share")));
    data.unwrap_or_default().join("crispen").join(name)
}

pub(crate) fn not_found(kind: &'static str, name: impl ToString) -> Error {
    Error::NotFound {
        kind,
        name: name.to_string(),
    }
}
