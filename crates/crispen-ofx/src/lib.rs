//! OpenFX host: finds image effect plug-ins and runs them on pictures.
//!
//! [`Registry`] loads plug-ins and describes their parameters. [`Effects`]
//! holds running instances and applies them to RGBA `f32` images.
#![allow(unsafe_code)]
// Plug-ins are C libraries that call back through tables of function pointers.

mod instance;
mod props;
mod registry;
mod suites;

pub use instance::{Effects, Job, More};
pub use registry::{KeyUse, ParamInfo, ParamKind, PluginInfo, Registry};

#[derive(Debug, Clone, thiserror::Error)]
pub enum OfxError {
    /// Its name, and after that which files could not be loaded, if any.
    #[error("no effect named `{0}` is installed{1}")]
    NotFound(String, String),
    #[error("{0}")]
    Unusable(String),
    #[error("there is no parameter `{0}`")]
    UnknownParam(String),
    #[error("parameter `{name}` needs {wanted}")]
    BadValue { name: String, wanted: &'static str },
    #[error("{action} failed{message}")]
    Failed {
        action: &'static str,
        message: String,
    },
}
