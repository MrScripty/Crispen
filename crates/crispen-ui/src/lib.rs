//! The desktop interface of Crispen. It only calls the public API of the
//! `crispen` library and can be left out of any build.

pub mod app;
mod curves;
#[cfg(feature = "ofx")]
mod effects;
pub mod gfx;
mod nodes;
mod palettes;
mod scene;
mod scopes;
mod theme;
mod thumbs;
pub mod ui;
mod viewer;
mod window;

pub use app::{Next, Shell};
pub use window::{Options, run};
