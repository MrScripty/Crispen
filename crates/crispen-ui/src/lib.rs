//! The desktop interface of Crispen. It only calls the public API of the
//! `crispen` library and can be left out of any build.

pub mod app;
mod curves;
mod effects;
pub mod gfx;
mod nodes;
mod palettes;
mod reel;
mod scene;
mod scopes;
pub mod surface;
mod theme;
mod thumbs;
pub mod ui;
mod viewer;
mod window;

pub use app::{Next, Shell};
pub use window::{Options, run};
