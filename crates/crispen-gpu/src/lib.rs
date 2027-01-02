//! Runs [`crispen_core`] plans as compute shaders.

mod between;
mod context;
mod denoise;
mod depth;
mod edges;
mod encoder;
mod layers;
mod memory;
mod network;
mod outline;
mod prores;
mod renderer;
mod script;
mod staging;
mod trouble;
mod unet;

pub use context::{Context, GpuError};
pub use denoise::{DenoiseError, Denoiser};
pub use depth::{DEPTH_PICTURE_SIDE, DepthNetwork};
pub use encoder::{ObjectEncoder, PICTURE_SIDE, Studied};
pub use memory::{MOST_PICTURES, MOST_POINTERS, ObjectMemory, Remembered};
pub use outline::{MOST_POINTS, OUTLINE_SIDE, OutlineNetwork, Outlines};
pub use renderer::{Arrived, Frame, GpuEffects, Pending, Pixels, Renderer, ScopeData, Source};
pub use trouble::{DeviceExt, Watch};
pub use wgpu;

/// WGSL `encode` and `decode` for a `Tf`, which holds a
/// [`TransferParams`](crispen_core::color::transfer::TransferParams).
pub const TRANSFER_WGSL: &str = include_str!("../shaders/transfer.wgsl");

/// The complete shader, with offsets generated from the core's block layout.
pub fn shader_source() -> String {
    [
        &crispen_core::engine::block::wgsl_constants(),
        TRANSFER_WGSL,
        include_str!("../shaders/point.wgsl"),
        include_str!("../shaders/passes.wgsl"),
    ]
    .concat()
}
