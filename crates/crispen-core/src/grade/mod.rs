//! The grade model: tools, the node graph and animation.

pub mod animate;
pub mod curve;
pub mod graph;
pub mod limits;
pub mod settings;
pub mod tools;

pub use animate::{Animation, Interpolation, Keyframe};
pub use curve::Curve;
pub use graph::{
    BlendMode, Compound, CompoundId, Effect, GraphError, INPUT, Node, NodeGraph, NodeId, NodeKind,
    SCRIPT,
};
pub use settings::{ParamInfo, ParamKind};
pub use tools::*;
