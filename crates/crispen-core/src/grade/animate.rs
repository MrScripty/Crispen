//! Keyframed parameters.
//!
//! A track names a number inside a node by its JSON path, for example
//! `primaries.gain.master` or `windows.0.center.1`, so every numeric parameter
//! can be animated without tool-specific code. For an effect it is the name of
//! a parameter, followed by `.0`, `.1` and so on where that has several numbers.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::graph::{Effect, NodeGraph, NodeId, NodeKind};
use super::limits;
use super::tools::Corrector;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Interpolation {
    Hold,
    Linear,
    #[default]
    Smooth,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keyframe {
    pub frame: u32,
    pub value: f32,
    /// How the value travels to the next key.
    #[serde(default)]
    pub interpolation: Interpolation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Animation {
    pub node: NodeId,
    pub path: String,
    /// Sorted by frame.
    pub keys: Vec<Keyframe>,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ParamError {
    #[error("no parameter at `{0}`")]
    UnknownPath(String),
    #[error("`{0}` is not a number")]
    NotANumber(String),
    #[error("invalid parameters: {0}")]
    Invalid(String),
    #[error("`{path}` goes from {low} to {high}, not {value}")]
    OutOfRange {
        path: String,
        value: f64,
        low: f64,
        high: f64,
    },
}

fn locate<'a>(root: &'a mut Value, path: &str) -> Option<&'a mut Value> {
    path.split('.').try_fold(root, |v, key| match v {
        Value::Object(m) => m.get_mut(key),
        Value::Array(a) => a.get_mut(key.parse::<usize>().ok()?),
        _ => None,
    })
}

fn to_value(c: &Corrector) -> Value {
    serde_json::to_value(c).expect("corrector parameters are plain data")
}

/// Reject numbers JSON cannot carry back (NaN and infinities become null).
fn from_value(v: Value) -> Result<Corrector, ParamError> {
    serde_json::from_value(v).map_err(|e| ParamError::Invalid(e.to_string()))
}

/// Read a numeric parameter by path.
pub fn get_param(c: &Corrector, path: &str) -> Result<f32, ParamError> {
    let mut v = to_value(c);
    let slot = locate(&mut v, path).ok_or_else(|| ParamError::UnknownPath(path.into()))?;
    slot.as_f64()
        .map(|n| n as f32)
        .ok_or_else(|| ParamError::NotANumber(path.into()))
}

/// The number a track of an effect stands for. Only parameters that are set
/// have one, since the core does not know a plug-in's defaults.
fn effect_slot<'a>(e: &'a mut Effect, path: &str) -> Option<&'a mut Value> {
    if e.params.contains_key(path) {
        return e.params.get_mut(path);
    }
    let (name, i) = path.rsplit_once('.')?;
    e.params.get_mut(name)?.get_mut(i.parse::<usize>().ok()?)
}

/// Read a numeric parameter of any node by path.
pub fn node_param(kind: &NodeKind, path: &str) -> Result<f32, ParamError> {
    match kind {
        NodeKind::Corrector { corrector } => get_param(corrector, path),
        NodeKind::Effect { effect } => effect_slot(&mut effect.clone(), path)
            .ok_or_else(|| ParamError::UnknownPath(path.into()))?
            .as_f64()
            .map(|n| n as f32)
            .ok_or_else(|| ParamError::NotANumber(path.into())),
        _ => Err(ParamError::UnknownPath(path.into())),
    }
}

/// Key what differs between two states of a node, where it is animated.
pub fn key_changes(
    tracks: &mut [Animation],
    node: NodeId,
    frame: u32,
    was: &NodeKind,
    now: &NodeKind,
) {
    for track in tracks.iter_mut().filter(|a| a.node == node) {
        if let (Ok(a), Ok(value)) = (node_param(was, &track.path), node_param(now, &track.path))
            && a != value
        {
            let before = track.keys.iter().rev().find(|k| k.frame <= frame);
            let interpolation = before.map_or(Interpolation::Smooth, |k| k.interpolation);
            track.set_key(Keyframe {
                frame,
                value,
                interpolation,
            });
        }
    }
}

/// Merge a partial JSON object into a corrector (RFC 7386). Unknown fields,
/// wrong types and values out of range are refused, and `c` is unchanged on error.
pub fn merge_params(c: &mut Corrector, patch: &Value) -> Result<(), ParamError> {
    fn merge(target: &mut Value, patch: &Value) {
        match (target, patch) {
            (Value::Object(t), Value::Object(p)) => {
                for (k, v) in p {
                    // Kept even when unknown, so deserialization reports it.
                    merge(t.entry(k.clone()).or_insert(Value::Null), v);
                }
            }
            (t, p) => *t = p.clone(),
        }
    }
    let mut v = to_value(c);
    merge(&mut v, patch);
    let next = from_value(v)?;
    limits::check_all(patch)?;
    *c = next;
    Ok(())
}

impl Animation {
    pub fn value_at(&self, frame: u32) -> Option<f32> {
        let i = self.keys.partition_point(|k| k.frame <= frame);
        let after = self.keys.get(i);
        let Some(a) = i.checked_sub(1).map(|j| self.keys[j]) else {
            return after.map(|k| k.value);
        };
        let Some(b) = after else { return Some(a.value) };
        let t = (frame - a.frame) as f32 / (b.frame - a.frame) as f32;
        let t = match a.interpolation {
            Interpolation::Hold => 0.0,
            Interpolation::Linear => t,
            Interpolation::Smooth => t * t * (3.0 - 2.0 * t),
        };
        Some(a.value + (b.value - a.value) * t)
    }

    pub fn set_key(&mut self, key: Keyframe) {
        match self.keys.binary_search_by_key(&key.frame, |k| k.frame) {
            Ok(i) => self.keys[i] = key,
            Err(i) => self.keys.insert(i, key),
        }
    }
}

/// Replace a number, keeping whole numbers whole.
fn put(slot: &mut Value, x: f32) {
    if slot.is_f64() {
        *slot = x.into();
    } else if slot.is_number() {
        *slot = (x.round() as i64).into();
    }
}

/// The graph as it stands at `frame`. Tracks pointing at parameters that no
/// longer exist are ignored, so deleting a window cannot break a render.
pub fn at_frame(graph: &NodeGraph, tracks: &[Animation], frame: u32) -> NodeGraph {
    let mut g = graph.clone();
    for node in &mut g.nodes {
        let id = node.id;
        let mut mine = tracks.iter().filter(|t| t.node == id).peekable();
        if mine.peek().is_none() {
            continue;
        }
        let c = match &mut node.kind {
            NodeKind::Corrector { corrector } => corrector,
            NodeKind::Effect { effect } => {
                for t in mine {
                    if let (Some(x), Some(slot)) = (t.value_at(frame), effect_slot(effect, &t.path))
                    {
                        put(slot, x);
                    }
                }
                continue;
            }
            _ => continue,
        };
        let mut v = to_value(c);
        for t in mine {
            if let (Some(x), Some(slot)) = (t.value_at(frame), locate(&mut v, &t.path)) {
                // Counts, unlike other whole numbers, cannot be negative.
                put(slot, if slot.is_u64() { x.max(0.0) } else { x });
            }
        }
        if let Ok(new) = from_value(v) {
            **c = new;
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn merge_changes_only_named_fields() {
        let mut c = Corrector::default();
        merge_params(
            &mut c,
            &json!({"primaries": {"gain": {"r": 1.2}, "contrast": 1.1}}),
        )
        .unwrap();
        assert_eq!(c.primaries.gain.r, 1.2);
        assert_eq!(c.primaries.gain.g, 1.0);
        assert_eq!(c.primaries.contrast, 1.1);
    }

    #[test]
    fn merge_rejects_unknown_fields_and_leaves_input_alone() {
        let mut c = Corrector::default();
        let e = merge_params(&mut c, &json!({"primaries": {"gian": 2}})).unwrap_err();
        assert!(e.to_string().contains("gian"), "{e}");
        assert!(c.is_neutral());
    }

    #[test]
    fn keyframes_interpolate_and_hold_past_the_ends() {
        let key = |frame, value| Keyframe {
            frame,
            value,
            interpolation: Interpolation::Linear,
        };
        let track = Animation {
            node: 1,
            path: "primaries.gain.master".into(),
            keys: vec![key(10, 1.0), key(20, 2.0)],
        };
        let at = |f| {
            let g = at_frame(&NodeGraph::default(), std::slice::from_ref(&track), f);
            g.corrector(1).unwrap().primaries.gain.master
        };
        assert_eq!((at(0), at(15), at(30)), (1.0, 1.5, 2.0));
    }

    #[test]
    fn effects_are_animated_by_parameter_name() {
        let mut g = NodeGraph::default();
        let effect = Effect {
            plugin: "x".into(),
            params: serde_json::from_value(json!({"a.b": 1.0, "n": 1, "color": [0.0, 0.5]}))
                .unwrap(),
        };
        let node = g.insert_effect(1, effect).unwrap();
        let track = |path: &str| Animation {
            node,
            path: path.into(),
            keys: vec![Keyframe {
                frame: 0,
                value: -1.6,
                interpolation: Interpolation::Hold,
            }],
        };
        let g = at_frame(&g, &["a.b", "n", "color.1", "gone.1"].map(track), 3);
        let params = &g.node(node).unwrap().effect().unwrap().params;
        assert_eq!(params["n"], json!(-2));
        assert_eq!(params["a.b"].as_f64().unwrap() as f32, -1.6);
        assert_eq!(params["color"][1].as_f64().unwrap() as f32, -1.6);
        assert_eq!(params["color"][0], json!(0.0));
    }
}
