//! OpenFX plug-ins as nodes.

use std::sync::Arc;

use crispen_core::grade::animate::{Animation, ParamError};
use crispen_core::grade::{CompoundId, Effect, GraphError, NodeGraph, NodeId, NodeKind};
use crispen_ofx::{OfxError, ParamInfo, ParamKind, Registry};
use serde_json::Value;

use crate::project::Target;
use crate::{Error, Result, Session};

fn is_number(kind: ParamKind) -> bool {
    use ParamKind::*;
    matches!(kind, Integer | Number | Color | Vector)
}

/// Fractional parameters are always written with a fraction, which is how
/// animation tells them from whole numbers.
fn settled(p: &ParamInfo, v: Value) -> Value {
    match (p.kind, v) {
        (ParamKind::Integer, v) => v,
        (_, Value::Array(list)) => list.into_iter().map(|v| settled(p, v)).collect(),
        (k, Value::Number(n)) if is_number(k) => n.as_f64().into(),
        (_, v) => v,
    }
}

impl Session {
    /// OpenFX plug-ins that can be added as nodes. The first call loads them.
    pub fn plugins(&self) -> &Arc<Registry> {
        self.engine().plugins()
    }

    /// Add a plug-in as a node after `after`, by default at the end.
    pub fn add_effect(&mut self, t: Target, after: Option<NodeId>, plugin: &str) -> Result<NodeId> {
        let g = &self.project().grade(t)?.graph;
        let last = g.node(g.output).ok().and_then(|n| n.compound);
        if let Some(c) = last.filter(|_| after.is_none()) {
            return self.add_effect_behind_compound(t, c, plugin);
        }
        self.insert_effect(t, plugin, |g, e| {
            g.insert_effect(after.unwrap_or(g.output), e)
        })
    }

    pub fn add_effect_behind_compound(
        &mut self,
        t: Target,
        compound: CompoundId,
        plugin: &str,
    ) -> Result<NodeId> {
        self.insert_effect(t, plugin, |g, e| {
            g.beside_compound(compound, |g, end| g.insert_effect(end, e))
        })
    }

    fn insert_effect(
        &mut self,
        t: Target,
        plugin: &str,
        insert: impl FnOnce(&mut NodeGraph, Effect) -> std::result::Result<NodeId, GraphError>,
    ) -> Result<NodeId> {
        let label = self.plugins().info(plugin)?.label;
        let effect = Effect {
            plugin: plugin.to_owned(),
            params: Default::default(),
        };
        self.edit(None, |p| {
            let g = &mut p.grade_mut(t)?.graph;
            let node = insert(g, effect)?;
            g.node_mut(node)?.label = label;
            Ok(node)
        })
    }

    pub(crate) fn set_effect_params(
        &mut self,
        t: Target,
        node: NodeId,
        patch: &Value,
        frame: Option<u32>,
        merge: Option<&str>,
    ) -> Result<()> {
        let Value::Object(patch) = patch else {
            return Err(Error::Invalid("parameters must be a JSON object".into()));
        };
        let effect = self.project().grade(t)?.graph.node(node)?.effect();
        let mut effect = effect.expect("checked by the caller").clone();
        let info = self.plugins().info(&effect.plugin)?;
        let mut set = Vec::new();
        for (name, value) in patch {
            let known = info.params.iter().find(|p| p.name == *name);
            let known = known.ok_or_else(|| OfxError::UnknownParam(name.clone()))?;
            if value.is_null() {
                effect.params.remove(name);
            } else {
                let value = settled(known, value.clone());
                effect.params.insert(name.clone(), value.clone());
                set.push((name.clone(), value));
            }
        }
        self.plugins().check(&effect.plugin, &effect.params)?;
        let gone = |a: &Animation| {
            let name = |p: &str| patch.get(p).is_some_and(Value::is_null);
            a.node == node && (name(&a.path) || a.path.rsplit_once('.').is_some_and(|p| name(p.0)))
        };
        self.edit(merge, |p| {
            let grade = p.grade_mut(t)?;
            // Back to the default means that nothing moves it any more.
            grade.animation.retain(|a| !gone(a));
            grade.change_node(node, frame, |kind| {
                if let NodeKind::Effect { effect } = kind {
                    effect
                        .params
                        .retain(|name, _| patch.get(name).is_none_or(|v| !v.is_null()));
                    effect.params.extend(set);
                }
                Ok(())
            })
        })
    }

    /// The effect with the parameter behind `path` written out, so that it can
    /// be animated. `None` for other nodes.
    pub(crate) fn keyable_effect(
        &self,
        t: Target,
        node: NodeId,
        path: &str,
    ) -> Result<Option<Effect>> {
        let Some(effect) = self.project().grade(t)?.graph.node(node)?.effect() else {
            return Ok(None);
        };
        let info = self.plugins().info(&effect.plugin)?;
        let find = |name: &str| info.params.iter().find(|p| p.name == name);
        let known = find(path).or_else(|| find(path.rsplit_once('.')?.0));
        let known = known.ok_or_else(|| OfxError::UnknownParam(path.to_owned()))?;
        if !is_number(known.kind) {
            return Err(ParamError::NotANumber(path.to_owned()).into());
        }
        let mut effect = effect.clone();
        let value = effect.params.remove(&known.name);
        let value = settled(known, value.unwrap_or_else(|| known.default.clone()));
        effect.params.insert(known.name.clone(), value);
        Ok(Some(effect))
    }
}
