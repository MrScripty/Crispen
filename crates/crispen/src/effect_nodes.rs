//! Nodes that run OpenFX plug-ins or color scripts.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use crispen_core::grade::animate::{Animation, ParamError};
use crispen_core::grade::settings::{self, SettingError};
use crispen_core::grade::{
    CompoundId, Effect, GraphError, NodeGraph, NodeId, NodeKind, ParamInfo, SCRIPT,
};
use crispen_core::script::{Script, Sources};
use serde::Serialize;
use serde_json::Value;

use crate::project::Target;
use crate::{Error, Result, Session, not_found};

/// Something that can be added as a node, with the settings that it describes itself.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EffectInfo {
    pub id: String,
    pub label: String,
    pub params: Vec<ParamInfo>,
}

#[cfg(feature = "ofx")]
fn from_plugin(p: crispen_ofx::PluginInfo) -> EffectInfo {
    use crispen_core::grade::ParamKind;
    use crispen_ofx::ParamKind as Theirs;
    let param = |p: crispen_ofx::ParamInfo| ParamInfo {
        name: p.name,
        label: p.label,
        kind: match p.kind {
            Theirs::Integer => ParamKind::Integer,
            Theirs::Number => ParamKind::Number,
            Theirs::Boolean => ParamKind::Boolean,
            Theirs::Choice => ParamKind::Choice,
            Theirs::Color => ParamKind::Color,
            Theirs::Vector => ParamKind::Vector,
            Theirs::Text => ParamKind::Text,
            Theirs::Button => ParamKind::Button,
            Theirs::Group => ParamKind::Group,
        },
        default: p.default,
        range: p.range,
        options: p.options,
        group: p.group,
        hint: p.hint,
    };
    EffectInfo {
        id: p.id,
        label: p.label,
        params: p.params.into_iter().map(param).collect(),
    }
}

fn from_script(name: &str, script: &Script) -> EffectInfo {
    EffectInfo {
        id: format!("{SCRIPT}{name}"),
        label: name.to_owned(),
        params: script.params.clone(),
    }
}

impl Session {
    /// OpenFX plug-ins that can be added as nodes. The first call loads them.
    #[cfg(feature = "ofx")]
    pub fn plugins(&self) -> &Arc<crispen_ofx::Registry> {
        self.engine().plugins()
    }

    /// The scripts of the project, and then the plug-ins of this machine.
    pub fn effects(&self) -> Vec<EffectInfo> {
        let scripts = self.luts().scripts();
        let all = scripts.map(|(n, s)| from_script(n, s));
        #[cfg(feature = "ofx")]
        let all = all.chain(self.plugins().list().into_iter().map(from_plugin));
        all.collect()
    }

    fn script(&self, id: &str) -> Option<Result<&Arc<Script>>> {
        let name = id.strip_prefix(SCRIPT)?;
        let script = self.luts().script(name);
        Some(script.ok_or_else(|| not_found("script", name)))
    }

    pub fn effect_info(&self, id: &str) -> Result<EffectInfo> {
        if let Some(script) = self.script(id) {
            return Ok(from_script(&id[SCRIPT.len()..], script?));
        }
        #[cfg(feature = "ofx")]
        return Ok(from_plugin(self.plugins().info(id)?));
        #[cfg(not(feature = "ofx"))]
        return Err(not_found("effect", id));
    }

    /// Whether an effect takes these settings.
    pub fn check_effect(&self, id: &str, params: &BTreeMap<String, Value>) -> Result<()> {
        if let Some(script) = self.script(id) {
            return Ok(script?.check(params)?);
        }
        #[cfg(feature = "ofx")]
        self.plugins().check(id, params)?;
        Ok(())
    }

    // ── Scripts ─────────────────────────────────────────────────────────────

    /// Put a script into the project. It takes the place of one of the same name, whose
    /// nodes keep the settings that still fit. The project holds a copy with all that the
    /// script includes.
    pub fn add_script(&mut self, name: &str, script: Script) -> Result<()> {
        if name.trim().is_empty() {
            return Err(Error::Invalid("a script needs a name".into()));
        }
        self.library().insert_script(name, script);
        self.touch();
        Ok(())
    }

    /// Read a `.dctl` file into the project under its file name.
    pub fn import_script(&mut self, path: &Path) -> Result<String> {
        let script = Script::open(path)?;
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        self.add_script(&name, script)?;
        Ok(name.into_owned())
    }

    /// Read a script again from the file that it came from.
    pub fn reload_script(&mut self, name: &str) -> Result<()> {
        let script = self.luts().script(name);
        let script = script.ok_or_else(|| not_found("script", name))?;
        let path = script.sources.path.clone();
        let path = path.ok_or_else(|| Error::Invalid(format!("`{name}` has no file")))?;
        self.add_script(name, Script::open(&path)?)
    }

    /// Put a script that is given as text into the project.
    pub fn write_script(&mut self, name: &str, text: &str) -> Result<()> {
        self.add_script(name, Script::build(Sources::text(name, text))?)
    }

    /// Remove a script that no grade uses any more.
    pub fn remove_script(&mut self, name: &str) -> Result<()> {
        if self.luts().script(name).is_none() {
            return Err(not_found("script", name));
        }
        let uses = |g: &crate::Grade| {
            let effects = g.graph.nodes.iter().filter_map(|n| n.effect());
            effects.into_iter().any(|e| e.script() == Some(name))
        };
        if self.any_grade(uses) {
            let message = format!("script `{name}` is still used by a grade");
            return Err(Error::Invalid(message));
        }
        self.library().remove_script(name);
        self.touch();
        Ok(())
    }

    // ── Nodes ───────────────────────────────────────────────────────────────

    /// Add a plug-in or a script (`dctl:` and its name) as a node after `after`, by default at the end.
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
        let label = self.effect_info(plugin)?.label;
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
        let info = self.effect_info(&effect.plugin)?;
        // What a changed script does not take any more is gone.
        let stale: Vec<String> = match effect.script() {
            Some(_) => settings::stale(&info.params, &effect.params),
            None => Vec::new(),
        };
        effect.params.retain(|name, _| !stale.contains(name));
        let mut set = Vec::new();
        for (name, value) in patch {
            let known = info.params.iter().find(|p| p.name == *name);
            let known = known.ok_or_else(|| SettingError::Unknown(name.clone()))?;
            if value.is_null() {
                effect.params.remove(name);
            } else {
                let value = known.settled(value.clone());
                effect.params.insert(name.clone(), value.clone());
                set.push((name.clone(), value));
            }
        }
        self.check_effect(&effect.plugin, &effect.params)?;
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
                    effect.params.retain(|name, _| {
                        !stale.contains(name) && patch.get(name).is_none_or(|v| !v.is_null())
                    });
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
        let info = self.effect_info(&effect.plugin)?;
        let find = |name: &str| info.params.iter().find(|p| p.name == name);
        let known = find(path).or_else(|| find(path.rsplit_once('.')?.0));
        let known = known.ok_or_else(|| SettingError::Unknown(path.to_owned()))?;
        if !known.is_number() {
            return Err(ParamError::NotANumber(path.to_owned()).into());
        }
        let mut effect = effect.clone();
        let value = effect.params.remove(&known.name);
        let value = known.settled(value.unwrap_or_else(|| known.default.clone()));
        effect.params.insert(known.name.clone(), value);
        Ok(Some(effect))
    }
}
