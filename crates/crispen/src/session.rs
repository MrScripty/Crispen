use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crispen_core::cdl::Cdl;
use crispen_core::color::{ColorSpace, OutputTransform};
use crispen_core::engine::plan::RenderRequest;
use crispen_core::grade::animate::{merge_params, node_param};
use crispen_core::grade::limits;
use crispen_core::grade::*;
use crispen_core::scopes::Scopes;
use crispen_core::script::{Script, Sources};
use crispen_core::{Image, Lens, Lut, LutLibrary, NoMasks, Sizing, View};
use crispen_io::{MediaInfo, RawSettings, StillFormat};
use serde::{Deserialize, Serialize};

use crate::engine::{Engine, FrameOptions, Rendered, Shot};
use crate::export::{ExportFormat, ExportJob, ExportRequest, numbered};
use crate::live::is_live;
use crate::masks::{ClipMasks, MaskLibrary, SavedDepth, SavedObject};
use crate::project::*;
use crate::recovery::Lost;
use crate::{Error, Result, not_found, shared};

const HISTORY: usize = 200;

/// Where a new node goes, relative to an existing one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NodePlacement {
    #[default]
    After,
    Before,
    /// Beside the node, averaged with it.
    Parallel,
    /// On top of the node, blended by its key.
    Layer,
    /// Affects what the node's key leaves out.
    Outside,
    /// Three nodes that grade red, green and blue separately.
    SplitterCombiner,
}

/// The grades of groups and of the timeline have no nodes at first. Whoever changes the
/// first one gets it.
fn start(g: &mut NodeGraph, node: NodeId) {
    if g.nodes.is_empty() && node == 1 {
        g.append(Corrector::default());
    }
}

fn place(
    g: &mut NodeGraph,
    beside: NodeId,
    at: NodePlacement,
) -> std::result::Result<NodeId, GraphError> {
    if beside == INPUT {
        return Ok(g.append(Corrector::default()));
    }
    match at {
        NodePlacement::After => g.insert_after(beside, Corrector::default()),
        NodePlacement::Before => g.insert_before(beside, Corrector::default()),
        NodePlacement::Parallel => g.add_parallel(beside),
        NodePlacement::Layer => g.add_layer(beside),
        NodePlacement::Outside => g.add_outside(beside),
        NodePlacement::SplitterCombiner => Ok(g.add_splitter_combiner(beside)?[0]),
    }
}

fn around(
    g: &mut NodeGraph,
    compound: CompoundId,
    at: NodePlacement,
) -> std::result::Result<NodeId, GraphError> {
    match at {
        NodePlacement::Before => g.insert_before_compound(compound, Corrector::default()),
        _ => g.beside_compound(compound, |g, end| place(g, end, at)),
    }
}

/// The project file: the project plus its lookup tables as `.cube` text, and its scripts.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectFile {
    project: Project,
    #[serde(default)]
    luts: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    scripts: BTreeMap<String, Sources>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    objects: Vec<SavedObject>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    depths: Vec<SavedDepth>,
}

/// What goes into a project file. Cheap to make, and may be written on another thread.
pub(crate) struct Copy {
    project: Arc<Project>,
    luts: Arc<LutLibrary>,
    masks: Arc<MaskLibrary>,
}

impl Copy {
    /// Write a project file. One that was there before stays whole if this fails.
    pub fn write(&self, path: &Path) -> Result<()> {
        let fail = |message: String| Error::Project {
            path: path.display().to_string(),
            message,
        };
        let luts = self.luts.names().map(|n| {
            (
                n.to_owned(),
                self.luts.get(n).expect("listed by the library").to_cube(),
            )
        });
        let scripts = self.luts.scripts();
        let scripts = scripts.map(|(n, s)| (n.to_owned(), s.sources.clone()));
        let file = ProjectFile {
            project: (*self.project).clone(),
            luts: luts.collect(),
            scripts: scripts.collect(),
            objects: self.masks.save(&self.project),
            depths: self.masks.save_depths(&self.project),
        };
        let text = serde_json::to_string_pretty(&file).map_err(|e| fail(e.to_string()))?;
        write_whole(path, &text).map_err(|e| fail(e.to_string()))
    }
}

/// Write a file. One that was there before stays whole if this fails.
pub(crate) fn write_whole(path: &Path, text: &str) -> std::io::Result<()> {
    let partial = path.with_extension(format!("partial-{}", std::process::id()));
    let written = std::fs::write(&partial, text).and_then(|()| std::fs::rename(&partial, path));
    written.inspect_err(|_| {
        let _ = std::fs::remove_file(&partial);
    })
}

/// A project being worked on.
pub struct Session {
    project: Arc<Project>,
    luts: Arc<LutLibrary>,
    pub(crate) masks: Arc<MaskLibrary>,
    /// [`MaskLibrary::changes`] when the project was saved.
    saved_masks: u64,
    undo: Vec<Arc<Project>>,
    redo: Vec<Arc<Project>>,
    /// Consecutive edits with the same key become one undo step.
    merging: Option<String>,
    revision: u64,
    saved: Arc<Project>,
    path: Option<PathBuf>,
    pub(crate) engine: Engine,
    exports: Vec<Arc<ExportJob>>,
    pub(crate) cuts: crate::cuts::Searches,
    #[cfg(feature = "objects")]
    pub(crate) finder: Arc<crate::objects::Finder>,
    #[cfg(feature = "objects")]
    pub(crate) objects: Vec<Arc<crate::objects::ObjectJob>>,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

/// Background work ends with its session.
impl Drop for Session {
    fn drop(&mut self) {
        self.stop_work();
    }
}

impl Session {
    pub fn new() -> Self {
        Self::with_engine(Engine::new())
    }

    pub fn with_engine(engine: Engine) -> Self {
        let project = Arc::new(Project::default());
        Self {
            saved: project.clone(),
            project,
            luts: Arc::default(),
            masks: Arc::default(),
            saved_masks: 0,
            undo: Vec::new(),
            redo: Vec::new(),
            merging: None,
            revision: 1,
            path: None,
            engine,
            exports: Vec::new(),
            cuts: Default::default(),
            #[cfg(feature = "objects")]
            finder: Arc::default(),
            #[cfg(feature = "objects")]
            objects: Vec::new(),
        }
    }

    // ── Project ─────────────────────────────────────────────────────────────

    pub fn project(&self) -> &Project {
        &self.project
    }

    /// The project as it is now, unaffected by later edits.
    pub fn snapshot(&self) -> Arc<Project> {
        self.project.clone()
    }

    pub fn luts(&self) -> &LutLibrary {
        &self.luts
    }

    /// Outlines of the objects that nodes are limited to.
    pub fn masks(&self) -> &MaskLibrary {
        &self.masks
    }

    pub fn device_name(&self) -> String {
        self.engine.device_name()
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub(crate) fn touch(&mut self) {
        self.revision += 1;
    }

    /// Changes whenever a render could look different.
    pub fn revision(&self) -> u64 {
        self.revision + self.masks.changes()
    }

    pub fn is_modified(&self) -> bool {
        !Arc::ptr_eq(&self.project, &self.saved) || self.masks.changes() != self.saved_masks
    }

    fn replace(
        &mut self,
        project: Project,
        luts: LutLibrary,
        masks: MaskLibrary,
        path: Option<PathBuf>,
    ) {
        #[cfg(feature = "objects")]
        self.objects.iter().for_each(|j| j.cancel());
        // The revision must not fall when the new library counts from zero.
        self.revision += self.masks.changes();
        self.saved_masks = masks.changes();
        self.masks = Arc::new(masks);
        self.project = Arc::new(project);
        self.saved = self.project.clone();
        self.luts = Arc::new(luts);
        self.undo.clear();
        self.redo.clear();
        self.merging = None;
        self.cuts.clear();
        self.revision += 1;
        self.path = path;
    }

    /// Start over with an empty project.
    pub fn reset(&mut self) {
        self.replace(
            Project::default(),
            LutLibrary::default(),
            MaskLibrary::default(),
            None,
        );
    }

    pub fn open(&mut self, path: &Path) -> Result<()> {
        let (project, luts, masks) = read_project(path)?;
        self.replace(project, luts, masks, Some(path.to_owned()));
        Ok(())
    }

    /// Go on with what a program that ended had not saved. It still is unsaved here.
    pub fn recover(&mut self, lost: &Lost) -> Result<()> {
        let (project, luts, masks) = read_project(&lost.copy())?;
        self.replace(project, luts, masks, lost.saved_as.clone());
        self.saved = Arc::default();
        Ok(())
    }

    pub fn save(&mut self, path: &Path) -> Result<()> {
        // Counted first, so that outlines found meanwhile stay unsaved changes.
        let changes = self.masks.changes();
        self.copy().write(path)?;
        self.saved = self.project.clone();
        self.saved_masks = changes;
        self.path = Some(path.to_owned());
        Ok(())
    }

    /// All that a project file holds, as it is now.
    pub(crate) fn copy(&self) -> Copy {
        Copy {
            project: self.project.clone(),
            luts: self.luts.clone(),
            masks: self.masks.clone(),
        }
    }

    /// Change the project as one undo step. Nothing changes when `f` or the
    /// checks afterwards fail. Pass the same `merge` key for every step of a
    /// drag to make the whole drag one step.
    pub fn edit<T>(
        &mut self,
        merge: Option<&str>,
        f: impl FnOnce(&mut Project) -> Result<T>,
    ) -> Result<T> {
        let mut next = (*self.project).clone();
        let result = f(&mut next)?;
        next.check(Some(&self.project))?;
        if next == *self.project {
            return Ok(result);
        }
        let continues = merge.is_some() && self.merging.as_deref() == merge;
        let before = std::mem::replace(&mut self.project, Arc::new(next));
        if !continues {
            self.undo.push(before);
            if self.undo.len() > HISTORY {
                self.undo.remove(0);
            }
        }
        self.redo.clear();
        self.merging = merge.map(str::to_owned);
        self.revision += 1;
        Ok(result)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self) -> bool {
        let Some(p) = self.undo.pop() else {
            return false;
        };
        self.redo.push(std::mem::replace(&mut self.project, p));
        self.merging = None;
        self.revision += 1;
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(p) = self.redo.pop() else {
            return false;
        };
        self.undo.push(std::mem::replace(&mut self.project, p));
        self.merging = None;
        self.revision += 1;
        true
    }

    // ── Clips ───────────────────────────────────────────────────────────────

    /// Add a still, numbered sequence (`shot.####.exr`) or video. Without a
    /// `space`, the file's own tag or the convention for its type is used.
    pub fn import(&mut self, path: &Path, space: Option<ColorSpace>) -> Result<ClipId> {
        let path = self.fresh(path)?;
        self.add_clip(path, space)
    }

    /// Import several files as [`import`](Self::import) does, much faster than one
    /// by one. Stops at the first that cannot be read.
    pub fn import_all(&mut self, files: &[PathBuf]) -> Result<Vec<ClipId>> {
        let files = files.iter().map(|f| self.fresh(f));
        let files = files.collect::<Result<Vec<_>>>()?;
        self.engine.look_at(files.iter().cloned());
        let each = files.into_iter();
        each.map(|f| self.add_clip(f, None)).collect()
    }

    /// The whole path of a file, about which nothing is remembered.
    fn fresh(&mut self, path: &Path) -> Result<PathBuf> {
        let path = if is_live(path) {
            path.to_owned()
        } else {
            std::path::absolute(path)
                .map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))?
        };
        self.engine.forget(&path);
        self.cuts.retain(|(file, _), _| *file != path);
        Ok(path)
    }

    fn add_clip(&mut self, path: PathBuf, space: Option<ColorSpace>) -> Result<ClipId> {
        let (scene, info) = if !is_live(&path) && crispen_scene::is_scene(&path) {
            let (settings, info) = self.engine.open_scene(&path)?;
            (Some(settings), info)
        } else {
            (None, self.engine.info(&path)?.clone())
        };
        self.edit(None, |p| {
            let mut clip = new_clip(p, &info, space);
            clip.scene = scene;
            let id = clip.id;
            p.clips.push(Arc::new(clip));
            Ok(id)
        })
    }

    pub fn remove_clip(&mut self, id: ClipId) -> Result<()> {
        self.edit(None, |p| {
            p.clip(id)?;
            p.clips.retain(|c| c.id != id);
            Ok(())
        })
    }

    /// Read about the media of all clips now, which is much faster than when
    /// [`media_info`](Self::media_info) is asked about one after another.
    pub fn look_at_media(&mut self) {
        let files = self.project.clips.iter().map(|c| c.path.clone());
        self.engine.look_at(files);
    }

    pub fn media_info(&mut self, id: ClipId) -> Result<MediaInfo> {
        self.engine.clip_info(self.project.clip(id)?)
    }

    /// Whether a clip can be developed with these settings.
    pub fn check_raw(&mut self, id: ClipId, raw: &RawSettings) -> Result<()> {
        raw.check().map_err(|e| Error::Invalid(e.to_string()))?;
        let info = self.media_info(id)?;
        let Some(shot) = info.raw else {
            return Err(Error::Invalid(format!(
                "{} has no raw settings; only Blackmagic RAW does",
                info.path.display()
            )));
        };
        match raw.iso {
            Some(iso) if iso != shot.iso && !shot.isos.contains(&iso) => Err(Error::Invalid(
                format!("this clip offers ISO {:?}", shot.isos),
            )),
            _ => Ok(()),
        }
    }

    /// Develop a camera raw clip differently. Settings left out are as the
    /// camera recorded them.
    pub fn set_raw(&mut self, id: ClipId, raw: RawSettings, merge: Option<&str>) -> Result<()> {
        self.check_raw(id, &raw)?;
        self.edit(merge, |p| {
            p.clip_mut(id)?.raw = raw;
            Ok(())
        })
    }

    /// Put a clip into a group, creating the group, or take it out.
    pub fn set_group(&mut self, id: ClipId, group: Option<&str>) -> Result<()> {
        self.edit(None, |p| {
            if let Some(g) = group {
                if g.trim().is_empty() {
                    return Err(Error::Invalid("a group needs a name".into()));
                }
                p.groups.entry(g.to_owned()).or_default();
            }
            p.clip_mut(id)?.group = group.map(str::to_owned);
            Ok(())
        })
    }

    /// Start a new version from the current grade, or a fresh one.
    pub fn add_version(&mut self, id: ClipId, name: Option<&str>, fresh: bool) -> Result<usize> {
        self.edit(None, |p| {
            let c = p.clip_mut(id)?;
            let grade = if fresh {
                Grade::default()
            } else {
                c.grade().clone()
            };
            let name = name.map_or_else(
                || format!("Version {}", c.versions.len() + 1),
                str::to_owned,
            );
            let textures = if fresh {
                Default::default()
            } else {
                c.versions[c.active_version].textures.clone()
            };
            c.versions.push(Version {
                name,
                grade,
                textures,
            });
            c.active_version = c.versions.len() - 1;
            Ok(c.active_version)
        })
    }

    pub fn select_version(&mut self, id: ClipId, index: usize) -> Result<()> {
        self.edit(None, |p| {
            let c = p.clip_mut(id)?;
            if index >= c.versions.len() {
                return Err(not_found("version", index));
            }
            c.active_version = index;
            Ok(())
        })
    }

    // ── Grades ──────────────────────────────────────────────────────────────

    pub fn add_node(
        &mut self,
        t: Target,
        beside: Option<NodeId>,
        at: NodePlacement,
    ) -> Result<NodeId> {
        self.edit(None, |p| {
            let g = &mut p.grade_mut(t)?.graph;
            let Some(beside) = beside else {
                // The end of the graph is behind a compound, not in it.
                if let Some(c) = g.node(g.output).ok().and_then(|n| n.compound) {
                    return Ok(around(g, c, at)?);
                }
                let last = g.output;
                return Ok(place(g, last, at)?);
            };
            Ok(place(g, beside, at)?)
        })
    }

    /// Add a corrector beside a compound as if that were a single node.
    pub fn add_node_beside_compound(
        &mut self,
        t: Target,
        compound: CompoundId,
        at: NodePlacement,
    ) -> Result<NodeId> {
        self.edit_graph(t, |g| around(g, compound, at))
    }

    /// Edit a graph's structure directly.
    pub fn edit_graph<T>(
        &mut self,
        t: Target,
        f: impl FnOnce(&mut NodeGraph) -> std::result::Result<T, GraphError>,
    ) -> Result<T> {
        self.edit(None, |p| Ok(f(&mut p.grade_mut(t)?.graph)?))
    }

    /// Change a node's parameters in place.
    pub fn edit_node(
        &mut self,
        t: Target,
        node: NodeId,
        merge: Option<&str>,
        f: impl FnOnce(&mut Corrector),
    ) -> Result<()> {
        self.edit(merge, |p| {
            let graph = &mut p.grade_mut(t)?.graph;
            start(graph, node);
            f(graph.corrector_mut(node)?);
            Ok(())
        })
    }

    /// Merge a partial JSON object into a node's parameters (RFC 7386).
    /// Unknown names and values out of range are refused. On an effect, null
    /// restores a default.
    pub fn set_params(
        &mut self,
        t: Target,
        node: NodeId,
        patch: &serde_json::Value,
        merge: Option<&str>,
    ) -> Result<()> {
        self.change_params(t, node, patch, None, merge)
    }

    /// Like [`Self::set_params`], but where a changed parameter is animated,
    /// its value is keyed at `frame`.
    pub fn set_params_at(
        &mut self,
        t: Target,
        node: NodeId,
        patch: &serde_json::Value,
        frame: u32,
        merge: Option<&str>,
    ) -> Result<()> {
        self.change_params(t, node, patch, Some(frame), merge)
    }

    fn change_params(
        &mut self,
        t: Target,
        node: NodeId,
        patch: &serde_json::Value,
        frame: Option<u32>,
        merge: Option<&str>,
    ) -> Result<()> {
        let mut graph = self.project.grade(t)?.graph.clone();
        start(&mut graph, node);
        if graph.node(node)?.effect().is_some() {
            return self.set_effect_params(t, node, patch, frame, merge);
        }
        let mut next = graph.corrector(node)?.clone();
        let (before, skies) = (next.matte.file(), next.sky.file());
        merge_params(&mut next, patch)?;
        let file = next.matte.file();
        if file != before && !file.path.is_empty() {
            self.engine.check_matte(&file)?;
        }
        let sky = next.sky.file();
        if sky != skies && !sky.path.is_empty() {
            self.engine.info(Path::new(&sky.path))?;
        }
        self.edit(merge, |p| {
            let grade = p.grade_mut(t)?;
            start(&mut grade.graph, node);
            grade.change_node(node, frame, |kind| {
                if let NodeKind::Corrector { corrector } = kind {
                    merge_params(corrector, patch)?;
                }
                Ok(())
            })
        })
    }

    /// Layers of an OpenEXR file that a node's matte can be read from.
    pub fn matte_layers(&self, file: &Path) -> Result<Vec<String>> {
        if is_live(file) {
            return Ok(self.engine.live(file)?.names());
        }
        if crispen_scene::is_scene(file) {
            let scene = crispen_scene::Scene::open(file)?;
            return Ok(scene.objects.iter().map(|o| o.name.clone()).collect());
        }
        Ok(crispen_io::Media::layers(file)?)
    }

    /// Limit a node with a matte from another file.
    pub fn use_matte(&mut self, t: Target, node: NodeId, file: &Path) -> Result<()> {
        self.engine.info(file)?;
        let path = file.to_string_lossy().into_owned();
        self.edit_node(t, node, None, |c| {
            (c.matte.path, c.matte.enabled) = (path, true);
            c.matte.layer.clear();
        })
    }

    /// Put the picture or video in a file where a node's key is.
    pub fn use_sky(&mut self, t: Target, node: NodeId, file: &Path) -> Result<()> {
        self.engine.info(file)?;
        let path = file.to_string_lossy().into_owned();
        self.edit_node(t, node, None, |c| {
            (c.sky.path, c.sky.kind) = (path, SkyKind::Picture);
        })
    }

    /// Make a clip the left eye of a stereoscopic shot, change how its eyes line
    /// up, or with `None` make it an ordinary one.
    pub fn set_stereo(
        &mut self,
        clip: ClipId,
        stereo: Option<Stereo>,
        merge: Option<&str>,
    ) -> Result<()> {
        if let Some(s) = &stereo {
            self.engine.info(&s.right)?;
        }
        self.edit(merge, |p| {
            p.clip_mut(clip)?.stereo = stereo;
            Ok(())
        })
    }

    /// Replace a whole grade, for example with one from another clip.
    pub fn set_grade(&mut self, t: Target, grade: Grade) -> Result<()> {
        self.edit(None, |p| {
            *p.grade_mut(t)? = grade;
            Ok(())
        })
    }

    /// Put a grade behind the one that is there, keyframes included.
    pub fn append_grade(&mut self, t: Target, grade: &Grade) -> Result<()> {
        self.edit(None, |p| {
            let own = p.grade_mut(t)?;
            let ids = own.graph.append_graph(&grade.graph);
            for a in &grade.animation {
                if let Some(node) = ids.get(&a.node) {
                    own.animation.push(Animation {
                        node: *node,
                        ..a.clone()
                    });
                }
            }
            Ok(())
        })
    }

    /// Share a node under a name, or no longer. Nodes of one name have the same
    /// settings in every grade of the project; editing one edits all. A node
    /// that takes a name already in use takes over its settings.
    pub fn share_node(&mut self, t: Target, node: NodeId, name: Option<&str>) -> Result<()> {
        if name.is_some_and(|n| n.trim().is_empty()) {
            return Err(Error::Invalid("a shared node needs a name".into()));
        }
        self.edit(None, |p| {
            let graph = &mut p.grade_mut(t)?.graph;
            graph.corrector(node)?;
            graph.node_mut(node)?.shared = name.map(str::to_owned);
            Ok(())
        })
    }

    /// Names of the project's shared nodes.
    pub fn shared_nodes(&self) -> Vec<String> {
        shared::names(&self.project)
    }

    /// Key a numeric parameter such as `primaries.gain.master`. Without a
    /// value, its present value is keyed.
    pub fn set_keyframe(
        &mut self,
        t: Target,
        node: NodeId,
        path: &str,
        frame: u32,
        value: Option<f32>,
        interpolation: Interpolation,
    ) -> Result<()> {
        let effect = self.keyable_effect(t, node, path)?;
        self.edit(None, |p| {
            let grade = p.grade_mut(t)?;
            let slot = grade.graph.node_mut(node)?;
            if let Some(effect) = effect {
                slot.kind = NodeKind::Effect { effect };
            }
            let now = node_param(&slot.kind, path)?;
            if let (NodeKind::Corrector { .. }, Some(v)) = (&slot.kind, value) {
                limits::check(path, v.into())?;
            }
            let track = grade
                .animation
                .iter()
                .position(|a| a.node == node && a.path == path);
            let i = track.unwrap_or_else(|| {
                grade.animation.push(Animation {
                    node,
                    path: path.into(),
                    keys: Vec::new(),
                });
                grade.animation.len() - 1
            });
            let track = &mut grade.animation[i];
            let value = value.or_else(|| track.value_at(frame)).unwrap_or(now);
            if !value.is_finite() {
                return Err(Error::Invalid("a keyframe needs a finite value".into()));
            }
            track.set_key(Keyframe {
                frame,
                value,
                interpolation,
            });
            Ok(())
        })
    }

    /// Keep a window's shape and place at a frame as its pose there. From then on, it
    /// changes between its poses, and changes at a frame are kept there.
    pub fn pose_window(
        &mut self,
        t: Target,
        node: NodeId,
        window: usize,
        frame: u32,
    ) -> Result<()> {
        self.edit(None, |p| {
            let c = p.grade_mut(t)?.graph.corrector_mut(node)?;
            let w = c.windows.get_mut(window);
            let w = w.ok_or_else(|| not_found("window", window))?;
            w.pose(frame);
            w.keep_pose(frame);
            Ok(())
        })
    }

    /// Remove a window's pose at a frame, or all. After the last one, the window stays as
    /// it was there; without a frame, as it was in its first.
    pub fn remove_window_pose(
        &mut self,
        t: Target,
        node: NodeId,
        window: usize,
        frame: Option<u32>,
    ) -> Result<()> {
        self.edit(None, |p| {
            let c = p.grade_mut(t)?.graph.corrector_mut(node)?;
            let w = c.windows.get_mut(window);
            let w = w.ok_or_else(|| not_found("window", window))?;
            let (first, before) = (w.poses.first().map_or(0, |p| p.frame), w.poses.len());
            w.pose(frame.unwrap_or(first));
            w.poses.retain(|p| frame.is_some_and(|f| f != p.frame));
            if w.poses.len() == before {
                return Err(not_found("pose at frame", frame.unwrap_or(0)));
            }
            Ok(())
        })
    }

    /// Remove one key, or the whole track.
    pub fn remove_keyframe(
        &mut self,
        t: Target,
        node: NodeId,
        path: &str,
        frame: Option<u32>,
    ) -> Result<()> {
        self.edit(None, |p| {
            let a = &mut p.grade_mut(t)?.animation;
            let track = a.iter_mut().find(|a| a.node == node && a.path == path);
            let track = track.ok_or_else(|| not_found("keyframe track", path))?;
            let before = track.keys.len();
            track.keys.retain(|k| frame.is_some_and(|f| f != k.frame));
            if track.keys.len() == before {
                return Err(not_found("keyframe", frame.unwrap_or_default()));
            }
            Ok(())
        })
    }

    // ── Stills, tables and CDL ──────────────────────────────────────────────

    pub fn grab_still(&mut self, clip: ClipId, frame: u32, name: Option<&str>) -> Result<StillId> {
        self.edit(None, |p| {
            let c = p.clip(clip)?.clone();
            let id = p.stills.iter().map(|s| s.id).max().unwrap_or(0) + 1;
            let still = Still {
                id,
                name: name.map_or_else(|| format!("{} {id}", c.name), str::to_owned),
                frame,
                group: c.group.as_ref().and_then(|g| p.groups.get(g)).cloned(),
                clip: c,
                timeline: p.timeline.clone(),
            };
            p.stills.push(Arc::new(still));
            Ok(id)
        })
    }

    pub fn remove_still(&mut self, id: StillId) -> Result<()> {
        self.edit(None, |p| {
            p.still(id)?;
            p.stills.retain(|s| s.id != id);
            Ok(())
        })
    }

    /// Give a clip the grade that a still was made with.
    pub fn apply_still(&mut self, id: StillId, clip: ClipId) -> Result<()> {
        let grade = self.project.still(id)?.clip.grade().clone();
        self.set_grade(Target::clip(clip), grade)
    }

    pub fn add_lut(&mut self, name: &str, lut: Lut) -> Result<()> {
        if name.trim().is_empty() {
            return Err(Error::Invalid("a LUT needs a name".into()));
        }
        Arc::make_mut(&mut self.luts).insert(name, lut);
        self.revision += 1;
        Ok(())
    }

    /// Read a `.cube` file into the library under its file name.
    pub fn import_lut(&mut self, path: &Path) -> Result<String> {
        let fail = |m: String| Error::Lut(format!("{}: {m}", path.display()));
        let text = std::fs::read_to_string(path).map_err(|e| fail(e.to_string()))?;
        let lut = Lut::parse_cube(&text).map_err(|e| fail(e.to_string()))?;
        let name = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        self.add_lut(&name, lut)?;
        Ok(name)
    }

    pub(crate) fn library(&mut self) -> &mut LutLibrary {
        Arc::make_mut(&mut self.luts)
    }

    /// Whether this holds for any grade of the project, those of stills included.
    pub(crate) fn any_grade(&self, f: impl Fn(&Grade) -> bool) -> bool {
        let p = &self.project;
        let group = |g: &Group| f(&g.pre) || f(&g.post);
        let clip = |c: &Clip| c.versions.iter().flat_map(Version::grades).any(&f);
        let still =
            |s: &Still| clip(&s.clip) || f(&s.timeline) || s.group.as_ref().is_some_and(group);
        f(&p.timeline)
            || p.groups.values().any(group)
            || p.clips.iter().any(|c| clip(c))
            || p.stills.iter().any(|s| still(s))
    }

    /// Remove a table that no grade uses any more.
    pub fn remove_lut(&mut self, name: &str) -> Result<()> {
        if self.luts.get(name).is_none() {
            return Err(not_found("LUT", name));
        }
        let uses = |g: &Grade| {
            let correctors = g.graph.nodes.iter().filter_map(Node::corrector);
            let mut luts = correctors.filter_map(|c| c.lut.as_ref());
            luts.any(|l| l.name == name)
        };
        let output = self.project.color.output_lut.as_deref() == Some(name);
        let used = output || self.any_grade(uses);
        if used {
            return Err(Error::Invalid(format!(
                "LUT `{name}` is still used by a grade"
            )));
        }
        Arc::make_mut(&mut self.luts).remove(name);
        self.revision += 1;
        Ok(())
    }

    /// Bake a clip's grade into a table from `input` code values to the
    /// project's output. Also returns the tools a table cannot represent.
    pub fn bake_lut(
        &mut self,
        clip: ClipId,
        frame: u32,
        size: usize,
        input: Option<ColorSpace>,
    ) -> Result<(Lut, Vec<&'static str>)> {
        if !(2..=129).contains(&size) {
            return Err(Error::Invalid("the table size must be 2 to 129".into()));
        }
        let project = self.project.clone();
        let luts = self.luts.clone();
        let masks = self.masks.clone();
        let shot = shot(&project, &luts, &masks, clip, frame)?;
        let mut dropped = Vec::new();
        let mut graphs = shot.graphs();
        for n in graphs.iter_mut().flat_map(|(_, g)| &mut g.nodes) {
            // Scripts that only look at colors work in a table as well.
            let script = n.effect().and_then(|e| luts.script(e.script()?));
            if n.effect().is_some() && n.enabled && !script.is_some_and(|s| s.color_only) {
                n.enabled = false;
                dropped.push("effects");
            }
            if let Some(c) = n.corrector_mut() {
                strip_spatial(c, &mut dropped);
            }
        }
        if shot.clip.sizing != Sizing::default() {
            dropped.push("sizing");
        }
        if shot.clip.lens != Lens::default() {
            dropped.push("lens correction");
        }
        if shot.clip.stabilizer.is_active() {
            dropped.push("stabilizer");
        }
        dropped.sort_unstable();
        dropped.dedup();
        let step = 1.0 / (size - 1) as f32;
        let (n, w) = (size as u32, (size * size) as u32);
        let lattice = Image::from_fn(w, n, |x, y| {
            [
                (x % n) as f32 * step,
                (x / n) as f32 * step,
                y as f32 * step,
                1.0,
            ]
        });
        let request = RenderRequest {
            reach: &[],
            graphs: &graphs.iter().map(|(_, g)| g).collect::<Vec<_>>(),
            luts: &luts,
            source_size: [w, n],
            output_size: [w, n],
            source_space: input.unwrap_or(shot.clip.source_space),
            timeline: project.color.timeline,
            output: &project.color.output,
            output_lut: project.color.output_lut.as_deref(),
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &Default::default(),
            masks: &NoMasks,
            frame,
            view: View::Final,
            frames: 1,
            keep_timeline: false,
        };
        let out = self.engine.render_image(lattice, &request)?;
        let out = self.engine.read(&out)?;
        // Red varies fastest in both layouts; rows of the picture are blue
        // slices with green running along them.
        let lut = Lut::from_fn_3d(&shot.clip.name, size, |c| {
            let i = |v: f32| (v / step).round() as u32;
            let p = out.at(i(c[1]) * n + i(c[0]), i(c[2]));
            [p[0], p[1], p[2]]
        });
        Ok((lut, dropped))
    }

    /// The part of a node's primaries that an ASC CDL carries.
    pub fn cdl(&self, t: Target, node: NodeId) -> Result<Cdl> {
        let c = self.project.grade(t)?.graph.corrector(node)?;
        let mut cdl = Cdl::from_primaries(&c.primaries);
        cdl.id = self.project.clip(t.clip)?.name.clone();
        Ok(cdl)
    }

    pub fn apply_cdl(&mut self, t: Target, node: NodeId, cdl: &Cdl) -> Result<()> {
        self.edit_node(t, node, None, |c| cdl.apply_to(&mut c.primaries))
    }

    // ── Rendering ───────────────────────────────────────────────────────────

    pub fn render(&mut self, clip: ClipId, frame: u32, o: &FrameOptions) -> Result<Rendered> {
        let (project, luts, masks) = self.parts();
        self.engine
            .render(&shot(&project, &luts, &masks, clip, frame)?, o)
    }

    pub fn render_still(&mut self, id: StillId, o: &FrameOptions) -> Result<Rendered> {
        let (project, luts, masks) = self.parts();
        let s = project.still(id)?;
        let shot = Shot {
            clip: &s.clip,
            group: s.group.as_ref(),
            timeline: &s.timeline,
            color: &project.color,
            blanking: project.blanking,
            luts: &luts,
            masks: ClipMasks {
                library: &masks,
                clip: s.clip.id,
                file: &s.clip.path,
            },
            frame: s.frame,
        };
        self.engine.render(&shot, o)
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn read(&self, frame: &Rendered) -> Result<Arc<Image>> {
        self.engine.read(frame)
    }

    /// How to render pictures that must make sense without color management: for another
    /// display if the project's is HDR or none, and the space they are then in.
    pub fn preview_display(&self) -> (Option<OutputTransform>, ColorSpace) {
        let space = self.project.color.output.space;
        let transfer = space.transfer;
        if transfer.is_hdr_display() || transfer.is_scene_referred() {
            return (Some(OutputTransform::default()), ColorSpace::SRGB);
        }
        (None, space)
    }

    pub fn read_rgba8(&self, frame: &Rendered) -> Result<Vec<u8>> {
        self.engine.read_rgba8(frame)
    }

    /// Measure a frame rendered for the project's output.
    pub fn scopes(&self, frame: &Rendered) -> Result<Scopes> {
        self.engine.scopes(frame, self.project.color.output.space)
    }

    /// Write one finished frame, by default in the format its name implies.
    pub fn export_frame(
        &mut self,
        clip: ClipId,
        frame: u32,
        path: &Path,
        format: Option<StillFormat>,
        overwrite: bool,
    ) -> Result<()> {
        let format = format
            .or_else(|| StillFormat::for_path(path))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "{}: choose a format or use a known extension",
                    path.display()
                ))
            })?;
        self.guard_output(path, overwrite)?;
        let out = self.render(clip, frame, &FrameOptions::default())?;
        crate::export::write_still(
            &self.engine,
            &out,
            path,
            format,
            self.project.color.output.space,
        )
    }

    /// Refuse paths that hold a source of this project, and existing files
    /// unless replacing them was asked for.
    pub(crate) fn guard_output(&self, path: &Path, overwrite: bool) -> Result<()> {
        let real = std::fs::canonicalize(path).ok();
        let is_source = |c: &Clip| {
            let right = c.stereo.as_ref().map(|s| &s.right);
            std::iter::once(&c.path)
                .chain(right)
                .any(|p| p == path || (real.is_some() && std::fs::canonicalize(p).ok() == real))
        };
        if self.project.clips.iter().any(|c| is_source(c)) {
            return Err(Error::Invalid(format!(
                "{} is source media of this project",
                path.display()
            )));
        }
        if !overwrite && path.exists() {
            return Err(Error::Exists(path.display().to_string()));
        }
        Ok(())
    }

    /// Refuse an export that would replace something it should not.
    pub(crate) fn guard_export(
        &self,
        path: &Path,
        format: ExportFormat,
        [first, last]: [u32; 2],
        overwrite: bool,
    ) -> Result<()> {
        if self.exports.iter().any(|j| j.is_open() && j.path == path) {
            let e = format!("another export is writing {}", path.display());
            return Err(Error::Invalid(e));
        }
        if let ExportFormat::Video(_) = format {
            return self.guard_output(path, overwrite);
        }
        if first < last && numbered(path, 0) == path {
            let e = "name image sequences with ####, for example shot.####.exr";
            return Err(Error::Invalid(e.into()));
        }
        (first..=last).try_for_each(|f| self.guard_output(&numbered(path, f), overwrite))
    }

    /// Render a range of a clip to files on a background thread, with the grades
    /// of this moment. Exports run one after another.
    pub fn start_export(&mut self, request: ExportRequest) -> Result<Arc<ExportJob>> {
        let last = self.exports.last();
        let id = last.map_or(1, |j| j.id + 1);
        // One that was cancelled while it waited is over, but not those before it.
        let open = self.exports.iter().any(|j| j.is_open());
        let before = last.filter(|_| open).cloned();
        let info = self.media_info(request.clip)?;
        let job = ExportJob::start(id, request, info, self, before)?;
        self.exports.push(job.clone());
        Ok(job)
    }

    /// Render several clips, each to files of its own in the folder that `path` names.
    /// They are called like the clips, with a number behind names that repeat.
    /// Starts nothing if one of them cannot be written.
    pub fn export_each(
        &mut self,
        clips: &[ClipId],
        request: &ExportRequest,
    ) -> Result<Vec<Arc<ExportJob>>> {
        self.look_at_media();
        let mut paths: Vec<PathBuf> = Vec::new();
        for clip in clips {
            let info = self.media_info(*clip)?;
            let c = self.project.clip(*clip)?;
            let (stem, span) = (c.file_stem(), c.span(info.frames));
            let path = (1..)
                .map(|n| match n {
                    1 => stem.clone(),
                    n => format!("{stem} {n}"),
                })
                .map(|name| request.path.join(request.format.file_name(&name)))
                .find(|p| !paths.iter().any(|q| q.as_os_str().eq_ignore_ascii_case(p)))
                .expect("there is always another number");
            self.guard_export(&path, request.format, span, request.overwrite)?;
            paths.push(path);
        }
        let each = clips.iter().zip(paths);
        each.map(|(clip, path)| {
            self.start_export(ExportRequest {
                clip: *clip,
                followed_by: Vec::new(),
                path,
                range: None,
                ..request.clone()
            })
        })
        .collect()
    }

    pub fn exports(&self) -> &[Arc<ExportJob>] {
        &self.exports
    }

    /// Cancel exports and searches, and wait until their threads are gone. A
    /// program that exits without dropping its session must call this first:
    /// graphics drivers crash when a thread still uses them at that point.
    pub fn stop_work(&mut self) {
        #[cfg(feature = "objects")]
        self.objects.iter().for_each(|j| j.cancel());
        self.exports.iter().for_each(|j| j.cancel());
        #[cfg(feature = "objects")]
        self.objects.iter().for_each(|j| j.worker.join());
        self.exports.iter().for_each(|j| j.worker.join());
    }

    pub(crate) fn parts(&self) -> (Arc<Project>, Arc<LutLibrary>, Arc<MaskLibrary>) {
        (self.project.clone(), self.luts.clone(), self.masks.clone())
    }
}

/// Read a project file with its tables and outlines.
pub(crate) fn read_project(path: &Path) -> Result<(Project, LutLibrary, MaskLibrary)> {
    let fail = |message: String| Error::Project {
        path: path.display().to_string(),
        message,
    };
    let text = std::fs::read_to_string(path).map_err(|e| fail(e.to_string()))?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| fail(e.to_string()))?;
    match value["project"]["version"].as_u64() {
        Some(v) if v == PROJECT_VERSION as u64 => {}
        Some(v) => return Err(fail(format!("project version {v} is not supported"))),
        None => return Err(fail("this is not a Crispen project".into())),
    }
    let mut file: ProjectFile = serde_json::from_value(value).map_err(|e| fail(e.to_string()))?;
    file.project.check(None).map_err(|e| fail(e.to_string()))?;
    let mut luts = LutLibrary::default();
    for (name, text) in file.luts {
        let lut = Lut::parse_cube(&text).map_err(|e| fail(format!("LUT `{name}`: {e}")))?;
        luts.insert(name, lut);
    }
    for (name, sources) in file.scripts {
        let script = Script::build(sources);
        let script = script.map_err(|e| fail(format!("script `{name}`: {e}")))?;
        luts.insert_script(name, script);
    }
    // Media that moved together with the project is found next to it.
    let folder = path.parent().unwrap_or(Path::new("."));
    for c in &mut file.project.clips {
        let moved = |p: &Path| {
            let beside = p.file_name().map(|n| folder.join(n));
            beside.filter(|b| !p.exists() && b.exists())
        };
        if let Some(b) = moved(&c.path) {
            Arc::make_mut(c).path = b;
        }
        if let Some(b) = c.stereo.as_ref().and_then(|s| moved(&s.right))
            && let Some(s) = &mut Arc::make_mut(c).stereo
        {
            s.right = b;
        }
    }
    let masks = MaskLibrary::load(file.objects, file.depths, &file.project).map_err(fail)?;
    Ok((file.project, luts, masks))
}

/// An ungraded clip with the next free id, not yet part of the project.
pub(crate) fn new_clip(p: &Project, info: &MediaInfo, space: Option<ColorSpace>) -> Clip {
    Clip {
        id: p.clips.iter().map(|c| c.id).max().unwrap_or(0) + 1,
        name: info
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        source_space: space.unwrap_or_else(|| info.assumed_space()),
        path: info.path.clone(),
        versions: vec![Version {
            name: "Version 1".into(),
            grade: Grade::default(),
            textures: Default::default(),
        }],
        active_version: 0,
        group: None,
        sizing: Sizing::default(),
        lens: Default::default(),
        dead_pixels: Vec::new(),
        flags: Default::default(),
        markers: Vec::new(),
        range: None,
        placement: Default::default(),
        stabilizer: Default::default(),
        stereo: None,
        raw: Default::default(),
        scene: None,
    }
}

pub(crate) fn shot<'a>(
    p: &'a Project,
    luts: &'a LutLibrary,
    masks: &'a MaskLibrary,
    clip: ClipId,
    frame: u32,
) -> Result<Shot<'a>> {
    let clip = p.clip(clip)?;
    Ok(Shot {
        clip,
        group: clip.group.as_ref().and_then(|g| p.groups.get(g)),
        timeline: &p.timeline,
        color: &p.color,
        blanking: p.blanking,
        luts,
        masks: ClipMasks {
            library: masks,
            clip: clip.id,
            file: &clip.path,
        },
        frame,
    })
}

/// Reset everything that depends on position or neighbouring pixels.
fn strip_spatial(c: &mut Corrector, dropped: &mut Vec<&'static str>) {
    let d = Corrector::default();
    let mut drop = |name, active: bool| {
        if active {
            dropped.push(name);
        }
    };
    drop("windows", c.windows.iter().any(|w| w.enabled));
    drop("noise reduction", c.noise_reduction != d.noise_reduction);
    drop("blur and sharpening", c.blur != d.blur);
    drop("glow", c.glow.amount > 0.0);
    drop("light rays", c.rays.amount > 0.0);
    drop("starburst", c.starburst.amount > 0.0);
    drop("reflections", c.reflections.amount > 0.0);
    drop("lens flare", c.flare.amount > 0.0);
    drop("skin smoothing", c.skin.amount > 0.0);
    drop("dehaze", c.dehaze.amount != 0.0);
    drop("steady light", !c.steady.stops.is_empty());
    drop("patch", c.patch.enabled);
    drop("contrast pop", c.contrast_pop.amount != 0.0);
    drop("texture", c.texture.is_active());
    drop("screen key", c.screen.enabled);
    drop("camera blur", c.camera_blur.is_active());
    drop("camera shake", c.camera_shake.is_active());
    drop("distort", c.distort.is_active());
    drop("stylizing", c.stylize.is_active());
    drop("trails", c.trails.is_active());
    drop("compression", c.compression.enabled);
    drop("old television", c.tv.enabled);
    drop("original detail", c.original_detail.is_active());
    drop("halo removal", c.halos.is_active());
    drop("prism blur", c.prism.is_active());
    drop("gate", c.gate.enabled);
    drop("another sky", c.sky.is_active());
    drop("film damage", c.damage.is_active());
    drop("mosaic", c.mosaic.size > 0.0);
    drop("lens blur", c.lens_blur.radius > 0.0);
    drop("mist", c.mist.amount > 0.0);
    drop("motion blur", c.motion_blur.shutter > 0.0);
    drop("band removal", c.repair.bands > 0.0);
    drop("dirt removal", c.repair.dirt > 0.0);
    drop("flicker removal", c.repair.flicker > 0.0);
    drop("grain", c.grain.amount > 0.0);
    drop("vignette", c.film.vignette != 0.0);
    drop("film movement", c.film.flicker > 0.0 || c.film.weave > 0.0);
    drop("midtone detail", c.primaries.midtone_detail != 0.0);
    drop(
        "matte finesse between pixels",
        c.qualifier.enabled && c.qualifier.finesse.is_spatial(),
    );
    drop("object mask", c.object.is_active());
    drop("external matte", c.matte.is_active());
    drop("depth key", c.depth.enabled);
    drop("relighting", c.relight.enabled);
    drop("node sizing", !c.sizing.is_neutral());
    c.windows.clear();
    c.patch = d.patch;
    (c.steady, c.contrast_pop, c.texture) = (d.steady, d.contrast_pop, d.texture);
    (c.object, c.matte, c.sizing) = (d.object, d.matte, d.sizing);
    (c.depth, c.relight, c.screen) = (d.depth, d.relight, d.screen);
    (c.noise_reduction, c.blur, c.glow, c.grain) = (d.noise_reduction, d.blur, d.glow, d.grain);
    (c.film.vignette, c.film.flicker, c.film.weave) = (0.0, 0.0, 0.0);
    (c.repair, c.mist, c.motion_blur) = (d.repair, d.mist, d.motion_blur);
    (c.rays, c.starburst, c.flare) = (d.rays, d.starburst, d.flare);
    c.reflections = d.reflections;
    (c.camera_blur, c.mosaic) = (d.camera_blur, d.mosaic);
    (c.camera_shake, c.damage) = (d.camera_shake, d.damage);
    (c.distort, c.stylize, c.trails) = (d.distort, d.stylize, d.trails);
    (c.prism, c.gate, c.sky) = (d.prism, d.gate, d.sky);
    (c.halos, c.tv) = (d.halos, d.tv);
    c.original_detail = d.original_detail;
    c.compression = d.compression;
    (c.skin, c.dehaze, c.lens_blur) = (d.skin, d.dehaze, d.lens_blur);
    (c.primaries.midtone_detail, c.primaries.tone_reach) = (0.0, 0.0);
    c.qualifier.finesse.strip_spatial();
}
