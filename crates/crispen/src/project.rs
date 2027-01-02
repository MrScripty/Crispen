use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

use crispen_core::color::{ColorSpace, OutputTransform};
use crispen_core::grade::animate::{at_frame, follow_windows, key_changes};
use crispen_core::grade::{Animation, NodeGraph, NodeId, NodeKind};
use crispen_core::{DeadPixel, Framing, Lens, Pose, Sizing, Stabilizer};
use crispen_io::RawSettings;
use crispen_scene::SceneSettings;
use serde::{Deserialize, Serialize};

use crate::marks::{MarkColor, Marker};
use crate::timeline::Placement;
use crate::{Error, Result, not_found, shared};

pub type ClipId = u32;
pub type StillId = u32;

/// Written into every project file and checked when one is opened.
pub const PROJECT_VERSION: u32 = 1;

/// A graph and its keyframes.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grade {
    pub graph: NodeGraph,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub animation: Vec<Animation>,
}

impl Grade {
    /// Passes the image through, for scopes that start out unused.
    pub fn empty() -> Self {
        Self {
            graph: NodeGraph::empty(),
            animation: Vec::new(),
        }
    }

    /// Change a node as it stands at `frame`, keying what is animated there.
    /// Without a frame, only the values below the animation change.
    pub fn change_node(
        &mut self,
        node: NodeId,
        frame: Option<u32>,
        change: impl FnOnce(&mut NodeKind) -> Result<()>,
    ) -> Result<()> {
        let was = match frame {
            Some(f) => {
                let shown = at_frame(&self.graph, &self.animation, f);
                shown.node(node)?.kind.clone()
            }
            None => self.graph.node(node)?.kind.clone(),
        };
        let mut now = was.clone();
        change(&mut now)?;
        self.replace_node(node, frame, &was, now)
    }

    /// Put a changed node in place of one that was seen as `was`.
    pub fn replace_node(
        &mut self,
        node: NodeId,
        frame: Option<u32>,
        was: &NodeKind,
        mut now: NodeKind,
    ) -> Result<()> {
        follow_windows(&mut self.animation, node, was, &now);
        if let Some(f) = frame {
            key_changes(&mut self.animation, node, f, was, &mut now);
        }
        self.graph.node_mut(node)?.kind = now;
        Ok(())
    }

    pub(crate) fn check(&mut self) -> Result<()> {
        self.graph.tidy();
        self.graph.validate()?;
        for n in &mut self.graph.nodes {
            if let Some(c) = n.corrector_mut() {
                c.normalize()?;
            }
        }
        let ids: Vec<_> = self.graph.nodes.iter().map(|n| n.id).collect();
        self.animation
            .retain(|t| !t.keys.is_empty() && ids.contains(&t.node));
        for t in &mut self.animation {
            t.keys.sort_by_key(|k| k.frame);
            t.keys.dedup_by_key(|k| k.frame);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Version {
    pub name: String,
    pub grade: Grade,
    /// Grades of the color textures of single objects in a 3D scene.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub textures: BTreeMap<u32, Grade>,
}

impl Version {
    pub(crate) fn grades(&self) -> impl Iterator<Item = &Grade> {
        std::iter::once(&self.grade).chain(self.textures.values())
    }
    pub(crate) fn grades_mut(&mut self) -> impl Iterator<Item = &mut Grade> {
        std::iter::once(&mut self.grade).chain(self.textures.values_mut())
    }
}

/// The right eye of a stereoscopic shot and how it lines up with the left one.
/// Both eyes share the clip's grade and settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Stereo {
    /// Picture or video of the right eye, frame by frame like the clip's own.
    pub right: PathBuf,
    /// Moves the eyes towards each other, in frame widths. Higher values bring
    /// the scene nearer to the viewer.
    pub convergence: f32,
    /// Corrections of the right eye: down in frame heights, clockwise in degrees,
    /// and size.
    pub vertical: f32,
    pub rotation: f32,
    pub zoom: f32,
}

impl Default for Stereo {
    fn default() -> Self {
        Self {
            right: PathBuf::new(),
            convergence: 0.0,
            vertical: 0.0,
            rotation: 0.0,
            zoom: 1.0,
        }
    }
}

impl Stereo {
    fn check(&self) -> Result<()> {
        for (name, v, [low, high]) in [
            ("convergence", self.convergence, [-0.5, 0.5]),
            ("vertical", self.vertical, [-0.5, 0.5]),
            ("rotation", self.rotation, [-45.0, 45.0]),
            ("zoom", self.zoom, [0.5, 2.0]),
        ] {
            if !(low..=high).contains(&v) {
                let e = format!("stereo: `{name}` must lie within {low} to {high}");
                return Err(Error::Invalid(e));
            }
        }
        if self.right.as_os_str().is_empty() {
            return Err(Error::Invalid("stereo: `right` names no file".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    pub id: ClipId,
    pub name: String,
    pub path: PathBuf,
    /// How the file's values are encoded.
    pub source_space: ColorSpace,
    /// Never empty.
    pub versions: Vec<Version>,
    pub active_version: usize,
    #[serde(default)]
    pub group: Option<String>,
    #[serde(default)]
    pub sizing: Sizing,
    #[serde(default)]
    pub lens: Lens,
    /// Dead and stuck pixels of the camera, which are covered.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dead_pixels: Vec<DeadPixel>,
    /// Colors by which people find clips again.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub flags: BTreeSet<MarkColor>,
    /// Notes on frames, in their order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub markers: Vec<Marker>,
    /// First and last frame used, inclusive; the whole file if not set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<[u32; 2]>,
    /// How it sits in the edit.
    #[serde(default, skip_serializing_if = "is_plain")]
    pub placement: Placement,
    #[serde(default, skip_serializing_if = "is_unsteadied")]
    pub stabilizer: Stabilizer,
    /// Makes the clip the left eye of a stereoscopic shot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stereo: Option<Stereo>,
    /// How camera raw is developed. Other media ignores it.
    #[serde(default, skip_serializing_if = "is_as_shot")]
    pub raw: RawSettings,
    /// How a 3D scene is seen and lit. Only scenes have it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<SceneSettings>,
}

fn is_as_shot(raw: &RawSettings) -> bool {
    *raw == RawSettings::default()
}

fn is_plain(p: &Placement) -> bool {
    *p == Placement::default()
}

fn is_unsteadied(s: &Stabilizer) -> bool {
    *s == Stabilizer::default()
}

impl Clip {
    /// The clip as one eye sees it.
    pub(crate) fn eye(&self, right: bool) -> Self {
        let mut c = self.clone();
        if let Some(s) = &self.stereo {
            let half = s.convergence * 0.5;
            if right {
                c.path = s.right.clone();
                // That is another camera.
                c.dead_pixels.clear();
                c.sizing.pan -= half;
                c.sizing.tilt += s.vertical;
                c.sizing.rotation += s.rotation;
                c.sizing.zoom *= s.zoom;
            } else {
                c.sizing.pan += half;
            }
        }
        c
    }

    /// A name for files made from it: without the extension of its media, the
    /// place of a sequence's numbers, and what file systems refuse.
    pub fn file_stem(&self) -> String {
        let extension = self.path.extension().map(|e| format!(".{}", e.display()));
        let name = extension.and_then(|e| self.name.strip_suffix(e.as_str()));
        let name = name.unwrap_or(&self.name).replace('#', "");
        let name = name.replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_");
        match name.trim_matches(['.', '_', '-', ' ']) {
            "" => format!("clip {}", self.id),
            name => name.to_owned(),
        }
    }

    /// First and last frame used of a file with this many.
    pub fn span(&self, frames: u32) -> [u32; 2] {
        let end = frames.max(1) - 1;
        let [a, b] = self.range.unwrap_or([0, end]);
        [a.min(end), b.clamp(a.min(end), end)]
    }

    /// The stabilizer for the frames that are used.
    pub fn steadied(&self) -> Stabilizer {
        match self.range {
            Some(range) => self.stabilizer.within(range),
            None => self.stabilizer.clone(),
        }
    }

    /// Where a frame of this size lies in the picture.
    pub fn framing(&self, frame: u32, [w, h]: [u32; 2]) -> Framing {
        let used = self.steadied();
        let steady = used.corrections(w as f32 / h.max(1) as f32);
        let at = used.index(frame);
        Framing {
            steady: steady.get(at).copied().unwrap_or(Pose::STILL),
            sizing: self.sizing,
        }
    }
    pub fn grade(&self) -> &Grade {
        &self.versions[self.active_version].grade
    }
    /// The grade of an object's textures; a neutral one until it is changed.
    pub fn textures(&self, object: u32) -> Result<&Grade> {
        static NEUTRAL: LazyLock<Grade> = LazyLock::new(Grade::default);
        if self.scene.is_none() {
            return Err(Error::Invalid("only 3D scenes have textures".into()));
        }
        let own = self.versions[self.active_version].textures.get(&object);
        Ok(own.unwrap_or(&NEUTRAL))
    }
    pub fn grade_mut(&mut self) -> &mut Grade {
        &mut self.versions[self.active_version].grade
    }
}

/// Grades shared by the clips of a group, around each clip's own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub pre: Grade,
    pub post: Grade,
}

impl Default for Group {
    fn default() -> Self {
        Self {
            pre: Grade::empty(),
            post: Grade::empty(),
        }
    }
}

/// A frozen look: everything needed to render the frame again exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Still {
    pub id: StillId,
    pub name: String,
    pub frame: u32,
    pub clip: Clip,
    #[serde(default)]
    pub group: Option<Group>,
    pub timeline: Grade,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ColorSettings {
    /// Space the tools work in.
    pub timeline: ColorSpace,
    pub output: OutputTransform,
    /// Table in the LUT library that replaces the output transform. It maps
    /// the timeline signal to the code values of `output.space`.
    pub output_lut: Option<String>,
}

impl Default for ColorSettings {
    fn default() -> Self {
        Self {
            timeline: ColorSpace::DAVINCI,
            output: OutputTransform::default(),
            output_lut: None,
        }
    }
}

/// Which of the grades applied to a clip an operation refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Scope {
    GroupPre,
    #[default]
    Clip,
    GroupPost,
    Timeline,
    /// The color textures of one object in a 3D scene, before it is lit.
    Textures(u32),
}

/// A grade, reached through a clip it applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Target {
    pub clip: ClipId,
    pub scope: Scope,
}

impl Target {
    pub fn clip(clip: ClipId) -> Self {
        Self {
            clip,
            scope: Scope::Clip,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub version: u32,
    pub name: String,
    #[serde(default)]
    pub color: ColorSettings,
    /// Width to height ratio of the finished picture; black bars cover the rest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blanking: Option<f32>,
    /// Frames a second when clips are joined; the first clip's if not set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_rate: Option<f64>,
    /// In timeline order. Shared so that undo steps cost little.
    #[serde(default)]
    pub clips: Vec<Arc<Clip>>,
    #[serde(default)]
    pub groups: BTreeMap<String, Group>,
    #[serde(default = "Grade::empty")]
    pub timeline: Grade,
    #[serde(default)]
    pub stills: Vec<Arc<Still>>,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            version: PROJECT_VERSION,
            name: "Untitled".into(),
            color: ColorSettings::default(),
            blanking: None,
            frame_rate: None,
            clips: Vec::new(),
            groups: BTreeMap::new(),
            timeline: Grade::empty(),
            stills: Vec::new(),
        }
    }
}

impl Project {
    pub fn clip(&self, id: ClipId) -> Result<&Clip> {
        self.clips
            .iter()
            .find(|c| c.id == id)
            .map(Arc::as_ref)
            .ok_or_else(|| not_found("clip", id))
    }

    pub fn clip_mut(&mut self, id: ClipId) -> Result<&mut Clip> {
        let c = self
            .clips
            .iter_mut()
            .find(|c| c.id == id)
            .ok_or_else(|| not_found("clip", id))?;
        Ok(Arc::make_mut(c))
    }

    pub fn still(&self, id: StillId) -> Result<&Still> {
        self.stills
            .iter()
            .find(|s| s.id == id)
            .map(Arc::as_ref)
            .ok_or_else(|| not_found("still", id))
    }

    pub fn grade(&self, t: Target) -> Result<&Grade> {
        let clip = self.clip(t.clip)?;
        let group = || {
            let name = clip
                .group
                .as_ref()
                .ok_or_else(|| Error::Invalid("the clip is not in a group".into()))?;
            self.groups
                .get(name)
                .ok_or_else(|| not_found("group", name))
        };
        Ok(match t.scope {
            Scope::Clip => clip.grade(),
            Scope::GroupPre => &group()?.pre,
            Scope::GroupPost => &group()?.post,
            Scope::Timeline => &self.timeline,
            Scope::Textures(object) => clip.textures(object)?,
        })
    }

    pub fn grade_mut(&mut self, t: Target) -> Result<&mut Grade> {
        self.grade(t)?;
        let group = self.clip(t.clip)?.group.clone().unwrap_or_default();
        Ok(match t.scope {
            Scope::Clip => self.clip_mut(t.clip)?.grade_mut(),
            Scope::GroupPre => &mut self.groups.get_mut(&group).expect("checked above").pre,
            Scope::GroupPost => &mut self.groups.get_mut(&group).expect("checked above").post,
            Scope::Timeline => &mut self.timeline,
            Scope::Textures(object) => {
                let clip = self.clip_mut(t.clip)?;
                let version = &mut clip.versions[clip.active_version];
                version.textures.entry(object).or_default()
            }
        })
    }

    /// Validate what changed since `before`, or everything.
    pub(crate) fn check(&mut self, before: Option<&Project>) -> Result<()> {
        shared::spread(self, before);
        self.timeline.check()?;
        for g in self.groups.values_mut() {
            g.pre.check()?;
            g.post.check()?;
        }
        if self
            .frame_rate
            .is_some_and(|r| !(1.0..=1000.0).contains(&r))
        {
            let e = "the frame rate must lie within 1 to 1000";
            return Err(Error::Invalid(e.into()));
        }
        let mut seen = std::collections::HashSet::new();
        for i in 0..self.clips.len() {
            let known = before
                .and_then(|b| b.clips.get(i))
                .is_some_and(|b| Arc::ptr_eq(b, &self.clips[i]));
            if !seen.insert(self.clips[i].id) {
                return Err(Error::Invalid(format!(
                    "clip id {} is used twice",
                    self.clips[i].id
                )));
            }
            if let Some(g) = &self.clips[i].group
                && !self.groups.contains_key(g)
            {
                return Err(not_found("group", g));
            }
            if !known {
                check_clip(Arc::make_mut(&mut self.clips[i]))?;
            }
        }
        for i in 0..self.stills.len() {
            let known = before
                .and_then(|b| b.stills.get(i))
                .is_some_and(|b| Arc::ptr_eq(b, &self.stills[i]));
            if !known {
                let s = Arc::make_mut(&mut self.stills[i]);
                check_clip(&mut s.clip)?;
                s.timeline.check()?;
                if let Some(g) = &mut s.group {
                    g.pre.check()?;
                    g.post.check()?;
                }
            }
        }
        Ok(())
    }
}

fn check_clip(c: &mut Clip) -> Result<()> {
    if c.active_version >= c.versions.len() {
        return Err(Error::Invalid(format!(
            "clip {} has no version {}",
            c.id, c.active_version
        )));
    }
    if c.range.is_some_and(|[first, last]| first > last) {
        let e = format!("clip {} must start before it ends", c.id);
        return Err(Error::Invalid(e));
    }
    c.check_marks()?;
    c.placement.check()?;
    c.stereo.as_ref().map_or(Ok(()), Stereo::check)?;
    c.raw.check().map_err(|e| Error::Invalid(e.to_string()))?;
    let mut grades = c.versions.iter_mut().flat_map(Version::grades_mut);
    grades.try_for_each(Grade::check)
}
