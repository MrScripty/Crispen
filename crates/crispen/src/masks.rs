//! Outlines of objects and depth of clips, kept beside the project like its
//! lookup tables.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crispen_core::grade::Corrector;
use crispen_core::{Depth, Mask, MaskSource};
use serde::{Deserialize, Serialize};

use crate::project::{ClipId, Grade, Project, Version};

type Outlines = BTreeMap<u32, Mask>;

/// Every object's outlines. Background work adds to it while others render, so
/// changes go through a shared reference.
///
/// Outlines belong to one clip: a grade copied to another clip finds none there
/// and leaves the picture alone until the object is selected again.
#[derive(Default)]
pub struct MaskLibrary {
    objects: RwLock<BTreeMap<(ClipId, String), Outlines>>,
    /// By media file, so that clips cut from one file share it.
    depths: RwLock<BTreeMap<PathBuf, BTreeMap<u32, Depth>>>,
    changes: AtomicU64,
}

/// An object as stored in a project file, by frame.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SavedObject {
    clip: ClipId,
    mask: String,
    frames: BTreeMap<u32, String>,
}

/// Depth as stored in a project file, by frame. The clip is any that uses the
/// media, whose path may change when a project moves.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SavedDepth {
    clip: ClipId,
    frames: BTreeMap<u32, String>,
}

/// Runs of successive frames, first and last inclusive.
fn runs<'a>(frames: impl Iterator<Item = &'a u32>) -> Vec<[u32; 2]> {
    let mut runs: Vec<[u32; 2]> = Vec::new();
    for f in frames {
        match runs.last_mut() {
            Some([_, last]) if *last + 1 == *f => *last = *f,
            _ => runs.push([*f, *f]),
        }
    }
    runs
}

impl MaskLibrary {
    fn depths<T>(&self, f: impl FnOnce(&BTreeMap<PathBuf, BTreeMap<u32, Depth>>) -> T) -> T {
        f(&self.depths.read().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn depth(&self, file: &Path, frame: u32) -> Option<Depth> {
        self.depths(|d| d.get(file)?.get(&frame).cloned())
    }

    /// Runs of frames whose depth is known, first and last inclusive.
    pub fn depth_frames(&self, file: &Path) -> Vec<[u32; 2]> {
        self.depths(|d| runs(d.get(file).into_iter().flat_map(|d| d.keys())))
    }

    fn edit_depths<T>(
        &self,
        f: impl FnOnce(&mut BTreeMap<PathBuf, BTreeMap<u32, Depth>>) -> T,
    ) -> T {
        let mut depths = self.depths.write().unwrap_or_else(|e| e.into_inner());
        let result = f(&mut depths);
        self.changes.fetch_add(1, Ordering::Release);
        result
    }

    #[cfg(feature = "objects")]
    pub(crate) fn insert_depth(&self, file: &Path, frame: u32, depth: Depth) {
        self.edit_depths(|d| d.entry(file.to_owned()).or_default().insert(frame, depth));
    }

    #[cfg(feature = "objects")]
    pub(crate) fn clear_depth(&self, file: &Path) {
        self.edit_depths(|d| d.remove(file));
    }

    /// Grows with every change.
    pub fn changes(&self) -> u64 {
        self.changes.load(Ordering::Acquire)
    }

    fn edit<T>(&self, f: impl FnOnce(&mut BTreeMap<(ClipId, String), Outlines>) -> T) -> T {
        let mut objects = self.objects.write().unwrap_or_else(|e| e.into_inner());
        let result = f(&mut objects);
        self.changes.fetch_add(1, Ordering::Release);
        result
    }

    fn read<T>(&self, f: impl FnOnce(&BTreeMap<(ClipId, String), Outlines>) -> T) -> T {
        f(&self.objects.read().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn get(&self, clip: ClipId, id: &str, frame: u32) -> Option<Mask> {
        self.read(|o| o.get(&(clip, id.to_owned()))?.get(&frame).cloned())
    }

    /// Runs of frames that have an outline, first and last inclusive.
    pub fn frames(&self, clip: ClipId, id: &str) -> Vec<[u32; 2]> {
        self.read(|o| {
            let outlines = o.get(&(clip, id.to_owned()));
            runs(outlines.into_iter().flat_map(|o| o.keys()))
        })
    }

    #[cfg(feature = "objects")]
    pub(crate) fn insert(&self, clip: ClipId, id: &str, frame: u32, mask: Mask) {
        self.edit(|o| {
            o.entry((clip, id.to_owned()))
                .or_default()
                .insert(frame, mask);
        });
    }

    /// Start another object, with the outlines of `from` if given. Changes get
    /// an object of their own so that undo returns to the earlier outlines.
    #[cfg(feature = "objects")]
    pub(crate) fn fork(&self, clip: ClipId, from: Option<&str>) -> String {
        self.edit(|o| {
            let outlines = from.and_then(|f| o.get(&(clip, f.to_owned())).cloned());
            add(o, clip, outlines.unwrap_or_default())
        })
    }

    /// Take over an object of another project's clip, under a new id.
    pub(crate) fn adopt(&self, clip: ClipId, from: &Self, old: ClipId, id: &str) -> String {
        let outlines = from.read(|o| o.get(&(old, id.to_owned())).cloned());
        self.edit(|o| add(o, clip, outlines.unwrap_or_default()))
    }

    /// What the project's grades use.
    pub(crate) fn save(&self, p: &Project) -> Vec<SavedObject> {
        let used = used(p);
        self.read(|o| {
            o.iter()
                .filter(|((_, id), outlines)| used.contains(id) && !outlines.is_empty())
                .map(|((clip, id), outlines)| SavedObject {
                    clip: *clip,
                    mask: id.clone(),
                    frames: outlines.iter().map(|(f, m)| (*f, m.to_text())).collect(),
                })
                .collect()
        })
    }

    /// The depth of the project's clips.
    pub(crate) fn save_depths(&self, p: &Project) -> Vec<SavedDepth> {
        let user = |file: &Path| p.clips.iter().find(|c| c.path == file).map(|c| c.id);
        self.depths(|d| {
            d.iter()
                .filter_map(|(file, frames)| {
                    Some(SavedDepth {
                        clip: user(file)?,
                        frames: frames.iter().map(|(f, d)| (*f, d.to_text())).collect(),
                    })
                })
                .collect()
        })
    }

    pub(crate) fn load(
        saved: Vec<SavedObject>,
        depths: Vec<SavedDepth>,
        p: &Project,
    ) -> Result<Self, String> {
        let library = Self::default();
        for s in depths {
            let frames = s.frames.into_iter().map(|(f, text)| {
                let depth = Depth::from_text(&text);
                let e = || format!("the depth of clip {} at frame {f} is damaged", s.clip);
                Ok((f, depth.ok_or_else(e)?))
            });
            let frames = frames.collect::<Result<_, String>>()?;
            let clip = p.clip(s.clip).map_err(|e| e.to_string())?;
            library.edit_depths(|d| d.insert(clip.path.clone(), frames));
        }
        for s in saved {
            let outlines = s.frames.into_iter().map(|(f, text)| {
                let mask = Mask::from_text(&text).ok_or_else(|| {
                    format!("the outline of `{}` at frame {f} is damaged", s.mask)
                })?;
                Ok((f, mask))
            });
            let outlines = outlines.collect::<Result<_, String>>()?;
            library.edit(|o| o.insert((s.clip, s.mask), outlines));
        }
        Ok(library)
    }
}

/// Store outlines under an id that no object had before.
fn add(o: &mut BTreeMap<(ClipId, String), Outlines>, clip: ClipId, outlines: Outlines) -> String {
    let number = |id: &str| id.strip_prefix("object-")?.parse::<u64>().ok();
    let last = o.keys().filter_map(|(_, id)| number(id)).max();
    let id = format!("object-{}", last.unwrap_or(0) + 1);
    o.insert((clip, id.clone()), outlines);
    id
}

fn used(p: &Project) -> HashSet<String> {
    let clips = p.clips.iter().map(|c| &**c);
    let clips = clips.chain(p.stills.iter().map(|s| &s.clip));
    let groups = p.groups.values();
    let groups = groups.chain(p.stills.iter().filter_map(|s| s.group.as_ref()));
    let grades = clips
        .flat_map(|c| c.versions.iter().flat_map(Version::grades))
        .chain(groups.flat_map(|g| [&g.pre, &g.post]))
        .chain([&p.timeline])
        .chain(p.stills.iter().map(|s| &s.timeline));
    let mask = |c: &Corrector| (!c.object.mask.is_empty()).then(|| c.object.mask.clone());
    grades
        .flat_map(|g: &Grade| &g.graph.nodes)
        .filter_map(|n| mask(n.corrector()?))
        .collect()
}

/// The outlines of one clip, as renderers ask for them.
#[derive(Clone, Copy)]
pub(crate) struct ClipMasks<'a> {
    pub library: &'a MaskLibrary,
    pub clip: ClipId,
    pub file: &'a Path,
}

impl MaskSource for ClipMasks<'_> {
    fn mask(&self, id: &str, frame: u32) -> Option<Mask> {
        self.library.get(self.clip, id, frame)
    }
    fn depth(&self, frame: u32) -> Option<Depth> {
        self.library.depth(self.file, frame)
    }
}
