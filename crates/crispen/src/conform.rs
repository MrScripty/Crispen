//! Bringing in an edit, and grades from another project.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crispen_core::LutLibrary;
use crispen_core::edit::{self, Edit, Shot, Source};
use crispen_core::edl;
use crispen_core::grade::{Corrector, NodeKind, SCRIPT};
use crispen_io::{MediaInfo, find_media, is_media};

use crate::marks::{MarkColor, Marker};
use crate::project::{Clip, ClipId, Grade, Version};
use crate::session::{Session, new_clip, read_project};
use crate::timeline::Placement;
use crate::{Error, Result};

/// What came out of [`Session::import_edit`].
#[derive(Debug, Clone, Default)]
pub struct Conformed {
    pub clips: Vec<ClipId>,
    /// Shots left out, with the reason.
    pub missing: Vec<String>,
    /// Things in the list that are not reproduced.
    pub notes: Vec<String>,
}

/// What came out of [`Session::color_trace`].
#[derive(Debug, Clone, Default)]
pub struct Traced {
    /// Clips that received a grade, and the name of the clip it came from.
    pub matched: Vec<(ClipId, String)>,
    pub unmatched: Vec<ClipId>,
}

fn lower(name: &str) -> String {
    name.trim().to_lowercase()
}

/// A name without its extension and frame numbers.
fn stem(name: &str) -> String {
    let name = lower(name);
    let base = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
    match base.find(['#', '[']) {
        Some(i) => base[..i].trim_end_matches(['.', '_', '-']).to_owned(),
        None => base.to_owned(),
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

fn letters(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).collect()
}

/// How well a file fits what an edit says about it; 0 if not at all.
fn likeness(names: &[String], reel: &str, said: Option<&Path>, path: &Path) -> u8 {
    if said == Some(path) {
        return 4;
    }
    let name = file_name(path);
    let mut names = names.iter().map(|n| {
        // Some programs write whole paths.
        n.rsplit(['/', '\\']).next().unwrap_or(n)
    });
    if names.clone().any(|n| lower(n) == lower(&name)) {
        return 3;
    }
    if names.any(|n| stem(n) == stem(&name)) {
        return 2;
    }
    let (reel, own) = (letters(&lower(reel)), letters(&stem(&name)));
    let same = reel == own || (reel.len() >= 6 && own.starts_with(&reel));
    (same && !own.is_empty()) as u8
}

/// First and last frame of the file that a shot uses, and the speed at which it
/// plays in an edit of `fps`.
fn used(shot: &Shot, info: &MediaInfo, fps: f64) -> std::result::Result<([u32; 2], f64), String> {
    let length = shot.frames().max(1) as f64;
    // First frame, number of frames, direction.
    let (first, mut n, direction) = match &shot.source {
        Source::Timecode(ends, rate) => {
            let start = info.timecode.as_deref();
            let count = |timecode: &str| {
                // The file knows best whether its numbers skip.
                let own = match start {
                    Some(s) if s.contains(';') => timecode.replace(';', ":").replacen(':', ";", 1),
                    Some(_) => timecode.replace(';', ":"),
                    None => timecode.to_owned(),
                };
                edl::frames_at(&own, info.fps)
                    .map(f64::from)
                    .ok_or_else(|| format!("{timecode} is no timecode at {:.3} fps", info.fps))
            };
            let zero = start.map_or(Ok(0.0), count)?;
            let [first, end] = [count(&ends[0])?, count(&ends[1])?];
            let (n, direction) = match rate {
                // What the list calls the end does not count the speed.
                Some(r) => ((length * *r as f64 / fps).abs().round(), r.signum()),
                None => (end - first, 1.0),
            };
            (first - zero, n, direction as f64)
        }
        Source::Seconds([a, b]) => {
            let [a, b] = [a, b].map(|v| v * info.fps);
            let n = (b - a).abs().round().max(1.0);
            match a <= b {
                true => (a.round(), n, 1.0),
                false => (a.round() - n, n, -1.0),
            }
        }
    };
    n = n.max(1.0);
    // Rates such as 23.976 and 24 count as the same.
    if (n / length - 1.0).abs() < 0.002 || (n - length).abs() <= 1.0 {
        n = length;
    }
    let frames = info.frames as f64;
    if first < 0.0 || first >= frames {
        let from = info.timecode.as_deref().unwrap_or("00:00:00:00");
        let asked = match &shot.source {
            Source::Timecode(ends, _) => ends[0].clone(),
            Source::Seconds(_) => format!("frame {first}"),
        };
        return Err(format!(
            "{asked} is outside the file, which starts at {from} and has {} frames",
            info.frames
        ));
    }
    let mut speed = n / length;
    let there = n.min(frames - first);
    if n - there <= 2.0 {
        // Programs disagree about the last frame. The edit keeps its length.
        speed = there / length;
    }
    let first = first as u32;
    Ok(([first, first + there as u32 - 1], speed * direction))
}

impl Session {
    /// Add the shots of an edit as clips, each limited to the frames it uses and
    /// with its place, speed and dissolves. Reads CMX 3600 decision lists, AAF,
    /// and XML from Final Cut Pro 7, Final Cut Pro and programs that write the same.
    /// Files are matched by path, name or reel, and by timecode, among the
    /// project's media, the paths in the edit and what lies below `folders`.
    /// Colors in a list go to the first node. Undo takes everything back.
    pub fn import_edit(&mut self, path: &Path, folders: &[PathBuf]) -> Result<Conformed> {
        let fail = |e: std::io::Error| Error::Invalid(format!("{}: {e}", path.display()));
        // Often written by old programs in old encodings.
        let bytes = std::fs::read(path).map_err(fail)?;
        let text = String::from_utf8_lossy(&bytes);
        let text = text.trim_start_matches(['\u{feff}', ' ', '\r', '\n']);
        let mut files: Vec<PathBuf> = Vec::new();
        for c in &self.project().clips {
            files.push(c.path.clone());
        }
        for f in folders {
            let folder = std::path::absolute(f).map_err(fail)?;
            files.extend(find_media(&folder)?);
        }
        let unusable = |e: String| Error::Invalid(format!("{}: {e}", path.display()));
        let edit = if edit::is_aaf(&bytes) {
            edit::from_aaf(&bytes).map_err(unusable)?
        } else if text.starts_with('<') {
            edit::from_xml(text).map_err(unusable)?
        } else {
            let events = edl::parse(text);
            // Such a list does not say its frame rate, but its media does.
            let fps = events.iter().find_map(|e| {
                let names: Vec<_> = e.file.iter().chain(&e.clip_name).cloned().collect();
                let file = files
                    .iter()
                    .find(|f| likeness(&names, &e.reel, None, f) > 0)?;
                Some(self.engine.info(file).ok()?.fps)
            });
            Edit::from_events(events, fps.unwrap_or(24.0))
        };
        if edit.shots.is_empty() {
            let more = edit.notes.first().map(|n| format!("; {n}"));
            let e = format!("{} lists no shots", path.display());
            return Err(Error::Invalid(e + &more.unwrap_or_default()));
        }
        let said = edit.shots.iter().filter_map(|s| s.path.clone());
        files.extend(said.filter(|p| p.is_absolute() && is_media(p) && p.is_file()));
        files.sort();
        files.dedup();

        let fitting = |f: &&PathBuf| {
            let mut shots = edit.shots.iter();
            shots.any(|e| likeness(&e.names, &e.reel, e.path.as_deref(), f) > 0)
        };
        self.engine.look_at(files.iter().filter(fitting).cloned());

        let mut result = Conformed {
            notes: edit.notes,
            ..Conformed::default()
        };
        let mut shots = Vec::new();
        let mut end = edit.start;
        for e in &edit.shots {
            let fits = |f: &PathBuf| likeness(&e.names, &e.reel, e.path.as_deref(), f);
            let mut fitting: Vec<_> = files
                .iter()
                .map(|f| (fits(f), f))
                .filter(|(l, _)| *l > 0)
                .collect();
            fitting.sort_by_key(|(l, _)| std::cmp::Reverse(*l));
            let mut reason = None;
            let hit = fitting.into_iter().find_map(|(_, file)| {
                let info = self.engine.info(file).cloned();
                match info.map_err(|e| e.to_string()).and_then(|i| {
                    let found = used(e, &i, edit.fps.unwrap_or(i.fps))?;
                    Ok((i, found))
                }) {
                    Ok(hit) => Some(hit),
                    Err(e) => {
                        reason.get_or_insert(e);
                        None
                    }
                }
            });
            let Some((info, (range, speed))) = hit else {
                let reason = reason.unwrap_or_else(|| "no file with this name or reel".into());
                result.missing.push(format!("{}: {reason}", e.label));
                continue;
            };
            let placement = Placement {
                speed,
                between: e.between,
                gap: (e.record[0] - end).clamp(0, 1_000_000) as u32,
                dissolve: e.dissolve,
                fade_out: e.fade_out,
            };
            end = e.record[0] + placement.length(range[1] - range[0] + 1) as i64;
            shots.push((e, info, range, placement));
        }
        if shots.is_empty() {
            let first = result.missing.first().cloned().unwrap_or_default();
            return Err(Error::Invalid(format!(
                "none of the {} shots were found; {first}",
                edit.shots.len()
            )));
        }
        result.clips = self.edit(None, |p| {
            let mut ids = Vec::new();
            for (shot, info, range, placement) in shots {
                let mut clip = new_clip(p, &info, None);
                (clip.range, clip.placement) = (Some(range), placement);
                if let Some(cdl) = &shot.cdl {
                    let graph = &mut clip.grade_mut().graph;
                    let node = graph.output;
                    cdl.apply_to(&mut graph.corrector_mut(node)?.primaries);
                }
                let [first, last] = range;
                for (at, color, note) in &shot.markers {
                    let along = (*at - shot.record[0]) as f64 * placement.speed;
                    let backward = placement.speed < 0.0;
                    let start = if backward { last } else { first } as f64;
                    let frame = (start + along).round().clamp(first as f64, last as f64) as u32;
                    clip.mark(Marker {
                        frame,
                        color: MarkColor::named(color).unwrap_or_default(),
                        note: note.clone(),
                    });
                }
                ids.push(clip.id);
                p.clips.push(clip.into());
            }
            p.frame_rate = p.frame_rate.or(edit.fps);
            Ok(ids)
        })?;
        Ok(result)
    }

    /// Give clips the grades that the same shots have in another project file,
    /// with their versions, framing, lookup tables and object outlines. Shots
    /// match by file, then by name; of several, the one that shares most frames.
    /// Only `clips` are changed, or all if it is empty.
    pub fn color_trace(&mut self, path: &Path, clips: &[ClipId]) -> Result<Traced> {
        let (from, luts, masks) = read_project(path)?;
        let ids: Vec<ClipId> = if clips.is_empty() {
            self.project().clips.iter().map(|c| c.id).collect()
        } else {
            clips.to_vec()
        };
        let mut result = Traced::default();
        let mut found = Vec::new();
        for id in ids {
            let clip = self.project().clip(id)?;
            let best = from
                .clips
                .iter()
                .filter_map(|c| Some((resemblance(clip, c)?, c)))
                .max_by_key(|(r, c)| (*r, std::cmp::Reverse(c.id)));
            match best {
                Some((_, c)) => {
                    result.matched.push((id, c.name.clone()));
                    found.push((id, Clip::clone(c)));
                }
                None => result.unmatched.push(id),
            }
        }
        if found.is_empty() {
            return Ok(result);
        }

        let groups: Vec<_> = found
            .iter()
            .filter_map(|(_, c)| c.group.as_ref())
            .filter(|g| !self.project().groups.contains_key(*g))
            .filter_map(|g| Some((g.clone(), from.groups.get(g)?.clone())))
            .collect();
        let grades = found
            .iter()
            .flat_map(|(_, c)| c.versions.iter().flat_map(Version::grades))
            .chain(groups.iter().flat_map(|(_, g)| [&g.pre, &g.post]));
        let names = self.adopt(&luts, grades)?;
        for (id, c) in &mut found {
            let old = c.id;
            let mut moved: HashMap<String, String> = HashMap::new();
            for v in &mut c.versions {
                v.grades_mut().for_each(|g| names.apply(g));
                v.grades_mut().flat_map(correctors).for_each(|c| {
                    if !c.object.mask.is_empty() {
                        let mask = moved.entry(c.object.mask.clone());
                        let own =
                            mask.or_insert_with_key(|m| self.masks.adopt(*id, &masks, old, m));
                        c.object.mask = own.clone();
                    }
                });
            }
        }
        self.edit(None, |p| {
            for (name, mut g) in groups {
                names.apply(&mut g.pre);
                names.apply(&mut g.post);
                p.groups.insert(name, g);
            }
            for (id, c) in found {
                let own = p.clip_mut(id)?;
                (own.versions, own.active_version) = (c.versions, c.active_version);
                (own.sizing, own.lens) = (c.sizing, c.lens);
                own.dead_pixels = c.dead_pixels;
                (own.stabilizer, own.raw) = (c.stabilizer, c.raw);
                own.source_space = c.source_space;
                own.group = c.group.or(own.group.take());
            }
            Ok(())
        })?;
        Ok(result)
    }
}

/// The names that tables and scripts from elsewhere have here.
#[derive(Default)]
pub(crate) struct Renamed {
    luts: HashMap<String, String>,
    scripts: HashMap<String, String>,
}

impl Renamed {
    pub fn apply(&self, g: &mut Grade) {
        for n in &mut g.graph.nodes {
            match &mut n.kind {
                NodeKind::Corrector { corrector } => {
                    if let Some(l) = &mut corrector.lut
                        && let Some(name) = self.luts.get(&l.name)
                    {
                        l.name.clone_from(name);
                    }
                }
                NodeKind::Effect { effect } => {
                    let name = effect.script().and_then(|n| self.scripts.get(n));
                    if let Some(name) = name {
                        effect.plugin = format!("{SCRIPT}{name}");
                    }
                }
                _ => {}
            }
        }
    }
}

/// `name`, or the first with a number behind it that is not taken.
fn free(name: &str, taken: impl Fn(&str) -> bool) -> String {
    let more = (2..).map(|n| format!("{name} {n}"));
    let mut all = std::iter::once(name.to_owned()).chain(more);
    all.find(|n| !taken(n)).expect("numbers do not end")
}

impl Session {
    /// Take over the tables and scripts that these grades use from elsewhere. Others of
    /// the same name must not change the look of either.
    pub(crate) fn adopt<'a>(
        &mut self,
        from: &LutLibrary,
        grades: impl IntoIterator<Item = &'a Grade>,
    ) -> Result<Renamed> {
        let mut names = Renamed::default();
        for g in grades {
            for name in tables(g)
                .filter(|n| !names.luts.contains_key(n))
                .collect::<Vec<_>>()
            {
                let Some(lut) = from.get(&name) else { continue };
                let new = free(&name, |n| self.luts().get(n).is_some_and(|l| l != lut));
                if self.luts().get(&new).is_none() {
                    self.add_lut(&new, lut.clone())?;
                }
                names.luts.insert(name, new);
            }
            for name in used_scripts(g) {
                let known = names.scripts.contains_key(&name);
                let Some(script) = from.script(&name).filter(|_| !known) else {
                    continue;
                };
                let other = |n: &str| {
                    let own = self.luts().script(n);
                    own.is_some_and(|s| s.sources.files != script.sources.files)
                };
                let new = free(&name, other);
                if self.luts().script(&new).is_none() {
                    self.library().insert_script(&new, script.clone());
                    self.touch();
                }
                names.scripts.insert(name, new);
            }
        }
        Ok(names)
    }
}

/// How sure it is that two clips are the same shot: kind of match, then frames
/// in common.
fn resemblance(a: &Clip, b: &Clip) -> Option<(u8, u32)> {
    let kind = match () {
        _ if a.path == b.path => 3,
        _ if lower(&file_name(&a.path)) == lower(&file_name(&b.path)) => 2,
        _ if stem(&a.name) == stem(&b.name) => 1,
        _ => return None,
    };
    let [a, b] = [a, b].map(|c| c.range.unwrap_or([0, u32::MAX]));
    let shared = a[1].min(b[1]).saturating_sub(a[0].max(b[0]));
    Some((kind, shared))
}

pub(crate) fn correctors(g: &mut Grade) -> impl Iterator<Item = &mut Corrector> {
    g.graph.nodes.iter_mut().filter_map(|n| n.corrector_mut())
}

pub(crate) fn tables(g: &Grade) -> impl Iterator<Item = String> {
    let nodes = g.graph.nodes.iter().filter_map(|n| n.corrector());
    nodes.filter_map(|c| Some(c.lut.as_ref()?.name.clone()))
}

pub(crate) fn used_scripts(g: &Grade) -> impl Iterator<Item = String> {
    let effects = g.graph.nodes.iter().filter_map(|n| n.effect());
    effects.filter_map(|e| Some(e.script()?.to_owned()))
}
