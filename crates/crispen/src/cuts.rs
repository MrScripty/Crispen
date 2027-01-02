//! Taking a finished film apart into its shots.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crispen_core::cuts::{CutFinder, HEIGHT, WIDTH};
use serde::Serialize;

use crate::conform::correctors;
use crate::engine::{FrameOptions, FrameView};
use crate::project::{Clip, ClipId};
use crate::timeline::Placement;
use crate::{Error, Result, Session};

/// How much a cut has to change the picture, from 0 to 1, unless told otherwise.
pub const CUT_THRESHOLD: f32 = 0.04;

/// How far the search for cuts has come, and what it found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Cuts {
    pub frames: u32,
    pub of: u32,
    /// The first frame of every shot but the first, as frames of the file.
    pub cuts: Vec<u32>,
}

impl Cuts {
    pub fn is_complete(&self) -> bool {
        self.frames >= self.of
    }
}

/// What searches have seen, by file and used frames.
pub(crate) type Searches = HashMap<(PathBuf, [u32; 2]), CutFinder>;

impl Session {
    /// Look for cuts within the frames that a clip uses, from where the last
    /// call stopped, until all are seen or `limit` has passed. The clip stays
    /// as it is; see [`Session::split_clip`].
    pub fn find_cuts(&mut self, clip: ClipId, threshold: f32, limit: Duration) -> Result<Cuts> {
        let start = Instant::now();
        if !(0.0..=1.0).contains(&threshold) {
            return Err(Error::Invalid("the threshold must be 0 to 1".into()));
        }
        let frames = self.media_info(clip)?.frames;
        let c = self.project().clip(clip)?;
        let [first, last] = c.span(frames);
        let key = (c.path.clone(), [first, last]);
        let of = last - first + 1;
        let mut finder = self.cuts.remove(&key).unwrap_or_default();
        // Finer than what is compared, which averages it.
        let mut o = FrameOptions::fit(WIDTH as u32 * 4, HEIGHT as u32 * 4);
        o = o.view(FrameView::Ungraded);
        (o.timeline_signal, o.unframed) = (true, true);
        while (finder.len() as u32) < of {
            let seen = self.render(clip, first + finder.len() as u32, &o);
            match seen.and_then(|f| self.read(&f)) {
                Ok(image) => finder.add(&image),
                Err(e) => {
                    self.cuts.insert(key, finder);
                    return Err(e);
                }
            }
            if start.elapsed() >= limit {
                break;
            }
        }
        let found = Cuts {
            frames: finder.len() as u32,
            of,
            cuts: finder
                .cuts(threshold)
                .iter()
                .map(|f| first + *f as u32)
                .collect(),
        };
        self.cuts.insert(key, finder);
        Ok(found)
    }

    /// Replace a clip by several that each start at one of these frames of the
    /// file, or where it started itself. All keep its grade and settings, and
    /// follow each other as it played. The first keeps its id.
    pub fn split_clip(&mut self, clip: ClipId, at: &[u32]) -> Result<Vec<ClipId>> {
        let frames = self.media_info(clip)?.frames;
        let whole = self.project().clip(clip)?.clone();
        let [first, last] = whole.span(frames);
        let mut starts = at.to_vec();
        starts.sort_unstable();
        starts.dedup();
        if starts.is_empty() || starts.iter().any(|s| *s <= first || *s > last) {
            let e = format!("a clip is split at frames after {first} and up to {last}");
            return Err(Error::Invalid(e));
        }
        starts.insert(0, first);
        let ends = starts[1..].iter().map(|s| s - 1).chain([last]);
        let mut ranges: Vec<_> = starts.iter().zip(ends).map(|(a, b)| [*a, b]).collect();
        // What plays backwards starts with its last frames.
        if whole.placement.speed < 0.0 {
            ranges.reverse();
        }
        let p = self.project();
        let next = p.clips.iter().map(|c| c.id).max().unwrap_or(0) + 1;
        let taken: HashSet<&str> = p.clips.iter().map(|c| c.name.as_str()).collect();
        let count = ranges.len();
        let mut parts: Vec<Clip> = Vec::with_capacity(count);
        for (i, range) in ranges.into_iter().enumerate() {
            let mut c = whole.clone();
            c.range = Some(range);
            let here = range[0]..=range[1];
            c.markers.retain(|m| here.contains(&m.frame));
            if i > 0 {
                c.id = next + i as u32 - 1;
                let numbers = i + 1..;
                let mut names = numbers.map(|n| format!("{} ({n})", whole.name));
                let free =
                    |n: &String| !taken.contains(n.as_str()) && parts.iter().all(|p| p.name != *n);
                c.name = names.find(free).expect("there is always another number");
            }
            let own = whole.placement;
            c.placement = Placement {
                speed: own.speed,
                between: own.between,
                gap: if i == 0 { own.gap } else { 0 },
                dissolve: if i == 0 { own.dissolve } else { 0 },
                fade_out: if i == count - 1 { own.fade_out } else { 0 },
            };
            parts.push(c);
        }
        for c in &mut parts[1..] {
            self.copy_outlines(c, whole.id);
        }
        let ids = parts.iter().map(|c| c.id).collect();
        self.edit(None, |p| {
            let place = p.clips.iter().position(|c| c.id == clip);
            let place = place.expect("it was read above");
            p.clips
                .splice(place..=place, parts.into_iter().map(Arc::new));
            Ok(ids)
        })
    }

    /// Outlines belong to one clip, so another one needs its own.
    fn copy_outlines(&self, to: &mut Clip, from: ClipId) {
        let mut copies: HashMap<String, String> = HashMap::new();
        let grades = to.versions.iter_mut().flat_map(|v| v.grades_mut());
        for c in grades.flat_map(correctors) {
            let mask = &mut c.object.mask;
            if !mask.is_empty() {
                let copy = copies.entry(mask.clone());
                let adopt = |m: &String| self.masks.adopt(to.id, &self.masks, from, m);
                mask.clone_from(copy.or_insert_with_key(adopt));
            }
        }
    }
}
