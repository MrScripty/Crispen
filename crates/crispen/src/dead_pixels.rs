//! Dead pixels of the camera that recorded a clip.

use std::sync::Arc;

use crispen_core::color::Transfer;
use crispen_core::dead::{self, Search};
use crispen_core::{ColorSpace, DeadPixel, Image};

use crate::engine::{FrameOptions, FrameView};
use crate::project::ClipId;
use crate::{Error, Result, Session};

/// As many frames are compared.
const FRAMES: u32 = 16;

/// A search for dead pixels that is under way.
pub struct DeadPixelSearch {
    clip: ClipId,
    frames: Vec<u32>,
    search: Search,
    seen: usize,
}

impl DeadPixelSearch {
    pub fn is_complete(&self) -> bool {
        self.search.next().is_none()
    }

    /// Frames looked at, of as many.
    pub fn progress(&self) -> [usize; 2] {
        // All are looked at again if something was found.
        let again = 1 + self.seen / (self.frames.len() + 1);
        [self.seen, self.frames.len() * again]
    }
}

impl Session {
    /// Find the pixels that show the same in all frames a clip uses, and cover them. Keeps
    /// those that are already known. Returns how many are new. The camera has to move,
    /// because small things in the scene look like dead pixels otherwise.
    pub fn find_dead_pixels(&mut self, clip: ClipId) -> Result<usize> {
        let mut search = self.search_dead_pixels(clip)?;
        while !search.is_complete() {
            self.look_for_dead_pixels(&mut search)?;
        }
        self.cover_dead_pixels(&search)
    }

    /// Begin what [`Session::find_dead_pixels`] does, to do it in steps.
    pub fn search_dead_pixels(&mut self, clip: ClipId) -> Result<DeadPixelSearch> {
        let frames = self.media_info(clip)?.frames;
        let range = self.project().clip(clip)?.range;
        let [first, last] = range.unwrap_or([0, frames.max(1) - 1]);
        let n = (last - first + 1).min(FRAMES);
        if n < 4 {
            return Err(Error::Invalid(
                "dead pixels are found by comparing frames, and this clip has too few; mark them \
                 by hand"
                    .into(),
            ));
        }
        let frames = (0..n)
            .map(|i| first + (u64::from(last - first) * u64::from(i) / u64::from(n - 1)) as u32);
        Ok(DeadPixelSearch {
            clip,
            frames: frames.collect(),
            search: Search::new(n as usize),
            seen: 0,
        })
    }

    /// Look at one more frame.
    pub fn look_for_dead_pixels(&mut self, search: &mut DeadPixelSearch) -> Result<()> {
        if let Some(i) = search.search.next() {
            let picture = self.recorded(search.clip, search.frames[i])?;
            search.search.add(&picture);
            search.seen += 1;
        }
        Ok(())
    }

    /// Cover what a complete search found. Returns how many are new.
    pub fn cover_dead_pixels(&mut self, search: &DeadPixelSearch) -> Result<usize> {
        let (clip, found) = (search.clip, search.search.found());
        if !found.moves {
            return Err(Error::Invalid(
                "the camera hardly moves in this clip, so dead pixels cannot be told from small \
                 things in the scene; search in another clip of the same camera, or mark them by \
                 hand"
                    .into(),
            ));
        }
        let known = &self.project().clip(clip)?.dead_pixels;
        let mut all = known.clone();
        all.extend(
            found
                .pixels
                .iter()
                .filter(|p| !known.iter().any(|k| k.meets(p))),
        );
        all.truncate(DeadPixel::COUNT);
        let new = all.len() - known.len();
        if new > 0 {
            self.edit(None, |p| {
                p.clip_mut(clip)?.dead_pixels = all;
                Ok(())
            })?;
        }
        Ok(new)
    }

    /// Cover the dead pixel next to a point of the framed picture, or if one is covered
    /// there already, no longer do so. Returns whether it is covered now.
    pub fn mark_dead_pixel(&mut self, clip: ClipId, frame: u32, at: [f32; 2]) -> Result<bool> {
        if !at.iter().all(|v| (0.0..=1.0).contains(v)) {
            return Err(Error::Invalid("the point lies outside the picture".into()));
        }
        let info = self.media_info(clip)?;
        let size = [info.width, info.height];
        let c = self.project().clip(clip)?;
        let place = c
            .lens
            .to_source(size, c.framing(frame, size).to_source(size, at));
        let place = [0, 1].map(|k| place[k] * size[k] as f32);
        let radius = (size[0].max(size[1]) / 200).max(8);
        let close = |p: &DeadPixel| {
            let far = [0, 1].map(|k| (p.at[k] as f32 + 0.5 - place[k]).abs());
            far[0].max(far[1]) <= (radius / 2).max(p.reach) as f32
        };
        let mut all = c.dead_pixels.clone();
        if let Some(i) = all.iter().position(close) {
            all.remove(i);
        } else {
            let picture = self.recorded(clip, frame)?;
            let Some(new) = dead::near(&picture, place, radius) else {
                return Err(Error::Invalid(
                    "no pixel stands out there; zoom in and click it where its surroundings are \
                     calm"
                        .into(),
                ));
            };
            if all.len() >= DeadPixel::COUNT {
                return Err(Error::Invalid("the clip has too many dead pixels".into()));
            }
            all.push(new);
        }
        let covered = all.len() > self.project().clip(clip)?.dead_pixels.len();
        self.edit(None, |p| {
            p.clip_mut(clip)?.dead_pixels = all;
            Ok(())
        })?;
        Ok(covered)
    }

    /// A frame as the camera recorded it, encoded so that equal steps look about equal.
    pub(crate) fn recorded(&mut self, clip: ClipId, frame: u32) -> Result<Arc<Image>> {
        let o = FrameOptions {
            view: FrameView::Ungraded,
            timeline_signal: true,
            unframed: true,
            as_recorded: true,
            ..FrameOptions::default()
        };
        let f = self.render(clip, frame, &o)?;
        let picture = self.read(&f)?;
        Ok(self.converted(&picture, self.recorded_space()))
    }

    /// The space of what [`Session::recorded`] returns.
    pub(crate) fn recorded_space(&self) -> ColorSpace {
        let mut space = self.project().color.timeline;
        if space.transfer == Transfer::Linear {
            space.transfer = Transfer::DavinciIntermediate;
        }
        space
    }
}
