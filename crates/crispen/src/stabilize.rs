//! Finding out how the camera moved, so that a clip can be steadied.

use std::time::{Duration, Instant};

use crispen_core::Pose;
use crispen_core::track::{Pyramid, estimate};
use serde::Serialize;

use crate::engine::{FrameOptions, FrameView};
use crate::project::ClipId;
use crate::{Result, Session};

/// Longest side of the pictures that are compared.
const SIDE: u32 = 960;

/// How far the analysis of a clip has come.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Analyzed {
    pub frames: u32,
    pub of: u32,
}

impl Analyzed {
    pub fn is_complete(&self) -> bool {
        self.frames >= self.of
    }
}

impl Session {
    pub fn analyzed(&mut self, clip: ClipId) -> Result<Analyzed> {
        let of = self.media_info(clip)?.frames;
        let path = &self.project().clip(clip)?.stabilizer.path;
        Ok(Analyzed {
            frames: (path.len() as u32).min(of),
            of,
        })
    }

    /// Measure the camera's movement from where the last call stopped, until
    /// the clip is done or `limit` has passed. Calls with the same `merge` form
    /// one undo step.
    pub fn analyze_movement(
        &mut self,
        clip: ClipId,
        limit: Duration,
        merge: Option<&str>,
    ) -> Result<Analyzed> {
        let start = Instant::now();
        let before = self.analyzed(clip)?;
        let mut path = self.project().clip(clip)?.stabilizer.path.clone();
        path.truncate(before.of as usize);
        if path.is_empty() {
            path.push(Pose::STILL);
        }
        if before.is_complete() {
            return Ok(before);
        }
        let mut o = FrameOptions::fit(SIDE, SIDE).view(FrameView::Ungraded);
        (o.timeline_signal, o.unframed) = (true, true);
        let look = |s: &mut Self, frame: u32| -> Result<(Pyramid, [f32; 2])> {
            let f = s.render(clip, frame, &o)?;
            let i = s.read(&f)?;
            Ok((Pyramid::new(&i), [i.width as f32, i.height as f32]))
        };
        let (mut last, size) = look(self, path.len() as u32 - 1)?;
        while path.len() < before.of as usize {
            let (next, _) = look(self, path.len() as u32)?;
            let center = size.map(|s| s * 0.5);
            // A frame without detail to follow, such as black, is taken as still.
            let step = estimate(&last, &next, center, |_, _| true)
                .filter(|m| m.confidence > 0.2)
                .map_or(Pose::STILL, |m| Pose::from_motion(&m, size[1]));
            path.push(path[path.len() - 1].then(&step));
            last = next;
            if start.elapsed() >= limit {
                break;
            }
        }
        self.edit(merge, |p| {
            p.clip_mut(clip)?.stabilizer.path = path;
            Ok(())
        })?;
        self.analyzed(clip)
    }
}
