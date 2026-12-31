//! Finding out how the camera moved, so that a clip can be steadied, and how its exposure
//! and white balance drifted.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crispen_core::light::LightFollower;
use crispen_core::track::{Pyramid, estimate};
use crispen_core::{Image, NodeId, Pose};
use serde::Serialize;

use crate::engine::{FrameOptions, FrameView};
use crate::project::{ClipId, Target};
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

/// Longest side of the pictures whose light is compared.
const LIGHT_SIDE: u32 = 480;

/// Measures a node's light from one frame to the next.
pub struct LightMeter {
    follower: LightFollower,
    at: u32,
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

    /// Measure how the light of what a node receives drifts, for [`SteadyLight`]: from the
    /// frame that all are to match, `like`, to the clip's end and then to its start. Goes
    /// on where the last call stopped until all is done or `limit` has passed. Keep `meter`
    /// between calls. With windows, an object or a key, only what they select counts.
    ///
    /// [`SteadyLight`]: crispen_core::grade::SteadyLight
    pub fn measure_light(
        &mut self,
        t: Target,
        node: NodeId,
        like: u32,
        meter: &mut Option<LightMeter>,
        limit: Duration,
        merge: Option<&str>,
    ) -> Result<Analyzed> {
        let start = Instant::now();
        let of = self.media_info(t.clip)?.frames;
        let c = self.project().grade(t)?.graph.corrector(node)?;
        let (mut from, mut stops) = (c.steady.from, c.steady.stops.clone());
        if stops.is_empty() {
            (from, stops) = (like.min(of.max(1) - 1), vec![[0.0; 3]]);
        }
        let transfer = self.node_space(t, node)?.transfer.params();
        let mut measured = 0;
        while (stops.len() as u32) < of && (measured == 0 || start.elapsed() < limit) {
            let last = from + stops.len() as u32 - 1;
            let forward = last + 1 < of;
            let (known, next) = match forward {
                true => (last, last + 1),
                false => (from, from - 1),
            };
            let mut m = match meter.take().filter(|m| m.at == known) {
                Some(m) => m,
                None => {
                    let (picture, key) = self.light_of(t, node, known)?;
                    let is = stops[if forward { stops.len() - 1 } else { 0 }];
                    let follower = LightFollower::new(&picture, &transfer, key.as_deref(), is);
                    LightMeter {
                        follower,
                        at: known,
                    }
                }
            };
            let (picture, key) = self.light_of(t, node, next)?;
            let found = m.follower.follow(&picture, key.as_deref());
            m.at = next;
            *meter = Some(m);
            // Finer steps than this cannot be seen, and would only fill files.
            let found = found.map(|v| (v * 1e4).round() / 1e4);
            if forward {
                stops.push(found);
            } else {
                stops.insert(0, found);
                from = next;
            }
            measured += 1;
        }
        let frames = stops.len() as u32;
        self.edit_node(t, node, merge, |c| {
            (c.steady.from, c.steady.stops) = (from, stops);
        })?;
        Ok(Analyzed { frames, of })
    }

    /// What a node receives, in its own space, and its key if it selects something.
    fn light_of(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
    ) -> Result<(Arc<Image>, Option<Arc<Image>>)> {
        let space = self.node_space(t, node)?;
        let picture = self.node_input(t, node, frame, LIGHT_SIDE)?;
        let picture = self.converted(&picture, space);
        let n = self.project().grade(t)?.graph.node(node)?;
        let linked = n.key_input.is_some();
        let c = self.project().grade(t)?.graph.corrector(node)?;
        if !linked && !c.selects() {
            return Ok((picture, None));
        }
        let scope = t.scope;
        let o = FrameOptions::fit(LIGHT_SIDE, LIGHT_SIDE).view(FrameView::Matte { scope, node });
        let key = self.render(t.clip, frame, &o)?;
        Ok((picture, Some(self.read(&key)?)))
    }
}
