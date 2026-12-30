//! Small pictures of clips, stills and nodes, refreshed one at a time while
//! nothing else is going on.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crispen::core::grade::NodeId;
use crispen::io::decode_rgba8;
use crispen::{ClipId, FrameOptions, FrameView, Rendered, Scope, Session, StillId};

use crate::gfx::{Painter, THUMB, THUMB_SLOTS};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Subject {
    Clip(ClipId),
    Still(StillId),
    Node(ClipId, Scope, NodeId),
    /// A grade in a file, by its key in [`Thumbs::files`].
    Saved(u64),
}

struct Entry {
    slot: usize,
    /// Identifies the content that was drawn.
    stamp: u64,
    used: u64,
}

#[derive(Default)]
pub struct Thumbs {
    entries: HashMap<Subject, Entry>,
    wanted: Option<(Subject, u64, u32)>,
    clock: u64,
    pub files: HashMap<u64, PathBuf>,
}

impl Thumbs {
    /// Slot of a thumbnail, once there is one. An outdated picture is returned
    /// until its replacement is ready.
    pub fn get(&mut self, of: Subject, stamp: u64, frame: u32) -> Option<usize> {
        self.clock += 1;
        let known = self.entries.get_mut(&of);
        if known.as_ref().is_none_or(|e| e.stamp != stamp) {
            self.wanted.get_or_insert((of, stamp, frame));
        }
        known.map(|e| {
            e.used = self.clock;
            e.slot
        })
    }

    /// Draw one outdated thumbnail. Returns whether there was one.
    pub fn refresh(&mut self, s: &mut Session, painter: &Painter) -> bool {
        let Some((of, stamp, frame)) = self.wanted.take() else {
            return false;
        };
        let slot = match self.entries.get(&of) {
            Some(e) => e.slot,
            None if self.entries.len() < THUMB_SLOTS => self.entries.len(),
            None => {
                let oldest = self.entries.iter().min_by_key(|e| e.1.used).map(|e| *e.0);
                let Some(e) = oldest.and_then(|o| self.entries.remove(&o)) else {
                    return false;
                };
                e.slot
            }
        };
        self.entries.insert(
            of,
            Entry {
                slot,
                stamp,
                used: self.clock,
            },
        );
        let saved = match of {
            Subject::Saved(key) => self.files.get(&key),
            _ => None,
        };
        if let Some(file) = saved {
            painter.set_thumb(slot, &file_picture(file));
            return true;
        }
        painter.set_thumb(slot, &picture(s, of, frame));
        if s.engine().unfinished()
            && let Some(e) = self.entries.get_mut(&of)
        {
            e.stamp = 0;
        }
        true
    }

    pub fn forget_wanted(&mut self) {
        self.wanted = None;
    }

    pub fn clear(&mut self) {
        // Slots stay assigned, so that they are not handed out twice.
        self.entries.values_mut().for_each(|e| e.stamp = 0);
    }
}

fn empty() -> Vec<u8> {
    [14u8, 14, 14, 255].repeat((THUMB[0] * THUMB[1]) as usize)
}

/// The picture in a grade file, centered.
fn file_picture(file: &Path) -> Vec<u8> {
    let mut out = empty();
    let bytes = crispen::grade_picture(file).ok();
    let Some((w, h, px)) = bytes.and_then(|b| decode_rgba8(&b).ok()) else {
        return out;
    };
    // Averages of whole blocks.
    let step = w.div_ceil(THUMB[0]).max(h.div_ceil(THUMB[1])).max(1);
    let (pw, ph) = (w / step, h / step);
    let (x, y) = ((THUMB[0] - pw) / 2, (THUMB[1] - ph) / 2);
    for (i, to) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let i = i as u32;
        let at = (i % THUMB[0])
            .checked_sub(x)
            .zip((i / THUMB[0]).checked_sub(y));
        let Some((u, v)) = at.filter(|(u, v)| *u < pw && *v < ph) else {
            continue;
        };
        for (c, to) in to.iter_mut().enumerate() {
            let rows = (0..step).flat_map(|b| (0..step).map(move |a| (a, b)));
            let sum: u32 = rows
                .map(|(a, b)| px[((v * step + b) * w + u * step + a) as usize][c] as u32)
                .sum();
            *to = (sum / (step * step)) as u8;
        }
    }
    out
}

fn picture(s: &mut Session, of: Subject, frame: u32) -> Vec<u8> {
    let mut o = FrameOptions::fit(THUMB[0], THUMB[1]);
    o.quick = true;
    if let Some(space) = super::app::substitute_display(&s.project().color.output) {
        o.output = Some(space);
    }
    let drawn: crispen::Result<Rendered> = match of {
        Subject::Clip(c) => s.render(c, frame, &o),
        Subject::Still(id) => s.render_still(id, &o),
        Subject::Node(c, Scope::Textures(_), _) => s.render(c, frame, &o),
        Subject::Node(c, scope, node) => {
            s.render(c, frame, &o.view(FrameView::Node { scope, node }))
        }
        Subject::Saved(_) => return empty(),
    };
    let [w, h] = THUMB.map(|v| v as usize);
    let mut out = empty();
    let read = drawn.and_then(|f| Ok((f.size(), s.read_rgba8(&f)?)));
    if let Ok(([pw, ph], px)) = read {
        let (pw, ph) = ((pw as usize).min(w), (ph as usize).min(h));
        let (x, y) = ((w - pw) / 2, (h - ph) / 2);
        for row in 0..ph {
            let to = ((y + row) * w + x) * 4;
            out[to..to + pw * 4].copy_from_slice(&px[row * pw * 4..][..pw * 4]);
        }
    }
    out
}
