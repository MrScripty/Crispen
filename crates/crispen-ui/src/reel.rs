//! Plays the clips one after another, as a joined export puts them together.

use std::sync::Arc;

use crispen::{Clip, ClipId, Film, Session};

use crate::app::App;

#[derive(Default)]
pub(crate) struct Reel {
    pub on: bool,
    /// The project's revision that it was made from.
    film: Option<(u64, Arc<Film>)>,
    /// Frame of the edit.
    pub at: u32,
    /// The clip and the frame of its file that belong to it.
    with: Option<(ClipId, u32)>,
}

impl Reel {
    pub fn film(&self) -> Option<&Arc<Film>> {
        self.film.as_ref().filter(|_| self.on).map(|(_, f)| f)
    }
}

impl App {
    /// Whether clips do anything together, or this one by itself, that is not seen in its file.
    pub(crate) fn has_edit(&self, s: &mut Session) -> bool {
        let p = s.snapshot();
        let moves = |c: &Arc<Clip>| s.media_info(c.id).is_ok_and(|m| m.frames > 1);
        let placed = p.clips.iter().any(|c| c.placement != Default::default());
        placed || p.clips.len() > 1 && p.clips.iter().any(moves)
    }

    /// Keep the place in the edit and the place in the clip together, whichever was changed.
    pub(crate) fn settle_reel(&mut self, s: &mut Session) {
        if !self.reel.on || !self.has_edit(s) {
            self.reel.film = None;
            self.reel.on = false;
            return;
        }
        let made = self.reel.film.as_ref().map(|(r, _)| *r);
        if made != Some(s.revision()) {
            let clips: Vec<_> = s.project().clips.iter().map(|c| c.id).collect();
            match s.film(&clips) {
                Ok(f) => self.reel.film = Some((s.revision(), Arc::new(f))),
                Err(e) => {
                    self.reel = Reel::default();
                    self.playing = None;
                    return self.say(e);
                }
            }
            // Another speed puts this frame in another place.
            if self.playing.is_none() {
                self.reel.with = None;
            }
        }
        let now = self.clip.map(|c| (c, self.frame));
        if self.reel.with != now
            && let (Some((clip, frame)), Some(film)) = (now, self.reel.film().cloned())
        {
            self.reel.at = film.when(clip, frame).unwrap_or(0);
            self.reel.with = now;
        }
    }

    /// Show this frame of the edit, and select the clip that plays there.
    pub(crate) fn seek(&mut self, at: u32) {
        let Some(film) = self.reel.film().cloned() else {
            return;
        };
        self.reel.at = at.min(film.length() - 1);
        if let Some((clip, frame)) = film.at(self.reel.at) {
            let playing = self.playing;
            self.select_clip(clip);
            (self.frame, self.playing) = (frame, playing);
        }
        self.reel.with = self.clip.map(|c| (c, self.frame));
    }

    /// The place that playback counts from: in the edit, or else in the clip.
    pub(crate) fn here(&self) -> u32 {
        match self.reel.film() {
            Some(_) => self.reel.at,
            None => self.frame,
        }
    }

    /// First and last frame of what plays.
    pub(crate) fn played(&self, used: [u32; 2]) -> [u32; 2] {
        self.reel.film().map_or(used, |f| [0, f.length() - 1])
    }

    /// Go to another place in what plays.
    pub(crate) fn go_to(&mut self, place: u32) {
        match self.reel.film() {
            Some(_) => {
                self.playing = None;
                self.seek(place);
            }
            None => self.go(place),
        }
    }
}
