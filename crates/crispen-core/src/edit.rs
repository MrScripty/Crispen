//! A finished edit: which part of which media plays when. Edit lists of every
//! kind are read into this form.

mod aaf;
mod xml;

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::cdl::Cdl;
use crate::edl::{Event, frames_at};

pub use aaf::{is_aaf, parse as from_aaf};
pub use xml::parse as from_xml;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Edit {
    /// Frames a second, if the list says it.
    pub fps: Option<f64>,
    /// The frame it starts at.
    pub start: i64,
    /// In the order they play. A shot may overlap the one before only where it
    /// dissolves from it.
    pub shots: Vec<Shot>,
    /// Things in the list that are not reproduced.
    pub notes: Vec<String>,
}

/// What a clip shows at moments between two of its frames, when it plays slower or faster
/// than its file or the edit has another frame rate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Between {
    /// The frame before: some are repeated or left out.
    #[default]
    Nearest,
    /// Both, one showing through the other.
    Blend,
    /// A new one, in which things are on their way. Takes a graphics card; without one
    /// frames are blended.
    Motion,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Shot {
    /// What to call it in messages.
    pub label: String,
    /// Names the media may have.
    pub names: Vec<String>,
    pub reel: String,
    /// Where the list says the media is.
    pub path: Option<PathBuf>,
    pub source: Source,
    pub between: Between,
    /// Its first frame in the edit and the one after its last.
    pub record: [i64; 2],
    /// Frames over which it appears out of the shot before, or out of black.
    pub dissolve: u32,
    /// Frames after its end over which it turns to black.
    pub fade_out: u32,
    pub cdl: Option<Cdl>,
    /// Frame in the edit, color and text of its markers.
    pub markers: Vec<(i64, String, String)>,
}

/// The part of the media a shot uses.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    /// Timecodes of the first frame and of the one after the last, and the frames
    /// a second at which it plays if that is not its own rate.
    Timecode([String; 2], Option<f32>),
    /// Seconds since the start of the media at which the shot starts and ends.
    /// It plays backwards if the end comes first.
    Seconds([f64; 2]),
}

impl Default for Source {
    fn default() -> Self {
        Self::Seconds([0.0; 2])
    }
}

impl Shot {
    pub fn frames(&self) -> i64 {
        self.record[1] - self.record[0]
    }

    /// Move an end in the edit, and with it what is seen of the media.
    fn move_end(&mut self, i: usize, to: i64) {
        if let Source::Seconds(s) = &mut self.source {
            let step = (s[1] - s[0]) / (self.record[1] - self.record[0]).max(1) as f64;
            s[i] += (to - self.record[i]) as f64 * step;
        }
        self.record[i] = to;
    }
}

/// What a track holds.
enum Item {
    Shot(Box<Shot>),
    Transition { range: [i64; 2], name: String },
}

/// Put the items of a track, in order, into the form of [`Edit::shots`].
fn track(items: Vec<Item>, notes: &mut Vec<String>) -> Vec<Shot> {
    let mut shots: Vec<Shot> = Vec::new();
    let mut waiting: Option<[i64; 2]> = None;
    for item in items {
        match item {
            Item::Transition {
                range: [a, b],
                name,
            } => {
                if a >= b {
                    continue;
                }
                if !name.to_lowercase().contains("dissolve") {
                    notes.push(format!("the transition \"{name}\" becomes a dissolve"));
                }
                if let Some(before) = shots.last_mut()
                    && (a..=b).contains(&before.record[1])
                    && before.record[0] < a
                {
                    before.move_end(1, a);
                    before.fade_out = (b - a) as u32;
                }
                waiting = Some([a, b]);
            }
            Item::Shot(mut s) => {
                if let Some([a, b]) = waiting.take()
                    && (a..=b).contains(&s.record[0])
                    && s.record[1] > a
                {
                    s.move_end(0, a);
                    s.dissolve = (b - a) as u32;
                    if let Some(before) = shots.last_mut().filter(|p| p.record[1] == a) {
                        before.fade_out = 0;
                    }
                }
                if s.frames() > 0 {
                    shots.push(*s);
                }
            }
        }
    }
    shots
}

/// What is seen of several tracks, the last one on top. Pictures are taken to
/// cover everything below them.
fn flatten(tracks: Vec<Vec<Shot>>) -> Vec<Shot> {
    let mut seen: Vec<Shot> = Vec::new();
    let mut covered: Vec<[i64; 2]> = Vec::new();
    for shots in tracks.into_iter().rev() {
        let mut own = Vec::new();
        for s in shots {
            let mut free = vec![s.record];
            for c in &covered {
                free = free
                    .into_iter()
                    .flat_map(|[a, b]| [[a, b.min(c[0])], [a.max(c[1]), b]])
                    .filter(|[a, b]| a < b)
                    .collect();
            }
            own.push(s.record);
            for [a, b] in free {
                let mut piece = s.clone();
                if a != s.record[0] {
                    piece.move_end(0, a);
                    piece.dissolve = 0;
                }
                if b != s.record[1] {
                    piece.move_end(1, b);
                    piece.fade_out = 0;
                }
                seen.push(piece);
            }
        }
        covered.extend(own);
    }
    seen.sort_by_key(|s| s.record[0]);
    seen
}

impl Edit {
    /// The events of a CMX 3600 list, which does not say its frame rate.
    pub fn from_events(events: Vec<Event>, fps: f64) -> Self {
        let mut edit = Self::default();
        for e in events {
            let name = e.clip_name.as_deref().unwrap_or(&e.reel);
            let label = format!("event {} ({name})", e.number);
            let record = [0, 1].map(|i| frames_at(&e.record[i], fps).map(i64::from));
            let [Some(a), Some(b)] = record else {
                edit.notes.push(format!(
                    "{label}: {} to {} is no place in an edit at {fps:.3} fps",
                    e.record[0], e.record[1]
                ));
                continue;
            };
            let (kind, length) = e.transition.unwrap_or_default();
            if !matches!(kind, 'C' | 'D' | '\0') {
                edit.notes
                    .push(format!("{label}: the wipe becomes a dissolve"));
            }
            let marker = |[at, color, note]: [String; 3]| {
                let at = frames_at(&at, fps).map(i64::from)?;
                (a..b).contains(&at).then_some((at, color, note))
            };
            edit.shots.push(Shot {
                markers: e.markers.into_iter().filter_map(marker).collect(),
                label,
                names: e.file.into_iter().chain(e.clip_name).collect(),
                reel: e.reel,
                path: None,
                source: Source::Timecode(e.source, e.speed),
                between: Between::Nearest,
                record: [a, b],
                dissolve: length,
                fade_out: e.fade_out,
                cdl: e.cdl,
            });
        }
        edit.start = edit.shots.first().map_or(0, |s| s.record[0]);
        edit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shot(name: &str, record: [i64; 2], source: [f64; 2]) -> Shot {
        Shot {
            label: name.into(),
            record,
            source: Source::Seconds(source),
            ..Shot::default()
        }
    }

    #[test]
    fn transitions_overlap_their_shots() {
        let dissolve = |a, b| Item::Transition {
            range: [a, b],
            name: "Cross Dissolve".into(),
        };
        // Cut at 100 with ten frames of dissolve around it, one second a frame.
        let items = vec![
            dissolve(0, 8),
            Item::Shot(shot("a", [0, 100], [10.0, 110.0]).into()),
            dissolve(95, 105),
            Item::Shot(shot("b", [100, 150], [50.0, 0.0]).into()),
            dissolve(140, 150),
        ];
        let mut notes = Vec::new();
        let s = track(items, &mut notes);
        assert_eq!((s[0].record, s[0].dissolve, s[0].fade_out), ([0, 95], 8, 0));
        assert_eq!(s[0].source, Source::Seconds([10.0, 105.0]));
        assert_eq!(
            (s[1].record, s[1].dissolve, s[1].fade_out),
            ([95, 140], 10, 10)
        );
        assert_eq!(s[1].source, Source::Seconds([55.0, 10.0]));
        assert!(notes.is_empty());
    }

    #[test]
    fn higher_tracks_cover_lower_ones() {
        let low = shot("low", [0, 100], [0.0, 100.0]);
        let high = shot("high", [40, 60], [7.0, 27.0]);
        let s = flatten(vec![vec![low], vec![high]]);
        let seen: Vec<_> = s.iter().map(|s| (&*s.label, s.record)).collect();
        assert_eq!(
            seen,
            [("low", [0, 40]), ("high", [40, 60]), ("low", [60, 100])]
        );
        assert_eq!(s[2].source, Source::Seconds([60.0, 100.0]));
    }
}
