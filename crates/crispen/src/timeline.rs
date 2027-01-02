//! Clips one after another, as a joined export plays them.

use crispen_core::edit::Between;
use serde::{Deserialize, Serialize};

use crate::project::ClipId;
use crate::{Error, Result};

/// How a clip sits in the edit. It matters where clips play one after another,
/// not when a clip is looked at alone.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Placement {
    /// Frames of the file for each frame of the edit; below 0 it plays backwards.
    pub speed: f64,
    pub between: Between,
    /// Frames of black before it.
    pub gap: u32,
    /// Frames over which it appears out of the clip before, or out of black after
    /// a gap. The clip before keeps running meanwhile.
    pub dissolve: u32,
    /// Frames after its end over which it turns to black, if a gap or nothing
    /// follows.
    pub fade_out: u32,
}

impl Default for Placement {
    fn default() -> Self {
        Self {
            speed: 1.0,
            between: Between::Nearest,
            gap: 0,
            dissolve: 0,
            fade_out: 0,
        }
    }
}

impl Placement {
    pub(crate) fn check(&self) -> Result<()> {
        if !(1e-6..=1000.0).contains(&self.speed.abs()) {
            let e = "a clip's speed must lie within 1000 and not be 0";
            return Err(Error::Invalid(e.into()));
        }
        if self.gap.max(self.dissolve).max(self.fade_out) > 1_000_000 {
            let e = "gaps, dissolves and fades are at most a million frames";
            return Err(Error::Invalid(e.into()));
        }
        Ok(())
    }

    /// How many frames of the edit this many frames of the file fill.
    pub fn length(&self, frames: u32) -> u32 {
        (frames as f64 / self.speed.abs()).round().clamp(1.0, 1e8) as u32
    }
}

/// A clip in its place.
#[derive(Debug, Clone)]
pub(crate) struct Part {
    pub clip: ClipId,
    /// First and last frame used, and the last there is.
    pub range: [u32; 2],
    pub last: u32,
    pub placement: Placement,
    /// Where it starts in the edit, after its gap.
    pub start: u32,
    pub length: u32,
}

impl Part {
    /// What to show, also a little after the clip's end.
    fn show(&self, k: u32) -> Shown {
        // Speeds are often ratios of frame counts and must hit whole frames.
        let along = k as f64 * self.placement.speed.abs() + 1e-6;
        let at = |n: u32| match self.placement.speed < 0.0 {
            true => self.range[1].saturating_sub(n),
            false => self.range[0].saturating_add(n).min(self.last),
        };
        let n = along as u32;
        let (frame, next) = (at(n), at(n.saturating_add(1)));
        let part = along.fract() as f32;
        let whole = next == frame || !(0.01..0.99).contains(&part);
        Shown {
            clip: self.clip,
            frame,
            toward: match self.placement.between {
                Between::Nearest => None,
                _ if whole => None,
                between => Some(Toward {
                    frame: next,
                    part,
                    follow: between == Between::Motion,
                }),
            },
        }
    }

    /// Frames for which it runs on after its end.
    pub fn tail(&self, next: Option<&Part>) -> u32 {
        match next {
            Some(n) if n.placement.gap == 0 => n.placement.dissolve.min(n.length),
            Some(n) => self.placement.fade_out.min(n.placement.gap),
            None => self.placement.fade_out,
        }
    }
}

/// A picture of a clip.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Shown {
    pub clip: ClipId,
    pub frame: u32,
    pub toward: Option<Toward>,
}

/// How far a picture is on the way to the next one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Toward {
    pub frame: u32,
    pub part: f32,
    /// Things move on their way, instead of showing through each other.
    pub follow: bool,
}

impl Shown {
    pub fn whole(clip: ClipId, frame: u32) -> Self {
        Self {
            clip,
            frame,
            toward: None,
        }
    }
}

type Source = Option<Shown>;

/// What an edit shows on a frame. `None` is black.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Moment {
    pub picture: Source,
    /// What it is appearing out of, and how much of that is left.
    pub under: Option<(Source, f32)>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Timeline {
    pub parts: Vec<Part>,
    pub length: u32,
}

impl Timeline {
    pub fn push(&mut self, clip: ClipId, range: [u32; 2], frames: u32, placement: Placement) {
        let before = self
            .parts
            .last()
            .map_or(0, |p| p.start.saturating_add(p.length));
        let length = placement.length(range[1] - range[0] + 1);
        let start = before.saturating_add(placement.gap);
        self.parts.push(Part {
            clip,
            range,
            last: frames.max(1) - 1,
            placement,
            start,
            length,
        });
        self.length = start
            .saturating_add(length)
            .saturating_add(placement.fade_out);
    }

    pub fn at(&self, t: u32) -> Moment {
        let i = self.parts.partition_point(|p| p.start <= t);
        let Some(i) = i.checked_sub(1) else {
            return Moment {
                picture: None,
                under: None,
            };
        };
        let p = &self.parts[i];
        let k = t - p.start;
        let show = |p: &Part, k| Some(p.show(k));
        let left = |k: u32, of: u32| 1.0 - (k + 1) as f32 / (of + 1) as f32;
        if k >= p.length {
            let (k_after, of) = (k - p.length, p.tail(self.parts.get(i + 1)));
            return Moment {
                picture: None,
                under: (k_after < of).then(|| (show(p, k), left(k_after, of))),
            };
        }
        let of = p.placement.dissolve.min(p.length);
        let before = i.checked_sub(1).filter(|_| p.placement.gap == 0);
        let before = before.map(|j| &self.parts[j]);
        Moment {
            picture: show(p, k),
            under: (k < of).then(|| (before.and_then(|b| show(b, b.length + k)), left(k, of))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_change_speed_and_overlap() {
        let mut t = Timeline::default();
        let place = |speed, gap, dissolve, fade_out| Placement {
            speed,
            gap,
            dissolve,
            fade_out,
            ..Placement::default()
        };
        let shown = |clip, frame| Some(Shown::whole(clip, frame));
        t.push(1, [10, 19], 25, Placement::default());
        t.push(2, [0, 9], 10, place(-2.0, 0, 3, 0));
        t.push(3, [4, 4], 10, place(1.0 / 6.0, 4, 1, 2));
        let starts: Vec<_> = t.parts.iter().map(|p| (p.start, p.length)).collect();
        assert_eq!((starts, t.length), (vec![(0, 10), (10, 5), (19, 6)], 27));
        let plain = |clip, frame| Moment {
            picture: shown(clip, frame),
            under: None,
        };
        assert_eq!(t.at(0), plain(1, 10));
        assert_eq!(t.at(9), plain(1, 19));
        let m = t.at(10);
        assert_eq!(
            (m.picture, m.under),
            (shown(2, 9), Some((shown(1, 20), 0.75)))
        );
        assert_eq!(t.at(13), plain(2, 3));
        assert_eq!(t.at(16).picture, None);
        assert_eq!(t.at(19).under, Some((None, 0.5)));
        assert_eq!(t.at(24), plain(3, 4));
        let end = t.at(26);
        assert_eq!((end.picture, end.under.unwrap().0), (None, shown(3, 5)));
        // The clip before may have no more frames.
        t.parts[0].last = 19;
        assert_eq!(t.at(12).under.unwrap().0, shown(1, 19));
    }

    #[test]
    fn slow_clips_show_what_lies_between() {
        let play = |speed, between| {
            let mut t = Timeline::default();
            let place = Placement {
                speed,
                between,
                ..Placement::default()
            };
            t.push(1, [4, 6], 7, place);
            let all = (0..t.length).map(|k| t.at(k).picture.unwrap());
            let all = all.map(|s| (s.frame, s.toward.map(|t| (t.frame, t.part, t.follow))));
            all.collect::<Vec<_>>()
        };
        let half = |to, follow| Some((to, 0.5, follow));
        let near = |all: Vec<(u32, Option<(u32, f32, bool)>)>| {
            let near = |p: f32| (p * 1000.0).round() / 1000.0;
            let all = all.into_iter();
            all.map(|(f, t)| (f, t.map(|(to, p, follow)| (to, near(p), follow))))
                .collect::<Vec<_>>()
        };
        // The file ends with the sixth frame.
        assert_eq!(
            near(play(0.5, Between::Motion)),
            [
                (4, None),
                (4, half(5, true)),
                (5, None),
                (5, half(6, true)),
                (6, None),
                (6, None)
            ]
        );
        assert_eq!(near(play(-0.5, Between::Blend))[1], (6, half(5, false)));
        assert!(play(0.5, Between::Nearest).iter().all(|f| f.1.is_none()));
        assert!(play(-1.0, Between::Motion).iter().all(|f| f.1.is_none()));
    }
}
