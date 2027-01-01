//! Flags on clips and markers on their frames, to find them again.

use serde::{Deserialize, Serialize};

use crate::project::{Clip, Project};
use crate::{ClipId, Error, Result};

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum MarkColor {
    #[default]
    Blue,
    Cyan,
    Green,
    Yellow,
    Orange,
    Red,
    Pink,
    Purple,
}

impl MarkColor {
    pub const ALL: [Self; 8] = [
        Self::Blue,
        Self::Cyan,
        Self::Green,
        Self::Yellow,
        Self::Orange,
        Self::Red,
        Self::Pink,
        Self::Purple,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Blue => "Blue",
            Self::Cyan => "Cyan",
            Self::Green => "Green",
            Self::Yellow => "Yellow",
            Self::Orange => "Orange",
            Self::Red => "Red",
            Self::Pink => "Pink",
            Self::Purple => "Purple",
        }
    }

    /// The color that edit lists call so. Names that are not here become the nearest.
    pub fn named(name: &str) -> Option<Self> {
        let name = name.to_ascii_lowercase();
        let own = Self::ALL
            .into_iter()
            .find(|c| c.name().eq_ignore_ascii_case(&name));
        own.or(match name.as_str() {
            "magenta" | "fuchsia" | "rose" => Some(Self::Pink),
            "lavender" | "violet" => Some(Self::Purple),
            "mint" | "sky" => Some(Self::Cyan),
            "lemon" | "sand" | "cream" => Some(Self::Yellow),
            "cocoa" => Some(Self::Orange),
            "white" | "black" => Some(Self::Blue),
            _ => None,
        })
    }
}

/// A note on one frame of a clip.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Marker {
    /// Counted from the start of the file, as everywhere.
    pub frame: u32,
    #[serde(default)]
    pub color: MarkColor,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

/// Markers that one clip can have.
pub const MOST_MARKERS: usize = 1000;

impl Clip {
    pub fn marker(&self, frame: u32) -> Option<&Marker> {
        self.markers.iter().find(|m| m.frame == frame)
    }

    /// Put a marker on its frame, in place of the one that may be there.
    pub fn mark(&mut self, marker: Marker) {
        self.markers.retain(|m| m.frame != marker.frame);
        let at = self.markers.partition_point(|m| m.frame < marker.frame);
        self.markers.insert(at, marker);
    }

    pub fn unmark(&mut self, frame: u32) {
        self.markers.retain(|m| m.frame != frame);
    }

    /// Give the clip this flag, or take it away if it has it.
    pub fn toggle_flag(&mut self, color: MarkColor) {
        if !self.flags.remove(&color) {
            self.flags.insert(color);
        }
    }

    pub(crate) fn check_marks(&mut self) -> Result<()> {
        self.markers.sort_by_key(|m| m.frame);
        self.markers.dedup_by_key(|m| m.frame);
        if self.markers.len() > MOST_MARKERS {
            let e = format!("a clip has at most {MOST_MARKERS} markers");
            return Err(Error::Invalid(e));
        }
        Ok(())
    }
}

/// Which clips to show.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipFilter {
    #[default]
    All,
    Graded,
    Ungraded,
    Flagged,
    Unflagged,
    /// With a flag of this color.
    Flag(MarkColor),
    /// With markers on frames that are used.
    Marked,
    Group(String),
}

impl ClipFilter {
    /// The filters that can find something else than all or nothing in this project.
    pub fn choices(p: &Project) -> Vec<Self> {
        let mut all = vec![
            Self::All,
            Self::Graded,
            Self::Ungraded,
            Self::Flagged,
            Self::Unflagged,
            Self::Marked,
        ];
        let used = |c: &MarkColor| p.clips.iter().any(|k| k.flags.contains(c));
        all.extend(MarkColor::ALL.into_iter().filter(used).map(Self::Flag));
        all.extend(p.groups.keys().cloned().map(Self::Group));
        all
    }

    pub fn name(&self) -> String {
        match self {
            Self::All => "All clips".into(),
            Self::Graded => "Graded".into(),
            Self::Ungraded => "Not graded".into(),
            Self::Flagged => "Flagged".into(),
            Self::Unflagged => "Not flagged".into(),
            Self::Flag(c) => format!("{} flag", c.name()),
            Self::Marked => "With markers".into(),
            Self::Group(g) => format!("Group {g}"),
        }
    }

    pub fn shows(&self, c: &Clip) -> bool {
        match self {
            Self::All => true,
            Self::Graded => *c.grade() != Default::default(),
            Self::Ungraded => *c.grade() == Default::default(),
            Self::Flagged => !c.flags.is_empty(),
            Self::Unflagged => c.flags.is_empty(),
            Self::Flag(color) => c.flags.contains(color),
            Self::Marked => {
                let used = c.range.unwrap_or([0, u32::MAX]);
                let mut frames = c.markers.iter().map(|m| m.frame);
                frames.any(|f| (used[0]..=used[1]).contains(&f))
            }
            Self::Group(g) => c.group.as_ref() == Some(g),
        }
    }

    pub fn clips(&self, p: &Project) -> Vec<ClipId> {
        let shown = p.clips.iter().filter(|c| self.shows(c));
        shown.map(|c| c.id).collect()
    }
}
