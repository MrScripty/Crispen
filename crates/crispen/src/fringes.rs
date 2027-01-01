//! Color fringes of the lens that took a clip.

use crispen_core::ColorSpace;
use crispen_core::color::Transfer;
use crispen_core::fringes::{Found, Search};

use crate::project::ClipId;
use crate::{Error, Result, Session};

/// As many frames are looked at. Together they show more of the lens than one.
const FRAMES: u32 = 3;

impl Session {
    /// Measure how far the lens spreads red and blue apart from green, and correct it in the
    /// whole clip. It takes a picture with things in focus far from its middle.
    pub fn find_fringes(&mut self, clip: ClipId) -> Result<Found> {
        let count = self.media_info(clip)?.frames.max(1);
        let c = self.project().clip(clip)?;
        let [first, last] = c.range.unwrap_or([0, count - 1]);
        // The colors of the file are what the lens has spread, not those of the timeline.
        let mut space = c.source_space;
        if space.transfer == Transfer::Linear {
            space.transfer = Transfer::DavinciIntermediate;
        }
        let n = (last - first + 1).min(FRAMES);
        let mut search = Search::default();
        for i in 0..n {
            let step = u64::from(last - first) * u64::from(2 * i + 1) / u64::from(2 * n);
            let picture = self.recorded(clip, first + step as u32)?;
            search.add(&self.in_space(&picture, space));
        }
        let found = search.found().ok_or_else(|| {
            Error::Invalid(
                "too little in these pictures shows what the lens does to colors; search in a \
                 clip of the same lens that has sharp things near its edges, or set it by hand"
                    .into(),
            )
        })?;
        let mut lens = self.project().clip(clip)?.lens;
        found.apply(&mut lens);
        if lens != self.project().clip(clip)?.lens {
            self.edit(None, |p| {
                p.clip_mut(clip)?.lens = lens;
                Ok(())
            })?;
        }
        Ok(found)
    }

    /// A picture of [`Session::recorded`] in another color space.
    fn in_space(
        &self,
        picture: &std::sync::Arc<crispen_core::Image>,
        to: ColorSpace,
    ) -> std::sync::Arc<crispen_core::Image> {
        self.converted_from(picture, self.recorded_space(), to)
    }
}
