//! Clips one after another, seen like a film: with their speeds, dissolves and fades.

use std::sync::{Arc, Mutex, PoisonError};

use crispen_core::Image;
use crispen_core::color::{OutputTransform, Transfer};
use crispen_core::engine::plan::Eyes;

use crate::engine::{Engine, FrameOptions, Rendered, fit};
use crate::project::ClipId;
use crate::session::{Session, shot};
use crate::timeline::{Moment, Shown, Timeline};
use crate::{Error, Result};

/// Clips in the order in which they play. It does not follow later changes of the project;
/// make a new one then.
pub struct Film {
    pub(crate) timeline: Timeline,
    size: [u32; 2],
    fps: f64,
    /// Slow clips show several pictures between the same two.
    kept: Mutex<Option<(Like, Pair)>>,
}

/// Pictures can only be used again if all of this is the same: the project's revision and
/// how they were rendered.
#[derive(PartialEq)]
struct Like {
    revision: u64,
    size: [u32; 2],
    eyes: Eyes,
    output: Option<OutputTransform>,
    quick: bool,
}

impl Film {
    /// In frames.
    pub fn length(&self) -> u32 {
        self.timeline.length
    }

    pub fn fps(&self) -> f64 {
        self.fps
    }

    /// Of its pictures.
    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Whether this frame is just a frame of a file, with nothing mixed in.
    pub fn is_plain(&self, t: u32) -> bool {
        let m = self.timeline.at(t);
        m.under.is_none() && m.picture.is_some_and(|p| p.toward.is_none())
    }

    /// Where clips start, without the first one.
    pub fn cuts(&self) -> impl Iterator<Item = u32> {
        self.timeline.parts.iter().skip(1).map(|p| p.start)
    }

    /// The clip that plays, and the frame of its file. Nothing in between clips.
    pub fn at(&self, t: u32) -> Option<(ClipId, u32)> {
        let shown = self.timeline.at(t).picture?;
        Some((shown.clip, shown.frame))
    }

    /// When a frame of a clip plays, or the nearest one that does.
    pub fn when(&self, clip: ClipId, frame: u32) -> Option<u32> {
        let p = self.timeline.parts.iter().find(|p| p.clip == clip)?;
        let frame = frame.clamp(p.range[0], p.range[1]);
        let along = match p.placement.speed < 0.0 {
            true => p.range[1] - frame,
            false => frame - p.range[0],
        };
        let k = (along as f64 / p.placement.speed.abs()).ceil() as u32;
        Some(p.start + k.min(p.length - 1))
    }
}

/// What to know of the values to mix two pictures.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Values {
    /// They are light, and not codes.
    #[cfg_attr(not(feature = "gpu"), expect(dead_code))]
    pub light: bool,
    /// They end at black and white.
    pub limited: bool,
}

/// The last two pictures that others lie between.
pub(crate) type Pair = Vec<(Shown, Rendered)>;

impl Engine {
    /// Put together what an edit shows on a frame of this size. `render` makes the picture
    /// of a clip's frame.
    pub(crate) fn show(
        &mut self,
        moment: &Moment,
        size: [u32; 2],
        values: Values,
        pair: &mut Pair,
        render: &mut dyn FnMut(&mut Self, ClipId, u32) -> Result<Rendered>,
    ) -> Result<Rendered> {
        let mut one = |shown: Shown| {
            let Some(to) = shown.toward else {
                return render(self, shown.clip, shown.frame);
            };
            let both = [shown.frame, to.frame].map(|f| {
                let f = Shown::whole(shown.clip, f);
                if let Some((_, r)) = pair.iter().find(|(s, _)| *s == f) {
                    return Ok(r.clone());
                }
                let r = render(self, f.clip, f.frame)?;
                if !self.unfinished() {
                    pair.truncate(1);
                    pair.insert(0, (f, r.clone()));
                }
                Ok::<_, Error>(r)
            });
            let [a, b] = both;
            self.between([&a?, &b?], to.part, to.follow, values)
        };
        let picture = moment.picture.map(&mut one).transpose()?;
        let under = match moment.under {
            Some((Some(shown), part)) => Some((Some(one(shown)?), part)),
            Some((None, part)) => Some((None, part)),
            None => None,
        };
        let or_black = |picture: Option<Rendered>| match picture {
            Some(p) => Ok(p),
            None => self.black(size),
        };
        let picture = or_black(picture)?;
        match under {
            Some((under, part)) => self.between([&picture, &or_black(under)?], part, false, values),
            None => Ok(picture),
        }
    }

    fn black(&self, [width, height]: [u32; 2]) -> Result<Rendered> {
        #[cfg(feature = "gpu")]
        if let Some(frame) = self.black_on_gpu([width, height])? {
            return Ok(frame);
        }
        let pixels = vec![[0.0, 0.0, 0.0, 1.0]; width as usize * height as usize];
        Ok(Rendered::Cpu(Arc::new(Image {
            width,
            height,
            pixels,
        })))
    }
}

impl Session {
    /// These clips one after another, each with its [`placement`](crate::Clip::placement),
    /// in the size of the first one and at the project's frame rate, or the first one's.
    pub fn film(&mut self, clips: &[ClipId]) -> Result<Film> {
        let mut timeline = Timeline::default();
        let mut first = None;
        for clip in clips {
            let own = self.media_info(*clip)?;
            let c = self.project().clip(*clip)?;
            timeline.push(*clip, c.span(own.frames), own.frames, c.placement);
            first.get_or_insert(own);
        }
        let first = first.ok_or_else(|| Error::Invalid("a film needs clips".into()))?;
        Ok(Film {
            timeline,
            size: [first.width, first.height],
            fps: self.project().frame_rate.unwrap_or(first.fps),
            kept: Mutex::default(),
        })
    }

    /// A frame of a film. `o.fit` limits its size.
    pub fn render_film(&mut self, film: &Film, t: u32, o: &FrameOptions) -> Result<Rendered> {
        let size = o.fit.map_or(film.size, |f| fit(film.size, f));
        let o = FrameOptions {
            canvas: Some(size),
            ..o.clone()
        };
        let (project, luts, masks) = self.parts();
        let space = o.output.as_ref().unwrap_or(&project.color.output).space;
        let values = Values {
            light: space.transfer == Transfer::Linear,
            limited: !space.transfer.is_scene_referred(),
        };
        let mut lacking = false;
        let mut render = |engine: &mut Engine, clip, frame| {
            let r = engine.render(&shot(&project, &luts, &masks, clip, frame)?, &o);
            lacking |= engine.unfinished();
            r
        };
        let like = Like {
            revision: self.revision(),
            size,
            eyes: o.eyes,
            output: o.output.clone(),
            quick: o.quick,
        };
        let mut kept = film.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let mut pair = match kept.take() {
            Some((of, pair)) if of == like => pair,
            _ => Pair::new(),
        };
        let moment = film.timeline.at(t);
        let shown = self
            .engine
            .show(&moment, size, values, &mut pair, &mut render);
        *kept = Some((like, pair));
        if lacking {
            self.engine.lacks_some();
        }
        shown
    }
}
