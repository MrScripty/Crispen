//! Follows an object with the memory that the network was trained with. It tells by itself
//! whether the object is in sight, and finds it again after it was not.

use std::any::Any;
use std::collections::VecDeque;
use std::sync::Arc;

use rayon::prelude::*;

use crate::choose::{bounds, inner_points, overlap, without_holes};
use crate::model::strength;
use crate::{Drawn, GRID, Prompt, SegmentError, View};

/// Pictures of which it is remembered what the object was like.
const POINTERS: usize = 15;
/// Frames between the pictures before the latest one. They show more of what an object can
/// look like than neighbors would.
const APART: u32 = 5;
/// The network is sure of an object from this presence and this score on. What it is less
/// sure of may be something similar, and would look ever more like the object to it if it
/// were remembered.
const SURE: (f32, f32) = (1.0, 0.6);
/// Frames for which an outline may wait until the network is sure that it is the object
/// that came back.
const WAIT: usize = 12;

/// What a memory keeps of an object in a picture. Only the memory can read it.
pub type Kept = Arc<dyn Any + Send + Sync>;

/// The memory of the network. `notes` are those of [`Drawn`].
pub trait Memory: Send + Sync {
    /// Above 0 if the object is in sight.
    fn presence(&self, notes: &[f32]) -> f32;

    /// Keep a picture and the outline of the object in it, positive on the object. `note`
    /// is the one about this outline. `given` outlines come from the user.
    fn remember(
        &self,
        view: &View,
        outline: &[f32],
        note: &[f32],
        given: bool,
    ) -> Result<Kept, String>;

    /// A picture in the light of what is kept: of the first one, of others in the order of
    /// time, and of objects by themselves with their ages in frames.
    fn recall(
        &self,
        view: &View,
        first: (&Kept, u32),
        pictures: &[&Kept],
        pointers: &[(&Kept, u32)],
    ) -> Result<View, String>;
}

/// A model that can draw outlines and has a memory.
pub struct Recall<'a> {
    pub memory: &'a dyn Memory,
    /// How many pictures to look back at, besides the first one.
    pub pictures: usize,
    pub draw: &'a (dyn Fn(&View, &Prompt) -> Result<Drawn, SegmentError> + Sync),
}

/// Follows an object from frame to frame with a [`Memory`].
pub struct Tracker<'a> {
    model: Recall<'a>,
    first: (u32, Kept),
    /// Frames on which the object was seen, most recent last. Those without it would only
    /// push out what it looks like.
    later: VecDeque<(u32, Kept)>,
    /// Some of them that are [`APART`], also from the first one.
    apart: VecDeque<(u32, Kept)>,
    /// Frames without the object since it was last seen, and what may be the object
    /// coming back.
    missed: Vec<(u32, Option<Vec<f32>>)>,
    /// Whether the object was chosen without small holes, so that later ones are mistakes.
    solid: bool,
}

/// Numbers per note.
const NOTE: usize = 256;
const CELLS: usize = GRID * GRID;

fn note(notes: &[f32], outline: usize) -> Option<&[f32]> {
    let notes = notes.as_chunks::<NOTE>().0;
    notes.get(1 + outline).map(|n| n.as_slice())
}

fn outlines(drawn: &Drawn) -> &[[f32; CELLS]] {
    drawn.outlines.as_chunks().0
}

fn failed(e: String) -> SegmentError {
    SegmentError::Model(e)
}

impl<'a> Tracker<'a> {
    /// Start where the object is known to be.
    pub fn new(
        model: Recall<'a>,
        frame: u32,
        view: &View,
        outline: &[f32],
    ) -> Result<Self, SegmentError> {
        // What the network says about this object, when it is asked for the like of it.
        let points = inner_points(outline, 3);
        let area = bounds(outline);
        let mut best: Option<(f32, Vec<f32>)> = None;
        for (points, area) in [(points.clone(), None), (points, area)] {
            let drawn = (model.draw)(view, &Prompt { points, area })?;
            for (i, o) in outlines(&drawn).iter().enumerate() {
                let o: Vec<f32> = o.iter().map(strength).collect();
                let like = overlap(&o, outline);
                if let Some(note) = note(&drawn.notes, i)
                    && best.as_ref().is_none_or(|b| like > b.0)
                {
                    best = Some((like, note.to_vec()));
                }
            }
        }
        let (_, note) = best.ok_or_else(|| failed("unexpected output".into()))?;
        let sides: Vec<f32> = outline.iter().map(|v| v - 0.5).collect();
        let kept = model.memory.remember(view, &sides, &note, true);
        Ok(Self {
            first: (frame, kept.map_err(failed)?),
            model,
            later: VecDeque::new(),
            apart: VecDeque::new(),
            missed: Vec::new(),
            solid: without_holes(outline.to_vec(), &[]) == outline,
        })
    }

    /// Frames that passed without the object since it was last seen.
    pub fn missed(&self) -> usize {
        self.missed.len()
    }

    /// Look at the next frame. Returns the outlines of the object that are certain now.
    /// Those of frames without it are empty, and follow when it is back.
    pub fn next(&mut self, frame: u32, view: &View) -> Result<Vec<(u32, Vec<f32>)>, SegmentError> {
        let memory = self.model.memory;
        let latest = self.later.back();
        let before = self.apart.iter();
        let before = before.filter(|k| latest.is_some_and(|l| l.0 != k.0));
        let pictures: Vec<_> = before.chain(latest).map(|k| &k.1).collect();
        let pictures = &pictures[pictures.len().saturating_sub(self.model.pictures)..];
        let age = |f: u32| frame.abs_diff(f);
        let pointers = self.later.iter().rev().map(|(f, k)| (k, age(*f)));
        let pointers: Vec<_> = pointers.collect();
        let first = (&self.first.1, age(self.first.0));
        let seen = memory.recall(view, first, pictures, &pointers);
        let drawn = (self.model.draw)(&seen.map_err(failed)?, &Prompt::default())?;
        let scores = drawn.scores.iter().enumerate();
        let best = scores.max_by(|a, b| a.1.total_cmp(b.1)).map(|b| b.0);
        let outline = best.and_then(|b| outlines(&drawn).get(b));
        let (Some(best), Some(outline)) = (best, outline) else {
            return Err(failed("unexpected output".into()));
        };
        let presence = memory.presence(&drawn.notes);
        let Some(note) = note(&drawn.notes, best).filter(|_| presence > 0.0) else {
            self.missed.push((frame, None));
            return Ok(Vec::new());
        };
        let strengths: Vec<f32> = outline.par_iter().map(strength).collect();
        let shown = if self.solid {
            without_holes(strengths, &[])
        } else {
            strengths
        };
        let sure = presence > SURE.0 && drawn.scores[best] > SURE.1;
        if !sure && !self.missed.is_empty() {
            self.missed.push((frame, Some(shown)));
            return Ok(Vec::new());
        }
        if !sure {
            return Ok(vec![(frame, shown)]);
        }
        let kept = memory.remember(view, outline, note, false);
        let kept = (frame, kept.map_err(failed)?);
        let last = self.apart.back().unwrap_or(&self.first).0;
        if age(last) >= APART {
            self.apart.push_back(kept.clone());
        }
        self.later.push_back(kept);
        for (list, most) in [
            (&mut self.later, POINTERS),
            (&mut self.apart, self.model.pictures),
        ] {
            if list.len() > most {
                list.pop_front();
            }
        }
        // What led up to this frame was the object too.
        let waited = self.missed.iter().rev();
        let waited = waited.take(WAIT).take_while(|m| m.1.is_some()).count();
        let absent = self.missed.len() - waited;
        let missed = self.missed.drain(..).enumerate();
        let mut found: Vec<_> = missed
            .map(|(i, (f, outline))| {
                let outline = outline.filter(|_| i >= absent);
                (f, outline.unwrap_or_else(|| vec![0.0; CELLS]))
            })
            .collect();
        found.push((frame, shown));
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A picture is one number: the column of the object, or -1 without it.
    fn disc(at: f32) -> Vec<f32> {
        let place = |i: usize| ((i % GRID) as f32 - at, (i / GRID) as f32 - 100.0);
        (0..GRID * GRID)
            .map(|i| 20.0 - place(i).0.hypot(place(i).1))
            .collect()
    }

    fn draw(view: &View, _: &Prompt) -> Result<Drawn, SegmentError> {
        // The second is what is meant. The first is somewhere else.
        let outlines = [disc(200.0), disc(view.here().unwrap()[0])].concat();
        let notes = [[view.here().unwrap()[0]; NOTE], [1.0; NOTE], [2.0; NOTE]].concat();
        Ok(Drawn {
            scores: vec![0.3, 0.9],
            outlines,
            notes,
        })
    }

    #[derive(Default)]
    struct Log(Mutex<Vec<String>>);

    impl Memory for Log {
        fn presence(&self, notes: &[f32]) -> f32 {
            notes[0]
        }

        fn remember(
            &self,
            view: &View,
            outline: &[f32],
            note: &[f32],
            given: bool,
        ) -> Result<Kept, String> {
            let on = outline[100 * GRID + 60] > 0.0;
            let line = format!("{} {on} {} {given}", view.here().unwrap()[0], note[0]);
            self.0.lock().unwrap().push(line);
            Ok(Arc::new(view.here().unwrap()[0]))
        }

        fn recall(
            &self,
            view: &View,
            first: (&Kept, u32),
            pictures: &[&Kept],
            pointers: &[(&Kept, u32)],
        ) -> Result<View, String> {
            let at = |k: &Kept| *k.downcast_ref::<f32>().unwrap();
            let pictures: Vec<_> = pictures.iter().map(|k| at(k)).collect();
            let ends = [pointers.first(), pointers.last()].map(|p| p.map(|p| (at(p.0), p.1)));
            let count = pointers.len();
            let line = format!("{} {} {pictures:?} {count} {ends:?}", at(first.0), first.1);
            self.0.lock().unwrap().push(line);
            Ok(view.clone())
        }
    }

    #[test]
    fn it_is_shown_the_first_and_the_latest_pictures() {
        let log = Log::default();
        let model = Recall {
            memory: &log,
            pictures: 3,
            draw: &draw,
        };
        let sides: Vec<f32> = disc(60.0).iter().map(strength).collect();
        let mut t = Tracker::new(model, 30, &View::Here(vec![60.0]), &sides).unwrap();
        // Backwards in time.
        assert_eq!(t.next(29, &View::Here(vec![61.0])).unwrap()[0].0, 29);
        assert!(t.next(28, &View::Here(vec![-1.0])).unwrap().is_empty());
        assert!(t.next(27, &View::Here(vec![-1.0])).unwrap().is_empty());
        assert_eq!(t.missed(), 2);
        let back = t.next(26, &View::Here(vec![64.0])).unwrap();
        assert_eq!(back.iter().map(|b| b.0).collect::<Vec<_>>(), [28, 27, 26]);
        assert!(back[1].1.iter().all(|v| *v == 0.0));
        assert!(back[2].1[100 * GRID + 64] > 0.9 && back[2].1[100 * GRID + 200] < 0.1);
        assert_eq!(t.missed(), 0);
        for f in (0..26).rev() {
            t.next(f, &View::Here(vec![f as f32 + 40.0])).unwrap();
        }
        let log = log.0.into_inner().unwrap();
        assert_eq!(log[0], "60 true 2 true");
        assert_eq!(log[1], "60 1 [] 0 [None, None]");
        assert_eq!(log[2], "61 true 2 false");
        assert_eq!(log[3], "60 2 [61.0] 1 [Some((61.0, 1)), Some((61.0, 1))]");
        // Frames without the object are not remembered.
        assert_eq!(log[4], "60 3 [61.0] 1 [Some((61.0, 2)), Some((61.0, 2))]");
        assert_eq!(log[5], "60 4 [61.0] 1 [Some((61.0, 3)), Some((61.0, 3))]");
        assert_eq!(log[6], "64 true 2 false");
        assert_eq!(
            log[log.len() - 2],
            "60 30 [50.0, 45.0, 41.0] 15 [Some((41.0, 1)), Some((55.0, 15))]"
        );
    }

    #[test]
    fn what_may_be_something_similar_waits_and_is_not_remembered() {
        let log = Log::default();
        let model = Recall {
            memory: &log,
            pictures: 3,
            draw: &draw,
        };
        let sides: Vec<f32> = disc(60.0).iter().map(strength).collect();
        let mut t = Tracker::new(model, 0, &View::Here(vec![60.0]), &sides).unwrap();
        // The presence is the column here: the network is not sure of what is at 0.5.
        let mut next = |f, at| {
            let found = t.next(f, &View::Here(vec![at])).unwrap();
            let seen = |o: &[f32]| o.iter().any(|v| *v > 0.5);
            found.iter().map(|(f, o)| (*f, seen(o))).collect::<Vec<_>>()
        };
        // It is shown while the object was in sight just before.
        assert_eq!(next(1, 0.5), [(1, true)]);
        assert_eq!(next(2, -1.0), []);
        assert_eq!(next(3, 0.5), []);
        assert_eq!(next(4, -1.0), []);
        assert_eq!(next(5, 0.5), []);
        assert_eq!(next(6, 0.5), []);
        // What led up to the object is shown, and what vanished again is not.
        let back = [(2, false), (3, false), (4, false), (5, true), (6, true)];
        assert_eq!(next(7, 64.0), [&back[..], &[(7, true)]].concat());
        let log = log.0.into_inner().unwrap();
        let kept = log.iter().filter(|l| l.ends_with("false"));
        assert_eq!(kept.collect::<Vec<_>>(), ["64 true 2 false"]);
    }
}
