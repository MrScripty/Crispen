//! Remembers what an object looks like, to find it again after it was out of sight.
//!
//! The model describes every place of a picture with a few hundred numbers. Places on
//! the object are told from others by whether their numbers are closer to those that
//! were seen on the object before, or to those seen elsewhere.

use std::collections::VecDeque;

use rayon::prelude::*;

use crate::choose::{bounds, follow, inner_points, suggestions, without_specks};
use crate::{Candidate, GRID, Prompt, SegmentError};

/// Pictures that are remembered besides the first one, and frames between them.
const PICTURES: usize = 6;
const APART: u32 = 4;
/// Places that are remembered of each picture: on the object, those elsewhere that look
/// most like it, and others.
const OWN: usize = 64;
const ALIKE: usize = 128;
const OTHERS: usize = 32;
/// Remembered places that a new one is compared with, the closest ones.
const CLOSEST: usize = 5;

// How well something has to match follows from a test with 30 people in 20 shots. A wall
// moved in front of each, and away again or not. Shares are of what is usual for the
// object. Somebody in the same clothes passes all of them.

/// What may be the object at first sight.
const MAYBE: f32 = 0.6;
/// What is the object rather than something else in the picture. The right person had 0.52
/// or more, most others 0.4 or less.
const SURE: f32 = 0.48;
/// What is as close to the object as it was before. The right person had 0.89 or more,
/// others down to 0.72.
const CLOSE: f32 = 0.82;
/// An outline that was followed is on something else below this closeness. It was 0.92 or
/// more where nothing came in between, and 0.58 to 0.78 on a wall or on somebody else.
const AWAY: f32 = 0.8;
/// How well objects match in most shots, for one that was seen in a few frames only.
const USUAL: f32 = 0.2;

/// How much smaller or larger than usual an object may be when it is found.
const SMALLER: f32 = 0.08;
const LARGER: f32 = 2.5;
/// Completing an outline must not make it larger than this.
const COMPLETE: f32 = 1.3;
/// What completes it may match a little worse than other things do, as edges and thin parts
/// did down to -0.15. A tent behind somebody had -0.4.
const NEW: f32 = -0.2;
/// An object below this share of its usual size is taken to be partly hidden.
const PARTLY: f32 = 0.7;
/// To be sure, this share of it has to be seen for so many frames.
const SEEN: f32 = 0.4;
const SEEN_FRAMES: usize = 4;
/// After so many frames in doubt, it is searched anew.
const DOUBT: usize = 12;

/// What a model makes of each place of a picture.
#[derive(Debug, Clone)]
pub struct Looks {
    side: usize,
    channels: usize,
    /// Place by place in reading order, each a direction of length 1.
    values: Vec<f32>,
}

impl Looks {
    /// From `side`² places, one after the other, with the same count of numbers each.
    pub fn new(side: usize, mut values: Vec<f32>) -> Option<Self> {
        let channels = values.len().checked_div(side * side)?;
        if channels == 0 || values.len() != side * side * channels || !GRID.is_multiple_of(side) {
            return None;
        }
        // What all places have in common tells nothing.
        let mut mean = vec![0.0; channels];
        for place in values.chunks_exact(channels) {
            mean.iter_mut().zip(place).for_each(|(m, v)| *m += v);
        }
        let count = (side * side) as f32;
        mean.iter_mut().for_each(|m| *m /= count);
        values.par_chunks_exact_mut(channels).for_each(|place| {
            place.iter_mut().zip(&mean).for_each(|(v, m)| *v -= m);
            let length = dot(place, place).sqrt().max(1e-9);
            place.iter_mut().for_each(|v| *v /= length);
        });
        Some(Self {
            side,
            channels,
            values,
        })
    }

    fn places(&self) -> std::slice::ChunksExact<'_, f32> {
        self.values.chunks_exact(self.channels)
    }

    /// An outline of the places around one that pass a test.
    fn around(&self, start: usize, test: impl Fn(usize) -> bool) -> Vec<f32> {
        let side = self.side;
        let mut part = vec![false; side * side];
        let mut open = vec![start];
        part[start] = true;
        while let Some(i) = open.pop() {
            let (x, y) = (i % side, i / side);
            let near = [
                (x > 0).then(|| i - 1),
                (x + 1 < side).then_some(i + 1),
                (y > 0).then(|| i - side),
                (y + 1 < side).then_some(i + side),
            ];
            for j in near.into_iter().flatten() {
                if !part[j] && test(j) {
                    part[j] = true;
                    open.push(j);
                }
            }
        }
        let step = GRID / side;
        (0..GRID * GRID)
            .map(|i| part[i / GRID / step * side + i % GRID / step] as u8 as f32)
            .collect()
    }

    /// How much of each place an outline covers.
    fn covered(&self, outline: &[f32]) -> Vec<f32> {
        let step = GRID / self.side;
        let mut sums = vec![0.0; self.side * self.side];
        for (i, v) in outline.iter().enumerate() {
            sums[i / GRID / step * self.side + i % GRID / step] += v / (step * step) as f32;
        }
        sums
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let mut sums = [0.0; LANES];
    for (a, b) in a.iter().zip(b) {
        for i in 0..LANES {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

/// Mean of the largest values.
fn top(values: &mut [f32], count: usize) -> f32 {
    let count = count.min(values.len());
    if count == 0 {
        return 0.0;
    }
    values.select_nth_unstable_by(count - 1, |a, b| b.total_cmp(a));
    values[..count].iter().sum::<f32>() / count as f32
}

struct Seen {
    own: Vec<f32>,
    elsewhere: Vec<f32>,
}

/// How places compare with what was seen before.
struct Compared {
    /// How close each is to the object.
    close: Vec<f32>,
    /// How much closer it is to the object than to anything else.
    closer: Vec<f32>,
}

/// What an object that is being followed looks like.
#[derive(Default)]
struct Memory {
    first: Option<Seen>,
    later: VecDeque<Seen>,
    /// The frame that was learned last.
    learned: u32,
    /// How close it usually is to what was seen, and how much closer than other things.
    usual: Option<[f32; 2]>,
    /// How large it usually is.
    size: f32,
}

impl Memory {
    /// Size of an outline next to the usual one.
    fn share(&self, outline: &[f32]) -> f32 {
        outline.iter().sum::<f32>() / self.size.max(1e-6)
    }

    /// How much closer the object is than other things.
    fn usually_closer(&self) -> f32 {
        self.usual.map_or(USUAL, |u| u[1].max(0.05))
    }

    /// Take note of the object in a frame where it is known to be.
    fn learn(&mut self, frame: u32, looks: &Looks, outline: &[f32]) {
        let size: f32 = outline.iter().sum();
        if self.first.is_none() {
            self.size = size;
        }
        let share = self.share(outline);
        // Things come nearer or go away slowly; what hides them is quick.
        self.size += (size - self.size) * if share < PARTLY { 0.005 } else { 0.05 };
        // What was cut off must not be learned as something else. The second time comes
        // at once, since it tells how well the object matches.
        let soon = self.usual.is_some() && frame.abs_diff(self.learned) < APART;
        if self.first.is_some() && (share < PARTLY || soon) {
            return;
        }
        let covered = looks.covered(outline);
        let most = covered.iter().copied().fold(0.0, f32::max);
        // Too small to say anything about it.
        if most < 0.3 {
            return;
        }
        if self.first.is_some() {
            let c = self.compare(looks, |i| covered[i] > 0.0);
            let now = [best(&c.close, &covered), best(&c.closer, &covered)];
            let usual = self.usual.get_or_insert(now);
            for (usual, now) in usual.iter_mut().zip(now) {
                *usual += (now - *usual) * 0.2;
            }
        }
        let some = |test: &dyn Fn(usize) -> bool, count: usize| {
            let places: Vec<_> = (0..covered.len()).filter(|i| test(*i)).collect();
            let step = places.len().div_ceil(count).max(1);
            let every = places.into_iter().step_by(step);
            every
                .flat_map(|i| &looks.values[i * looks.channels..][..looks.channels])
                .copied()
                .collect::<Vec<_>>()
        };
        let own = some(&|i| covered[i] >= most.min(0.99) * 0.9, OWN);
        // The edge of the object belongs to neither.
        let near = |i: usize| {
            let (x, y) = (i % looks.side, i / looks.side);
            let last = looks.side - 1;
            let rows = y.saturating_sub(1)..=(y + 1).min(last);
            rows.flat_map(|v| (x.saturating_sub(1)..=(x + 1).min(last)).map(move |u| (u, v)))
                .any(|(u, v)| covered[v * looks.side + u] > 0.1)
        };
        let away: Vec<bool> = (0..covered.len()).map(|i| !near(i)).collect();
        let mut alike: Vec<(f32, usize)> = looks
            .places()
            .enumerate()
            .par_bridge()
            .filter(|(i, _)| away[*i])
            .map(|(i, p)| (closeness(p, &[&own]), i))
            .collect();
        alike.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut elsewhere = some(&|i| away[i], OTHERS);
        for (_, i) in alike.into_iter().take(ALIKE) {
            elsewhere.extend(&looks.values[i * looks.channels..][..looks.channels]);
        }
        let seen = Seen { own, elsewhere };
        self.learned = frame;
        if self.first.is_none() {
            self.first = Some(seen);
        } else {
            self.later.push_back(seen);
            if self.later.len() > PICTURES {
                self.later.pop_front();
            }
        }
    }

    /// Compare the places that pass a test.
    fn compare(&self, looks: &Looks, test: impl Fn(usize) -> bool + Sync) -> Compared {
        let seen: Vec<&Seen> = self.first.iter().chain(&self.later).collect();
        let own: Vec<_> = seen.iter().map(|s| s.own.as_slice()).collect();
        let elsewhere: Vec<_> = seen.iter().map(|s| s.elsewhere.as_slice()).collect();
        let places = looks.values.par_chunks_exact(looks.channels);
        let compared = places.enumerate().map(|(i, p)| {
            if !test(i) {
                return (-1.0, -1.0);
            }
            let close = closeness(p, &own);
            (close, close - closeness(p, &elsewhere))
        });
        let (close, closer) = compared.unzip();
        Compared { close, closer }
    }

    /// Whether an outline that was followed is still on the object.
    fn holds(&self, looks: &Looks, outline: &[f32]) -> bool {
        self.usual.is_none_or(|[usual, _]| {
            let covered = looks.covered(outline);
            let c = self.compare(looks, |i| covered[i] > 0.0);
            best(&c.close, &covered) >= usual * AWAY
        })
    }

    /// Whether an outline is the object and not something that resembles it.
    fn recognizes(&self, looks: &Looks, outline: &[f32]) -> bool {
        let covered = looks.covered(outline);
        let c = self.compare(looks, |i| covered[i] > 0.0);
        let close = |[usual, _]: [f32; 2]| best(&c.close, &covered) >= usual * CLOSE;
        self.usual.is_none_or(close)
            && best(&c.closer, &covered) + mean(&c.closer, &covered) >= self.usually_closer() * SURE
    }

    /// Look for the object in a picture where nobody knows its place, or for all of it
    /// where only the part `now` is known. `None` means that nothing looks enough like it.
    fn find(
        &self,
        looks: &Looks,
        now: Option<&[f32]>,
        ask: Ask,
    ) -> Result<Option<Vec<f32>>, SegmentError> {
        if self.first.is_none() {
            return Ok(None);
        }
        let usual = self.usually_closer();
        let matches = self.compare(looks, |_| true).closer;
        let known = now.map(|n| looks.covered(n));
        let place = |i: &usize| known.as_ref().is_none_or(|k| k[*i] > 0.1);
        let places = (0..matches.len()).filter(place);
        let Some(peak) = places.max_by(|a, b| matches[*a].total_cmp(&matches[*b])) else {
            return Ok(None);
        };
        if matches[peak] < usual * MAYBE {
            return Ok(None);
        }
        // What matches about as well around the best place may be a shirt; with what still
        // matches a little, it is the person.
        let mut found = Vec::new();
        for least in [0.4, 0.1] {
            let rough = looks.around(peak, |i| matches[i] >= matches[peak] * least);
            let points = inner_points(&rough, 3);
            let some = suggestions(&points, bounds(&rough), ask)?;
            found.extend(some.into_iter().map(|c| without_specks(c.outline, &points)));
        }
        // The most of the object, and nothing else: other things match far worse than its
        // edges do.
        let gain = |outline: &[f32]| {
            let covered = looks.covered(outline);
            let all = covered.iter().zip(&matches);
            all.map(|(c, m)| c * (m + 0.1)).sum::<f32>()
        };
        let good = |outline: &[f32]| match now {
            // It has to hold what is known, and what is new must not be something else.
            Some(now) => {
                let new: Vec<f32> = outline
                    .iter()
                    .zip(now)
                    .map(|(a, b)| a - a.min(*b))
                    .collect();
                holds_part(outline, now)
                    && self.share(outline) < COMPLETE
                    && mean(&matches, &looks.covered(&new)) >= usual * NEW
            }
            None => {
                (SMALLER..LARGER).contains(&self.share(outline))
                    && best(&matches, &looks.covered(outline)) >= usual * MAYBE
            }
        };
        let least = now.map_or(f32::MIN, &gain);
        let whole = found
            .into_iter()
            .filter(|o| good(o))
            .map(|o| (gain(&o), o))
            .filter(|(g, _)| *g > least)
            .max_by(|a, b| a.0.total_cmp(&b.0));
        Ok(whole.map(|w| w.1))
    }
}

type Ask<'a> = &'a (dyn Fn(&Prompt) -> Result<Vec<Candidate>, SegmentError> + Sync);

/// Follows an object from frame to frame, also when it is out of sight for a while.
pub struct Follower {
    memory: Memory,
    outline: Vec<f32>,
    /// Whether the object was there in the last frame.
    seen: bool,
    /// Frames since it was last certain to be there, and what may be it in them.
    open: Vec<(u32, Option<Vec<f32>>)>,
}

impl Follower {
    /// Start where the object is known to be.
    pub fn new(frame: u32, looks: Option<&Looks>, outline: Vec<f32>) -> Self {
        let mut memory = Memory::default();
        if let Some(looks) = looks {
            memory.learn(frame, looks, &outline);
        }
        Self {
            memory,
            outline,
            seen: true,
            open: Vec::new(),
        }
    }

    /// Frames that passed without the object, as far as anybody can tell.
    pub fn missed(&self) -> usize {
        self.open.len()
    }

    /// Look at the next frame. `moved` tells where an outline of the last one should be
    /// now. Returns the frames for which it is certain now where the object is; an empty
    /// outline means that it was out of sight.
    pub fn next(
        &mut self,
        frame: u32,
        looks: Option<&Looks>,
        moved: impl FnOnce(&[f32]) -> Vec<f32>,
        ask: Ask,
    ) -> Result<Vec<(u32, Vec<f32>)>, SegmentError> {
        let expected = self.seen.then(|| moved(&self.outline));
        let mut now = match &expected {
            Some(e) => follow(e, ask)?,
            None => None,
        };
        if let Some(looks) = looks {
            now = now.filter(|n| self.memory.holds(looks, n));
        }
        let mut followed = now.is_some();
        if let Some(looks) = looks
            && now.as_ref().is_none_or(|n| self.memory.share(n) < PARTLY)
        {
            now = self.memory.find(looks, now.as_deref(), ask)?.or(now);
        }
        // Much of it may have come into sight at once.
        if let (Some(expected), Some(now)) = (&expected, &now) {
            followed |= holds_part(now, expected);
        }
        self.seen = now.is_some();
        if let Some(now) = &now {
            self.outline.clone_from(now);
        }
        if let (true, Some(now)) = (self.open.is_empty() && followed, &now) {
            if let Some(looks) = looks {
                self.memory.learn(frame, looks, now);
            }
            return Ok(vec![(frame, now.clone())]);
        }
        if !followed {
            // What was followed before was something else.
            self.open.iter_mut().for_each(|o| o.1 = None);
        }
        self.open.push((frame, now));
        let since = self.open.iter().rev().take_while(|o| o.1.is_some());
        let since = since.count();
        let certain = since >= SEEN_FRAMES
            && self.memory.share(&self.outline) >= SEEN
            && looks.is_some_and(|l| self.memory.recognizes(l, &self.outline));
        if !certain {
            if since >= DOUBT {
                self.open.iter_mut().for_each(|o| o.1 = None);
                self.seen = false;
            }
            return Ok(Vec::new());
        }
        let nothing = || vec![0.0; GRID * GRID];
        let open = self.open.drain(..);
        Ok(open.map(|(f, o)| (f, o.unwrap_or_else(nothing))).collect())
    }
}

fn closeness(place: &[f32], groups: &[&[f32]]) -> f32 {
    let others = groups.iter().flat_map(|g| g.chunks_exact(place.len()));
    let mut near: Vec<f32> = others.map(|o| dot(place, o)).collect();
    top(&mut near, CLOSEST)
}

/// Whether most of `part` lies in an outline.
fn holds_part(outline: &[f32], part: &[f32]) -> bool {
    let both: f32 = outline.iter().zip(part).map(|(a, b)| a.min(*b)).sum();
    both > 0.0 && both >= part.iter().sum::<f32>() * 0.7
}

/// The mean of the values that an outline covers.
fn mean(values: &[f32], covered: &[f32]) -> f32 {
    let sum: f32 = values.iter().zip(covered).map(|(v, c)| v * c).sum();
    sum / covered.iter().sum::<f32>().max(1e-6)
}

/// The mean of the best quarter of the values that an outline covers.
fn best(values: &[f32], covered: &[f32]) -> f32 {
    let most = covered.iter().copied().fold(0.0, f32::max);
    let inside = values.iter().zip(covered);
    let mut inside: Vec<f32> = inside
        .filter(|(_, c)| **c > 0.0 && **c >= most * 0.5)
        .map(|(m, _)| *m)
        .collect();
    let count = inside.len().div_ceil(4);
    top(&mut inside, count)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLACES: usize = 64;

    fn square(x: usize, y: usize, size: usize) -> Vec<f32> {
        let inside = |v: usize, from: usize| (from * 4..(from + size) * 4).contains(&v);
        let cell = |i: usize| inside(i % GRID, x) && inside(i / GRID, y);
        (0..GRID * GRID).map(|i| cell(i) as u8 as f32).collect()
    }

    /// Things of some kinds on a background of kind 0.
    fn picture(things: &[(usize, &[f32])]) -> Looks {
        let mut values = Vec::new();
        for i in 0..PLACES * PLACES {
            let at = i / PLACES * 4 * GRID + i % PLACES * 4;
            let on = things.iter().find(|t| t.1[at] > 0.0);
            let mut place = [0.0; 4];
            place[on.map_or(0, |t| t.0)] = 1.0;
            // No two places are quite alike.
            place[3] += (i * 7 % 11) as f32 * 0.02;
            values.extend(place);
        }
        Looks::new(PLACES, values).unwrap()
    }

    fn outlining(things: &[&[f32]], p: &Prompt) -> Result<Vec<Candidate>, SegmentError> {
        let [x, y] = p.points[0].map(|v| (v * GRID as f32) as usize);
        let at = things.iter().filter(|t| t[y * GRID + x] > 0.0);
        let outline = |t: &&[f32]| Candidate {
            outline: t.to_vec(),
            score: 0.9,
        };
        Ok(at.map(outline).collect())
    }

    #[test]
    fn looks_need_whole_places() {
        assert!(Looks::new(0, Vec::new()).is_none());
        assert!(Looks::new(64, vec![0.0; 100]).is_none());
        assert!(Looks::new(60, vec![0.0; 60 * 60 * 2]).is_none());
        assert!(Looks::new(64, vec![0.0; 64 * 64 * 2]).is_some());
    }

    #[test]
    fn a_jump_to_another_place_has_to_prove_itself() {
        let (here, there) = (square(10, 10, 8), square(40, 40, 8));
        let start = picture(&[(1, &here)]);
        let mut f = Follower::new(0, Some(&start), here.clone());
        let mut next = |frame, shape: &[f32]| {
            let still = |o: &[f32]| o.to_vec();
            let ask = |p: &Prompt| outlining(&[shape], p);
            f.next(frame, Some(&picture(&[(1, shape)])), still, &ask)
                .unwrap()
        };
        assert_eq!(next(1, &here).len(), 1);
        for frame in 2..=4 {
            assert!(next(frame, &there).is_empty());
        }
        // Back again before that was certain.
        for frame in 5..=7 {
            assert!(next(frame, &here).is_empty());
        }
        let found = next(8, &here);
        assert_eq!(found.len(), 7);
        for (frame, outline) in found {
            let seen = outline.iter().any(|v| *v > 0.0);
            assert_eq!(seen, frame >= 5, "frame {frame}");
        }
    }

    #[test]
    fn a_hidden_object_is_told_from_others() {
        let (own, other) = (square(10, 10, 8), square(40, 40, 8));
        let both = picture(&[(1, &own), (2, &other)]);
        let mut f = Follower::new(0, Some(&both), own.clone());
        let mut next = |frame: u32, things: &[(usize, &[f32])]| {
            let shapes: Vec<_> = things.iter().map(|t| t.1).collect();
            let still = |o: &[f32]| o.to_vec();
            f.next(frame, Some(&picture(things)), still, &|p| {
                outlining(&shapes, p)
            })
            .unwrap()
        };
        for frame in 1..=6 {
            let found = next(frame, &[(1, &own), (2, &other)]);
            assert_eq!(found, [(frame, own.clone())]);
        }
        // Out of sight, and something new shows up that is neither.
        let new = square(25, 40, 8);
        for frame in 7..=20 {
            assert!(next(frame, &[(2, &other), (3, &new)]).is_empty());
        }
        // A glimpse of it does not count if it is gone again.
        let glimpse = square(50, 10, 3);
        assert!(next(21, &[(1, &glimpse), (2, &other)]).is_empty());
        assert!(next(22, &[(2, &other)]).is_empty());
        // First only a corner of it returns, in another place, then all.
        let (corner, all) = (square(30, 10, 3), square(30, 10, 8));
        for frame in 23..=28 {
            assert!(next(frame, &[(1, &corner), (2, &other)]).is_empty());
        }
        let found = next(29, &[(1, &all), (2, &other)]);
        assert_eq!(found.len(), 23);
        assert!(found[..16].iter().all(|f| f.1.iter().all(|v| *v == 0.0)));
        assert_eq!(found[16], (23, corner));
        assert_eq!(found[22], (29, all));
    }
}
