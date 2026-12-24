//! Finding where one shot ends and another begins in a finished film.

use std::collections::VecDeque;

use crate::Image;

/// Size of the pictures that are compared.
pub const WIDTH: usize = 64;
pub const HEIGHT: usize = 36;

/// How far back frames are compared. A flash up to one frame shorter than this
/// is not taken for a shot.
const BACK: usize = 4;

/// Pictures are moved this far against each other to find their best match, so
/// that a camera in motion does not look like a cut.
const REACH: isize = 4;

/// A cut changes the picture this many times as much as the frames on its calmer
/// side do, and those on the other side. Found with films joined from known shots.
const STANDS_OUT: [f32; 2] = [5.0, 1.6];

/// How much every frame of a video differs from those before it.
#[derive(Debug, Clone, Default)]
pub struct CutFinder {
    last: VecDeque<Vec<[f32; 3]>>,
    /// Differences from 1 to [`BACK`] frames earlier.
    steps: Vec<[f32; BACK]>,
}

/// Average the picture down to the size that is compared.
fn small(image: &Image) -> Vec<[f32; 3]> {
    let (w, h) = (image.width as usize, image.height as usize);
    let span = |i: usize, parts: usize, of: usize| {
        let from = i * of / parts;
        from..((i + 1) * of / parts).max(from + 1)
    };
    let cell = |x: usize, y: usize| {
        let mut sum = [0.0; 3];
        let mut count = 0.0;
        for row in span(y, HEIGHT, h) {
            for p in &image.pixels[row * w..][span(x, WIDTH, w)] {
                (0..3).for_each(|c| sum[c] += p[c].clamp(0.0, 1.0));
                count += 1.0;
            }
        }
        sum.map(|s| s / count)
    };
    (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
        .map(|(x, y)| cell(x, y))
        .collect()
}

/// The mean difference where two pictures overlap, at the offset that suits
/// them best.
fn difference(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    let at = |dx: isize, dy: isize| {
        let (w, h) = (WIDTH as isize, HEIGHT as isize);
        let (left, right) = (0.max(-dx), w.min(w - dx));
        let mut sum = 0.0;
        for y in 0.max(-dy)..h.min(h - dy) {
            let row = |y: isize, x: isize| (y * w + x) as usize;
            let a = &a[row(y, left)..row(y, right)];
            let b = &b[row(y + dy, left + dx)..row(y + dy, right + dx)];
            for (a, b) in a.iter().zip(b) {
                sum += (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
            }
        }
        sum / (3 * (w - dx.abs()) * (h - dy.abs())) as f32
    };
    let offsets = (-REACH..=REACH).flat_map(|dy| (-REACH..=REACH).map(move |dx| (dx, dy)));
    offsets.map(|(dx, dy)| at(dx, dy)).fold(f32::MAX, f32::min)
}

impl CutFinder {
    /// Frames seen so far.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Look at the next frame, whose values should be about evenly visible, as
    /// those of log and display signals are.
    pub fn add(&mut self, frame: &Image) {
        let new = small(frame);
        let mut step = [0.0; BACK];
        for (s, old) in step.iter_mut().zip(&self.last) {
            *s = difference(old, &new);
        }
        self.steps.push(step);
        self.last.push_front(new);
        self.last.truncate(BACK);
    }

    /// The first frame of every shot but the first one, counted from 0. A cut
    /// changes the picture by at least `threshold` of its range; 0.04 suits most
    /// films. Dissolves and fades are not found.
    pub fn cuts(&self, threshold: f32) -> Vec<usize> {
        let one = |i: usize| self.steps[i][0];
        let is_cut = |&i: &usize| {
            let new = one(i);
            if new < threshold {
                return false;
            }
            // The middle of three, because another cut may be close.
            let usual = |frames: std::ops::Range<usize>| {
                let mut d: Vec<f32> = frames.map(one).collect();
                d.sort_by(f32::total_cmp);
                d.get(d.len() / 2).copied().unwrap_or(0.0)
            };
            let before = usual(i.saturating_sub(3).max(1)..i);
            let after = usual(i + 1..(i + 4).min(self.len()));
            let [calm, other] = STANDS_OUT;
            if new < calm * before.min(after) || new < other * before.max(after) {
                return false;
            }
            // The picture from before a flash returns after it.
            !(1..BACK).any(|long| {
                let starts = self.steps.get(i + long).map(|s| s[long]);
                let ends = (i > long).then(|| self.steps[i][long]);
                [starts, ends].iter().flatten().any(|d| *d < new * 0.5)
            })
        };
        (1..self.len()).filter(is_cut).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shot of blobs that drift by `speed` pixels a frame.
    fn frame(shot: u32, n: usize, speed: f32, light: f32) -> Image {
        let (w, h) = (192, 108);
        let seed = shot as f32 * 1.7;
        let mut i = Image::new(w, h);
        for (k, p) in i.pixels.iter_mut().enumerate() {
            let x = (k % w as usize) as f32 + speed * n as f32;
            let y = (k / w as usize) as f32;
            let v =
                |f: f32| 0.4 + 0.25 * ((x * 0.05 * f + seed).sin() * (y * 0.07 + seed * f).cos());
            *p = [
                v(1.0) + light,
                v(1.4) + light,
                v(0.7 + 0.1 * seed) + light,
                1.0,
            ];
        }
        i
    }

    #[test]
    fn cuts_are_found_but_not_motion_or_flashes() {
        let mut f = CutFinder::default();
        for n in 0..60 {
            // The second shot pans fast, and a lamp flashes for two frames in it.
            let (shot, speed) = match n {
                0..20 => (0, 0.3),
                20..45 => (1, 8.0),
                _ => (2, 0.0),
            };
            let light = if (30..32).contains(&n) { 0.3 } else { 0.0 };
            f.add(&frame(shot, n, speed, light));
        }
        assert_eq!(f.cuts(0.03), [20, 45]);
        assert!(f.cuts(1.0).is_empty());
    }

    #[test]
    fn short_and_missing_videos_have_no_cuts() {
        let mut f = CutFinder::default();
        assert!(f.is_empty() && f.cuts(0.0).is_empty());
        f.add(&frame(0, 0, 0.0, 0.0));
        assert!(f.cuts(0.0).is_empty());
    }
}
