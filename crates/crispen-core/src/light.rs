//! Finding out how a camera's exposure and white balance drifted during a shot.
//!
//! Places are compared with themselves on other frames, along the camera's movement. What
//! most of them agree on is the camera's doing; somebody in black who walks in is not.

use crate::Pose;
use crate::color::transfer::{TransferParams, decode_rgb};
use crate::image::Image;
use crate::track::{Pyramid, estimate};

/// Pictures are compared in about this many blocks across.
const ACROSS: u32 = 96;
/// Linear light below this is mostly noise.
const DARK: f32 = 0.004;
/// Places that differ by less than this many stops from the middle one agree with it.
const APART: f32 = 0.15;
/// The result is the average of places that differ by less than this.
const CLOSE: f32 = 0.04;
/// With less than this part of the places in view and in agreement, comparing with an
/// earlier frame than the last ends.
const ENOUGH: f32 = 0.35;
/// Fewer places than this tell nothing.
const FEWEST: usize = 12;

/// Average light in blocks, with 0 in alpha where nothing can be told.
struct Blocks {
    image: Image,
    height: f32,
}

impl Blocks {
    fn new(picture: &Image, transfer: &TransferParams, key: Option<&Image>) -> Self {
        let side = (picture.width / ACROSS).max(1);
        let (w, h) = (picture.width / side, picture.height / side);
        let image = Image::from_fn(w.max(1), h.max(1), |x, y| {
            let (mut sum, mut weight) = ([0.0f32; 3], 0.0);
            for j in 0..side {
                for i in 0..side {
                    let at = (
                        (x * side + i).min(picture.width - 1),
                        (y * side + j).min(picture.height - 1),
                    );
                    let k = key.map_or(1.0, |k| k.at(at.0, at.1)[1].clamp(0.0, 1.0));
                    let [r, g, b, _] = picture.at(at.0, at.1);
                    let light = decode_rgb(transfer, [r, g, b]);
                    sum = std::array::from_fn(|c| sum[c] + light[c] * k);
                    weight += k;
                }
            }
            let mean = sum.map(|v| v / weight.max(1e-6));
            let known = weight > 0.5 * (side * side) as f32 && mean.iter().all(|v| *v > DARK);
            let [r, g, b] = mean;
            [r, g, b, known as u32 as f32]
        });
        Self {
            image,
            height: h.max(1) as f32,
        }
    }
}

/// Follows the light of one frame through the frames after or before it.
pub struct LightFollower {
    transfer: TransferParams,
    /// The frame that others are compared with, and how its light differs from the first.
    key: Blocks,
    key_stops: [f32; 3],
    /// The camera's movement since then.
    moved: Pose,
    last: (Pyramid, Blocks),
    stops: [f32; 3],
}

impl LightFollower {
    /// `stops`: how much brighter red, green and blue of this frame are already known to
    /// be. With a `key`, only what it selects counts.
    pub fn new(
        picture: &Image,
        transfer: &TransferParams,
        key: Option<&Image>,
        stops: [f32; 3],
    ) -> Self {
        let blocks = || Blocks::new(picture, transfer, key);
        Self {
            transfer: *transfer,
            key: blocks(),
            key_stops: stops,
            moved: Pose::STILL,
            last: (Pyramid::new(picture), blocks()),
            stops,
        }
    }

    /// How much brighter red, green and blue of the next frame are than those of the
    /// first, in stops. Where that cannot be told, as in black, they are as before.
    pub fn follow(&mut self, picture: &Image, key: Option<&Image>) -> [f32; 3] {
        let size = [picture.width as f32, picture.height as f32];
        let next = (
            Pyramid::new(picture),
            Blocks::new(picture, &self.transfer, key),
        );
        let step = estimate(&self.last.0, &next.0, size.map(|s| s * 0.5), |_, _| true)
            .filter(|m| m.confidence > 0.2)
            .map_or(Pose::STILL, |m| Pose::from_motion(&m, size[1]));
        self.moved = self.moved.then(&step);
        let found = compare(&self.key, &next.1, &self.moved, true)
            .map(|d| std::array::from_fn(|c| self.key_stops[c] + d[c]));
        let found = found.or_else(|| {
            // Too much has changed since: go on from the last frame.
            let last =
                std::mem::replace(&mut self.last.1, Blocks::new(picture, &self.transfer, key));
            (self.key, self.key_stops, self.moved) = (last, self.stops, step);
            compare(&self.key, &next.1, &self.moved, false)
                .map(|d| std::array::from_fn(|c| self.key_stops[c] + d[c]))
        });
        self.last = next;
        self.stops = found.unwrap_or(self.stops);
        self.stops
    }
}

/// How much brighter `b` is than `a` where both show the same places, in stops. With
/// `strict`, there is no answer unless many of them agree.
fn compare(a: &Blocks, b: &Blocks, moved: &Pose, strict: bool) -> Option<[f32; 3]> {
    let size = [a.image.width as f32, a.height];
    let [m0, m1, m2, m3, m4, m5] = moved.matrix(size);
    let mut seen: Vec<[f32; 3]> = Vec::new();
    let mut known = 0;
    for y in 0..a.image.height {
        for x in 0..a.image.width {
            let was = a.image.at(x, y);
            if was[3] < 1.0 {
                continue;
            }
            known += 1;
            let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
            let at = [m0 * x + m1 * y + m2, m3 * x + m4 * y + m5];
            if (0..2).any(|k| at[k] < 0.5 || at[k] > size[k] - 0.5) {
                continue;
            }
            let is = b.image.bilinear(at[0], at[1]);
            if is[3] > 0.999 {
                seen.push(std::array::from_fn(|c| (is[c] / was[c]).log2()));
            }
        }
    }
    let enough = if strict { known as f32 * ENOUGH } else { 0.0 };
    if seen.len() < FEWEST.max(enough as usize) {
        return None;
    }
    let middle: [f32; 3] = std::array::from_fn(|c| {
        let mut v: Vec<f32> = seen.iter().map(|s| s[c]).collect();
        let half = v.len() / 2;
        *v.select_nth_unstable_by(half, f32::total_cmp).1
    });
    let within = |s: &[f32; 3], d: f32| (0..3).all(|c| (s[c] - middle[c]).abs() < d);
    if seen.iter().filter(|s| within(s, APART)).count() < enough as usize {
        return None;
    }
    // An average is steadier than the middle one.
    let (mut sum, mut count) = (middle, 1.0);
    for s in seen.iter().filter(|s| within(s, CLOSE)) {
        sum = std::array::from_fn(|c| sum[c] + s[c]);
        count += 1.0;
    }
    Some(sum.map(|v| v / count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColorSpace;

    /// A textured wall that a camera pans along, while somebody in black walks in.
    fn frame(n: u32, light: [f32; 3]) -> Image {
        let transfer = ColorSpace::DAVINCI.transfer;
        let noise = |x: f32, y: f32| ((x * 0.31).sin() * (y * 0.23).cos() + (x * 0.07).cos()) * 0.1;
        Image::from_fn(384, 216, |x, y| {
            let (x, y) = (x as f32, y as f32);
            let person = (x - (n as f32 * 8.0 - 60.0)).abs() < 50.0 && y > 40.0;
            let wall = 0.3 + noise(x + n as f32 * 3.0, y);
            let base = if person {
                [0.01, 0.01, 0.012]
            } else {
                [wall, wall * 0.8, wall * 0.6]
            };
            let [r, g, b] = std::array::from_fn(|c| transfer.encode(base[c] * light[c].exp2()));
            [r, g, b, 1.0]
        })
    }

    #[test]
    fn drifting_light_is_told_from_people_and_movement() {
        let transfer = ColorSpace::DAVINCI.transfer.params();
        let drift = |n: u32| {
            let t = n as f32 / 30.0;
            [0.8 * t, 0.6 * t, 0.3 * t + 0.1 * (t * 9.0).sin()]
        };
        let mut f = LightFollower::new(&frame(0, drift(0)), &transfer, None, [0.0; 3]);
        for n in 1..=30 {
            let found = f.follow(&frame(n, drift(n)), None);
            for c in 0..3 {
                let off = found[c] - (drift(n)[c] - drift(0)[c]);
                assert!(off.abs() < 0.02, "frame {n}, channel {c}: {off}");
            }
        }
        // A black frame tells nothing, and what comes after it still counts.
        let before = f.stops;
        assert_eq!(f.follow(&frame(30, [-20.0; 3]), None), before);
    }
}
