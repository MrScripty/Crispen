//! Trails, smears and the uneven steps of stop motion: pictures of other frames of a clip.

use super::plan::Pass;
use super::point::{self, LUMA, Params};
use crate::grade::Trails;
use crate::image::Image;
use crate::math::dot;

/// The most frames that are held, or looked at on one side.
pub(super) const MOST: u32 = 10;

/// The frame that is shown at `frame` when each one is held for a while.
pub(super) fn held(t: &Trails, frame: u32) -> u32 {
    let each = i64::from(t.frames.clamp(1, MOST));
    let (frame, start) = (i64::from(frame), i64::from(t.start));
    let uneven = t.uneven.clamp(0.0, 1.0);
    // Where the steps begin. They never change places: each moves by half a step at most.
    let begins = |step: i64| {
        let chance = point::hash3(step as i32, 0, 0x570F)[0] - 0.5;
        start + step * each + (chance * uneven * each as f32).round() as i64
    };
    let step = (frame - start).div_euclid(each);
    let last = [step + 1, step, step - 1].map(begins);
    let now = last.into_iter().find(|b| *b <= frame).unwrap_or(frame);
    now.max(0) as u32
}

/// Adds another picture to the light that was gathered. `u = [params block, 0 to mix, 1 for
/// the lighter and 2 for the darker, 1 for the first picture and 2 for the last]`, `f =
/// [weight, least brightness, least saturation, and where a pixel comes from]`.
pub(super) fn trail(q: Params, src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let block = p.u[0] as usize;
    let rgb = |v: [f32; 4]| [v[0], v[1], v[2]];
    let before = src[1].at(x, y);
    let own = point::timeline_decode(q, block, rgb(before));
    let (mut sum, mut all) = match p.u[2] & 1 != 0 {
        true => (own, 1.0),
        false => {
            let s = src[0].at(x, y);
            (rgb(s), s[3])
        }
    };
    let (u, v) = (x as f32 + 0.5, y as f32 + 0.5);
    let at = [
        p.f[3] * u + p.f[4] * v + p.f[5],
        p.f[3] * v - p.f[4] * u + p.f[6],
    ];
    // Nothing comes from outside of the picture.
    let [w, h] = [src[2].width, src[2].height].map(|n| n as f32);
    let inside = at[0].min(at[1]).min(w - at[0]).min(h - at[1]) + 0.5;
    let signal = rgb(src[2].bilinear(at[0], at[1]));
    let light = point::timeline_decode(q, block, signal);
    let high = light[0].max(light[1]).max(light[2]);
    let low = light[0].min(light[1]).min(light[2]).max(0.0);
    let over = |value: f32, least: f32| match least > 0.0 {
        true => ((value - least) * 10.0 + 0.5).clamp(0.0, 1.0),
        false => 1.0,
    };
    let weight = p.f[0]
        * inside.clamp(0.0, 1.0)
        * over(dot(LUMA, signal), p.f[1])
        * over(1.0 - low / high.max(1e-6), p.f[2]);
    match p.u[1] {
        0 => {
            sum = std::array::from_fn(|c| sum[c] + light[c] * weight);
            all += weight;
        }
        1 => sum = std::array::from_fn(|c| sum[c].max(light[c] * weight)),
        _ => sum = std::array::from_fn(|c| sum[c].min(own[c] + (light[c] - own[c]) * weight)),
    }
    if p.u[2] & 2 == 0 {
        return [sum[0], sum[1], sum[2], all];
    }
    let out = point::timeline_encode(q, block, sum.map(|v| v / all));
    [out[0], out[1], out[2], before[3]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grade::TrailKind;

    #[test]
    fn frames_are_held_in_steps() {
        let mut t = Trails {
            kind: TrailKind::Steps,
            frames: 3,
            start: 1,
            ..Trails::default()
        };
        let shown: Vec<u32> = (0..9).map(|f| held(&t, f)).collect();
        assert_eq!(shown, [0, 1, 1, 1, 4, 4, 4, 7, 7]);
        t.frames = 1;
        assert!((0..9).all(|f| held(&t, f) == f));
        (t.frames, t.uneven) = (6, 1.0);
        let shown: Vec<u32> = (0..600).map(|f| held(&t, f)).collect();
        assert!(shown.iter().zip(0..).all(|(s, f)| *s <= f));
        assert!(shown.is_sorted());
        let mut steps = shown.clone();
        steps.dedup();
        let long: Vec<u32> = steps.windows(2).map(|s| s[1] - s[0]).collect();
        let (least, most) = (long.iter().min().unwrap(), long.iter().max().unwrap());
        assert!(*least < 4 && *most > 8 && *most <= 12, "{least} to {most}");
        assert!((95..=105).contains(&steps.len()), "{}", steps.len());
    }
}
