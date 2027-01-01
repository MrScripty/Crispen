//! Make a shot resemble another one.
//!
//! The levels of two pictures differ because the camera was set differently, and
//! because they show different things. Pictures that show the same are matched
//! level by level. The more they differ in what they show, the more the answer
//! comes from [`EVIDENCE`]: how far each difference between two pictures of the same
//! scene told, on average, of the camera.

use crate::analyze::{channel, percentile};
use crate::color::space::ColorSpace;
use crate::engine::point::LUMA;
use crate::grade::tools::Primaries;
use crate::image::Image;
use crate::math::dot;

/// What a match changes, on the signal of a node.
#[derive(Clone, Copy, Debug)]
struct Change {
    gain: [f32; 3],
    offset: [f32; 3],
    saturation: f32,
}

impl Change {
    fn apply(&self, p: [f32; 3]) -> [f32; 3] {
        let c: [f32; 3] = std::array::from_fn(|k| p[k] * self.gain[k] + self.offset[k]);
        let y = dot(LUMA, c);
        c.map(|v| y + (v - y) * self.saturation)
    }

    /// Between this (0) and another change (1).
    fn toward(&self, other: &Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            gain: std::array::from_fn(|k| mix(self.gain[k], other.gain[k])),
            offset: std::array::from_fn(|k| mix(self.offset[k], other.offset[k])),
            saturation: mix(self.saturation, other.saturation),
        }
    }
}

/// Match a reference picture, both in the signal the node works on, which is that of `space`.
pub fn match_reference(image: &Image, reference: &Image, space: ColorSpace, p: &mut Primaries) {
    let small = [image, reference].map(|i| colors(&i.fit_within(SMALL, SMALL)));
    let [have, want] = &small;
    let levels = by_levels(image, reference);
    let unlike = unlikeness(have, want, &levels);
    let [a, b] = [have, want].map(|c| meaning_of_color(c, space, USUAL_VARIETY));
    let meaning = a.min(b);
    let change = by_evidence(have, want, meaning).toward(&levels, trust(unlike, meaning));

    let d = Primaries::default();
    (p.lift, p.gamma, p.gain, p.offset) = (d.lift, d.gamma, d.gain, d.offset);
    p.lum_mix = 0.0;
    [p.gain.r, p.gain.g, p.gain.b] = change.gain;
    [p.offset.r, p.offset.g, p.offset.b] = change.offset;
    p.saturation = change.saturation;
}

/// Pictures are compared at this size.
const SMALL: u32 = 64;

fn colors(image: &Image) -> Vec<[f32; 3]> {
    image.pixels.iter().map(|p| [p[0], p[1], p[2]]).collect()
}

/// Give each channel the same dark and bright ends, then the same saturation.
fn by_levels(image: &Image, reference: &Image) -> Change {
    let ends = |i: &Image, c: usize| {
        let mut v = channel(i, |p| p[c]);
        [percentile(&mut v, 0.05), percentile(&mut v, 0.95)]
    };
    let mut change = Change {
        gain: [1.0; 3],
        offset: [0.0; 3],
        saturation: 1.0,
    };
    for c in 0..3 {
        let ([a, b], [x, y]) = (ends(image, c), ends(reference, c));
        change.gain[c] = ((y - x) / (b - a).max(0.02)).clamp(0.25, 4.0);
        change.offset[c] = x - change.gain[c] * a;
    }
    let chroma = |i: &Image, change: Option<&Change>| {
        let mut v = channel(i, |p| {
            let c = change.map_or(p, |g| g.apply(p));
            let y = dot(LUMA, c);
            (c[0] - y).hypot(c[2] - y)
        });
        percentile(&mut v, 0.8)
    };
    let (have, want) = (chroma(image, Some(&change)), chroma(reference, None));
    if have > 1e-3 {
        change.saturation = (want / have).clamp(0.3, 2.0);
    }
    change
}

/// How different the pictures still are after a change, over the levels of several
/// mixtures of the channels. 0 for the same.
fn unlikeness(have: &[[f32; 3]], want: &[[f32; 3]], change: &Change) -> f32 {
    const MIXTURES: [[f32; 3]; 10] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.707, -0.707, 0.0],
        [0.0, 0.707, -0.707],
        [0.707, 0.0, -0.707],
        [0.577, 0.577, 0.577],
        [0.816, -0.408, -0.408],
        [-0.408, 0.816, -0.408],
        [-0.408, -0.408, 0.816],
    ];
    let one = |m: [f32; 3]| {
        let a = sorted(have.iter().map(|c| dot(m, change.apply(*c))));
        let b = sorted(want.iter().map(|c| dot(m, *c)));
        let gap = |i: usize| (level(&a, i as f32 * 0.05) - level(&b, i as f32 * 0.05)).abs();
        (1..20).map(gap).sum::<f32>() / 19.0 / (spread(&b) + 0.01)
    };
    MIXTURES.map(one).iter().sum::<f32>() / MIXTURES.len() as f32
}

/// For [`meaning_of`]. Shots in daylight vary by 0.02, under stage lights by 0.05.
pub(crate) const USUAL_VARIETY: f32 = 0.06;

/// How much the colors of a picture tell of the camera, 0 to 1. The more they vary from place
/// to place, as under stage lights, the less it is: half at the given variety. That is
/// measured in the log signal of the default timeline, whatever space the colors are in.
fn meaning_of_color(colors: &[[f32; 3]], space: ColorSpace, half: f32) -> f32 {
    let log = |v: f32| {
        ColorSpace::DAVINCI
            .transfer
            .encode(space.transfer.decode(v))
    };
    let tints: Vec<_> = colors.iter().map(|c| tint(&c.map(log))).collect();
    let of = |k: usize| spread(&tints.iter().map(|t| t[k]).collect::<Vec<_>>());
    1.0 / (1.0 + (of(0).hypot(of(1)) / half).powi(2))
}

/// The same for a whole picture.
pub(crate) fn meaning_of(image: &Image, space: ColorSpace, half: f32) -> f32 {
    meaning_of_color(&colors(&image.fit_within(SMALL, SMALL)), space, half)
}

/// How much to trust [`by_levels`]. Measured on shots with a known answer.
fn trust(unlike: f32, meaning: f32) -> f32 {
    // The same view has the same colors, however much they vary.
    let same = ((0.09 - unlike) / 0.03).clamp(0.0, 1.0);
    usual_trust(unlike) * (meaning + (1.0 - meaning) * same)
}

fn usual_trust(unlike: f32) -> f32 {
    const POINTS: [[f32; 2]; 5] = [
        [0.06, 1.0],
        [0.09, 0.75],
        [0.12, 0.35],
        [0.2, 0.2],
        [0.35, 0.0],
    ];
    if unlike <= POINTS[0][0] {
        return 1.0;
    }
    let part = POINTS.windows(2).find(|w| unlike <= w[1][0]);
    part.map_or(0.0, |w| {
        let t = (unlike - w[0][0]) / (w[1][0] - w[0][0]);
        w[0][1] + t * (w[1][1] - w[0][1])
    })
}

/// What each of [`traits`] tells when it is higher in the reference: of exposure, of
/// red and blue in the white balance, of contrast and of saturation. A ridge
/// regression over 156 shots of seven shoots with three cameras, each changed by
/// random settings and matched to another moment or part of the same shot.
const EVIDENCE: [[f32; 5]; 21] = [
    [0.139, 0.005, -0.024, -0.268, 0.082],
    [0.049, -0.012, 0.011, 0.189, -0.130],
    [-0.064, -0.005, 0.003, -0.042, 0.077],
    [0.066, -0.003, 0.008, -0.047, -0.009],
    [0.126, 0.016, -0.003, 0.316, -0.176],
    [0.050, -0.003, 0.003, 0.055, -0.047],
    [0.125, -0.002, 0.035, 1.037, -0.807],
    [0.046, 0.183, 0.078, -0.100, -0.478],
    [-0.234, 0.053, 0.224, -0.096, -0.209],
    [-0.247, 0.131, 0.088, -0.014, 0.175],
    [-0.006, 0.089, 0.058, 0.223, -0.065],
    [-0.038, 0.358, 0.261, 0.161, -0.002],
    [-0.113, 0.111, 0.066, 0.102, 0.164],
    [0.064, 0.057, 0.098, 0.097, 0.184],
    [-0.094, 0.011, 0.101, -0.244, -0.730],
    [-0.048, 0.215, -0.023, 0.014, -0.232],
    [0.226, -0.032, 0.168, 0.226, 0.447],
    [-0.217, -0.035, 0.013, 0.699, 0.762],
    [0.061, -0.008, -0.146, -0.145, 1.026],
    [0.224, -0.317, 0.076, 0.181, 1.572],
    [0.269, -0.153, -0.207, 0.787, 4.277],
];

fn by_evidence(have: &[[f32; 3]], want: &[[f32; 3]], meaning: f32) -> Change {
    let (a, b) = (traits(have), traits(want));
    let mut sum = [0.0; 5];
    for (row, (a, b)) in EVIDENCE.iter().zip(a.iter().zip(&b)) {
        for (s, w) in sum.iter_mut().zip(row) {
            *s += w * (b - a) * meaning;
        }
    }
    let [exposure, red, blue, contrast, saturation] = sum;
    let contrast = contrast.clamp(-0.5, 1.0);
    let gain = 1.0 + contrast;
    let saturation = (1.0 + saturation / gain).clamp(0.3, 2.0);
    // Contrast turns around the middle of the picture.
    let middle = have.iter().map(|c| dot(LUMA, *c)).sum::<f32>() / have.len() as f32;
    // The balance leaves luminance alone.
    let balance = -(LUMA[0] * red + LUMA[2] * blue);
    let flat = exposure - contrast * middle;
    // Saturation comes last and scales the balance too.
    let offset = [red + balance, balance, blue + balance].map(|v| flat + v / saturation);
    Change {
        gain: [gain; 3],
        offset,
        saturation,
    }
}

/// Numbers that describe a picture's levels and colors.
fn traits(colors: &[[f32; 3]]) -> [f32; 21] {
    let light = |c: &[f32; 3]| dot(LUMA, *c);
    let strength = |c: &[f32; 3]| tint(c)[0].hypot(tint(c)[1]);
    let of = |f: &dyn Fn(&[f32; 3]) -> f32| sorted(colors.iter().map(f));
    let (lights, strengths) = (of(&light), of(&strength));
    let tints = [0, 1].map(|k| of(&|c| tint(c)[k]));
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    let part = |keep: &dyn Fn(&[f32; 3]) -> bool| {
        let some: Vec<[f32; 2]> = colors.iter().filter(|c| keep(c)).map(tint).collect();
        [0, 1].map(|k| some.iter().map(|t| t[k]).sum::<f32>() / some.len().max(1) as f32)
    };
    let (grey, dark, bright) = (
        level(&strengths, 0.5),
        level(&lights, 0.25),
        level(&lights, 0.75),
    );
    let [near_grey, brightest, darkest] = [
        part(&|c| strength(c) <= grey),
        part(&|c| light(c) >= bright),
        part(&|c| light(c) <= dark),
    ];
    [
        level(&lights, 0.05),
        dark,
        level(&lights, 0.5),
        bright,
        level(&lights, 0.95),
        mean(&lights),
        spread(&lights),
        mean(&tints[0]),
        mean(&tints[1]),
        level(&tints[0], 0.5),
        level(&tints[1], 0.5),
        near_grey[0],
        near_grey[1],
        brightest[0],
        brightest[1],
        darkest[0],
        darkest[1],
        mean(&strengths),
        level(&strengths, 0.8),
        spread(&tints[0]),
        spread(&tints[1]),
    ]
}

/// Red and blue above or below luminance.
fn tint(c: &[f32; 3]) -> [f32; 2] {
    let y = dot(LUMA, *c);
    [c[0] - y, c[2] - y]
}

fn sorted(values: impl Iterator<Item = f32>) -> Vec<f32> {
    let mut v: Vec<f32> = values.collect();
    v.sort_unstable_by(f32::total_cmp);
    v
}

/// The value below which a part of sorted ones lies, between neighbors if need be.
fn level(sorted: &[f32], part: f32) -> f32 {
    let at = (sorted.len() - 1) as f32 * part;
    let (i, t) = (at as usize, at.fract());
    let next = sorted[(i + 1).min(sorted.len() - 1)];
    sorted[i] + (next - sorted[i]) * t
}

/// Standard deviation.
fn spread(v: &[f32]) -> f32 {
    let n = v.len() as f32;
    let mean = v.iter().sum::<f32>() / n;
    (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ground, sky and some colored things; `seed` places and mixes them anew.
    fn scene(seed: u32, camera: impl Fn([f32; 3]) -> [f32; 3]) -> Image {
        let things = [
            [0.42, 0.30, 0.28],
            [0.30, 0.38, 0.27],
            [0.30, 0.33, 0.44],
            [0.5, 0.48, 0.4],
        ];
        Image::from_fn(128, 72, |x, y| {
            let block = (x / 9 + seed * 5) * 31 + (y / 9 + seed * 3) * 17;
            let noise = ((x * 37 + y * 101 + seed * 7) % 23) as f32 / 23.0 * 0.06;
            let c = match block.wrapping_mul(2_654_435_761) >> 16 & 7 {
                t @ 0..4 => things[t as usize],
                _ => [0.34, 0.34, 0.33],
            };
            let [r, g, b] = camera(c.map(|v| v + noise + y as f32 * 0.001));
            [r, g, b, 1.0]
        })
    }

    #[test]
    fn colors_tell_as_much_in_every_space() {
        let (log, display) = (ColorSpace::DAVINCI, ColorSpace::SRGB);
        let in_log = scene(1, |c| c);
        let on_display = scene(1, |c| {
            c.map(|v| display.transfer.encode(log.transfer.decode(v)))
        });
        let [a, b] = [(in_log, log), (on_display, display)]
            .map(|(i, space)| meaning_of(&i, space, USUAL_VARIETY));
        assert!((a - b).abs() < 0.02 && (0.1..0.9).contains(&a), "{a} {b}");
    }

    #[test]
    fn a_shot_matches_itself_unchanged() {
        let img = scene(1, |c| c);
        let mut p = Primaries::default();
        match_reference(&img, &img, ColorSpace::DAVINCI, &mut p);
        assert!((p.gain.r - 1.0).abs() < 1e-3 && p.offset.g.abs() < 1e-3);
        assert!((p.saturation - 1.0).abs() < 1e-3);
    }

    #[test]
    fn under_colored_lights_little_changes() {
        // One light from the left, one from the right, and the camera turns.
        let lit = |turn: u32| {
            Image::from_fn(128, 72, |x, y| {
                let v = 0.3 + (y % 9) as f32 * 0.01;
                match (x + turn) / 32 % 3 {
                    0 => [v + 0.2, v - 0.05, v, 1.0],
                    1 => [v, v - 0.05, v + 0.2, 1.0],
                    _ => [v - 0.05, v + 0.15, v, 1.0],
                }
            })
        };
        let mut p = Primaries::default();
        match_reference(&lit(0), &lit(40), ColorSpace::DAVINCI, &mut p);
        for v in [p.offset.r, p.offset.g, p.offset.b, p.gain.r - 1.0] {
            assert!(v.abs() < 0.03, "{p:?}");
        }
        assert!((p.saturation - 1.0).abs() < 0.1, "{p:?}");
    }

    #[test]
    fn the_same_things_are_matched_exactly_and_others_with_care() {
        let off = |c: [f32; 3]| [c[0] * 0.9 + 0.09, c[1] * 0.9 + 0.05, c[2] * 0.9 + 0.03];
        let mean = |a: &Image, b: &Image, p: &Primaries| {
            let change = Change {
                gain: [p.gain.r, p.gain.g, p.gain.b],
                offset: [p.offset.r, p.offset.g, p.offset.b],
                saturation: p.saturation,
            };
            let gap = |(a, b): ([f32; 3], [f32; 3])| {
                let c = change.apply(a);
                (0..3).map(|k| (c[k] - b[k]).abs()).sum::<f32>() / 3.0
            };
            let pairs = colors(a).into_iter().zip(colors(b));
            pairs.map(gap).sum::<f32>() / a.pixels.len() as f32
        };
        let (wrong, right) = (scene(1, off), scene(1, |c| c));
        let untouched = mean(&wrong, &right, &Primaries::default());
        let mut p = Primaries::default();
        match_reference(&wrong, &right, ColorSpace::DAVINCI, &mut p);
        assert!(mean(&wrong, &right, &p) < untouched * 0.05);

        // Another shot, with a red wall over half of it that this one does not have.
        let mut other = scene(2, |c| c);
        for (i, c) in other.pixels.iter_mut().enumerate() {
            if i % 128 < 64 {
                *c = [0.5, 0.28, 0.25, 1.0];
            }
        }
        match_reference(&wrong, &other, ColorSpace::DAVINCI, &mut p);
        assert!(
            p.saturation < 1.5 && p.gain.r < 1.5 && p.gain.r > 0.67,
            "{p:?}"
        );
        let levels = by_levels(&wrong, &other);
        let mut plain = p.clone();
        [plain.gain.r, plain.gain.g, plain.gain.b] = levels.gain;
        [plain.offset.r, plain.offset.g, plain.offset.b] = levels.offset;
        plain.saturation = levels.saturation;
        assert!(mean(&wrong, &right, &p) < mean(&wrong, &right, &plain));
    }
}
