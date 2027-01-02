//! Per-pixel evaluation from the packed parameter block.
//!
//! `crispen-gpu/shaders/point.wgsl` mirrors this file function for function;
//! the parity tests in `crispen-gpu` compare the two.

use super::block::{
    AXIS_GRID, AXIS_TABLE, CURVE_SIZE, HUE_TABLE, PIN, SLICE_TABLE, TF_LEN, WARP_HUES, WARP_SATS,
    film, flag, flare, ghost, input, node, output, stroke, window,
};
use crate::color::aces2;
use crate::color::perceptual::{SATURATION_SCALE, key_axes};
use crate::color::render::{self, ToneScale};
use crate::color::transfer::{TransferParams, decode_rgb, encode_rgb};
use crate::math::{Rgb, apply, dot, mix, mix3, ramp};

/// Luma weights for operations on the encoded signal.
pub const LUMA: Rgb = [0.2126, 0.7152, 0.0722];
/// The weights of older video, which some of DaVinci Resolve's tools go by.
const LUMA_601: Rgb = [0.299, 0.587, 0.114];

const LMS_TO_LAB: [f32; 9] = [
    0.210_454_26,
    0.793_617_8,
    -0.004_072_047,
    1.977_998_5,
    -2.428_592_2,
    0.450_593_7,
    0.025_904_037,
    0.782_771_77,
    -0.808_675_77,
];
const LAB_TO_LMS: [f32; 9] = [
    1.0,
    0.396_337_78,
    0.215_803_76,
    1.0,
    -0.105_561_346,
    -0.063_854_17,
    1.0,
    -0.089_484_18,
    -1.291_485_5,
];

/// Read-only view of the parameter and table buffers.
#[derive(Clone, Copy)]
pub struct Params<'a> {
    pub p: &'a [f32],
    pub luts: &'a [f32],
}

/// Where a pixel sits in the frame.
#[derive(Clone, Copy)]
pub struct Site {
    pub x: f32,
    pub y: f32,
    /// Frame height in pixels.
    pub height: f32,
}

impl<'a> Params<'a> {
    #[inline]
    pub(super) fn f(&self, at: usize) -> f32 {
        self.p[at]
    }
    #[inline]
    fn u(&self, at: usize) -> u32 {
        self.p[at] as u32
    }
    #[inline]
    fn v3(&self, at: usize) -> Rgb {
        [self.p[at], self.p[at + 1], self.p[at + 2]]
    }
    #[inline]
    fn v4(&self, at: usize) -> [f32; 4] {
        [self.p[at], self.p[at + 1], self.p[at + 2], self.p[at + 3]]
    }
    #[inline]
    pub(super) fn m3(&self, at: usize) -> &'a [f32] {
        &self.p[at..at + 9]
    }
    #[inline]
    pub fn tf(&self, at: usize) -> TransferParams {
        let mut p = [0.0; TF_LEN - 1];
        p.copy_from_slice(&self.p[at + 1..at + TF_LEN]);
        TransferParams {
            kind: self.u(at),
            p,
        }
    }
}

#[inline]
fn add(v: Rgb, k: f32) -> Rgb {
    v.map(|c| c + k)
}

// ── Color space plumbing ────────────────────────────────────────────────────

pub fn input_transform(q: Params, b: usize, c: Rgb) -> Rgb {
    if q.f(b + input::BYPASS) != 0.0 {
        return c;
    }
    let lin = apply(q.m3(b + input::MATRIX), decode_rgb(&q.tf(b + input::TF), c));
    encode_rgb(&q.tf(b + input::TL_TF), lin)
}

/// Multiply the light of a color that is still in the source's encoding.
pub fn scale_source(q: Params, b: usize, c: Rgb, gain: f32) -> Rgb {
    let tf = q.tf(b + input::TF);
    encode_rgb(&tf, decode_rgb(&tf, c).map(|v| v * gain))
}

pub fn to_node_space(q: Params, b: usize, c: Rgb) -> Rgb {
    if q.u(b + node::FLAGS) & flag::CONVERT == 0 {
        return c;
    }
    let lin = apply(
        q.m3(b + node::TO_NODE),
        decode_rgb(&q.tf(b + node::TL_TF), c),
    );
    encode_rgb(&q.tf(b + node::TF), lin)
}

fn from_node_space(q: Params, b: usize, c: Rgb) -> Rgb {
    if q.u(b + node::FLAGS) & flag::CONVERT == 0 {
        return c;
    }
    let lin = apply(
        q.m3(b + node::FROM_NODE),
        decode_rgb(&q.tf(b + node::TF), c),
    );
    encode_rgb(&q.tf(b + node::TL_TF), lin)
}

// ── Grading operations ──────────────────────────────────────────────────────

/// Half-width in stops of the bends at both ends of a zone's ramp.
const ZONE_BEND: f32 = 0.805;

/// Zero below a bend of half-width `r` around 0 and a straight line above it.
#[inline]
fn bend(x: f32, r: f32) -> f32 {
    if x < r {
        let t = (x + r).max(0.0);
        t * t / (4.0 * r)
    } else {
        x
    }
}

/// Share of a zone that ramps up over `width` stops beyond its range.
#[inline]
fn zone(past: f32, width: f32) -> f32 {
    (bend(past, ZONE_BEND) - bend(past - width, ZONE_BEND)) / width
}

/// The JzAzBz color space (Safdar et al. 2017), in which DaVinci Resolve's HDR
/// wheels work: cone responses from CIE XYZ, a curve close to PQ, and one
/// lightness and two color axes from that.
mod jzazbz {
    use super::{Rgb, apply};

    const CONES: [f32; 9] = [
        0.674_207_84,
        0.382_799_34,
        -0.047_570_46,
        0.149_284_16,
        0.739_628_34,
        0.083_327_3,
        0.070_941_08,
        0.174_768,
        0.670_97,
    ];
    const FROM_CONES: [f32; 9] = [
        1.661_373,
        -0.914_523_1,
        0.231_362_08,
        -0.325_075_87,
        1.571_847,
        -0.218_253_83,
        -0.090_982_81,
        -0.312_728_3,
        1.522_766_6,
    ];
    const AXES: [f32; 9] = [
        0.5, 0.5, 0.0, 3.524, -4.066_708, 0.542_708, 0.199_076, 1.096_799, -1.295_875,
    ];
    const FROM_AXES: [f32; 9] = [
        1.0,
        0.138_605_04,
        0.058_047_316,
        1.0,
        -0.138_605_04,
        -0.058_047_316,
        1.0,
        -0.096_019_24,
        -0.811_891_9,
    ];
    /// Linear 1.0 is 100 nits, and the curve counts in 10000.
    const SCALE: f32 = 0.01;
    /// The curve is `((C1 + C2 z) / (1 + C3 z))^M` with `z = x^N`. Written with
    /// its distance from one, `GAP (1 - z) / (1 + C3 z)`, it keeps its precision
    /// in single floats although M is so large.
    const N: f32 = 0.159_301_76;
    const M: f32 = 134.034_38;
    const C3: f32 = 18.6875;
    const GAP: f32 = 0.164_062_5;
    /// What the curve makes of zero.
    const FLOOR: f32 = 3.727e-11;

    fn curve(x: f32) -> f32 {
        let z = (x * SCALE).max(0.0).powf(N);
        let s = GAP * (1.0 - z) / (1.0 + C3 * z);
        // ln(1 - s)
        let w = s / (2.0 - s);
        let q = w * w;
        let ln = -2.0 * w * (1.0 + q * (1.0 / 3.0 + q * (0.2 + q / 7.0)));
        (M * ln).exp()
    }

    fn curve_inverse(v: f32) -> f32 {
        let t = v.max(FLOOR).ln() / M;
        // 1 - exp(t), kept where the curve still has a value.
        let series = 1.0 + t / 4.0 * (1.0 + t / 5.0 * (1.0 + t / 6.0));
        let s = -t * (1.0 + t / 2.0 * (1.0 + t / 3.0 * series));
        let s = s.max(-0.0075);
        ((GAP - s).max(0.0) / (GAP + C3 * s)).powf(1.0 / N) / SCALE
    }

    pub fn from_xyz(xyz: Rgb) -> Rgb {
        apply(&AXES, apply(&CONES, xyz).map(curve))
    }

    pub fn to_xyz(v: Rgb) -> Rgb {
        apply(&FROM_CONES, apply(&FROM_AXES, v).map(curve_inverse))
    }
}

/// How colorful a boost can make a color: `[hue in degrees, limit, bend of the
/// line to the next corner]` in JzAzBz, at a lightness `Jz` of one. Measured in
/// renders of DaVinci Resolve.
const LIMIT: [[f32; 3]; 6] = [
    [48.5656, 0.404_91, -0.017_16],
    [106.5307, 0.312_49, -0.017_77],
    [138.2806, 0.479_06, -0.009_86],
    [196.1102, 0.201_83, -0.082_89],
    [266.7955, 0.496_51, -0.047_7],
    [333.6755, 0.331_04, -0.003_97],
];

/// Factor on the colorfulness of `[light, a, b]` for a saturation above one. It
/// fades out toward the limit of the hue, and in dark colors near grey, where it
/// would raise noise. `luma`: linear luminance.
fn boost([light, a, b]: Rgb, luma: f32, sat: f32) -> f32 {
    let hue = (b.atan2(a).to_degrees() - LIMIT[0][0]).rem_euclid(360.0) + LIMIT[0][0];
    let i = LIMIT.iter().rposition(|c| c[0] <= hue).unwrap_or(0);
    let ([from, low, bend], next) = (LIMIT[i], LIMIT[(i + 1) % 6]);
    let u = (hue - from) / (next[0] - from).rem_euclid(360.0);
    let limit = mix(low, next[1], u) + bend * u * (1.0 - u);
    // Jz of the published space; `light` is one at 10,000 nits, where it stops.
    let light = light.min(1.0);
    let jz = 0.44 * light / (1.0 - 0.56 * light);
    let near = a.hypot(b) / (limit * jz.max(1e-9).powf(0.4));
    let more = 3.0 * (sat - 1.0) * (luma + 2.0 * near).min(1.0);
    ((1.0 + more) / (1.0 + more * near)).max(1.0)
}

/// Move a color away from or toward the grey of the same lightness.
fn saturate_even(q: Params, b: usize, v: Rgb, sat: f32) -> Rgb {
    let luma = dot(q.v3(b + node::HDR_TO_XYZ + 3), v);
    if luma <= 0.0 {
        return v;
    }
    let to_xyz = q.m3(b + node::HDR_TO_XYZ);
    let jz = jzazbz::from_xyz(apply(to_xyz, v).map(|c| c.max(0.0)));
    let k = if sat > 1.0 { boost(jz, luma, sat) } else { sat };
    // At its limit a color stays as it is, also outside the visible ones.
    if k == 1.0 {
        return v;
    }
    let out = jzazbz::to_xyz([jz[0], jz[1] * k, jz[2] * k]);
    apply(q.m3(b + node::HDR_FROM_XYZ), out.map(|c| c.max(0.0)))
}

/// Linear luminance below which a balance fades out.
const BALANCE_BLACK: f32 = 0.002;

/// Shift a color without changing its luminance. `share`: how much of it to do.
fn balance(q: Params, b: usize, v: Rgb, [x, y]: [f32; 2], share: f32) -> Rgb {
    let luma = dot(q.v3(b + node::HDR_TO_XYZ + 3), v);
    if share <= 0.0 || luma <= 0.0 {
        return v;
    }
    // At the same brightness for all, so that exposure does not matter.
    let even = apply(q.m3(b + node::HDR_TO_XYZ), v).map(|c| (c / luma).clamp(0.0, 1e4));
    let [light, a, b_] = jzazbz::from_xyz(even);
    let out = jzazbz::to_xyz([light, a + x, b_ + y]);
    let out = [out[0].max(0.0), 1.0, out[2].max(0.0)].map(|c| c * luma);
    mix3(v, apply(q.m3(b + node::HDR_FROM_XYZ), out), share)
}

fn hdr_wheels(q: Params, b: usize, lin: Rgb) -> Rgb {
    let weights = q.v3(b + node::HDR_TO_XYZ + 3);
    let luma = dot(weights, lin);
    // In noise around black the channels cancel out. Lowering the contrast would
    // blow it up by its luminance, so negative channels count as positive here.
    let stops = (dot(weights, lin.map(f32::abs)).max(1e-6) / 0.18).log2();
    let past = stops - q.f(b + node::HDR_PIVOT);
    // Contrast ends 16 stops above the pivot.
    let more = (q.f(b + node::HDR_CONTRAST) * past).min((16.0 - past).max(0.0));
    // Exposure and balance.
    let mut sum = q.v3(b + node::HDR_GLOBAL);
    sum[0] += more;
    let mut sat = q.f(b + node::HDR_SAT);
    let mut act = |at: usize, above: bool| {
        let past = stops - q.f(at + 4);
        let w = zone(if above { past } else { -past }, q.f(at + 5));
        for (c, s) in sum.iter_mut().enumerate() {
            *s += w * q.f(at + c);
        }
        sat *= mix(1.0, q.f(at + 3), w);
    };
    for z in 0..6 {
        act(b + node::HDR_ZONES + z * 6, z >= 3);
    }
    for i in 0..q.f(b + node::HDR_COUNT) as usize {
        let at = q.f(b + node::HDR_MORE) as usize + i * 7;
        act(at, q.f(at + 6) > 0.0);
    }
    let [exposure, x, y] = sum;
    let mut v = lin;
    if x != 0.0 || y != 0.0 {
        let share = (luma / BALANCE_BLACK).clamp(0.0, 1.0);
        v = balance(q, b, v, [x, y], share);
    }
    if sat != 1.0 {
        v = saturate_even(q, b, v, sat);
    }
    // Last, because the saturation depends on how bright a color is.
    let v = v.map(|c| c * exposure.exp2());
    // Fades out one stop above mid grey.
    let dark = (1.0 - dot(weights, v) / 0.36).clamp(0.0, 1.0);
    add(v, q.f(b + node::HDR_BLACK) * dark)
}

#[inline]
fn lgg(x: f32, offset: f32, lift: f32, gain: f32, inv_gamma: f32) -> f32 {
    let v = gain * (x + lift * (1.0 - x)) + offset;
    // Mirrored below zero, so dark colors stay in order.
    v.abs().powf(inv_gamma).copysign(v)
}

fn primaries(q: Params, b: usize, flags: u32, x: Rgb) -> Rgb {
    let mut o = x;
    // Luminance goes through the same steps, and the channels follow it.
    let mut y = dot(LUMA, x);
    if flags & flag::PRIMARY != 0 {
        let (off, lift) = (q.v3(b + node::OFFSET), q.v3(b + node::LIFT));
        let (gain, ig) = (q.v3(b + node::GAIN), q.v3(b + node::INV_GAMMA));
        o = std::array::from_fn(|c| lgg(x[c], off[c], lift[c], gain[c], ig[c]));
        y = lgg(
            y,
            q.f(b + node::Y_OFFSET),
            q.f(b + node::Y_LIFT),
            q.f(b + node::Y_GAIN),
            q.f(b + node::Y_INV_GAMMA),
        );
    }
    if flags & flag::CONTRAST != 0 {
        o = o.map(|v| contrast(q, b, flags, v));
        y = contrast(q, b, flags, y);
    }
    if flags & flag::CURVES != 0 {
        let shape = |c: usize, x: f32| match q.f(b + node::CURVES + c) {
            at if at >= 0.0 => curve(q, at as usize, x),
            _ => x,
        };
        o = std::array::from_fn(|c| shape(c, o[c]));
        y = shape(3, y);
    }
    add(o, (y - dot(LUMA, o)) * q.f(b + node::LUM_MIX))
}

/// The contrast curve above 1, from the pivot at 0 to the end of the range at 1,
/// see `tone_curves::contrast`.
fn s_curve(q: Params, b: usize, d: f32, beyond: usize) -> f32 {
    let at = |i: usize| q.f(b + node::S_CURVE + i);
    let (t, h) = (at(0), at(1));
    if d >= 1.0 {
        return 1.0 + at(beyond) * (d - 1.0);
    }
    let (start, width, low, high, from, to) = if d < t {
        (0.0, t, 0.0, h, q.f(b + node::CONTRAST), at(2))
    } else if d < t + 0.25 {
        (t, 0.25, h, h + 0.25, at(2), at(3))
    } else {
        (t + 0.25, 0.75 - t, h + 0.25, 1.0, at(3), at(4))
    };
    let u = (d - start) / width;
    let (rise, from, to) = (high - low, from * width, to * width);
    let y = low + u * (from + u * (3.0 * rise - 2.0 * from - to + u * (from + to - 2.0 * rise)));
    y.min(1.0)
}

fn contrast(q: Params, b: usize, flags: u32, x: f32) -> f32 {
    let pivot = q.f(b + node::PIVOT);
    if flags & flag::S_CURVE == 0 {
        pivot + (x - pivot) * q.f(b + node::CONTRAST)
    } else if x < pivot {
        pivot - pivot * s_curve(q, b, (pivot - x) / pivot, 5)
    } else {
        pivot + (1.0 - pivot) * s_curve(q, b, (x - pivot) / (1.0 - pivot), 6)
    }
}

/// What shadows add to an area of brightness `y`: a power, less in the light.
fn shadows(y: f32, power: f32, end: f32) -> f32 {
    if y >= TONE_WHITE + TONE_FADE {
        0.0
    } else if y <= TONE_WHITE - TONE_FADE {
        (1.0 - y / 2.0) * (y.powf(power) - y)
    } else {
        // Round off the bend at white.
        let t = (y - TONE_WHITE + TONE_FADE) / (2.0 * TONE_FADE);
        end * (1.0 - t) * (1.0 - t * (0.592 - 0.127 * t))
    }
}

/// What highlights add: the same upside down, from black to twice the white.
fn highlights(y: f32, power: f32, end: f32) -> f32 {
    if y <= HIGHLIGHT_LAST {
        y / 2.0 * (2.0 - 2.0 * (1.0 - y / 2.0).powf(power) - y)
    } else {
        end * (2.0 - y).max(0.0) / (2.0 - HIGHLIGHT_LAST)
    }
}

/// Factors of shadows and highlights in black and at [`NEAR_BLACK`], where the power
/// gets steep.
fn blacks([low, high]: [f32; 2], ends: [f32; 2]) -> [f32; 2] {
    [0.25, NEAR_BLACK].map(|y| 1.0 + (shadows(y, low, ends[0]) + highlights(y, high, ends[1])) / y)
}

/// Parameters of [`tones`] for −1 to 1 of shadows, highlights and detail.
pub fn tone_params(shadow: f32, highlight: f32, detail: f32) -> [f32; 7] {
    let powers = [(-0.75 * shadow).exp2(), (1.5 * highlight).exp2()];
    let ends = [
        shadows(TONE_WHITE - TONE_FADE, powers[0], 0.0),
        highlights(HIGHLIGHT_LAST, powers[1], 0.0),
    ];
    let [black, near] = blacks(powers, ends);
    [powers[0], powers[1], ends[0], ends[1], black, near, detail]
}

const TONE_WHITE: f32 = 1.0;
const TONE_FADE: f32 = 1.0 / 16.0;
const HIGHLIGHT_LAST: f32 = 1.875;
const NEAR_BLACK: f32 = 0.004;

/// Shadows, highlights and midtone detail, as in DaVinci Resolve. `area` gives the
/// brightness around a pixel as `a·y + b`. Where it rises, colors are multiplied,
/// where it falls, all channels lose the same: texture never gets flatter. Detail
/// then adds to what sets the pixel apart from its area.
fn tones(q: Params, b: usize, x: Rgb, area: [f32; 2]) -> Rgb {
    let f = |i| q.f(b + i);
    let own = dot(LUMA, x);
    let y = area[0] * own + area[1];
    let ratio = if y < NEAR_BLACK {
        mix(
            f(node::BLACKS),
            f(node::BLACKS + 1),
            (y / NEAR_BLACK).max(0.0),
        )
    } else {
        let low = shadows(y, f(node::SHADOWS), f(node::TONE_ENDS));
        let high = highlights(y, f(node::HIGHLIGHTS), f(node::TONE_ENDS + 1));
        1.0 + (low + high) / y
    };
    let (up, lost) = (ratio.max(1.0), y * (1.0 - ratio.min(1.0)));
    let o = x.map(|v| v * up - lost);
    let now = dot(LUMA, o);
    let more = f(node::DETAIL) * (now * (2.0 - now)).max(0.0) * (own - y);
    o.map(|v| v + more)
}

/// Saturation that grows the less of it there is.
fn color_boost(q: Params, b: usize, x: Rgb) -> Rgb {
    let y = dot(LUMA, x);
    let mean = (x[0] + x[1] + x[2]) / 3.0;
    let off = x.map(|v| v - mean);
    // Distance from the grey axis; one for a pure red.
    let far = (1.5 * dot(off, off)).max(1e-10).sqrt();
    let k = (1.0 + q.f(b + node::BOOST) * far.powf(-0.6)).max(0.0);
    x.map(|v| y + (v - y) * k)
}

#[inline]
fn curve(q: Params, at: usize, x: f32) -> f32 {
    let last = (CURVE_SIZE - 1) as f32;
    let p = x * last;
    // Linear extension past both ends, using the end segments' slopes.
    let i = p.clamp(0.0, last - 1.0) as usize;
    let (a, b) = (q.f(at + i), q.f(at + i + 1));
    a + (b - a) * (p - i as f32)
}

fn soft_clip(q: Params, b: usize, x: Rgb) -> Rgb {
    let at = |i: usize| q.f(b + node::CLIP + i);
    x.map(|c| {
        let v = c - bend(c - at(1), at(3));
        at(0) + bend(v - at(0), at(2))
    })
}

struct Perceived {
    l: f32,
    hue: f32,
    sat: f32,
}

fn perceive(q: Params, b: usize, lin: Rgb) -> Perceived {
    let lms = apply(q.m3(b + node::TO_LMS), lin).map(f32::cbrt);
    let lab = apply(&LMS_TO_LAB, lms);
    let hue = lab[2].atan2(lab[1]) / std::f32::consts::TAU;
    Perceived {
        l: lab[0],
        hue: hue - hue.floor(),
        sat: lab[1].hypot(lab[2]) / lab[0].max(1e-4) * SATURATION_SCALE,
    }
}

#[inline]
fn table(q: Params, at: usize, size: usize, stride: usize, x: f32, k: usize) -> f32 {
    let p = x.clamp(0.0, 1.0) * (size - 1) as f32;
    let i = (p as usize).min(size - 2);
    let (a, b) = (q.f(at + i * stride + k), q.f(at + (i + 1) * stride + k));
    a + (b - a) * (p - i as f32)
}

fn warp(q: Params, at: usize, hue: f32, sat: f32) -> Rgb {
    let h = hue * WARP_HUES as f32;
    let s = sat.clamp(0.0, 1.0) * (WARP_SATS - 1) as f32;
    let (h0, s0) = (h as usize % WARP_HUES, (s as usize).min(WARP_SATS - 2));
    let (th, ts) = (h - h.floor(), s - s0 as f32);
    let h1 = (h0 + 1) % WARP_HUES;
    let cell = |h: usize, s: usize| q.v3(at + (h * WARP_SATS + s) * 3);
    mix3(
        mix3(cell(h0, s0), cell(h1, s0), th),
        mix3(cell(h0, s0 + 1), cell(h1, s0 + 1), th),
        ts,
    )
}

/// Movement and stops that the warper's pins give a color of the plane. Near a pin
/// the others count less and less, so that every pin's color arrives exactly.
fn pinned(q: Params, b: usize, at: [f32; 2], lightness: f32) -> Rgb {
    let first = q.u(b + node::PINS) as usize;
    let (mut sum, mut total, mut left) = ([0.0; 3], 0.0, 1.0);
    for i in 0..q.f(b + node::PIN_COUNT) as usize {
        let p = first + i * PIN;
        let range = q.f(p + 5);
        let d = (at[0] - q.f(p)).hypot(at[1] - q.f(p + 1));
        let near = 1.0 - ramp(range * 0.2, range, d);
        if near <= 0.0 {
            continue;
        }
        let k = near / (1.0 - near).max(1e-4);
        let pivot = q.f(p + 8);
        let above = ramp(pivot - PIN_BLEND, pivot + PIN_BLEND, lightness);
        let tone = mix(q.f(p + 6), q.f(p + 7), above) * k;
        let change = q.v3(p + 2);
        sum = std::array::from_fn(|c| sum[c] + change[c] * tone);
        total += k;
        left *= 1.0 - near;
    }
    sum.map(|v| v / total.max(1e-6) * (1.0 - left))
}

fn axis_warp(q: Params, at: usize, chroma: f32, luma: f32) -> [f32; 2] {
    let last = (AXIS_GRID - 1) as f32;
    let (c, l) = (
        (chroma * 0.5 + 0.5).clamp(0.0, 1.0) * last,
        luma.clamp(0.0, 1.0) * last,
    );
    let (c0, l0) = (
        (c as usize).min(AXIS_GRID - 2),
        (l as usize).min(AXIS_GRID - 2),
    );
    let (tc, tl) = (c - c0 as f32, l - l0 as f32);
    std::array::from_fn(|k| {
        let cell = |c: usize, l: usize| q.f(at + (c * AXIS_GRID + l) * 2 + k);
        mix(
            mix(cell(c0, l0), cell(c0 + 1, l0), tc),
            mix(cell(c0, l0 + 1), cell(c0 + 1, l0 + 1), tc),
            tl,
        )
    })
}

fn perceptual_tools(q: Params, b: usize, x: Rgb) -> Rgb {
    let tf = q.tf(b + node::TF);
    let v = perceive(q, b, decode_rgb(&tf, x));
    let (mut hue, mut sat, mut stops) = (v.hue, v.sat, 0.0);
    // Near-neutral pixels have no reliable hue, so hue-keyed brightness fades.
    let colored = ramp(0.0, 0.08, v.sat);
    if q.f(b + node::HUE_LUT) >= 0.0 {
        let at = q.u(b + node::HUE_LUT) as usize;
        hue += table(q, at, HUE_TABLE, 3, v.hue, 0);
        sat *= table(q, at, HUE_TABLE, 3, v.hue, 1);
        stops += table(q, at, HUE_TABLE, 3, v.hue, 2) * colored;
    }
    if q.f(b + node::LUM_LUT) >= 0.0 {
        sat *= table(
            q,
            q.u(b + node::LUM_LUT) as usize,
            AXIS_TABLE,
            1,
            dot(LUMA, x),
            0,
        );
    }
    if q.f(b + node::SAT_LUT) >= 0.0 {
        let at = q.u(b + node::SAT_LUT) as usize;
        sat *= table(q, at, AXIS_TABLE, 2, v.sat, 0);
        stops += table(q, at, AXIS_TABLE, 2, v.sat, 1);
    }
    let angle = hue * std::f32::consts::TAU;
    let (mut u, mut w) = (sat * angle.cos(), sat * angle.sin());
    if q.f(b + node::WARP) >= 0.0 {
        let hue = hue - hue.floor();
        let d = warp(q, q.u(b + node::WARP) as usize, hue, sat);
        u += d[0];
        w += d[1];
        stops += d[2];
    }
    if q.f(b + node::PIN_COUNT) > 0.0 {
        let d = pinned(q, b, [u, w], v.l);
        u += d[0];
        w += d[1];
        stops += d[2];
    }
    let mut lift = 0.0;
    for i in 0..2 {
        if q.f(b + node::AXIS + i) < 0.0 {
            continue;
        }
        let (cs, sn) = (
            q.f(b + node::AXIS_DIR + i * 2),
            q.f(b + node::AXIS_DIR + i * 2 + 1),
        );
        let d = axis_warp(
            q,
            q.u(b + node::AXIS + i) as usize,
            u * cs + w * sn,
            dot(LUMA, x),
        );
        // Colors far to the side of the axis are of other hues.
        let near = 1.0 - ramp(0.15, 0.5, (w * cs - u * sn).abs());
        u += d[0] * near * cs;
        w += d[0] * near * sn;
        lift += d[1] * near;
    }
    let c = v.l.max(1e-4) / SATURATION_SCALE;
    let k = (stops / 3.0).exp2();
    let lms = apply(&LAB_TO_LMS, [v.l, u * c, w * c]).map(|t| {
        let t = t * k;
        t * t * t
    });
    add(encode_rgb(&tf, apply(q.m3(b + node::FROM_LMS), lms)), lift)
}

/// Length of a color seen as an arrow from black, with luma along the grey axis
/// and the distance from grey across it, and the parts themselves.
#[inline]
fn arrow(x: Rgb) -> (f32, f32, f32) {
    let luma = key_axes(x)[0].max(0.0);
    let mean = (x[0] + x[1] + x[2]) / 3.0;
    let off = x.map(|v| v - mean);
    let across = dot(off, off).sqrt();
    (luma.hypot(across), luma, across)
}

/// How much of the slice reaches a color: a positive `depth` spares dark colors, a
/// negative one bright ones.
fn depth_share(length: f32, depth: f32) -> f32 {
    if depth == 0.0 {
        return 1.0;
    }
    let length = length.min(1.0);
    let far = if depth > 0.0 { length } else { 1.0 - length };
    1.0 - (-((far + 0.05) / depth).powi(2)).exp()
}

/// Turn, deepen and saturate a color by its hue around the grey axis, as DaVinci
/// Resolve does. Saturation is a mix of two ways: holding the largest channel, and
/// turning the color as an arrow toward or away from grey at a constant length.
fn color_slice(q: Params, b: usize, x: Rgb) -> Rgb {
    let turns = (0.5 * 3f32.sqrt() * (x[1] - x[2])).atan2(x[0] - 0.5 * (x[1] + x[2]))
        / std::f32::consts::TAU;
    let at = q.u(b + node::SLICE) as usize;
    let [cs, sn, saturation, density, vibrance] =
        std::array::from_fn(|k| table(q, at, SLICE_TABLE, 5, turns - turns.floor(), k));
    let [density_depth, saturation_depth, turned] = q.v3(b + node::SLICE_MIX);
    let length = arrow(x).0;

    let span = |x: Rgb| {
        let (hi, lo) = (x[0].max(x[1]).max(x[2]), x[0].min(x[1]).min(x[2]));
        (hi, lo, x[0] + x[1] + x[2] - hi - lo)
    };
    let (hi, lo, mid) = span(x);
    let share = depth_share(length, density_depth);
    let depth = share * density * ((hi - mid) + 0.5 * (mid - lo));
    let x = x.map(|c| lo + (c - lo) * (1.0 + share * (vibrance - 1.0)));
    let (own, side) = ((1.0 + 2.0 * cs) / 3.0, (1.0 - cs) / 3.0);
    let lean = sn / 3f32.sqrt();
    let x: Rgb = std::array::from_fn(|c| {
        own * x[c] + (side - lean) * x[(c + 1) % 3] + (side + lean) * x[(c + 2) % 3] - depth
    });
    if (saturation - 1.0).abs() < 1e-5 {
        return x;
    }

    let (hi, lo, _) = span(x);
    let mut more = (saturation - 1.0) * depth_share(length, saturation_depth);
    if more > 0.0 {
        // Pure colors have no room left.
        more *= 1.5 * (1.0 - ((hi - lo) / hi.max(1e-6)).clamp(0.0, 1.0));
    }
    let k = 1.0 + more;
    let seen = x.map(|c| c.max(0.0));
    let (length, luma, across) = arrow(seen);
    let angle = k * across.atan2(luma.max(1e-9));
    let (grey, color) = (
        length * angle.cos(),
        length * angle.sin() / across.max(1e-9),
    );
    std::array::from_fn(|c| {
        let held = hi + k * (x[c] - hi);
        mix(held, grey + color * (seen[c] - luma), turned)
    })
}

/// Half the width in lightness over which a pin's tonal ranges meet.
const PIN_BLEND: f32 = 0.2;

/// How far beside the screen's hue a color may lean towards it: 32 degrees off,
/// which leaves yellow and skin alone in front of a green screen.
const SPILL_SLOPE: f32 = 1.6;

fn despill(q: Params, b: usize, x: Rgb) -> Rgb {
    let tf = q.tf(b + node::TF);
    let lms = apply(q.m3(b + node::TO_LMS), decode_rgb(&tf, x)).map(f32::cbrt);
    let [l, u, w] = apply(&LMS_TO_LAB, lms);
    let [cs, sn, amount] = q.v3(b + node::DESPILL);
    let along = u * cs + w * sn;
    let beside = (w * cs - u * sn).abs();
    let extra = (along - beside * SPILL_SLOPE).max(0.0) * amount;
    if extra == 0.0 {
        return x;
    }
    let lms = apply(&LAB_TO_LMS, [l, u - extra * cs, w - extra * sn]).map(|t| t * t * t);
    encode_rgb(&tf, apply(q.m3(b + node::FROM_LMS), lms))
}

/// Below this lightness, saturation is mostly noise.
pub const EVEN_DARK: f32 = 0.05;

/// Bring a color closer to another. Saturation is chroma by lightness, which the
/// shading of a thing does not change.
fn even_out(q: Params, b: usize, x: Rgb) -> Rgb {
    let tf = q.tf(b + node::TF);
    let lms = apply(q.m3(b + node::TO_LMS), decode_rgb(&tf, x)).map(f32::cbrt);
    let [l, u, w] = apply(&LMS_TO_LAB, lms);
    let (cs, sn) = (q.f(b + node::EVEN), q.f(b + node::EVEN + 1));
    let [hue, saturation, lightness] = q.v3(b + node::EVEN_SHARE);
    let angle = (w * cs - u * sn).atan2(u * cs + w * sn);
    let s = u.hypot(w) / l.max(EVEN_DARK);
    // Hues that are not alike stay. A grey has no hue, so it takes that of the target.
    let alike = 1.0 - ramp(1.5, 2.3, angle.abs());
    let colored = s / (s + 0.02 * saturation + 1e-9);
    let (sin, cos) = (angle * (1.0 - hue * alike) * colored).sin_cos();
    let l = mix(l, q.f(b + node::EVEN_L), lightness);
    let c = mix(s, q.f(b + node::EVEN_S), saturation) * l.max(EVEN_DARK);
    let lab = [l, c * (cs * cos - sn * sin), c * (sn * cos + cs * sin)];
    let lms = apply(&LAB_TO_LMS, lab).map(|t| t * t * t);
    encode_rgb(&tf, apply(q.m3(b + node::FROM_LMS), lms))
}

fn before_tone(q: Params, b: usize, flags: u32, x: Rgb) -> Rgb {
    let mut o = x;
    if flags & flag::DESPILL != 0 {
        o = despill(q, b, o);
    }
    if q.f(b + node::EVEN_L) > 0.0 {
        o = even_out(q, b, o);
    }
    if flags & flag::WHITE != 0 {
        let tf = q.tf(b + node::TF);
        o = encode_rgb(&tf, apply(q.m3(b + node::WHITE), decode_rgb(&tf, o)));
    }
    o
}

/// The luminance that shadows, highlights and detail go by.
pub fn tone_level(q: Params, b: usize, x: Rgb) -> f32 {
    let flags = q.u(b + node::FLAGS);
    dot(LUMA, before_tone(q, b, flags, to_node_space(q, b, x)))
}

/// Every pixel is an area of its own.
const ALONE: [f32; 2] = [1.0, 0.0];

/// All per-pixel tools of a node, in and out of the node's space.
pub fn grade(q: Params, b: usize, x: Rgb, area: [f32; 2]) -> Rgb {
    let flags = q.u(b + node::FLAGS);
    let mut o = before_tone(q, b, flags, x);
    if flags & flag::TONE != 0 {
        o = tones(q, b, o, area);
    }
    if flags & flag::BOOST != 0 {
        o = color_boost(q, b, o);
    }
    if flags & flag::HDR != 0 {
        let tf = q.tf(b + node::TF);
        o = encode_rgb(&tf, hdr_wheels(q, b, decode_rgb(&tf, o)));
    }
    if flags & (flag::PRIMARY | flag::CONTRAST | flag::CURVES) != 0 {
        o = primaries(q, b, flags, o);
    }
    if flags & flag::LOG_WHEELS != 0 {
        o = std::array::from_fn(|c| curve(q, q.u(b + node::LOG + c) as usize, o[c]));
    }
    if flags & flag::SATURATION != 0 {
        o = apply(q.m3(b + node::SATURATION), o);
    }
    if flags & flag::MIXER != 0 {
        let m = apply(q.m3(b + node::MIXER), o);
        o = if flags & flag::PRESERVE_LUM != 0 {
            add(m, dot(LUMA, o) - dot(LUMA, m))
        } else {
            m
        };
    }
    if flags & flag::SLICE != 0 {
        o = color_slice(q, b, o);
    }
    if flags & flag::PERCEPTUAL != 0 {
        o = perceptual_tools(q, b, o);
    }
    if flags & flag::SOFT_CLIP != 0 {
        o = soft_clip(q, b, o);
    }
    o
}

// ── Key ─────────────────────────────────────────────────────────────────────

/// Rises over `soft`, half way up at zero.
#[inline]
fn edge(d: f32, soft: f32) -> f32 {
    ramp(-soft * 0.5, soft * 0.5, d)
}

/// Between edges: where the selection starts, is full, begins to fade and ends.
#[inline]
fn band(q: Params, at: usize, x: f32) -> f32 {
    ramp(q.f(at), q.f(at + 1), x) * (1.0 - ramp(q.f(at + 2), q.f(at + 3), x))
}

/// How far a point is from a straight line between two others.
pub fn segment_distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let (pa, ba) = ([p[0] - a[0], p[1] - a[1]], [b[0] - a[0], b[1] - a[1]]);
    let along = pa[0] * ba[0] + pa[1] * ba[1];
    let h = (along / (ba[0] * ba[0] + ba[1] * ba[1]).max(1e-9)).clamp(0.0, 1.0);
    (pa[0] - ba[0] * h).hypot(pa[1] - ba[1] * h)
}

/// 1 up to `reach`, then straight down to 0 over `soft`.
fn falloff(d: f32, reach: f32, soft: f32) -> f32 {
    (1.0 - (d - reach) / soft.max(1e-4)).clamp(0.0, 1.0)
}

/// How near a color is to a stroke of the 3D key, luminance aside.
fn near_stroke(q: Params, b: usize, at: usize, p: [f32; 2]) -> f32 {
    let (points, n) = (q.u(at + stroke::POINTS), q.u(at + stroke::COUNT));
    // Everything inside the outline is as good as a sample.
    let distance = |p| polygon_distance(q, points as usize, n as usize, p).max(0.0);
    let (reach, soft) = (q.f(at + stroke::NEAR), q.f(at + stroke::NEAR + 1));
    let steps = q.f(b + node::Q_STEPS);
    let d = distance(p);
    if steps == 0.0 {
        return falloff(d, reach, soft);
    }
    let full = q.f(b + node::Q_FULL);
    if d > full.max(reach + soft) + 1.5 / steps {
        return 0.0;
    }
    // Between the entries of a table.
    let cell = p.map(|v| (v * steps).floor());
    let part: [f32; 2] = std::array::from_fn(|k| p[k] * steps - cell[k]);
    let entry = |i: f32, j: f32| {
        let d = distance([(cell[0] + i) / steps, (cell[1] + j) / steps]);
        if d <= full {
            1.0
        } else {
            falloff(d, reach, soft)
        }
    };
    let row = |j| entry(0.0, j) + (entry(1.0, j) - entry(0.0, j)) * part[0];
    row(0.0) + (row(1.0) - row(0.0)) * part[1]
}

/// Raw qualifier matte of a node-space color.
pub fn qualify(q: Params, b: usize, x: Rgb) -> f32 {
    let mode = q.u(b + node::Q_MODE);
    if mode == 1 {
        return (0..3)
            .map(|c| band(q, b + node::Q_RGB + c * 4, x[c]))
            .fold(1.0, f32::min);
    }
    let p = key_axes(x);
    let lum = band(q, b + node::Q_LUM, p[0]);
    if mode == 2 {
        return lum;
    }
    if mode == 0 {
        let saturation = p[1].hypot(p[2]);
        let color = band(q, b + node::Q_SAT, saturation);
        // What is left of a grey after rounding has no hue.
        let turns = if saturation > 1e-6 {
            p[2].atan2(p[1]) / std::f32::consts::TAU
        } else {
            0.0
        };
        let d = (turns - q.f(b + node::Q_CENTER) + 2.5).fract() - 0.5;
        return lum.min(color * band(q, b + node::Q_HUE, d));
    }
    let first = q.u(b + node::Q_STROKES) as usize;
    let mut k = 0.0f32;
    for i in 0..q.u(b + node::Q_COUNT) as usize {
        let at = first + i * stroke::LEN;
        let [middle, reach, below, above] = q.v4(at + stroke::LUM);
        let soft = if p[0] < middle { below } else { above };
        let lum = falloff((p[0] - middle).abs(), reach, soft);
        let lum = lum + q.f(b + node::Q_ROUND) * lum * lum * (1.0 - lum);
        let near = near_stroke(q, b, at, [p[1], p[2]]) * lum;
        k = if q.f(at + stroke::SUBTRACT) != 0.0 {
            k.min(1.0 - near)
        } else {
            k.max(near)
        };
    }
    k
}

/// The matte within its black and white point.
pub fn clip_matte(q: Params, b: usize, k: f32) -> f32 {
    let at = b + node::Q_LEVELS;
    let (black, white) = (q.f(at), q.f(at + 1));
    ((k - black) / (white - black).max(1e-4)).clamp(0.0, 1.0)
}

/// Weaken or strengthen a matte by the brightness of the picture `x`. Same formula
/// as DaVinci Resolve.
pub fn tone_matte(q: Params, b: usize, k: f32, x: Rgb) -> f32 {
    let [low, mid, high] = q.v3(b + node::Q_TONE);
    if low == 0.0 && mid == 0.0 && high == 0.0 {
        return k;
    }
    let y = dot(LUMA, x).clamp(0.0, 1.0);
    let rest = 1.0 - y;
    let more = 4.0 * (low * rest * rest * rest + 3.0 * mid * y * rest + high * y * y * y);
    (k * (1.0 + more)).clamp(0.0, 1.0)
}

/// Move the edge of a blurred matte.
pub fn finish_matte(q: Params, b: usize, k: f32) -> f32 {
    let edge = q.f(b + node::Q_IN_OUT);
    ((k - (-edge).max(0.0)) / (1.0 - edge.abs()).max(1e-4)).clamp(0.0, 1.0)
}

fn polygon_distance(q: Params, at: usize, n: usize, p: [f32; 2]) -> f32 {
    let point = |i: usize| [q.f(at + i * 2), q.f(at + i * 2 + 1)];
    let mut d = 1e9f32;
    let mut inside = false;
    let mut b = point(n - 1);
    for i in 0..n {
        let a = point(i);
        let (e, w) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
        let h =
            ((w[0] * e[0] + w[1] * e[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-12)).clamp(0.0, 1.0);
        let v = [w[0] - e[0] * h, w[1] - e[1] * h];
        d = d.min(v[0] * v[0] + v[1] * v[1]);
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
        b = a;
    }
    if inside { -d.sqrt() } else { d.sqrt() }
}

fn window_mask(q: Params, w: usize, s: Site) -> f32 {
    let px = 1.0 / s.height;
    let (x, y) = (
        s.x * px - q.f(w + window::CENTER),
        s.y * px - q.f(w + window::CENTER + 1),
    );
    let (cs, sn) = (q.f(w + window::COS), q.f(w + window::SIN));
    let (mut u, mut v) = (x * cs + y * sn, y * cs - x * sn);
    // How much of the window a pixel covers along its axes.
    let mut fine = [px; 2];
    let mut seen = 1.0;
    if q.f(w + window::BENT) != 0.0 {
        let m = q.m3(w + window::PLANE);
        let far = m[6] * x + m[7] * y + m[8];
        // Nothing lies behind the horizon.
        seen = if far > 1e-4 { 1.0 } else { 0.0 };
        let far = far.max(1e-4);
        u = (m[0] * x + m[1] * y + m[2]) / far;
        v = (m[3] * x + m[4] * y + m[5]) / far;
        fine = [(0, u), (3, v)]
            .map(|(r, at)| px * (m[r] - at * m[6]).hypot(m[r + 1] - at * m[7]) / far);
    }
    let (sx, sy) = (q.f(w + window::SIZE), q.f(w + window::SIZE + 1));
    let across = [fine[0], fine[0], fine[1], fine[1]];
    let soft = |i: usize| q.f(w + window::SOFT + i).max(across[i]);
    let [round, inner] = [0, 1].map(|i| q.f(w + window::SOFT + i).max(fine[0].max(fine[1])));
    let m = match q.u(w + window::KIND) {
        0 => {
            edge(u + sx, soft(0))
                * edge(sx - u, soft(1))
                * edge(v + sy, soft(2))
                * edge(sy - v, soft(3))
        }
        1 => {
            // Distance from the center in units of the radius. The center is always
            // fully selected, however soft the edge.
            let r = (u / sx).hypot(v / sy);
            let half = round * 0.5 / sx.min(sy);
            1.0 - ramp((1.0 - half).max(0.0), 1.0 + half, r)
        }
        2 => {
            let bound = |i: usize| q.f(w + window::BOUNDS + i);
            if u < bound(0) || v < bound(1) || u > bound(2) || v > bound(3) {
                0.0
            } else {
                let d = polygon_distance(
                    q,
                    q.u(w + window::POINTS) as usize,
                    q.u(w + window::COUNT) as usize,
                    [u, v],
                );
                let side = if d > 0.0 { round } else { inner };
                1.0 - edge(d, side)
            }
        }
        _ => edge(v, round),
    } * seen;
    let m = if q.f(w + window::INVERT) != 0.0 {
        1.0 - m
    } else {
        m
    };
    m * q.f(w + window::OPACITY)
}

/// Two selections as one. The larger value wins, and where the values are close
/// the change between them is rounded off, so soft edges meet without a crease.
/// Nothing with nothing stays 0. Everything with something can exceed 1, which
/// counts until all selections are joined.
fn join_masks(a: f32, b: f32) -> f32 {
    let near = (0.5 - (a - b).abs()).max(0.0);
    (a.max(b) + 0.5 * near * near - 0.125) * (8.0 / 7.0)
}

/// The part that two selections share.
fn limit_mask(a: f32, b: f32) -> f32 {
    1.0 - join_masks(1.0 - a, 1.0 - b)
}

/// A key after its gain, offset and inversion.
pub fn adjust_key(k: f32, gain: f32, offset: f32, invert: bool) -> f32 {
    let k = (k * gain + offset).clamp(0.0, 1.0);
    if invert { 1.0 - k } else { k }
}

/// The keys `a` and `b` as one. `mode` 0 multiplies them, 1 adds the second to the
/// first, 2 does so where `a` is the first of a key mixer, 3 keeps what they share, and
/// 4 adds the first to the second, where that is the only connected key.
pub fn mix_keys(mode: u32, a: f32, b: f32) -> f32 {
    match mode {
        0 => a * b,
        1 => join_masks(a, b).clamp(0.0, 1.0),
        3 => limit_mask(a, b).clamp(0.0, 1.0),
        4 => join_masks(join_masks(b, 0.0), a).clamp(0.0, 1.0),
        _ => join_masks(join_masks(a, 0.0), b).clamp(0.0, 1.0),
    }
}

pub fn windows(q: Params, b: usize, s: Site) -> f32 {
    let n = q.u(b + node::WINDOW_COUNT) as usize;
    if n == 0 {
        return 1.0;
    }
    let first = q.u(b + node::WINDOWS) as usize;
    let mut m = window_mask(q, first, s);
    if q.u(first + window::MODE) == 1 {
        m = 1.0 - m;
    }
    for i in 1..n {
        let w = first + i * window::LEN;
        let k = window_mask(q, w, s);
        m = match q.u(w + window::MODE) {
            0 => join_masks(m, k),
            1 => 1.0 - join_masks(1.0 - m, k),
            _ => limit_mask(m, k),
        };
    }
    m
}

/// The node's final key. `matte` replaces the qualifier when it was already
/// cleaned up by spatial passes; `external` is the connected node's key, or else what
/// the node's own masks select. The rules are those of DaVinci Resolve.
pub fn key(q: Params, b: usize, x: Rgb, s: Site, matte: Option<f32>, external: f32) -> f32 {
    let flags = q.u(b + node::FLAGS);
    if flags & flag::KEYED == 0 {
        return 1.0;
    }
    let adjusted = |k: f32, at: usize| {
        let [gain, offset, invert] = q.v3(b + at);
        adjust_key(k, gain, offset, invert != 0.0)
    };
    let windowed = q.u(b + node::WINDOW_COUNT) > 0;
    let masked = flags & flag::MASKED != 0;
    // The node's own mask joins the others as a connected key does.
    let linked = flags & flag::LINKED != 0 || masked && (windowed || flags & flag::QUALIFIER != 0);
    let qualified = flags & flag::QUALIFIER != 0;
    let mut k = windows(q, b, s);
    if qualified || linked {
        let matte = if qualified {
            let raw =
                matte.unwrap_or_else(|| tone_matte(q, b, clip_matte(q, b, qualify(q, b, x)), x));
            adjusted(finish_matte(q, b, raw), node::KEY_QUALIFIER)
        } else {
            0.0
        };
        let input = if masked {
            external
        } else {
            adjusted(external, node::KEY_INPUT)
        };
        // The first selection is joined with nothing, which bends it a little. Only a
        // qualifier alone, as it comes, is taken without that.
        let first = if windowed {
            k
        } else if linked {
            input
        } else {
            matte
        };
        let plain = q.v3(b + node::KEY_QUALIFIER) == [1.0, 0.0, 0.0] && q.u(b + node::Q_MODE) != 2;
        k = if windowed || linked || !plain {
            join_masks(first, 0.0)
        } else {
            first
        };
        // What adds comes before what limits.
        let matte_left = qualified && (windowed || linked);
        let input_left = linked && windowed;
        let matte_adds = q.f(b + node::KEY_QUALIFIER + 3) != 0.0;
        let input_adds = !masked && q.f(b + node::KEY_INPUT + 3) != 0.0;
        if matte_left && matte_adds {
            k = join_masks(k, matte);
        }
        if input_left && input_adds {
            k = join_masks(k, input);
        }
        if matte_left && !matte_adds {
            k = limit_mask(k, matte);
        }
        if input_left && !input_adds {
            k = limit_mask(k, input);
        }
    }
    k = k.clamp(0.0, 1.0);
    if !linked {
        k *= external;
    }
    adjusted(k, node::KEY_OUTPUT)
}

// ── Node output ─────────────────────────────────────────────────────────────

/// PCG hash of a lattice point; integer arithmetic so both renderers agree.
pub(super) fn hash3(x: i32, y: i32, seed: u32) -> Rgb {
    let (mut a, mut b, mut c) = (
        (x as u32)
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223),
        (y as u32)
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223),
        seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
    );
    for _ in 0..2 {
        a = a.wrapping_add(b.wrapping_mul(c));
        b = b.wrapping_add(c.wrapping_mul(a));
        c = c.wrapping_add(a.wrapping_mul(b));
        a ^= a >> 16;
        b ^= b >> 16;
        c ^= c >> 16;
    }
    [a, b, c].map(|v| (v >> 8) as f32 / 16_777_216.0 - 0.5)
}

/// Uneven values from -0.5 to 0.5 with one wave per step. The first coordinate repeats after
/// `around` steps, unless that is 0.
pub(super) fn cloud_layer(p: [f32; 3], around: i32, seed: u32) -> f32 {
    let cell = p.map(f32::floor);
    let t: [f32; 3] = std::array::from_fn(|i| {
        let t = p[i] - cell[i];
        t * t * (3.0 - 2.0 * t)
    });
    let [x, y, z] = cell.map(|c| c as i32);
    let at = |dx: i32, dy: i32, dz: i32| {
        let x = if around > 0 {
            (x + dx).rem_euclid(around)
        } else {
            x + dx
        };
        hash3(x, y + dy, (z + dz) as u32 ^ seed)[0]
    };
    let row = |dy, dz| mix(at(0, dy, dz), at(1, dy, dz), t[0]);
    let sheet = |dz| mix(row(0, dz), row(1, dz), t[1]);
    mix(sheet(0), sheet(1), t[2])
}

/// Uneven haze, 0..1, that changes with the third coordinate. See [`cloud_layer`].
pub(super) fn clouds(p: [f32; 3], around: i32) -> f32 {
    let coarse = cloud_layer(p, around, 0x5bd1_0000);
    let fine = cloud_layer(p.map(|v| v * 2.0), around * 2, 0x2f7a_0000);
    (0.5 + 1.4 * coarse + 0.7 * fine).clamp(0.0, 1.0)
}

pub(super) fn flare_place(q: Params, list: usize) -> [f32; 2] {
    [q.f(list + flare::PLACE), q.f(list + flare::PLACE + 1)]
}

/// The light of a lens flare at a pixel.
pub(super) fn flare(q: Params, list: usize, at: [f32; 2], height: f32) -> Rgb {
    let f = |i: usize| q.f(list + i);
    let rgb3 = |i: usize| [f(i), f(i + 1), f(i + 2)];
    let place = flare_place(q, list);
    let d = [(at[0] - place[0]) / f(flare::STRETCH), at[1] - place[1]];
    let r = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-3);
    let turn = f(flare::TURN);
    let square = |v: f32| v * v;

    let mut white = f(flare::GLARE) / (1.0 + square(2.0 * r / height));
    white += f(flare::SPOT) * square(1.0 / (1.0 + square(r / f(flare::SPOT_SIZE))));
    if f(flare::STAR) > 0.0 {
        let rays = f(flare::RAYS);
        let step = std::f32::consts::TAU / rays;
        let a = d[1].atan2(d[0]) - turn;
        let i = (a / step + 0.5).floor();
        let off = a - i * step;
        let index = (i as i32).rem_euclid(rays as i32);
        let longest = f(flare::STAR_SIZE);
        let long = longest * (1.0 - f(flare::UNEVEN) * (hash3(index, 7, 3)[0] + 0.5));
        let width = 0.6 + 0.006 * longest + 0.012 * r;
        let beam = (-square(r * off.sin() / width)).exp() * (-3.0 * r / long.max(1.0)).exp();
        white += f(flare::STAR) * beam;
    }
    let mut sum = rgb3(flare::COLOR).map(|c| c * white);
    let streak = rgb3(flare::STREAK);
    if streak[0] + streak[1] + streak[2] > 0.0 {
        let thin = 0.6 + 0.0015 * height;
        let [x, y] = [(at[0] - place[0]).abs(), (at[1] - place[1]).abs()];
        let line = (-square(y / thin)).exp() + 0.15 * (-y / (6.0 * thin)).exp();
        let k = line * (-3.0 * x / f(flare::STREAK_SIZE)).exp();
        sum = std::array::from_fn(|c| sum[c] + streak[c] * k);
    }
    let smooth = |t: f32| {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let tint = rgb3(flare::COLOR);
    for i in 0..f(flare::COUNT) as usize {
        let g = flare::LEN + i * ghost::LEN;
        let radius = f(g + ghost::RADIUS);
        let e = [
            (at[0] - f(g + ghost::PLACE)) / radius / f(flare::STRETCH),
            (at[1] - f(g + ghost::PLACE + 1)) / radius,
        ];
        let own = (e[0] * e[0] + e[1] * e[1]).sqrt();
        if own > 1.5 {
            continue;
        }
        let mut far = own;
        let mut k = 1.0;
        let angle = e[1].atan2(if own > 1e-4 { e[0] } else { 1.0 });
        match f(g + ghost::SHAPE) as u32 {
            1 => {
                let half = std::f32::consts::PI / f(flare::BLADES);
                let a = angle - turn;
                let a = a - (a / (2.0 * half)).floor() * 2.0 * half - half;
                far *= a.cos() / half.cos();
            }
            2 => {
                let u = (angle / std::f32::consts::TAU + 0.5) * 90.0;
                k = square(clouds([u, own, 0.0], 90));
            }
            _ => {}
        }
        let [middle, edge, soft, rainbow, cut] = std::array::from_fn(|i| f(g + ghost::MIDDLE + i));
        let soft = soft.max(1.5 / radius);
        if cut != 0.0 {
            let m = [
                e[0] - f(flare::WAY) * cut * 1.5,
                e[1] - f(flare::WAY + 1) * cut * 1.5,
            ];
            let m = (m[0] * m[0] + m[1] * m[1]).sqrt();
            k *= smooth((1.0 - m) / soft.max(0.2));
        }
        for c in 0..3 {
            let far = far / (1.0 + rainbow * 0.15 * (c as f32 - 1.0));
            let body = middle + (edge - middle) * square(far.min(1.0)) * far.min(1.0);
            sum[c] += tint[c] * f(g + ghost::COLOR + c) * body * k * smooth((1.0 - far) / soft);
        }
    }
    sum
}

fn grain(q: Params, b: usize, x: Rgb, s: Site) -> Rgb {
    let cell = (q.f(b + node::GRAIN_SIZE) * s.height).max(1.0);
    let (u, v) = (s.x / cell, s.y / cell);
    let (i, j) = (u.floor(), v.floor());
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let (tu, tv) = (smooth(u - i), smooth(v - j));
    let seed = q.u(b + node::GRAIN_SEED);
    let at = |dx: i32, dy: i32| hash3(i as i32 + dx, j as i32 + dy, seed);
    let n = mix3(
        mix3(at(0, 0), at(1, 0), tu),
        mix3(at(0, 1), at(1, 1), tu),
        tv,
    );
    let grey = (n[0] + n[1] + n[2]) / 3.0;
    let y = dot(LUMA, x).clamp(0.0, 1.0);
    let k = q.f(b + node::GRAIN) * (0.25 + 3.0 * y * (1.0 - y));
    let sat = q.f(b + node::GRAIN_SAT);
    std::array::from_fn(|c| x[c] + k * mix(grey, n[c], sat))
}

fn node_lut(q: Params, b: usize, x: Rgb) -> Rgb {
    let (lo, scale) = (q.v3(b + node::LUT_MIN), q.v3(b + node::LUT_SCALE));
    let p: Rgb = std::array::from_fn(|c| (x[c] - lo[c]) * scale[c]);
    let (at, n) = (
        q.u(b + node::LUT) as usize,
        q.u(b + node::LUT_SIZE) as usize,
    );
    let read = |i: usize| {
        [
            q.luts[at + i * 3],
            q.luts[at + i * 3 + 1],
            q.luts[at + i * 3 + 2],
        ]
    };
    let y = if q.u(b + node::LUT_KIND) == 0 {
        crate::lut::sample_1d(read, n, p)
    } else {
        crate::lut::sample_3d(read, n, p)
    };
    mix3(x, y, q.f(b + node::LUT_MIX))
}

/// See [`crate::grade::FilmLook`]. `m` is its block.
/// What the film look does to skin, at full strength each way, in the logarithmic space
/// of the timeline. As measured with a chart of hues in DaVinci Resolve's Film Look
/// Creator: about a third of a stop, and half a stop in blue.
const ROSY: Rgb = [0.024, 0.025, 0.029];
const GOLDEN: Rgb = [0.016, 0.013, 0.019];

fn film_skin(x: Rgb, amount: f32) -> Rgb {
    let [r, g, b] = x;
    let range = r - b;
    if amount == 0.0 || range <= 0.0 || g >= r || g <= b {
        return x;
    }
    // From red over skin, at 36 degrees, to before yellow.
    let hue = (g - b) / range;
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let near = smooth((hue / 0.6).min(1.0)) * smooth(((0.9 - hue) / 0.3).clamp(0.0, 1.0));
    let share = amount * near * (range / 0.09).min(1.0);
    let way = if amount > 0.0 { ROSY } else { GOLDEN };
    std::array::from_fn(|c| x[c] + share * way[c])
}

fn film_look(q: Params, b: usize, m: usize, x: Rgb, s: Site) -> Rgb {
    let mut o = x;
    let stops = q.f(m + film::VIGNETTE);
    let mut light = q.f(m + film::LIGHT);
    if stops != 0.0 {
        // 1 in the corners, whatever the shape of the picture.
        let u = 2.0 * s.x / (s.height * q.f(m + film::ASPECT)) - 1.0;
        let v = 2.0 * s.y / s.height - 1.0;
        let from = q.f(m + film::FROM);
        let far = ((u * u + v * v) * 0.5).sqrt();
        let t = ((far - from) / (1.0 - from)).clamp(0.0, 1.0);
        light *= (-stops * t * t * (3.0 - 2.0 * t)).exp2();
    }
    if light != 1.0 {
        let tf = q.tf(b + node::TF);
        o = encode_rgb(&tf, decode_rgb(&tf, o).map(|v| v * light));
    }
    o = film_skin(o, q.f(m + film::SKIN));
    // More dye takes light from the weaker channels; strong colors have most of it.
    let rich = q.f(m + film::RICHNESS);
    let top = o[0].max(o[1]).max(o[2]);
    o = o.map(|v| {
        let gap = top - v;
        top - gap * (1.0 + rich * (-3.0 * gap).exp())
    });
    let (black, pivot) = (q.f(m + film::BLACK), q.f(m + film::PIVOT));
    let silver = q.f(m + film::BLEACH);
    let y = dot(LUMA, o);
    o = o.map(|v| mix(v, y, 0.6 * silver) + 0.5 * silver * (y - pivot));
    let y = dot(LUMA, o);
    let side = if y < pivot {
        ((pivot - y) / (pivot - black)).min(1.0)
    } else {
        ((y - pivot) / (1.0 - pivot)).min(1.0)
    };
    let tint = q.v3(if y < pivot {
        m + film::SHADOWS
    } else {
        m + film::HIGHLIGHTS
    });
    let share = side * (2.0 - side);
    let fade = 0.6 * q.f(m + film::FADE) * (pivot - black);
    std::array::from_fn(|c| {
        let v = o[c] + tint[c] * share;
        let low = 1.0 - ((v - black) / (pivot - black)).clamp(0.0, 1.0);
        v + fade * low * low.sqrt()
    })
}

/// Film look, grain, color space transform and LUT, and without a transform the return to the
/// timeline's space.
fn finish(q: Params, b: usize, graded: Rgb, s: Site) -> Rgb {
    let flags = q.u(b + node::FLAGS);
    let mut o = graded;
    let look = q.u(b + node::FILM) as usize;
    if look != 0 {
        o = film_look(q, b, look, o, s);
    }
    if flags & flag::GRAIN != 0 {
        o = grain(q, b, o, s);
    }
    let transform = q.u(b + node::TRANSFORM) as usize;
    if transform != 0 {
        o = output_transform(q, transform, o);
    }
    if flags & flag::LUT != 0 {
        o = node_lut(q, b, o);
    }
    if transform != 0 {
        return o;
    }
    from_node_space(q, b, o)
}

/// A node without spatial tools: timeline signal in, signal and key out.
/// `top` blended over `base`; `mode` indexes `BlendMode::ALL`. The formulas are
/// DaVinci Resolve's, also for values outside 0 to 1.
pub fn blend(mode: u32, base: Rgb, top: Rgb) -> Rgb {
    let each = |f: fn(f32, f32) -> f32| std::array::from_fn(|c| f(base[c], top[c]));
    let hard = |b: f32, t: f32| {
        if t < 0.5 {
            2.0 * b * t
        } else {
            1.0 - 2.0 * (1.0 - b) * (1.0 - t)
        }
    };
    let ratio = |a: f32, b: f32| a / b.abs().max(1e-6).copysign(b);
    let sum = |c: Rgb| c[0] + c[1] + c[2];
    // The color of one over the brightness of the other, both as YIQ.
    let recolor = |color: Rgb, light: Rgb| {
        let i = dot([0.596, -0.274, -0.322], color);
        let q = dot([0.212, -0.523, 0.311], color);
        let y = dot(LUMA_601, light);
        [
            y + 0.956 * i + 0.621 * q,
            y - 0.272 * i - 0.647 * q,
            y - 1.105 * i + 1.702 * q,
        ]
    };
    // `color` as far from grey as `strong`, at the base's luminance.
    let strength = |color: Rgb, strong: Rgb| {
        let far = |c: Rgb| {
            let mean = sum(c) / 3.0;
            let off = c.map(|v| v - mean);
            dot(off, off).sqrt()
        };
        let (y, own) = (dot(LUMA, base), dot(LUMA, color));
        // What is left of a grey after rounding has no hue to strengthen.
        let own_far = far(color);
        let k = if own_far > 1e-5 {
            far(strong) / own_far
        } else {
            0.0
        };
        color.map(|v| y + (v - own) * k)
    };
    let dodge = |b: f32, t: f32| if t < 1.0 { ratio(b, 1.0 - t) } else { 1.0 };
    let burn = |b: f32, t: f32| {
        if t > 0.0 {
            1.0 - ratio(1.0 - b, t)
        } else {
            0.0
        }
    };
    // Base `b`, top `t`; positions in `BlendMode::ALL`.
    match mode {
        1 => each(|b, t| b + t),
        2 => each(|b, t| b - t),
        3 => each(|b, t| b * t),
        4 => each(ratio),
        5 => each(|b, t| 1.0 - (1.0 - b) * (1.0 - t)),
        6 => std::array::from_fn(|c| hard(top[c], base[c])),
        7 => each(|b, t| {
            if t <= 0.5 {
                b - (1.0 - 2.0 * t) * b * (1.0 - b)
            } else if b <= 0.25 {
                b + (2.0 * t - 1.0) * (((16.0 * b - 12.0) * b + 4.0) * b - b)
            } else {
                b + (2.0 * t - 1.0) * (b.sqrt() - b)
            }
        }),
        8 => std::array::from_fn(|c| hard(base[c], top[c])),
        9 => each(|b, t| b + 2.0 * t - 1.0),
        10 => std::array::from_fn(|c| {
            let (b, t) = (base[c], top[c]);
            if t <= 0.5 {
                burn(b, 2.0 * t)
            } else {
                dodge(b, 2.0 * t - 1.0)
            }
        }),
        11 => each(|b, t| {
            if t <= 0.5 {
                b.min(2.0 * t)
            } else {
                b.max(2.0 * t - 1.0)
            }
        }),
        12 => each(|b, t| if b + t >= 1.0 { 1.0 } else { 0.0 }),
        13 => std::array::from_fn(|c| dodge(base[c], top[c])),
        14 => std::array::from_fn(|c| burn(base[c], top[c])),
        15 => each(|b, t| (b + t - 1.0).max(0.0)),
        16 => each(f32::min),
        17 => each(f32::max),
        18 => {
            if sum(base) < sum(top) {
                base
            } else {
                top
            }
        }
        19 => {
            if sum(base) > sum(top) {
                base
            } else {
                top
            }
        }
        20 => each(|b, t| (b - t).abs()),
        21 => each(|b, t| b + t - 2.0 * b * t),
        22 => strength(top, base),
        23 => strength(base, top),
        24 => recolor(top, base),
        25 => recolor(base, top),
        _ => top,
    }
}

/// Put a node's result over what came in.
fn join(q: Params, b: usize, x: Rgb, o: Rgb, k: f32) -> Rgb {
    let (o, k) = shares(q, b, x, o, k);
    std::array::from_fn(|c| mix(x[c], o[c], k[c]))
}

/// What a node with the result `o` puts over its input `x`, and how much of it.
pub(super) fn shares(q: Params, b: usize, x: Rgb, o: Rgb, k: f32) -> (Rgb, Rgb) {
    if q.u(b + node::FLAGS) & flag::JOIN == 0 {
        return (o, [k; 3]);
    }
    let o = blend(q.u(b + node::BLEND), x, o);
    (o, std::array::from_fn(|c| k * q.f(b + node::CHANNELS + c)))
}

pub fn run_node(q: Params, b: usize, x: Rgb, s: Site, external: f32) -> [f32; 4] {
    let local = to_node_space(q, b, x);
    let k = key(q, b, local, s, None, external);
    if k <= 0.0 {
        return [x[0], x[1], x[2], 0.0];
    }
    let o = join(q, b, x, finish(q, b, grade(q, b, local, ALONE), s), k);
    [o[0], o[1], o[2], k]
}

/// The per-pixel tools alone, leaving the result in the node's space.
pub fn run_grade(q: Params, b: usize, x: Rgb, area: Option<[f32; 2]>) -> Rgb {
    grade(q, b, to_node_space(q, b, x), area.unwrap_or(ALONE))
}

/// The matte alone, before spatial cleanup.
pub fn run_qualify(q: Params, b: usize, x: Rgb) -> f32 {
    qualify(q, b, to_node_space(q, b, x))
}

/// Join a spatially processed result back into the image, or leave it `apart`.
pub fn run_finish(
    q: Params,
    b: usize,
    x: Rgb,
    graded: Rgb,
    s: Site,
    matte: Option<f32>,
    external: f32,
    apart: bool,
) -> [f32; 4] {
    let k = key(q, b, to_node_space(q, b, x), s, matte, external);
    let o = finish(q, b, graded, s);
    let o = if apart { o } else { join(q, b, x, o, k) };
    [o[0], o[1], o[2], k]
}

/// Node-space color to linear light and back, for spatial tools.
/// Light of a color in the timeline's encoding.
pub fn timeline_decode(q: Params, b: usize, c: Rgb) -> Rgb {
    decode_rgb(&q.tf(b + node::TL_TF), c)
}

pub fn timeline_encode(q: Params, b: usize, c: Rgb) -> Rgb {
    encode_rgb(&q.tf(b + node::TL_TF), c)
}

pub fn node_decode(q: Params, b: usize, x: Rgb) -> Rgb {
    decode_rgb(&q.tf(b + node::TF), x)
}
pub fn node_encode(q: Params, b: usize, x: Rgb) -> Rgb {
    encode_rgb(&q.tf(b + node::TF), x)
}

// ── Output ──────────────────────────────────────────────────────────────────

fn aces_table(q: Params, at: usize, x: f32) -> f32 {
    let n = render::ACES_TABLE_SIZE;
    let p = (x.max(1e-10).log10() + 6.0) / 11.0 * (n - 1) as f32;
    let p = p.clamp(0.0, (n - 1) as f32);
    let i = (p as usize).min(n - 2);
    mix(q.f(at + i), q.f(at + i + 1), p - i as f32)
}

/// Timeline signal to display code values, or the color space transform of a node.
pub fn output_transform(q: Params, b: usize, c: Rgb) -> Rgb {
    if q.f(b + output::BYPASS) != 0.0 {
        return c;
    }
    if q.f(b + output::LUT) >= 0.0 {
        let at = q.u(b + output::LUT) as usize;
        let read = |i: usize| {
            [
                q.luts[at + i * 3],
                q.luts[at + i * 3 + 1],
                q.luts[at + i * 3 + 2],
            ]
        };
        return crate::lut::sample_3d(read, q.u(b + output::LUT_SIZE) as usize, c);
    }
    let lin = decode_rgb(&q.tf(b + output::TL_TF), c);
    let mut v = apply(q.m3(b + output::TO_RENDER), lin);
    match q.u(b + output::TONE) {
        1 => {
            let s = b + output::SCALE;
            let ts = ToneScale {
                m2: q.f(s),
                s2: q.f(s + 1),
                g: q.f(s + 2),
                toe: q.f(s + 3),
            };
            v = render::neutral_render(v, &ts);
        }
        2 => {
            v = render::aces_rrt_sweeteners(v).map(|x| x.max(0.0));
            v = apply(q.m3(b + output::AP0_TO_AP1), v).map(|x| x.max(0.0));
            let y = dot(render::ACES_AP1_LUMA, v);
            v = v.map(|x| mix(y, x, render::ACES_RRT_SATURATION));
            let at = q.u(b + output::TABLE) as usize;
            v = v.map(|x| aces_table(q, at, x));
            let surround = q.f(b + output::SURROUND);
            if surround != 0.0 {
                let k = dot(render::ACES_AP1_LUMA, v).max(1e-10).powf(surround);
                v = v.map(|x| x * k);
                let y = dot(render::ACES_AP1_LUMA, v);
                v = v.map(|x| mix(y, x, q.f(b + output::ODT_SAT)));
            }
            v = v.map(|x| x * q.f(b + output::NITS));
        }
        3 => v = aces2::render(&q.p[q.u(b + output::TABLE) as usize..], v),
        _ => {}
    }
    v = apply(q.m3(b + output::TO_DISPLAY), v);
    if q.f(b + output::COMPRESS) > 0.0 {
        v = render::gamut_compress(v, q.f(b + output::COMPRESS));
    }
    if q.f(b + output::CLAMP) != 0.0 {
        v = v.map(|x| x.clamp(0.0, q.f(b + output::PEAK)));
    }
    if q.f(b + output::LIMIT) != 0.0 {
        // Unclamped pictures may still hold less than nothing of a color.
        v = apply(q.m3(b + output::FROM_LIMIT), v.map(|x| x.max(0.0))).map(|x| x.max(0.0));
    }
    encode_rgb(&q.tf(b + output::TF), v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Places of a mask of DaVinci Resolve's Magic Mask, a window and a qualifier, and
    /// what Resolve makes of them in one node: the mask with the window, with the
    /// qualifier, and with both.
    #[test]
    fn masks_join_as_in_resolve() {
        const PLACES: [[f32; 6]; 8] = [
            [0.7901, 0.6049, 0.9127, 0.5886, 0.7997, 0.6435],
            [0.8713, 0.6273, 0.9505, 0.6326, 0.8822, 0.6963],
            [0.4201, 0.6386, 0.5776, 0.4167, 0.3500, 0.3898],
            [0.3797, 0.3346, 0.7010, 0.2111, 0.3366, 0.2352],
            [0.9099, 0.3667, 0.9324, 0.3273, 0.9018, 0.3740],
            [0.7898, 0.6587, 0.8068, 0.6385, 0.7510, 0.6647],
            [0.8748, 0.6546, 0.9357, 0.6614, 0.8779, 0.7201],
            [0.7050, 0.3527, 0.6109, 0.3090, 0.5834, 0.3342],
        ];
        let site = Site {
            x: 50.0,
            y: 50.0,
            height: 100.0,
        };
        for [mask, window, matte, with_window, with_matte, with_both] in PLACES {
            let joined = |windowed: bool, qualified: bool| {
                let mut p = vec![0.0; node::LEN + window::LEN];
                let mut flags = flag::KEYED | flag::MASKED;
                if qualified {
                    flags |= flag::QUALIFIER;
                }
                p[node::FLAGS] = flags as f32;
                p[node::KEY_QUALIFIER] = 1.0;
                p[node::KEY_OUTPUT] = 1.0;
                // Those of a connected key say nothing of the node's own mask.
                p[node::KEY_INPUT + 1] = 0.7;
                (p[node::WINDOWS], p[node::WINDOW_COUNT]) =
                    (node::LEN as f32, windowed as u8 as f32);
                // A circle over the whole frame, as strong as the window is here.
                let w = &mut p[node::LEN..];
                (w[window::KIND], w[window::OPACITY], w[window::COS]) = (1.0, window, 1.0);
                (w[window::CENTER], w[window::CENTER + 1]) = (0.5, 0.5);
                (w[window::SIZE], w[window::SIZE + 1]) = (9.0, 9.0);
                let q = Params { p: &p, luts: &[] };
                key(q, 0, [0.4; 3], site, Some(matte), mask)
            };
            for (got, want) in [
                (joined(false, false), mask),
                (joined(true, false), with_window),
                (joined(false, true), with_matte),
                (joined(true, true), with_both),
            ] {
                assert!((got - want).abs() < 2e-4, "{got} {want}");
            }
        }
    }
}
