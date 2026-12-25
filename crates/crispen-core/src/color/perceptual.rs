//! Oklab coordinates used by the hue, saturation and qualifier tools.
//!
//! Saturation is chroma divided by lightness, which stays constant when
//! exposure changes, so a selection survives a brightness adjustment.

use super::gamut::Gamut;
use super::space::ColorSpace;
use super::transfer::decode_rgb;
use crate::math::{Mat3, inverse, mul, mul_vec};

const XYZ_TO_LMS: Mat3 = [
    [0.8189330101, 0.3618667424, -0.1288597137],
    [0.0329845436, 0.9293118715, 0.0361456387],
    [0.0482003018, 0.2643662691, 0.6338517070],
];

pub const LMS_TO_LAB: Mat3 = [
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
];

/// Scales C/L so that a fully saturated Rec.709 red is close to 1.
pub const SATURATION_SCALE: f32 = 2.5;

/// Linear RGB in `gamut` to LMS, normalized so equal RGB gives equal LMS.
pub fn rgb_to_lms(gamut: Gamut) -> Mat3 {
    let m = mul(&XYZ_TO_LMS, &gamut.to_xyz_d65());
    let white = mul_vec(&m, [1.0; 3]);
    std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] / white[i]))
}

pub fn lms_to_rgb(gamut: Gamut) -> Mat3 {
    inverse(&rgb_to_lms(gamut))
}

/// Oklab of linear RGB; reference implementation for UI and analysis code.
pub fn oklab(gamut: Gamut, rgb: [f64; 3]) -> [f64; 3] {
    mul_vec(&LMS_TO_LAB, mul_vec(&rgb_to_lms(gamut), rgb).map(f64::cbrt))
}

/// Luminance, blue and red difference of a code value: the axes of the
/// qualifier. They are Rec. 601 Y′CbCr as in DaVinci Resolve, with the color
/// differences from −1 to 1.
#[inline]
pub fn key_axes([r, g, b]: [f32; 3]) -> [f32; 3] {
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    [y, (b - y) / 0.886, (r - y) / 0.701]
}

/// Hue (turns), saturation and luminance of a code value as the qualifier
/// counts them.
pub fn describe_key(code: [f32; 3]) -> [f32; 3] {
    let [y, b, r] = key_axes(code);
    [
        (r.atan2(b) / std::f32::consts::TAU).rem_euclid(1.0),
        b.hypot(r),
        y,
    ]
}

/// Hue (turns), saturation and signal luma of a color encoded in `space`: the
/// coordinates used by the secondary curves.
pub fn describe(space: ColorSpace, code: [f32; 3]) -> [f32; 3] {
    let lin = decode_rgb(&space.transfer.params(), code);
    let [l, a, b] = oklab(space.gamut, lin.map(f64::from));
    let saturation = a.hypot(b) / l.max(1e-4) * SATURATION_SCALE as f64;
    let luma = crate::math::dot([0.2126, 0.7152, 0.0722], code);
    [hue_turns(a, b) as f32, saturation as f32, luma]
}

/// Hue as a fraction of a turn in `0..1`.
pub fn hue_turns(a: f64, b: f64) -> f64 {
    (b.atan2(a) / std::f64::consts::TAU).rem_euclid(1.0)
}

/// Linear RGB for a hue (turns), saturation and Oklab lightness; draws strips.
pub fn from_hsl(gamut: Gamut, hue: f64, saturation: f64, lightness: f64) -> [f64; 3] {
    let c = saturation * lightness / SATURATION_SCALE as f64;
    let (s, k) = (hue * std::f64::consts::TAU).sin_cos();
    let lms = mul_vec(&inverse(&LMS_TO_LAB), [lightness, c * k, c * s]);
    mul_vec(&lms_to_rgb(gamut), lms.map(|v| v * v * v))
}
