//! White balance as a chromatic adaptation matrix.

use super::gamut::{Gamut, adaptation, xy_to_xyz};
use crate::math::{IDENTITY, Mat3, inverse, mul};

/// Neutral point of the temperature control.
pub const NEUTRAL_KELVIN: f64 = 6504.0;
/// Temperature offsets are limited to the range where the locus fit is valid.
pub const TEMPERATURE_LIMIT: f64 = 4000.0;
/// CIE 1960 distance from the locus at a tint of 100.
const TINT_FULL_DUV: f64 = 0.03;

/// Planckian locus in CIE 1960 uv (Krystek 1985, valid 1000–15000 K).
fn planckian_uv(t: f64) -> [f64; 2] {
    let u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t)
        / (1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t * t);
    let v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t)
        / (1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t * t);
    [u, v]
}

fn uv_to_xy([u, v]: [f64; 2]) -> [f64; 2] {
    let d = 2.0 * u - 8.0 * v + 4.0;
    [3.0 * u / d, 2.0 * v / d]
}

fn xy_to_uv([x, y]: [f64; 2]) -> [f64; 2] {
    let d = -2.0 * x + 12.0 * y + 3.0;
    [4.0 * x / d, 6.0 * y / d]
}

/// The white point that the controls declare the scene to have been lit by.
fn scene_white(temperature: f64, tint: f64) -> [f64; 2] {
    let kelvin = NEUTRAL_KELVIN + temperature.clamp(-TEMPERATURE_LIMIT, TEMPERATURE_LIMIT);
    let at = planckian_uv(kelvin);
    let neutral = planckian_uv(NEUTRAL_KELVIN);
    let ahead = planckian_uv(kelvin * 1.001);
    let (tu, tv) = (ahead[0] - at[0], ahead[1] - at[1]);
    let len = tu.hypot(tv);
    let duv = tint / 100.0 * TINT_FULL_DUV;
    let d65 = xy_to_uv(super::gamut::D65);
    // Offsets are taken from D65 so zero is exactly neutral. The normal points
    // toward green, so a positive tint pushes the result toward magenta.
    uv_to_xy([
        d65[0] + at[0] - neutral[0] + tv / len * duv,
        d65[1] + at[1] - neutral[1] - tu / len * duv,
    ])
}

/// Matrix applied to linear RGB in `gamut`. Positive `temperature` (kelvin)
/// warms the image; positive `tint` (−100..100) adds magenta.
pub fn balance_matrix(gamut: Gamut, temperature: f64, tint: f64) -> Mat3 {
    if temperature == 0.0 && tint == 0.0 {
        return IDENTITY;
    }
    let src = xy_to_xyz(scene_white(temperature, tint));
    let adapt = adaptation(src, xy_to_xyz(super::gamut::D65));
    let to_xyz = gamut.to_xyz_d65();
    mul(&inverse(&to_xyz), &mul(&adapt, &to_xyz))
}

/// Temperature and tint that make a linear color in `gamut` neutral, limited to
/// the range of the controls. `None` for colors without a usable chromaticity.
pub fn neutralize(gamut: Gamut, rgb: [f64; 3]) -> Option<(f64, f64)> {
    let [x, y, z] = crate::math::mul_vec(&gamut.to_xyz_d65(), rgb);
    let sum = x + y + z;
    if y <= 1e-6 || sum <= 1e-6 {
        return None;
    }
    let want = xy_to_uv([x / sum, y / sum]);
    let error = |temperature: f64| {
        // Tint is a straight offset, so the best one follows by projection.
        let on = xy_to_uv(scene_white(temperature, 0.0));
        let full = xy_to_uv(scene_white(temperature, 100.0));
        let axis = [full[0] - on[0], full[1] - on[1]];
        let to = [want[0] - on[0], want[1] - on[1]];
        let t = (to[0] * axis[0] + to[1] * axis[1]) / (axis[0].powi(2) + axis[1].powi(2));
        let t = t.clamp(-1.0, 1.0);
        ((to[0] - axis[0] * t).hypot(to[1] - axis[1] * t), t * 100.0)
    };
    let mut best = (f64::MAX, 0.0, 0.0);
    let mut center = 0.0;
    let mut span = TEMPERATURE_LIMIT;
    for _ in 0..12 {
        for i in -10..=10 {
            let k = (center + span * i as f64 / 10.0).clamp(-TEMPERATURE_LIMIT, TEMPERATURE_LIMIT);
            let (e, tint) = error(k);
            if e < best.0 {
                best = (e, k, tint);
            }
        }
        center = best.1;
        span *= 0.3;
    }
    Some((best.1, best.2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::mul_vec;

    #[test]
    fn direction_of_controls() {
        let warm = mul_vec(&balance_matrix(Gamut::Rec709, 1000.0, 0.0), [0.18; 3]);
        assert!(warm[0] > warm[1] && warm[1] > warm[2], "{warm:?}");
        let magenta = mul_vec(&balance_matrix(Gamut::Rec709, 0.0, 30.0), [0.18; 3]);
        assert!(
            magenta[1] < magenta[0] && magenta[1] < magenta[2],
            "{magenta:?}"
        );
    }

    #[test]
    fn picking_a_cast_removes_it() {
        for (t, tint) in [(-1500.0, 10.0), (2200.0, -25.0), (400.0, 0.0)] {
            // Light grey as it looks under the given illuminant.
            let cast = mul_vec(&inverse(&balance_matrix(Gamut::Rec709, t, tint)), [0.4; 3]);
            let (a, b) = neutralize(Gamut::Rec709, cast).unwrap();
            let fixed = mul_vec(&balance_matrix(Gamut::Rec709, a, b), cast);
            assert!((fixed[0] - fixed[1]).abs() < 2e-3, "{fixed:?}");
            assert!((fixed[2] - fixed[1]).abs() < 2e-3, "{fixed:?}");
        }
    }
}
