//! Transfer functions.
//!
//! Every curve reduces to a small [`TransferParams`] block evaluated by the
//! same few formulas on the CPU and in WGSL, so constants live here only.
//!
//! Scale convention: scene linear 0.18 is mid grey. Display-referred linear 1.0
//! is 100 cd/m², which is reference white for SDR displays.

use serde::{Deserialize, Serialize};

use crate::math::{Rgb, dot};

pub const TF_LINEAR: u32 = 0;
pub const TF_GAMMA: u32 = 1;
pub const TF_MONCURVE: u32 = 2;
pub const TF_LOG_LINEAR: u32 = 3;
pub const TF_LOG_MIRROR: u32 = 4;
pub const TF_PQ: u32 = 5;
pub const TF_HLG: u32 = 6;
pub const TF_APPLE_LOG: u32 = 7;
pub const TF_N_LOG: u32 = 8;
pub const TF_ACES_CC: u32 = 9;
pub const TF_HLG_SCENE: u32 = 10;

macro_rules! transfers {
    ($($variant:ident, $id:literal, $label:literal;)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum Transfer { $(#[serde(rename = $id)] $variant,)* }

        impl Transfer {
            pub const ALL: &'static [Transfer] = &[$(Transfer::$variant,)*];
            pub const fn id(self) -> &'static str { match self { $(Transfer::$variant => $id,)* } }
            pub const fn label(self) -> &'static str { match self { $(Transfer::$variant => $label,)* } }
        }
    };
}

transfers! {
    Linear, "linear", "Linear";
    Srgb, "srgb", "sRGB";
    Gamma22, "gamma22", "Gamma 2.2";
    Gamma24, "gamma24", "Gamma 2.4 (BT.1886)";
    Gamma26, "gamma26", "Gamma 2.6";
    Gamma18, "gamma18", "Gamma 1.8";
    Rec709Camera, "rec709-oetf", "Rec.709 (scene)";
    Pq, "pq", "ST 2084 (PQ)";
    Hlg, "hlg", "HLG (1000 nit)";
    HlgScene, "hlg-scene", "HLG (scene)";
    AcesCc, "acescc", "ACEScc";
    AcesCct, "acescct", "ACEScct";
    DavinciIntermediate, "davinci-intermediate", "DaVinci Intermediate";
    LogC3, "logc3", "ARRI LogC3 (EI 800)";
    LogC4, "logc4", "ARRI LogC4";
    SLog2, "s-log2", "Sony S-Log2";
    SLog3, "s-log3", "Sony S-Log3";
    Log3G10, "log3g10", "RED Log3G10";
    VLog, "v-log", "Panasonic V-Log";
    CanonLog2, "canon-log2", "Canon Log 2";
    CanonLog3, "canon-log3", "Canon Log 3";
    FLog, "f-log", "Fujifilm F-Log";
    FLog2, "f-log2", "Fujifilm F-Log2";
    NLog, "n-log", "Nikon N-Log";
    BmdFilm5, "bmd-film5", "Blackmagic Film Gen 5";
    AppleLog, "apple-log", "Apple Log";
    DLog, "d-log", "DJI D-Log";
    Cineon, "cineon", "Cineon Film Log";
}

/// Curve kind plus coefficients, as consumed by both renderers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransferParams {
    pub kind: u32,
    pub p: [f32; 8],
}

fn params(kind: u32, p: [f64; 8]) -> TransferParams {
    TransferParams {
        kind,
        p: p.map(|v| v as f32),
    }
}

/// `y = c·log2(a·x + b) + d` above `cut`, `y = e·x + f` below it.
fn log_linear(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64, cut: f64) -> TransferParams {
    params(TF_LOG_LINEAR, [a, b, c, d, e, f, cut, e * cut + f])
}

/// Convert a log10 slope to the equivalent log2 slope.
fn per_decade(c: f64) -> f64 {
    c * std::f64::consts::LOG10_2
}

fn moncurve(gamma: f64, offset: f64, slope: f64, lin_break: f64) -> TransferParams {
    params(
        TF_MONCURVE,
        [
            gamma,
            offset,
            slope,
            lin_break,
            lin_break * slope,
            0.0,
            0.0,
            0.0,
        ],
    )
}

impl Transfer {
    /// Whether values are proportional to scene light. Display-referred images
    /// need no rendering transform to be shown on a display.
    pub fn is_scene_referred(self) -> bool {
        !matches!(
            self,
            Transfer::Srgb
                | Transfer::Gamma18
                | Transfer::Gamma22
                | Transfer::Gamma24
                | Transfer::Gamma26
                | Transfer::Pq
                | Transfer::Hlg
        )
    }

    pub fn is_hdr_display(self) -> bool {
        matches!(self, Transfer::Pq | Transfer::Hlg)
    }

    pub fn params(self) -> TransferParams {
        let gamma = |g: f64| params(TF_GAMMA, [g, 1.0 / g, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        match self {
            Transfer::Linear => params(TF_LINEAR, [0.0; 8]),
            Transfer::Srgb => moncurve(2.4, 0.055, 12.92, 0.0031308),
            Transfer::Gamma18 => gamma(1.8),
            Transfer::Gamma22 => gamma(2.2),
            Transfer::Gamma24 => gamma(2.4),
            Transfer::Gamma26 => gamma(2.6),
            Transfer::Rec709Camera => moncurve(1.0 / 0.45, 0.099, 4.5, 0.018),
            Transfer::Pq => params(TF_PQ, [0.0; 8]),
            Transfer::Hlg => params(TF_HLG, [0.0; 8]),
            Transfer::HlgScene => params(TF_HLG_SCENE, [0.0; 8]),
            Transfer::AcesCc => params(TF_ACES_CC, [0.0; 8]),
            Transfer::AcesCct => log_linear(
                1.0,
                0.0,
                1.0 / 17.52,
                9.72 / 17.52,
                10.5402377416545,
                0.0729055341958355,
                0.0078125,
            ),
            Transfer::DavinciIntermediate => {
                let c = 0.07329248;
                log_linear(1.0, 0.0075, c, 7.0 * c, 10.44426855, 0.0, 0.00262409)
            }
            Transfer::LogC3 => {
                // Continuous form of the published EI 800 constants.
                let a = 1.0 / (0.18 * 0.005 * 2.0 / 0.01);
                let (b, c, d) = (0.0522722750, 0.2471896383, 0.3855369987);
                let cut = (1.0 / 9.0 - b) / a;
                let e = c * a / ((a * cut + b) * std::f64::consts::LN_10);
                let f = c * (a * cut + b).log10() + d - e * cut;
                log_linear(a, b, per_decade(c), d, e, f, cut)
            }
            Transfer::LogC4 => {
                let a = (262_144.0 - 16.0) / 117.45;
                let b = (1023.0 - 95.0) / 1023.0;
                let c = 95.0 / 1023.0;
                let s = 7.0 * std::f64::consts::LN_2 * 2f64.powf(7.0 - 14.0 * c / b) / (a * b);
                let t = (2f64.powf(14.0 * (-c / b) + 6.0) - 64.0) / a;
                log_linear(a, 64.0, b / 14.0, c - 6.0 * b / 14.0, 1.0 / s, -t / s, t)
            }
            Transfer::SLog2 => {
                let (scale, offset) = (876.0 / 1023.0, 64.0 / 1023.0);
                let a = 155.0 / 219.0 / 0.9;
                log_linear(
                    a,
                    0.037584,
                    per_decade(0.432699) * scale,
                    0.646596 * scale + offset,
                    a * 5.0 * scale,
                    0.030001222851889303 * scale + offset,
                    0.0,
                )
            }
            Transfer::SLog3 => log_linear(
                1.0 / 0.19,
                0.01 / 0.19,
                per_decade(261.5 / 1023.0),
                420.0 / 1023.0,
                (171.2102946929 - 95.0) / 0.01125 / 1023.0,
                95.0 / 1023.0,
                0.01125,
            ),
            Transfer::Log3G10 => log_linear(
                155.975327,
                2.55975327,
                per_decade(0.224282),
                0.0,
                15.1927,
                0.151927,
                -0.01,
            ),
            Transfer::VLog => log_linear(
                1.0,
                0.00873,
                per_decade(0.241514),
                0.598206,
                5.6,
                0.125,
                0.01,
            ),
            Transfer::CanonLog2 => params(
                TF_LOG_MIRROR,
                [
                    87.099375 / 0.9,
                    per_decade(0.24136077),
                    0.092864125,
                    0.092864125,
                    0.0,
                    0.092864125,
                    0.0,
                    0.0,
                ],
            ),
            Transfer::CanonLog3 => params(
                TF_LOG_MIRROR,
                [
                    14.98325 / 0.9,
                    per_decade(0.36726845),
                    0.12783901,
                    0.12240537,
                    1.9754798 / 0.9,
                    0.12512219,
                    0.014 * 0.9,
                    0.0,
                ],
            ),
            Transfer::FLog => log_linear(
                0.555556,
                0.009468,
                per_decade(0.344676),
                0.790453,
                8.735631,
                0.092864,
                0.00089,
            ),
            Transfer::FLog2 => log_linear(
                5.555556,
                0.064829,
                per_decade(0.245281),
                0.384316,
                8.799461,
                0.092864,
                0.000889,
            ),
            Transfer::NLog => params(TF_N_LOG, [0.0; 8]),
            Transfer::BmdFilm5 => log_linear(
                1.0,
                0.005494072432257808,
                0.08692876065491224 * std::f64::consts::LN_2,
                0.5300133392291939,
                8.283605932402494,
                0.09246575342465753,
                0.005,
            ),
            Transfer::AppleLog => params(TF_APPLE_LOG, [0.0; 8]),
            Transfer::DLog => log_linear(
                0.9892,
                0.0108,
                per_decade(0.256663),
                0.584555,
                6.025,
                0.0929,
                0.0078,
            ),
            Transfer::Cineon => {
                // The film curve has no published toe; continue it with its tangent.
                let (a, b, c) = (1.0 - 0.0108, 0.0108, 300.0 / 1023.0);
                let d = 685.0 / 1023.0;
                let e = c * a / (b * std::f64::consts::LN_10);
                log_linear(a, b, per_decade(c), d, e, c * b.log10() + d, 0.0)
            }
        }
    }

    pub fn decode(self, v: f32) -> f32 {
        decode(&self.params(), v)
    }

    pub fn encode(self, v: f32) -> f32 {
        encode(&self.params(), v)
    }
}

const PQ_M1: f32 = 0.159_301_76;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

const HLG_A: f32 = 0.178_832_77;
const HLG_B: f32 = 0.284_668_92;
const HLG_C: f32 = 0.559_910_7;
/// HLG display peak in units of 100 cd/m².
const HLG_PEAK: f32 = 10.0;
const LUMA_2020: Rgb = super::gamut::Gamut::Rec2020.luma();

const APPLE_R0: f32 = -0.056_410_88;
const APPLE_C: f32 = 47.287_11;
const APPLE_BETA: f32 = 0.009_640_52;
const APPLE_GAMMA: f32 = 0.085_504_79;
const APPLE_DELTA: f32 = 0.693_369_45;
const APPLE_RT: f32 = 0.01;

/// Encoded value to linear, one channel.
#[inline]
pub fn decode(t: &TransferParams, v: f32) -> f32 {
    let p = &t.p;
    let sign = if v < 0.0 { -1.0 } else { 1.0 };
    let m = v.abs();
    match t.kind {
        TF_GAMMA => sign * m.powf(p[0]),
        TF_MONCURVE => {
            sign * if m <= p[4] {
                m / p[2]
            } else {
                ((m + p[1]) / (1.0 + p[1])).powf(p[0])
            }
        }
        TF_LOG_LINEAR => {
            if v > p[7] {
                (((v - p[3]) / p[2]).exp2() - p[1]) / p[0]
            } else {
                (v - p[5]) / p[4]
            }
        }
        TF_LOG_MIRROR => {
            if v > p[4] * p[6] + p[5] {
                (((v - p[3]) / p[1]).exp2() - 1.0) / p[0]
            } else if v < -p[4] * p[6] + p[5] {
                -(((p[2] - v) / p[1]).exp2() - 1.0) / p[0]
            } else if p[4] != 0.0 {
                (v - p[5]) / p[4]
            } else {
                0.0
            }
        }
        TF_PQ => {
            // The curve ends at 10,000 cd/m².
            let e = m.min(1.0).powf(1.0 / PQ_M2);
            sign * 100.0 * ((e - PQ_C1).max(0.0) / (PQ_C2 - PQ_C3 * e)).powf(1.0 / PQ_M1)
        }
        TF_HLG_SCENE => 12.0 * decode(&TransferParams { kind: TF_HLG, ..*t }, v),
        TF_HLG => {
            sign * if m <= 0.5 {
                m * m / 3.0
            } else {
                (((m - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
            }
        }
        TF_APPLE_LOG => {
            let pt = APPLE_C * (APPLE_RT - APPLE_R0) * (APPLE_RT - APPLE_R0);
            if v >= pt {
                ((v - APPLE_DELTA) / APPLE_GAMMA).exp2() - APPLE_BETA
            } else {
                (v.max(0.0) / APPLE_C).sqrt() + APPLE_R0
            }
        }
        TF_N_LOG => {
            if v < 452.0 / 1023.0 {
                let c = v * 1023.0 / 650.0;
                c * c * c - 0.0075
            } else {
                ((v * 1023.0 - 619.0) / 150.0).exp()
            }
        }
        TF_ACES_CC => {
            let x = (v * 17.52 - 9.72).exp2();
            if v <= (9.72 - 15.0) / 17.52 {
                (x - 2f32.powi(-16)) * 2.0
            } else {
                x
            }
        }
        _ => v,
    }
}

/// Linear to encoded value, one channel.
#[inline]
pub fn encode(t: &TransferParams, v: f32) -> f32 {
    let p = &t.p;
    let sign = if v < 0.0 { -1.0 } else { 1.0 };
    let m = v.abs();
    match t.kind {
        TF_GAMMA => sign * m.powf(p[1]),
        TF_MONCURVE => {
            sign * if m <= p[3] {
                m * p[2]
            } else {
                (1.0 + p[1]) * m.powf(1.0 / p[0]) - p[1]
            }
        }
        TF_LOG_LINEAR => {
            if v > p[6] {
                p[2] * (p[0] * v + p[1]).log2() + p[3]
            } else {
                p[4] * v + p[5]
            }
        }
        TF_LOG_MIRROR => {
            if v > p[6] {
                p[1] * (p[0] * v + 1.0).log2() + p[3]
            } else if v < -p[6] {
                -p[1] * (1.0 - p[0] * v).log2() + p[2]
            } else {
                p[4] * v + p[5]
            }
        }
        TF_PQ => {
            let y = (m / 100.0).powf(PQ_M1);
            sign * ((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y)).powf(PQ_M2)
        }
        TF_HLG_SCENE => encode(&TransferParams { kind: TF_HLG, ..*t }, v / 12.0),
        TF_HLG => {
            sign * if m <= 1.0 / 12.0 {
                (3.0 * m).sqrt()
            } else {
                HLG_A * (12.0 * m - HLG_B).ln() + HLG_C
            }
        }
        TF_APPLE_LOG => {
            if v >= APPLE_RT {
                APPLE_GAMMA * (v + APPLE_BETA).log2() + APPLE_DELTA
            } else {
                let d = (v - APPLE_R0).max(0.0);
                APPLE_C * d * d
            }
        }
        TF_N_LOG => {
            if v < 0.328 {
                650.0 / 1023.0 * (v + 0.0075).cbrt()
            } else {
                (150.0 * v.ln() + 619.0) / 1023.0
            }
        }
        TF_ACES_CC => {
            let lin = if v < 2f32.powi(-15) {
                2f32.powi(-16) + v.max(0.0) * 0.5
            } else {
                v
            };
            (lin.log2() + 9.72) / 17.52
        }
        _ => v,
    }
}

/// Encoded RGB to linear, including HLG's luminance-dependent system gamma.
#[inline]
pub fn decode_rgb(t: &TransferParams, v: Rgb) -> Rgb {
    let e = v.map(|c| decode(t, c));
    if t.kind == TF_HLG {
        let k = HLG_PEAK * dot(LUMA_2020, e).max(1e-6).powf(0.2);
        return e.map(|c| c * k);
    }
    e
}

/// Linear RGB to encoded, the exact inverse of [`decode_rgb`].
#[inline]
pub fn encode_rgb(t: &TransferParams, v: Rgb) -> Rgb {
    if t.kind == TF_HLG {
        let y = (dot(LUMA_2020, v) / HLG_PEAK).max(1e-7);
        let k = y.powf(-0.2 / 1.2) / HLG_PEAK;
        return v.map(|c| encode(t, c * k));
    }
    v.map(|c| encode(t, c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_curve_round_trips() {
        for &t in Transfer::ALL {
            for i in 0..=400 {
                let x = 10f32.powf(-4.0 + 5.5 * i as f32 / 400.0);
                if t == Transfer::Hlg && x > 1.0 || t == Transfer::Pq && x > 100.0 {
                    continue;
                }
                let back = t.decode(t.encode(x));
                assert!(
                    (back - x).abs() <= x * 2e-4 + 2e-6,
                    "{}: {x} -> {back}",
                    t.id()
                );
            }
        }
    }

    #[test]
    fn curves_are_continuous_and_increasing() {
        for &t in Transfer::ALL {
            let mut last = t.encode(-0.02);
            for i in 1..=20_000 {
                let x = -0.02 + i as f32 * 1e-4;
                let y = t.encode(x);
                // PQ raises an f32 to the 78th power, which costs a few ulps.
                assert!(y >= last - 1e-5, "{} decreases at {x}", t.id());
                // N-Log's cube root is genuinely vertical at its black offset.
                if t != Transfer::NLog && t != Transfer::Pq && t != Transfer::AcesCc && x > 0.0005 {
                    assert!(y - last < 0.01, "{} jumps at {x}: {last} -> {y}", t.id());
                }
                last = y;
            }
        }
    }

    /// Mid grey code values printed in each vendor's white paper.
    #[test]
    fn mid_grey_matches_published_code_values() {
        for (t, want) in [
            (Transfer::LogC3, 0.391),
            (Transfer::LogC4, 0.2784),
            (Transfer::SLog3, 420.0 / 1023.0),
            (Transfer::SLog2, 347.0 / 1023.0),
            (Transfer::Log3G10, 1.0 / 3.0),
            (Transfer::VLog, 0.4233),
            (Transfer::CanonLog2, 0.398),
            (Transfer::CanonLog3, 0.343),
            (Transfer::FLog, 0.4593),
            (Transfer::FLog2, 0.3910),
            (Transfer::NLog, 372.0 / 1023.0),
            (Transfer::BmdFilm5, 0.3836),
            (Transfer::AppleLog, 0.4882),
            (Transfer::DavinciIntermediate, 0.336),
            (Transfer::AcesCct, 0.4136),
            (Transfer::DLog, 0.3988),
        ] {
            let got = t.encode(0.18);
            assert!((got - want).abs() < 1.5e-3, "{}: {got} vs {want}", t.id());
        }
    }

    #[test]
    fn pq_reference_levels() {
        assert!((Transfer::Pq.encode(1.0) - 0.508078).abs() < 1e-4);
        assert!((Transfer::Pq.encode(10.0) - 0.751827).abs() < 1e-4);
        assert!((Transfer::Pq.encode(100.0) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn hlg_round_trips_through_system_gamma() {
        let t = Transfer::Hlg.params();
        let x = [4.0, 1.5, 0.3];
        let back = decode_rgb(&t, encode_rgb(&t, x));
        for c in 0..3 {
            assert!((back[c] - x[c]).abs() < 1e-3);
        }
        assert!((encode_rgb(&t, [10.0; 3])[0] - 1.0).abs() < 1e-3);
    }
}
