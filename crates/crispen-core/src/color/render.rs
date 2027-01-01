//! Output rendering: scene light to a target display.

use serde::{Deserialize, Serialize};

use super::gamut::Gamut;
use super::space::ColorSpace;
use crate::math::{Rgb, dot, mix3};

/// Peak luminance variants of the ACES 1.x output transforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Aces1Peak {
    #[serde(rename = "sdr-video")]
    SdrVideo,
    #[serde(rename = "sdr-cinema")]
    SdrCinema,
    #[serde(rename = "1000")]
    Nits1000,
    #[serde(rename = "2000")]
    Nits2000,
    #[serde(rename = "4000")]
    Nits4000,
}

/// Colors that an ACES 2.0 output may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Aces2Limit {
    /// All that the output's own gamut holds.
    #[default]
    Output,
    Rec709,
    #[serde(rename = "p3-d65")]
    P3D65,
}

impl Aces2Limit {
    pub fn gamut(self, output: Gamut) -> Gamut {
        match self {
            Self::Rec709 => Gamut::Rec709,
            Self::P3D65 => Gamut::P3D65,
            Self::Output => match output {
                Gamut::Rec709 | Gamut::P3D65 | Gamut::P3Dci | Gamut::AdobeRgb => output,
                // No display shows more than this.
                _ => Gamut::Rec2020,
            },
        }
    }
}

/// How scene light is mapped into the display's range.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum ToneMap {
    /// [`ToneMap::Neutral`] for scene-referred media and none for media that is
    /// already display-referred, so an sRGB picture passes through unchanged.
    #[default]
    Auto,
    /// Values above the display's white clip.
    None,
    /// Neutral filmic rendering with hue-stable highlights.
    Neutral,
    /// ACES 1.3 RRT + ODT.
    Aces1 { peak: Aces1Peak },
    /// ACES 2.0 for the output's peak luminance.
    Aces2 {
        #[serde(default)]
        limit: Aces2Limit,
    },
}

/// Conversion from the timeline to what the display receives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct OutputTransform {
    pub space: ColorSpace,
    pub tone_map: ToneMap,
    /// Display peak in cd/m²; only used for PQ and HLG outputs.
    pub peak_nits: f32,
    /// Bring out-of-gamut colors back inside instead of clipping channels.
    pub gamut_compress: bool,
    /// Use only colors of this smaller gamut, which the display encoding then carries.
    /// HDR is delivered as Rec.2020 with the colors of P3, for example. Has no effect if
    /// the gamut is not inside that of `space`, or on camera and working spaces.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gamut_limit: Option<Gamut>,
}

impl Default for OutputTransform {
    fn default() -> Self {
        Self {
            space: ColorSpace::SRGB,
            tone_map: ToneMap::Auto,
            peak_nits: 1000.0,
            gamut_compress: true,
            gamut_limit: None,
        }
    }
}

impl OutputTransform {
    /// Peak in cd/m² of the selected output encoding.
    pub fn effective_peak(&self) -> f32 {
        if self.space.transfer.is_hdr_display() {
            self.peak_nits.clamp(100.0, 10_000.0)
        } else {
            100.0
        }
    }

    /// The gamut of the colors that come out.
    pub fn used_gamut(&self) -> Gamut {
        let out = self.space.gamut;
        let inside = |g: &Gamut| {
            // The red of P3 lies a hair outside of Rec.2020.
            g.convert_to(out).as_flattened().iter().all(|v| *v > -0.003)
        };
        let limit = self.gamut_limit.filter(inside);
        let limit = limit.filter(|_| !self.space.transfer.is_scene_referred());
        limit.unwrap_or(out)
    }

    /// Replace [`ToneMap::Auto`] with the behavior for this kind of source.
    pub fn resolve_tone_map(&self, source: ColorSpace) -> ToneMap {
        match self.tone_map {
            ToneMap::Auto
                if source.transfer.is_scene_referred()
                    && !self.space.transfer.is_scene_referred() =>
            {
                ToneMap::Neutral
            }
            ToneMap::Auto => ToneMap::None,
            other => other,
        }
    }
}

// ── Neutral rendering ───────────────────────────────────────────────────────

/// Michaelis–Menten tone scale (Daniele Siragusano's formulation, as adopted by
/// ACES 2). Output is in units of 100 cd/m²; 0.18 lands on 10 cd/m² for SDR.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneScale {
    pub m2: f32,
    pub s2: f32,
    pub g: f32,
    pub toe: f32,
}

impl ToneScale {
    /// Scene light that reaches the display's peak.
    pub fn roof(peak_nits: f64) -> f64 {
        128.0 + (896.0 - 128.0) * (peak_nits / 100.0).ln() / 100f64.ln()
    }

    /// Display light of middle grey.
    pub fn grey(peak_nits: f64) -> f64 {
        0.10013 * (1.0 + (peak_nits / 100.0).log2() * 0.14)
    }

    pub fn new(peak_nits: f64) -> Self {
        let (nr, g, c, t1) = (100.0, 1.15, 0.18, 0.04);
        let r_hit = Self::roof(peak_nits);
        let m0 = peak_nits / nr;
        let m1 = 0.5 * (m0 + (m0 * (m0 + 4.0 * t1)).sqrt());
        let u = ((r_hit / m1) / (r_hit / m1 + 1.0)).powf(g);
        let m = m1 / u;
        let c_t = Self::grey(peak_nits);
        let g_ip = 0.5 * (c_t + (c_t * (c_t + 4.0 * t1)).sqrt());
        let k = (g_ip / m).powf(1.0 / g);
        let g_ipp2 = -(m1 * k) / (k - 1.0);
        let w2 = c / g_ipp2;
        let s2 = w2 * m1;
        let u2 = ((r_hit / m1) / (r_hit / m1 + w2)).powf(g);
        Self {
            m2: (m1 / u2) as f32,
            s2: s2 as f32,
            g: g as f32,
            toe: t1 as f32,
        }
    }

    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        let x = x.max(0.0);
        let f = self.m2 * (x / (x + self.s2)).powf(self.g);
        f * f / (f + self.toe)
    }
}

/// Share of the per-channel curve in the neutral rendering. The remainder keeps
/// the scene's channel ratios, which holds hue as colors get brighter.
pub const NEUTRAL_CHANNEL_MIX: f32 = 0.65;

/// Render linear light through the neutral curve; output in units of 100 nits.
#[inline]
pub fn neutral_render(rgb: Rgb, ts: &ToneScale) -> Rgb {
    let p = rgb.map(|c| c.max(0.0));
    let sq = dot(p, p);
    if sq < 1e-12 {
        return [0.0; 3];
    }
    // A power norm sits between the maximum and the mean, so saturated colors
    // are neither crushed nor blown out.
    let norm = (p[0] * p[0] * p[0] + p[1] * p[1] * p[1] + p[2] * p[2] * p[2]) / sq;
    let k = ts.eval(norm) / norm;
    let ratio = rgb.map(|c| c * k);
    let channel = p.map(|c| ts.eval(c));
    mix3(ratio, channel, NEUTRAL_CHANNEL_MIX)
}

// ── Gamut compression ───────────────────────────────────────────────────────

/// Distances from the achromatic axis below this are untouched.
pub const COMPRESS_THRESHOLD: f32 = 0.85;
/// The distance that lands exactly on the gamut boundary.
pub const COMPRESS_LIMIT: f32 = 1.6;
const COMPRESS_POWER: f32 = 1.2;

/// Scale such that a distance of [`COMPRESS_LIMIT`] compresses to 1.
pub fn compress_scale() -> f32 {
    let (l, t, p) = (COMPRESS_LIMIT, COMPRESS_THRESHOLD, COMPRESS_POWER);
    (l - t) / (((1.0 - t) / (l - t)).powf(-p) - 1.0).powf(1.0 / p)
}

/// Soft-compress each channel's distance from the achromatic axis
/// (the ACES 1.3 reference gamut compressor's curve).
#[inline]
pub fn gamut_compress(rgb: Rgb, scale: f32) -> Rgb {
    let ach = rgb[0].max(rgb[1]).max(rgb[2]);
    if ach <= 1e-6 {
        return rgb.map(|c| c.max(0.0));
    }
    rgb.map(|c| {
        let d = (ach - c) / ach;
        if d <= COMPRESS_THRESHOLD {
            return c;
        }
        let n = (d - COMPRESS_THRESHOLD) / scale;
        let q = COMPRESS_THRESHOLD
            + scale * n / (1.0 + n.powf(COMPRESS_POWER)).powf(1.0 / COMPRESS_POWER);
        ach * (1.0 - q)
    })
}

// ── ACES 1.3 ────────────────────────────────────────────────────────────────

type Knot = [f64; 3];

const RRT_CURVE: [Knot; 7] = [
    [-5.26017743, -4.0, 0.0],
    [-3.75502745, -3.57868829, 0.55982688],
    [-2.24987747, -1.82131329, 1.77532247],
    [-0.74472749, 0.68124124, 1.55],
    [1.06145248, 2.87457742, 0.8787017],
    [2.86763245, 3.83406206, 0.18374463],
    [4.67381243, 4.0, 0.0],
];

const ODT_48_CURVE: [Knot; 15] = [
    [-2.54062362, -1.69897000, 0.0],
    [-2.08035721, -1.58843500, 0.4803088],
    [-1.62009080, -1.35350000, 0.5405565],
    [-1.15982439, -1.04695000, 0.79149813],
    [-0.69955799, -0.65640000, 0.9055625],
    [-0.23929158, -0.22141000, 0.98460368],
    [0.22097483, 0.22814402, 0.96884766],
    [0.68124124, 0.68124124, 1.0],
    [1.01284632, 0.99142189, 0.87078346],
    [1.34445140, 1.25800000, 0.73702127],
    [1.67605648, 1.44995000, 0.42068113],
    [2.00766156, 1.55910000, 0.23763206],
    [2.33926665, 1.62260000, 0.14535362],
    [2.67087173, 1.66065457, 0.08416378],
    [3.00247681, 1.68124124, 0.04],
];

const HDR_1000_CURVE: [Knot; 7] = [
    [-5.60050155, -4.0, 0.0],
    [-4.09535157, -3.57868829, 0.55982688],
    [-2.59020159, -1.82131329, 1.77532247],
    [-1.08505161, 0.68124124, 1.55],
    [0.22347059, 2.22673503, 0.81219728],
    [1.53199279, 2.87906206, 0.1848466],
    [2.84051500, 3.0, 0.0],
];

const HDR_2000_CURVE: [Knot; 7] = [
    [-5.59738488, -4.0, 0.0],
    [-4.09223490, -3.57868829, 0.55982688],
    [-2.58708492, -1.82131329, 1.77532247],
    [-1.08193494, 0.68124124, 1.55],
    [0.37639718, 2.42130131, 0.83637009],
    [1.83472930, 3.16609199, 0.18505799],
    [3.29306142, 3.30103000, 0.0],
];

const HDR_4000_CURVE: [Knot; 7] = [
    [-5.59503319, -4.0, 0.0],
    [-4.08988322, -3.57868829, 0.55982688],
    [-2.58473324, -1.82131329, 1.77532247],
    [-1.07958326, 0.68124124, 1.55],
    [0.52855878, 2.61625839, 0.85652519],
    [2.13670081, 3.45351273, 0.18474395],
    [3.74484285, 3.60205999, 0.0],
];

/// Quadratic spline through knots with given slopes, extended linearly.
fn spline(knots: &[Knot], x: f64) -> f64 {
    let first = knots[0];
    let last = knots[knots.len() - 1];
    if x <= first[0] {
        return first[1] + first[2] * (x - first[0]);
    }
    if x >= last[0] {
        return last[1] + last[2] * (x - last[0]);
    }
    let i = knots.partition_point(|k| k[0] <= x) - 1;
    let ([x0, y0, m0], [x1, y1, m1]) = (knots[i], knots[i + 1]);
    let h = x1 - x0;
    let secant = (y1 - y0) / h;
    // Two parabolas joined halfway reproduce both the values and the slopes.
    let mid = 2.0 * secant - 0.5 * (m0 + m1);
    let t = x - x0;
    let half = h * 0.5;
    if t <= half {
        y0 + m0 * t + (mid - m0) / h * t * t
    } else {
        let y_mid = y0 + (m0 + mid) * 0.5 * half;
        let s = t - half;
        y_mid + mid * s + (m1 - mid) / h * s * s
    }
}

/// Domain of [`aces_tone_table`] in log10 of ACES exposure.
pub const ACES_TABLE_RANGE: [f64; 2] = [-6.0, 5.0];
pub const ACES_TABLE_SIZE: usize = 4096;

/// The combined RRT and ODT tone scale sampled over log10 exposure.
/// Output is display linear with 1.0 at the peak.
pub fn aces_tone_table(peak: Aces1Peak) -> Vec<f32> {
    let [lo, hi] = ACES_TABLE_RANGE;
    let normalize = |nits: f64, white: f64, black: f64| (nits - black) / (white - black);
    (0..ACES_TABLE_SIZE)
        .map(|i| {
            let x = lo + (hi - lo) * i as f64 / (ACES_TABLE_SIZE - 1) as f64;
            let y = match peak {
                Aces1Peak::SdrVideo | Aces1Peak::SdrCinema => normalize(
                    10f64.powf(spline(&ODT_48_CURVE, spline(&RRT_CURVE, x))),
                    48.0,
                    0.02,
                ),
                Aces1Peak::Nits1000 => {
                    normalize(10f64.powf(spline(&HDR_1000_CURVE, x)), 1000.0, 1e-4)
                }
                Aces1Peak::Nits2000 => {
                    normalize(10f64.powf(spline(&HDR_2000_CURVE, x)), 2000.0, 1e-4)
                }
                Aces1Peak::Nits4000 => {
                    normalize(10f64.powf(spline(&HDR_4000_CURVE, x)), 4000.0, 1e-4)
                }
            };
            y as f32
        })
        .collect()
}

pub fn aces_peak_nits(peak: Aces1Peak) -> f32 {
    match peak {
        Aces1Peak::SdrVideo | Aces1Peak::SdrCinema => 100.0,
        Aces1Peak::Nits1000 => 1000.0,
        Aces1Peak::Nits2000 => 2000.0,
        Aces1Peak::Nits4000 => 4000.0,
    }
}

fn aces_saturation(rgb: Rgb) -> f32 {
    let lo = rgb[0].min(rgb[1]).min(rgb[2]);
    let hi = rgb[0].max(rgb[1]).max(rgb[2]);
    (hi.max(1e-10) - lo.max(1e-10)) / hi.max(1e-2)
}

/// The RRT's glow and red modifiers, applied in AP0.
#[inline]
pub fn aces_rrt_sweeteners(c: Rgb) -> Rgb {
    let [r, g, b] = c;
    let chroma = (b * (b - g) + g * (g - r) + r * (r - b)).max(0.0).sqrt();
    let yc = (b + g + r + 1.75 * chroma) / 3.0;
    let x = (aces_saturation(c) - 0.4) * 5.0;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let t = (1.0 - 0.5 * sign * x).max(0.0);
    let gain = 0.05 * (1.0 + sign * (1.0 - t * t)) * 0.5;
    let mid = 0.08;
    let glow = if yc >= mid * 2.0 {
        0.0
    } else if yc <= mid * 2.0 / 3.0 {
        gain
    } else {
        gain * (mid / yc - 0.5)
    };
    let mut o = c.map(|v| v * (1.0 + glow));

    let hue = (3f32.sqrt() * (o[1] - o[2])).atan2(2.0 * o[0] - (o[1] + o[2]));
    let k = hue * 1.697_652_7 + 2.0;
    if k > 0.0 && k < 4.0 {
        let t = k.fract();
        let w = match k as u32 {
            0 => 0.25 * t * t * t,
            1 => 0.25 + t * (0.75 + t * (0.75 - 0.75 * t)),
            2 => 1.0 + t * t * (-1.5 + 0.75 * t),
            _ => 0.25 + t * (-0.75 + t * (0.75 - 0.25 * t)),
        };
        o[0] += w * aces_saturation(o) * (0.03 - o[0]) * 0.18;
    }
    o
}

pub const ACES_AP1_LUMA: Rgb = [0.272_228_72, 0.674_081_76, 0.053_689_517];
/// Exponent − 1 of the dark-to-dim surround compensation.
pub const ACES_DIM_SURROUND: f32 = 0.9811 - 1.0;
pub const ACES_RRT_SATURATION: f32 = 0.96;
pub const ACES_ODT_SATURATION: f32 = 0.93;

/// Gamut in which each tone map operates.
pub fn rendering_gamut(tone_map: ToneMap, output: Gamut) -> Gamut {
    match tone_map {
        ToneMap::Aces1 { .. } => Gamut::AcesAp0,
        ToneMap::Aces2 { .. } => Gamut::AcesAp1,
        ToneMap::Neutral => Gamut::Rec2020,
        ToneMap::Auto | ToneMap::None => output,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_curve_anchors() {
        let ts = ToneScale::new(100.0);
        assert!((ts.eval(0.18) - 0.10).abs() < 0.002, "{}", ts.eval(0.18));
        assert!((ts.eval(128.0) - 1.0).abs() < 0.002, "{}", ts.eval(128.0));
        let hdr = ToneScale::new(1000.0);
        assert!((hdr.eval(512.0) - 10.0).abs() < 0.05, "{}", hdr.eval(512.0));
    }

    #[test]
    fn neutral_rendering_keeps_grey_neutral() {
        let ts = ToneScale::new(100.0);
        let o = neutral_render([0.4; 3], &ts);
        assert!((o[0] - o[1]).abs() < 1e-6 && (o[1] - o[2]).abs() < 1e-6);
    }

    #[test]
    fn compressor_contains_out_of_gamut_and_leaves_the_rest() {
        let s = compress_scale();
        assert_eq!(gamut_compress([0.5, 0.3, 0.2], s), [0.5, 0.3, 0.2]);
        let o = gamut_compress([1.0, -0.5, 0.2], s);
        assert!(o[1] >= 0.0 && o[1] < 0.15, "{o:?}");
    }
}
