//! False color: every pixel in the color of the band that its brightness falls into, to
//! judge exposure by eye.

use serde::{Deserialize, Serialize};

use crate::color::render::{OutputTransform, ToneMap};
use crate::color::{ColorSpace, Gamut, Transfer};

/// What the bands measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FalseColor {
    /// The level of the finished picture in percent of its range.
    Levels,
    /// Light in the scene, in stops from middle grey.
    Exposure,
}

/// A range of brightness, up to where the next one starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    /// The first brightness above it.
    pub end: f32,
    /// For sRGB. `None` leaves these places grey, as bright as they are.
    pub color: Option<[f32; 3]>,
}

const fn band(end: f32, color: u32) -> Band {
    let [_, r, g, b] = color.to_be_bytes();
    Band {
        end,
        color: Some([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]),
    }
}

const fn plain(end: f32) -> Band {
    Band { end, color: None }
}

const LEVELS: [Band; 9] = [
    band(0.4, 0x731ABF),
    band(8.0, 0x1A40D9),
    plain(33.0),
    band(40.0, 0x33B340),
    plain(52.0),
    band(60.0, 0xF28CA6),
    plain(93.0),
    band(99.6, 0xF2D933),
    band(f32::INFINITY, 0xF21A1A),
];

/// Each whole stop lies in the middle of its band. Cold colors are darker than middle
/// grey, warm ones brighter.
const EXPOSURE: [Band; 14] = [
    band(-6.5, 0x000000),
    band(-5.5, 0x2B0B45),
    band(-4.5, 0x4B1E8F),
    band(-3.5, 0x2746C8),
    band(-2.5, 0x2F8BE6),
    band(-1.5, 0x27B8B8),
    band(-0.5, 0x2F9E4F),
    band(0.5, 0x808080),
    band(1.5, 0xB9D94C),
    band(2.5, 0xF2D43A),
    band(3.5, 0xF5A02C),
    band(4.5, 0xEE5A2A),
    band(5.5, 0xC0142A),
    band(f32::INFINITY, 0xFFFFFF),
];

/// The light of middle grey.
const GREY: f32 = 0.18;
/// Light below this counts as none. It is 14 stops under middle grey.
const DARKEST: f32 = 1e-5;

impl FalseColor {
    pub const ALL: [Self; 2] = [Self::Levels, Self::Exposure];

    /// From dark to bright.
    pub fn bands(self) -> &'static [Band] {
        match self {
            Self::Levels => &LEVELS,
            Self::Exposure => &EXPOSURE,
        }
    }

    /// The output that pictures have to be rendered for, if not the project's own: one
    /// that keeps all the light of the scene.
    pub fn output(self) -> Option<OutputTransform> {
        (self == Self::Exposure).then(|| OutputTransform {
            space: ColorSpace {
                gamut: Gamut::AcesAp1,
                transfer: Transfer::AcesCct,
            },
            tone_map: ToneMap::None,
            gamut_compress: false,
            ..OutputTransform::default()
        })
    }

    /// Brightness of a pixel of such a picture: percent or stops.
    pub fn measure(self, rgb: [f32; 3]) -> f32 {
        let sum = |w: [f32; 3], c: [f32; 3]| w[0] * c[0] + w[1] * c[1] + w[2] * c[2];
        match self {
            Self::Levels => sum(Gamut::Rec709.luma(), rgb) * 100.0,
            Self::Exposure => {
                let light = rgb.map(|v| Transfer::AcesCct.decode(v));
                (sum(Gamut::AcesAp1.luma(), light).max(DARKEST) / GREY).log2()
            }
        }
    }

    /// Which band it falls into.
    pub fn find(self, brightness: f32) -> usize {
        let all = self.bands();
        let found = all.iter().position(|b| brightness < b.end);
        found.unwrap_or(all.len() - 1)
    }

    /// The color, for sRGB, that stands for a pixel, and its band.
    pub fn show(self, rgb: [f32; 3]) -> ([f32; 3], usize) {
        let brightness = self.measure(rgb);
        let i = self.find(brightness);
        let grey = [(brightness / 100.0).clamp(0.0, 1.0); 3];
        (self.bands()[i].color.unwrap_or(grey), i)
    }
}

/// `false_levels(rgb)` and `false_exposure(rgb)`, which do the same as
/// [`FalseColor::show`]. They need the transfer functions.
pub fn wgsl() -> String {
    let list = |v: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", v[0], v[1], v[2]);
    let mut s = String::new();
    for scale in FalseColor::ALL {
        let weights = |g: Gamut| list(g.luma());
        let (name, measure) = match scale {
            FalseColor::Levels => (
                "levels",
                format!("dot(c, {}) * 100.0", weights(Gamut::Rec709)),
            ),
            FalseColor::Exposure => {
                let light = "vec3<f32>(acescct_light(c.r), acescct_light(c.g), acescct_light(c.b))";
                let sum = format!("dot({light}, {})", weights(Gamut::AcesAp1));
                (
                    "exposure",
                    format!("log2(max({sum}, {DARKEST:?}) / {GREY:?})"),
                )
            }
        };
        s += &format!("fn false_{name}(c: vec3<f32>) -> vec3<f32> {{\n    let b = {measure};\n");
        for band in scale.bands() {
            let color = band.color.map_or("vec3<f32>(b / 100.0)".into(), list);
            s += &match band.end.is_finite() {
                true => format!("    if b < {:?} {{ return {color}; }}\n", band.end),
                false => format!("    return {color};\n}}\n"),
            };
        }
    }
    s + "fn acescct_light(v: f32) -> f32 {\n    return select(exp2(v * 17.52 - 9.72), (v - 0.0729055341958355) / 10.5402377416545, v <= 0.155251141552511);\n}\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stops_are_counted_from_middle_grey() {
        let scale = FalseColor::Exposure;
        for stop in -6..=6 {
            let light = GREY * (stop as f32).exp2();
            let code = Transfer::AcesCct.encode(light);
            let found = scale.measure([code; 3]);
            assert!((found - stop as f32).abs() < 1e-3, "{stop}: {found}");
            // Black has the first band for itself.
            assert_eq!(scale.find(found), (stop + 7) as usize);
        }
        assert_eq!(scale.find(scale.measure([0.0; 3])), 0);
        assert_eq!(scale.find(scale.measure([5.0; 3])), scale.bands().len() - 1);
    }

    #[test]
    fn bands_follow_each_other() {
        for scale in FalseColor::ALL {
            let mut ends = scale.bands().iter().map(|b| b.end);
            assert!(ends.clone().is_sorted());
            assert_eq!(ends.next_back(), Some(f32::INFINITY));
        }
        let (grey, _) = FalseColor::Levels.show([0.7; 3]);
        assert!(grey.iter().all(|v| (v - 0.7).abs() < 1e-5));
        let (black, first) = FalseColor::Levels.show([0.0; 3]);
        assert!(first == 0 && black[2] > black[1]);
    }
}
