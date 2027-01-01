//! What an HDR10 file says about its pictures, so that a display can fit them
//! into what it can show (SMPTE ST 2086, CTA-861.3).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::render::aces_peak_nits;
use super::{Gamut, OutputTransform, ToneMap, Transfer};

/// How bright the pictures of a video get, in cd/m². The light of a pixel is
/// that of its strongest channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightLevel {
    /// The brightest pixel (MaxCLL).
    pub max_cll: u16,
    /// The brightest average of a frame (MaxFALL).
    pub max_fall: u16,
}

/// Finds the [`LightLevel`] of PQ frames, looking at one after the other.
#[derive(Debug, Clone)]
pub struct LightMeter {
    /// cd/m² for every 16-bit code value.
    nits: Vec<f32>,
    brightest: u16,
    average: f64,
}

impl Default for LightMeter {
    fn default() -> Self {
        let nits = |v: u16| Transfer::Pq.decode(v as f32 / 65535.0) * 100.0;
        Self {
            nits: (0..=u16::MAX).map(nits).collect(),
            brightest: 0,
            average: 0.0,
        }
    }
}

impl LightMeter {
    pub fn add(&mut self, frame: &[[u16; 4]]) {
        const PART: usize = 1 << 14;
        let (brightest, sum) = frame
            .par_chunks(PART)
            .map(|part| {
                let light = part.iter().map(|[r, g, b, _]| *r.max(g).max(b));
                light.fold((0, 0.0), |(most, sum), v| {
                    (v.max(most), sum + self.nits[v as usize] as f64)
                })
            })
            .reduce(|| (0, 0.0), |a, b| (a.0.max(b.0), a.1 + b.1));
        self.brightest = self.brightest.max(brightest);
        self.average = self.average.max(sum / frame.len().max(1) as f64);
    }

    pub fn level(&self) -> LightLevel {
        LightLevel {
            max_cll: self.nits[self.brightest as usize].round() as u16,
            max_fall: self.average.round() as u16,
        }
    }
}

/// The display that a grade was made for, and the light in its pictures if that
/// is known.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mastering {
    /// Red, green, blue and white in CIE xy.
    pub primaries: [[f64; 2]; 4],
    pub peak_nits: f32,
    pub light: Option<LightLevel>,
}

impl Mastering {
    /// cd/m² of black on the display, which is only ever stated, not used.
    pub const BLACK_NITS: f64 = 0.0001;

    /// `None` unless the output is PQ: other files do not carry this.
    pub fn of(output: &OutputTransform, light: Option<LightLevel>) -> Option<Self> {
        if output.space.transfer != Transfer::Pq {
            return None;
        }
        let gamut: Gamut = match output.tone_map {
            ToneMap::Aces2 { limit } => limit.gamut(output.used_gamut()),
            _ => output.used_gamut(),
        };
        Some(Self {
            primaries: gamut.primaries(),
            peak_nits: match output.tone_map {
                ToneMap::Aces1 { peak } => aces_peak_nits(peak),
                _ => output.effective_peak(),
            },
            light,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_brightest_pixel_and_frame_are_found() {
        let code = |nits: f32| (Transfer::Pq.encode(nits / 100.0) * 65535.0).round() as u16;
        let dark = vec![[code(10.0), code(50.0), 0, u16::MAX]; 100];
        let mut lit = dark.clone();
        lit[7] = [0, 0, code(1000.0), 0];
        let mut m = LightMeter::default();
        assert_eq!(m.level(), LightLevel::default());
        m.add(&lit);
        m.add(&dark);
        // 99 pixels of 50 and one of 1000.
        assert_eq!(
            m.level(),
            LightLevel {
                max_cll: 1000,
                max_fall: 60
            }
        );
    }

    #[test]
    fn only_pq_has_a_mastering_display() {
        let mut o = OutputTransform::default();
        assert_eq!(Mastering::of(&o, None), None);
        o.space = "rec2100-pq".parse().unwrap();
        let m = Mastering::of(&o, None).unwrap();
        assert_eq!(
            (m.peak_nits, m.primaries),
            (1000.0, Gamut::Rec2020.primaries())
        );
        o.tone_map = ToneMap::Aces2 {
            limit: super::super::Aces2Limit::P3D65,
        };
        assert_eq!(
            Mastering::of(&o, None).unwrap().primaries,
            Gamut::P3D65.primaries()
        );
        (o.tone_map, o.gamut_limit) = (ToneMap::Auto, Some(Gamut::P3D65));
        let limited = Mastering::of(&o, None).unwrap();
        assert_eq!(limited.primaries, Gamut::P3D65.primaries());
    }
}
