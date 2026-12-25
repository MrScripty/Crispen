//! Signal analysis of a finished frame.
//!
//! Scopes read display code values, so they show exactly what is on screen.

use serde::{Deserialize, Serialize};

use crate::color::space::ColorSpace;
use crate::color::transfer::decode_rgb;
use crate::engine::point::LUMA;
use crate::image::Image;
use crate::math::{apply, to_f32};

pub const LEVELS: usize = 256;
pub const WAVEFORM_COLUMNS: usize = 512;
pub const VECTORSCOPE_SIZE: usize = 256;
pub const CIE_SIZE: usize = 256;
/// Largest x and y chromaticity on the CIE plot.
pub const CIE_EXTENT: f32 = 0.9;

/// Counts gathered from one image.
#[derive(Debug, Clone, PartialEq)]
pub struct Scopes {
    /// Red, green, blue and luma histograms of [`LEVELS`] bins.
    pub histogram: Vec<[u32; 4]>,
    /// `[red, green, blue, luma]` counts, `column * LEVELS + level`.
    pub waveform: Vec<[u32; 4]>,
    /// `cr * VECTORSCOPE_SIZE + cb`, both centered on half size.
    pub vectorscope: Vec<u32>,
    /// `y * CIE_SIZE + x` over 0..[`CIE_EXTENT`], black pixels left out.
    pub cie: Vec<u32>,
}

/// Transfer function and matrix to XYZ, in the parameter buffer's layout.
pub fn cie_params(space: ColorSpace) -> Vec<f32> {
    let t = space.transfer.params();
    let mut p = vec![t.kind as f32];
    p.extend(t.p);
    p.extend(to_f32(&space.gamut.to_xyz_native()));
    p
}

/// Rec.709 color difference signals of a code value, each −0.5..0.5.
pub fn chroma(rgb: [f32; 3]) -> [f32; 2] {
    let y = crate::math::dot(LUMA, rgb);
    [(rgb[2] - y) / 1.8556, (rgb[0] - y) / 1.5748]
}

fn level(v: f32) -> usize {
    (v.clamp(0.0, 1.0) * (LEVELS - 1) as f32 + 0.5) as usize
}

/// `space` is how the picture's code values are encoded.
pub fn measure(image: &Image, space: ColorSpace) -> Scopes {
    let (tf, to_xyz) = (
        space.transfer.params(),
        to_f32(&space.gamut.to_xyz_native()),
    );
    let mut s = Scopes {
        histogram: vec![[0; 4]; LEVELS],
        waveform: vec![[0; 4]; WAVEFORM_COLUMNS * LEVELS],
        vectorscope: vec![0; VECTORSCOPE_SIZE * VECTORSCOPE_SIZE],
        cie: vec![0; CIE_SIZE * CIE_SIZE],
    };
    for (i, p) in image.pixels.iter().enumerate() {
        let x = i % image.width as usize;
        let column = x * WAVEFORM_COLUMNS / image.width as usize;
        let c = [p[0], p[1], p[2]];
        let values = [c[0], c[1], c[2], crate::math::dot(LUMA, c)];
        for (k, v) in values.into_iter().enumerate() {
            let l = level(v);
            s.histogram[l][k] += 1;
            s.waveform[column * LEVELS + l][k] += 1;
        }
        let at =
            |v: f32| ((v + 0.5).clamp(0.0, 1.0) * (VECTORSCOPE_SIZE - 1) as f32 + 0.5) as usize;
        let [cb, cr] = chroma(c);
        s.vectorscope[at(cr) * VECTORSCOPE_SIZE + at(cb)] += 1;
        let xyz = apply(&to_xyz, decode_rgb(&tf, c));
        let sum = xyz[0] + xyz[1] + xyz[2];
        if sum > 1e-4 {
            let at = |v: f32| {
                let v = (v / sum / CIE_EXTENT).clamp(0.0, 1.0);
                (v * (CIE_SIZE - 1) as f32 + 0.5) as usize
            };
            s.cie[at(xyz[1]) * CIE_SIZE + at(xyz[0])] += 1;
        }
    }
    s
}

/// Numbers that let a caller judge an image without looking at a plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Statistics {
    /// Per channel and luma, in display code values.
    pub mean: [f32; 4],
    /// 1st, 50th and 99th percentile.
    pub black: [f32; 4],
    pub median: [f32; 4],
    pub white: [f32; 4],
    /// Fraction of pixels at or below 0 and at or above 1.
    pub clipped_low: [f32; 4],
    pub clipped_high: [f32; 4],
    /// Mean chroma magnitude, 0..~0.6.
    pub mean_chroma: f32,
    /// Hue angle of the average color on the vectorscope, degrees.
    pub cast_angle: f32,
    /// Distance of the average color from neutral.
    pub cast_strength: f32,
}

impl Scopes {
    pub fn statistics(&self) -> Statistics {
        let total: u64 = self
            .histogram
            .iter()
            .map(|b| b[3] as u64)
            .sum::<u64>()
            .max(1);
        let value = |i: usize| i as f32 / (LEVELS - 1) as f32;
        let percentile = |p: f64| -> [f32; 4] {
            std::array::from_fn(|k| {
                let goal = (total as f64 * p) as u64;
                let mut seen = 0;
                for (i, b) in self.histogram.iter().enumerate() {
                    seen += b[k] as u64;
                    if seen > goal {
                        return value(i);
                    }
                }
                1.0
            })
        };
        let share = |i: usize| self.histogram[i].map(|n| n as f32 / total as f32);
        let mean = std::array::from_fn(|k| {
            let sum: f64 = self
                .histogram
                .iter()
                .enumerate()
                .map(|(i, b)| b[k] as f64 * value(i) as f64)
                .sum();
            (sum / total as f64) as f32
        });
        let (mut sum, mut magnitude) = ([0.0f64; 2], 0.0f64);
        for (i, &n) in self.vectorscope.iter().enumerate().filter(|(_, n)| **n > 0) {
            let at = |v: usize| v as f64 / (VECTORSCOPE_SIZE - 1) as f64 - 0.5;
            let (cb, cr) = (at(i % VECTORSCOPE_SIZE), at(i / VECTORSCOPE_SIZE));
            sum = [sum[0] + cb * n as f64, sum[1] + cr * n as f64];
            magnitude += cb.hypot(cr) * n as f64;
        }
        let cast = sum.map(|v| v / total as f64);
        Statistics {
            mean,
            black: percentile(0.01),
            median: percentile(0.5),
            white: percentile(0.99),
            clipped_low: share(0),
            clipped_high: share(LEVELS - 1),
            mean_chroma: (magnitude / total as f64) as f32,
            cast_angle: cast[1].atan2(cast[0]).to_degrees() as f32,
            cast_strength: cast[0].hypot(cast[1]) as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_ramp_measures_as_neutral() {
        let img = Image::from_fn(256, 4, |x, _| {
            let v = x as f32 / 255.0;
            [v, v, v, 1.0]
        });
        let s = measure(&img, ColorSpace::SRGB);
        assert!(s.histogram.iter().all(|b| *b == [4; 4]));
        let st = s.statistics();
        assert!(
            st.cast_strength < 0.003 && (st.median[3] - 0.5).abs() < 0.01,
            "{st:?}"
        );
    }
}
