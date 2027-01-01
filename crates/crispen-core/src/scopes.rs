//! Signal analysis of a finished frame.
//!
//! Scopes read display code values, so they show exactly what is on screen.

use serde::{Deserialize, Serialize};

use crate::color::gamut::Gamut;
use crate::color::space::ColorSpace;
use crate::color::transfer::decode_rgb;
use crate::image::Image;
use crate::math::{apply, dot, to_f32};

/// Every level of a 10-bit signal has a bin of its own.
pub const LEVELS: usize = 1024;
pub const WAVEFORM_COLUMNS: usize = 512;
pub const VECTORSCOPE_SIZE: usize = 512;
pub const CIE_SIZE: usize = 512;
/// Largest x and y chromaticity on the CIE plot.
pub const CIE_EXTENT: f32 = 0.9;

/// Length of a measurement on the GPU: histogram, waveform, vectorscope and
/// chromaticity one after another, in the layout of [`Scopes`].
pub const WORDS: usize =
    (1 + WAVEFORM_COLUMNS) * LEVELS * 4 + VECTORSCOPE_SIZE * VECTORSCOPE_SIZE + CIE_SIZE * CIE_SIZE;

/// The sizes above for shaders.
pub fn wgsl_constants() -> String {
    let vector = (1 + WAVEFORM_COLUMNS) * LEVELS * 4;
    let mut s = format!("const CIE_EXTENT: f32 = {CIE_EXTENT};\n");
    for (name, v) in [
        ("SCOPE_LEVELS", LEVELS),
        ("WAVEFORM_COLUMNS", WAVEFORM_COLUMNS),
        ("VECTORSCOPE_SIZE", VECTORSCOPE_SIZE),
        ("CIE_SIZE", CIE_SIZE),
        ("SCOPE_WAVEFORM", LEVELS * 4),
        ("SCOPE_VECTOR", vector),
        ("SCOPE_CIE", vector + VECTORSCOPE_SIZE * VECTORSCOPE_SIZE),
    ] {
        s += &format!("const {name}: u32 = {v}u;\n");
    }
    s
}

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

/// Transfer function, matrix to XYZ and luma weights, in the parameter buffer's
/// layout.
pub fn params(space: ColorSpace) -> Vec<f32> {
    let t = space.transfer.params();
    let mut p = vec![t.kind as f32];
    p.extend(t.p);
    p.extend(to_f32(&space.gamut.to_xyz_native()));
    p.extend(space.gamut.luma());
    p
}

/// Blue and red color difference signals of a code value, each −0.5..0.5, by the
/// weights of [`crate::color::Gamut::luma`].
pub fn chroma(luma: [f32; 3], rgb: [f32; 3]) -> [f32; 2] {
    let y = dot(luma, rgb);
    [(2, rgb[2]), (0, rgb[0])].map(|(k, v)| (v - y) / (2.0 * (1.0 - luma[k])))
}

/// The other way: a color without luma that has these color difference signals.
pub fn from_chroma(luma: [f32; 3], [cb, cr]: [f32; 2]) -> [f32; 3] {
    let (r, b) = (cr * 2.0 * (1.0 - luma[0]), cb * 2.0 * (1.0 - luma[2]));
    [r, -(luma[0] * r + luma[2] * b) / luma[1], b]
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
    let luma = space.gamut.luma();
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
        let values = [c[0], c[1], c[2], dot(luma, c)];
        for (k, v) in values.into_iter().enumerate() {
            let l = level(v);
            s.histogram[l][k] += 1;
            s.waveform[column * LEVELS + l][k] += 1;
        }
        let at =
            |v: f32| ((v + 0.5).clamp(0.0, 1.0) * (VECTORSCOPE_SIZE - 1) as f32 + 0.5) as usize;
        let [cb, cr] = chroma(luma, c);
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
    /// How many of all pixels, 0..1, have a color that a gamut does not hold. Those right
    /// at its edge do not count.
    pub fn outside(&self, gamut: Gamut) -> f32 {
        /// In steps of the plot, whose places are rounded.
        const EDGE: f64 = 1.5;
        let [r, g, b, _] = gamut.primaries();
        let step = f64::from(CIE_EXTENT) / (CIE_SIZE - 1) as f64;
        let beyond = |p: [f64; 2]| {
            [(r, g), (g, b), (b, r)].iter().any(|(a, b)| {
                let (dx, dy): (f64, f64) = (b[0] - a[0], b[1] - a[1]);
                let side = dx * (p[1] - a[1]) - dy * (p[0] - a[0]);
                side < -EDGE * step * dx.hypot(dy)
            })
        };
        let counted = self.cie.iter().enumerate().filter(|(_, n)| **n > 0);
        let out =
            counted.filter(|(i, _)| beyond([i % CIE_SIZE, i / CIE_SIZE].map(|v| v as f64 * step)));
        let out: u64 = out.map(|(_, n)| u64::from(*n)).sum();
        let all: u64 = self.histogram.iter().map(|b| u64::from(b[3])).sum();
        out as f32 / all.max(1) as f32
    }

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
    fn colors_that_a_gamut_lacks_are_counted() {
        // The three colors of P3 and of Rec.2020, and grey.
        let space: ColorSpace = "rec2020/linear".parse().unwrap();
        let p3 = to_f32(&Gamut::P3D65.convert_to(Gamut::Rec2020));
        let img = Image::from_fn(8, 1, |x, _| {
            let mut v = [0.0; 3];
            match x {
                0..=5 => v[x as usize % 3] = 0.5,
                _ => v = [0.2; 3],
            }
            if x < 3 {
                v = apply(&p3, v).map(|c| c.max(0.0));
            }
            [v[0], v[1], v[2], 1.0]
        });
        let s = measure(&img, space);
        let out = [Gamut::Rec2020, Gamut::P3D65, Gamut::Rec709].map(|g| s.outside(g));
        // The blue of P3 is that of Rec.709.
        assert_eq!(out, [0.0, 3.0 / 8.0, 5.0 / 8.0]);
    }

    #[test]
    fn neutral_ramp_measures_as_neutral() {
        let img = Image::from_fn(LEVELS as u32, 4, |x, _| {
            let v = x as f32 / (LEVELS - 1) as f32;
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

    #[test]
    fn chroma_follows_the_output() {
        for gamut in [Gamut::Rec709, Gamut::Rec2020] {
            let luma = gamut.luma();
            assert!((luma.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            // Pure blue and pure red reach the ends of their axes.
            assert!((chroma(luma, [0.0, 0.0, 1.0])[0] - 0.5).abs() < 1e-6);
            assert!((chroma(luma, [1.0, 0.0, 0.0])[1] - 0.5).abs() < 1e-6);
            let c = [0.7, 0.2, 0.4];
            let back = from_chroma(luma, chroma(luma, c));
            let y = dot(luma, c);
            assert!((0..3).all(|k| (back[k] + y - c[k]).abs() < 1e-6));
        }
        // Green is where the two standards differ most.
        let green = |g: Gamut| chroma(g.luma(), [0.0, 1.0, 0.0]);
        assert!((green(Gamut::Rec709)[0] + 0.3854).abs() < 1e-4);
        assert!((green(Gamut::Rec2020)[0] + 0.3604).abs() < 1e-4);
    }
}
