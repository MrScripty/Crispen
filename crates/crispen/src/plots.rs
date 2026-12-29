//! Scopes drawn as pictures, for callers without a scope display of their own.

use crispen_core::color::Gamut;
use crispen_core::scopes::{
    CIE_SIZE, LEVELS, Scopes, VECTORSCOPE_SIZE, WAVEFORM_COLUMNS, from_chroma,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScopeKind {
    /// Luma by horizontal position.
    Waveform,
    /// Red, green and blue waveforms side by side.
    Parade,
    Vectorscope,
    Histogram,
    /// CIE 1931 chromaticity.
    Cie,
}

const TINT: [[f32; 3]; 4] = [
    [1.0, 0.25, 0.2],
    [0.25, 1.0, 0.35],
    [0.3, 0.5, 1.0],
    [0.9, 0.9, 0.9],
];
const W: usize = WAVEFORM_COLUMNS;
const H: usize = 512;
/// Levels in a row of the picture.
const STEP: usize = LEVELS / H;
const _: () = assert!(VECTORSCOPE_SIZE == H && CIE_SIZE == H);

/// RGBA8 picture of a scope as `(width, height, pixels)`. Levels rise upward,
/// with grid lines at every quarter of the range. `gamut` is that of the output.
pub fn plot(s: &Scopes, kind: ScopeKind, gamut: Gamut) -> (u32, u32, Vec<[u8; 4]>) {
    let wide = !matches!(kind, ScopeKind::Vectorscope | ScopeKind::Cie);
    let (w, h) = (if wide { W } else { H }, H);
    let luma = gamut.luma();
    let mut px = vec![[0.03f32; 3]; w * h];
    let peak = |v: u32, scale: f32| 1.0 - (-(v as f32) * scale).exp();
    let wave = |column: usize, row: usize, c: usize| -> u32 {
        let at = column * LEVELS + row * STEP;
        s.waveform[at..at + STEP].iter().map(|b| b[c]).sum()
    };
    let pixels = s
        .histogram
        .iter()
        .map(|b| b[3] as f32)
        .sum::<f32>()
        .max(1.0);
    // Picture columns do not divide evenly among waveform columns.
    let columns: Vec<f32> = s
        .waveform
        .chunks(LEVELS)
        .map(|c| c.iter().map(|b| b[3] as f32).sum::<f32>().max(1.0))
        .collect();
    // Bars of a 256th of the range: a picture of 8 bits would leave finer ones empty.
    let bars: Vec<[u32; 4]> = (s.histogram.as_chunks::<{ LEVELS / 256 }>().0.iter())
        .map(|b| std::array::from_fn(|c| b.iter().map(|n| n[c]).sum()))
        .collect();
    // Clipped pixels would otherwise flatten everything else.
    let tops: [f32; 4] = std::array::from_fn(|c| {
        let inner = bars[1..bars.len() - 1].iter().map(|b| b[c]).max();
        inner.unwrap_or(1).max(1) as f32
    });
    let line = |i: usize| i.is_multiple_of(H / 4) || i == H - 1;
    for y in 0..h {
        let level = h - 1 - y;
        for x in 0..w {
            let out = &mut px[y * w + x];
            let grid = if wide {
                line(y)
            } else {
                x == w / 2 || y == h / 2
            };
            if grid && kind != ScopeKind::Cie {
                *out = [0.16; 3];
            }
            let mut add = |tint: [f32; 3], v: f32| (0..3).for_each(|c| out[c] += tint[c] * v);
            match kind {
                ScopeKind::Waveform => add(TINT[3], peak(wave(x, level, 3), 60.0 / columns[x])),
                ScopeKind::Parade => {
                    let c = (x * 3 / w).min(2);
                    let column = (x * 3 - c * w).min(W - 1);
                    add(
                        TINT[c],
                        peak(wave(column, level, c), 60.0 / columns[column]),
                    );
                }
                ScopeKind::Histogram => {
                    for (c, tint) in TINT.iter().enumerate().take(3) {
                        let bar = bars[x * bars.len() / w][c] as f32 / tops[c];
                        if bar * (h - 1) as f32 >= level as f32 {
                            add(*tint, 0.55);
                        }
                    }
                }
                ScopeKind::Vectorscope => {
                    let v = peak(
                        s.vectorscope[level * VECTORSCOPE_SIZE + x],
                        16000.0 / pixels,
                    );
                    let at = |i: usize| i as f32 / (VECTORSCOPE_SIZE - 1) as f32 - 0.5;
                    let hue = from_chroma(luma, [at(x), at(level)]);
                    add(hue.map(|c| 0.75 + c), v);
                }
                ScopeKind::Cie => {
                    add(TINT[3], peak(s.cie[level * CIE_SIZE + x], 16000.0 / pixels));
                }
            }
        }
    }
    let bytes = px.iter().map(|p| {
        let [r, g, b] = p.map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 1.8) * 255.0) as u8);
        [r, g, b, 255]
    });
    (w as u32, h as u32, bytes.collect())
}
