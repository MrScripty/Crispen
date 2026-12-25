//! Scopes drawn as pictures, for callers without a scope display of their own.

use crispen_core::scopes::{CIE_SIZE, LEVELS, Scopes, VECTORSCOPE_SIZE, WAVEFORM_COLUMNS};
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
const H: usize = LEVELS;

/// RGBA8 picture of a scope as `(width, height, pixels)`. Levels rise upward,
/// with grid lines at every quarter of the range.
pub fn plot(s: &Scopes, kind: ScopeKind) -> (u32, u32, Vec<[u8; 4]>) {
    let wide = !matches!(kind, ScopeKind::Vectorscope | ScopeKind::Cie);
    let (w, h) = (if wide { W } else { 256 }, H);
    let mut px = vec![[0.03f32; 3]; w * h];
    let peak = |v: u32, scale: f32| 1.0 - (-(v as f32) * scale).exp();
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
    let line = |i: usize| i.is_multiple_of(LEVELS / 4) || i == LEVELS - 1;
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
                ScopeKind::Waveform => add(
                    TINT[3],
                    peak(s.waveform[x * LEVELS + level][3], 60.0 / columns[x]),
                ),
                ScopeKind::Parade => {
                    let c = (x * 3 / w).min(2);
                    let column = (x * 3 - c * w).min(W - 1);
                    add(
                        TINT[c],
                        peak(
                            s.waveform[column * LEVELS + level][c],
                            60.0 / columns[column],
                        ),
                    );
                }
                ScopeKind::Histogram => {
                    let bin = x * LEVELS / w;
                    for (c, tint) in TINT.iter().enumerate().take(3) {
                        // Clipped pixels would otherwise flatten everything else.
                        let inner = s.histogram[1..LEVELS - 1].iter().map(|b| b[c]).max();
                        let top = inner.unwrap_or(1).max(1) as f32;
                        if s.histogram[bin][c] as f32 / top * (h - 1) as f32 >= level as f32 {
                            add(*tint, 0.55);
                        }
                    }
                }
                ScopeKind::Vectorscope => {
                    let v = peak(s.vectorscope[level * VECTORSCOPE_SIZE + x], 4000.0 / pixels);
                    let (cb, cr) = (x as f32 / 255.0 - 0.5, level as f32 / 255.0 - 0.5);
                    let hue =
                        [cr * 1.5748, -cb * 0.1873 - cr * 0.4681, cb * 1.8556].map(|c| 0.75 + c);
                    add(hue, v);
                }
                ScopeKind::Cie => {
                    add(TINT[3], peak(s.cie[level * CIE_SIZE + x], 4000.0 / pixels));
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
