//! Planar YUV, as video decoders produce it, to full-range RGB. Values beyond
//! the nominal range, common in camera footage, are kept.

use rayon::prelude::*;

use crate::image::Image;

/// How the planes of a frame are stored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YuvFormat {
    /// Chroma planes are halved in width or height.
    pub half: [bool; 2],
    pub depth: u32,
    pub full_range: bool,
    /// Whether chroma samples coincide with the first luma sample of their
    /// pair, instead of lying between the two.
    pub on_luma: [bool; 2],
    /// Weights of red and blue in luma.
    pub weights: [f32; 2],
    /// Cb and Cr alternate in one plane, and all values are in the high bits of
    /// their words, as video units of graphics cards have them (NV12 and P010).
    pub paired: bool,
}

/// Constants of the conversion, shared with the shader.
#[derive(Debug, Clone, Copy)]
pub struct YuvMatrix {
    pub black: f32,
    pub y_gain: f32,
    pub c_gain: f32,
    pub grey: f32,
    pub r_cr: f32,
    pub g_cb: f32,
    pub g_cr: f32,
    pub b_cb: f32,
}

impl YuvFormat {
    /// Interpret FFmpeg's names. `None` for formats that need its converter.
    pub fn parse(pix_fmt: &str, range: &str, location: &str, weights: [f32; 2]) -> Option<Self> {
        let jpeg = pix_fmt.starts_with("yuvj");
        let rest = pix_fmt
            .strip_prefix("yuvj")
            .or_else(|| pix_fmt.strip_prefix("yuv"))?;
        let (sampling, depth) = rest.split_once('p')?;
        let half = match sampling {
            "420" => [true, true],
            "422" => [true, false],
            "444" => [false, false],
            _ => return None,
        };
        let depth = match depth {
            "" => 8,
            "9le" => 9,
            "10le" => 10,
            "12le" => 12,
            "14le" => 14,
            "16le" => 16,
            _ => return None,
        };
        let on_luma = match location {
            "center" => [false, false],
            "topleft" => [true, true],
            _ => [!jpeg, false],
        };
        Some(Self {
            half,
            depth,
            full_range: jpeg || range == "pc",
            on_luma,
            weights,
            paired: false,
        })
    }

    pub fn chroma_size(&self, w: usize, h: usize) -> [usize; 2] {
        [
            if self.half[0] { w.div_ceil(2) } else { w },
            if self.half[1] { h.div_ceil(2) } else { h },
        ]
    }

    /// How far values are above the lowest bits of their words.
    pub fn raised(&self) -> u32 {
        match self.paired && self.depth > 8 {
            true => 16 - self.depth,
            false => 0,
        }
    }

    /// Bytes of one frame.
    pub fn bytes(&self, w: usize, h: usize) -> usize {
        let [cw, ch] = self.chroma_size(w, h);
        (w * h + 2 * cw * ch) * if self.depth > 8 { 2 } else { 1 }
    }

    pub fn matrix(&self) -> YuvMatrix {
        let unit = (1u32 << (self.depth - 8)) as f32;
        let (black, y_gain, c_gain) = if self.full_range {
            let top = ((1u32 << self.depth) - 1) as f32;
            (0.0, 1.0 / top, 1.0 / top)
        } else {
            (16.0 * unit, 1.0 / (219.0 * unit), 1.0 / (224.0 * unit))
        };
        let [kr, kb] = self.weights;
        let kg = 1.0 - kr - kb;
        let (r_cr, b_cb) = (2.0 * (1.0 - kr), 2.0 * (1.0 - kb));
        YuvMatrix {
            black,
            y_gain,
            c_gain,
            grey: 128.0 * unit,
            r_cr,
            g_cb: -kb * b_cb / kg,
            g_cr: -kr * r_cr / kg,
            b_cb,
        }
    }

    /// Convert one frame of [`Self::bytes`] bytes.
    pub fn to_image(&self, data: &[u8], width: u32, height: u32) -> Image {
        let (w, h) = (width as usize, height as usize);
        let [cw, ch] = self.chroma_size(w, h);
        let wide = self.depth > 8;
        let step = if wide { 2 } else { 1 };
        let (luma, chroma) = data.split_at(w * h * step);
        // Where the two start, and from one value to the next.
        let (cr_at, apart) = match self.paired {
            true => (step, 2),
            false => (cw * ch * step, 1),
        };
        let (cb, cr) = (chroma, &chroma[cr_at.min(chroma.len())..]);
        let raised = self.raised();
        let row = |plane: &[u8], apart: usize, y: usize, out: &mut [f32]| {
            let values = &plane[y * out.len() * apart * step..];
            if wide {
                let values = values.as_chunks::<2>().0.iter().step_by(apart);
                for (o, b) in out.iter_mut().zip(values) {
                    *o = (u16::from_le_bytes(*b) >> raised) as f32;
                }
            } else {
                for (o, b) in out.iter_mut().zip(values.iter().step_by(apart)) {
                    *o = *b as f32;
                }
            }
        };
        let m = self.matrix();
        let mut out = vec![[0.0f32; 4]; w * h];
        out.par_chunks_mut(w).enumerate().for_each_init(
            || vec![0.0f32; w * 3 + cw * 2],
            |scratch, (y, out)| {
                let (l, rest) = scratch.split_at_mut(w);
                let (u, rest) = rest.split_at_mut(w);
                let (v, rest) = rest.split_at_mut(w);
                let (near, far) = rest.split_at_mut(cw);
                row(luma, 1, y, l);
                for (plane, to) in [(cb, &mut *u), (cr, &mut *v)] {
                    let (a, b, t) = between(y, self.half[1], self.on_luma[1], ch);
                    row(plane, apart, a, near);
                    if t > 0.0 {
                        row(plane, apart, b, far);
                        for (n, f) in near.iter_mut().zip(&*far) {
                            *n += (*f - *n) * t;
                        }
                    }
                    widen(near, to, self.half[0], self.on_luma[0]);
                }
                for (((o, l), u), v) in out.iter_mut().zip(&*l).zip(&*u).zip(&*v) {
                    let y = (l - m.black) * m.y_gain;
                    let (cb, cr) = ((u - m.grey) * m.c_gain, (v - m.grey) * m.c_gain);
                    *o = [
                        y + m.r_cr * cr,
                        y + m.g_cb * cb + m.g_cr * cr,
                        y + m.b_cb * cb,
                        1.0,
                    ];
                }
            },
        );
        Image {
            width,
            height,
            pixels: out,
        }
    }

    /// Encode rows of 16-bit RGBA codes; alpha is dropped. Eight-bit results
    /// are dithered so that smooth gradients do not turn into bands.
    pub fn encode(&self, rgba: &[u16], width: u32, height: u32) -> Vec<u8> {
        let (w, h) = (width as usize, height as usize);
        assert_eq!(rgba.len(), w * h * 4, "the frame has the wrong size");
        let [cw, ch] = self.chroma_size(w, h);
        let m = self.matrix();
        let [kr, kb] = self.weights;
        let kg = 1.0 - kr - kb;
        let step = if self.depth > 8 { 2 } else { 1 };
        let top = ((1u32 << self.depth) - 1) as f32;
        let put = |out: &mut [u8], y: usize, values: &[f32]| {
            for (x, v) in values.iter().enumerate() {
                if step == 2 {
                    let v = (v + 0.5).clamp(0.0, top) as u16;
                    out[x * 2..][..2].copy_from_slice(&v.to_le_bytes());
                } else {
                    out[x] = (v + dither(x, y)).clamp(0.0, top) as u8;
                }
            }
        };
        // Blue and red difference of a row at full width.
        let difference = |y: usize, cb: &mut [f32], cr: &mut [f32]| {
            let row = rgba[y * w * 4..][..w * 4].as_chunks::<4>().0;
            for ((p, cb), cr) in row.iter().zip(cb).zip(cr) {
                let [r, g, b] = [p[0], p[1], p[2]].map(|v| v as f32 / 65535.0);
                let l = kr * r + kg * g + kb * b;
                *cb = (b - l) / m.b_cb;
                *cr = (r - l) / m.r_cr;
            }
        };
        let mut out = vec![0u8; self.bytes(w, h)];
        let (luma, chroma) = out.split_at_mut(w * h * step);
        let (cb, cr) = chroma.split_at_mut(cw * ch * step);
        luma.par_chunks_mut(w * step).enumerate().for_each_init(
            || vec![0.0f32; w],
            |line, (y, out)| {
                let row = rgba[y * w * 4..][..w * 4].as_chunks::<4>().0;
                for (p, l) in row.iter().zip(line.iter_mut()) {
                    let [r, g, b] = [p[0], p[1], p[2]].map(|v| v as f32 / 65535.0);
                    *l = (kr * r + kg * g + kb * b) / m.y_gain + m.black;
                }
                put(out, y, line);
            },
        );
        let rows = cb
            .par_chunks_mut(cw * step)
            .zip(cr.par_chunks_mut(cw * step));
        rows.enumerate().for_each_init(
            || vec![0.0f32; w * 4 + cw],
            |scratch, (y, (out_b, out_r))| {
                let (b, rest) = scratch.split_at_mut(w);
                let (r, rest) = rest.split_at_mut(w);
                let (b2, rest) = rest.split_at_mut(w);
                let (r2, narrow) = rest.split_at_mut(w);
                if self.half[1] {
                    difference(y * 2, b, r);
                    // Chroma sited on luma rows takes the even row alone.
                    if !self.on_luma[1] && y * 2 + 1 < h {
                        difference(y * 2 + 1, b2, r2);
                        for (a, n) in b.iter_mut().zip(&*b2).chain(r.iter_mut().zip(&*r2)) {
                            *a = (*a + n) * 0.5;
                        }
                    }
                } else {
                    difference(y, b, r);
                }
                for (full, out) in [(b, out_b), (r, out_r)] {
                    shrink(full, narrow, self.half[0], self.on_luma[0]);
                    for v in narrow.iter_mut() {
                        *v = *v / m.c_gain + m.grey;
                    }
                    put(out, y, narrow);
                }
            },
        );
        if self.paired {
            self.pair(&mut out, w * h * 2);
        }
        out
    }

    /// Turn planes into the layout of [`Self::paired`], whose chroma starts at `luma`.
    fn pair(&self, planes: &mut [u8], luma: usize) {
        let up = 16 - self.depth;
        let raise = |b: &[u8]| (u16::from_le_bytes([b[0], b[1]]) << up).to_le_bytes();
        let (y, chroma) = planes.split_at_mut(luma);
        y.par_chunks_mut(2).for_each(|b| {
            let v = raise(b);
            b.copy_from_slice(&v);
        });
        let from = chroma.to_vec();
        let (cb, cr) = from.split_at(from.len() / 2);
        let from = cb.par_chunks(2).zip(cr.par_chunks(2));
        chroma.par_chunks_mut(4).zip(from).for_each(|(to, (b, r))| {
            to[..2].copy_from_slice(&raise(b));
            to[2..].copy_from_slice(&raise(r));
        });
    }
}

/// Rounding offset between 0 and 1, exclusive, in an 8 × 8 Bayer pattern.
fn dither(x: usize, y: usize) -> f32 {
    let (x, y) = (x as u32, y as u32);
    let mut v = 0;
    for bit in 0..3 {
        let (a, b) = ((x >> bit) & 1, (y >> bit) & 1);
        v |= ((a ^ b) << 1 | b) << (2 * (2 - bit));
    }
    (v as f32 + 0.5) / 64.0
}

/// Halve a chroma row without aliasing; the counterpart of [`widen`].
fn shrink(full: &[f32], out: &mut [f32], half: bool, on_luma: bool) {
    if !half {
        out.copy_from_slice(full);
        return;
    }
    let at = |i: isize| full[i.clamp(0, full.len() as isize - 1) as usize];
    for (x, o) in out.iter_mut().enumerate() {
        let i = 2 * x as isize;
        *o = if on_luma {
            (16.0 * at(i) + 9.0 * (at(i - 1) + at(i + 1)) - at(i - 3) - at(i + 3)) / 32.0
        } else {
            (at(i) + at(i + 1)) * 0.5
        };
    }
}

/// The two chroma rows around a luma row and the weight of the second.
fn between(y: usize, half: bool, on_luma: bool, rows: usize) -> (usize, usize, f32) {
    if !half {
        return (y, y, 0.0);
    }
    let i = y / 2;
    match (y.is_multiple_of(2), on_luma) {
        (true, true) => (i, i, 0.0),
        (false, true) => (i, (i + 1).min(rows - 1), 0.5),
        (true, false) => (i, i.saturating_sub(1), 0.25),
        (false, false) => (i, (i + 1).min(rows - 1), 0.25),
    }
}

/// Interpolate a chroma row to the luma positions.
fn widen(c: &[f32], out: &mut [f32], half: bool, on_luma: bool) {
    if !half {
        out.copy_from_slice(c);
        return;
    }
    let at = |i: isize| c[i.clamp(0, c.len() as isize - 1) as usize];
    for (x, o) in out.iter_mut().enumerate() {
        let i = (x / 2) as isize;
        *o = match (x.is_multiple_of(2), on_luma) {
            (true, true) => at(i),
            (false, true) => (9.0 * (at(i) + at(i + 1)) - at(i - 1) - at(i + 2)) / 16.0,
            (true, false) => at(i) * 0.75 + at(i - 1) * 0.25,
            (false, false) => at(i) * 0.75 + at(i + 1) * 0.25,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REC709: [f32; 2] = [0.2126, 0.0722];

    fn flat(layout: YuvFormat, w: usize, h: usize, yuv: [u16; 3]) -> Vec<u8> {
        let [cw, ch] = layout.chroma_size(w, h);
        let mut out = Vec::new();
        for (v, n) in yuv.into_iter().zip([w * h, cw * ch, cw * ch]) {
            for _ in 0..n {
                let b = v.to_le_bytes();
                out.extend_from_slice(if layout.depth > 8 { &b } else { &b[..1] });
            }
        }
        assert_eq!(out.len(), layout.bytes(w, h));
        out
    }

    #[test]
    fn reference_levels_map_to_pure_colors() {
        // 75 % and 100 % bars from ITU-R BT.709 in 8 and 10 bits.
        let cases = [
            ("yuv420p", [235u16, 128, 128], [1.0, 1.0, 1.0]),
            ("yuv420p", [16, 128, 128], [0.0, 0.0, 0.0]),
            ("yuv420p", [63, 102, 240], [1.0, 0.0, 0.0]),
            ("yuv422p10le", [940, 512, 512], [1.0, 1.0, 1.0]),
            ("yuv422p10le", [250, 409, 960], [1.0, 0.0, 0.0]),
            ("yuv444p10le", [127, 960, 471], [0.0, 0.0, 1.0]),
        ];
        for (format, yuv, want) in cases {
            let l = YuvFormat::parse(format, "tv", "left", REC709).unwrap();
            let px = l.to_image(&flat(l, 5, 3, yuv), 5, 3).pixels;
            assert_eq!(px.len(), 15);
            for p in px {
                for c in 0..3 {
                    assert!((p[c] - want[c]).abs() < 0.006, "{format} {yuv:?}: {p:?}");
                }
            }
        }
    }

    #[test]
    fn chroma_ramps_stay_straight() {
        // A linear chroma ramp must come out linear, whatever the siting.
        for (on_luma, first) in [(true, 0.0), (false, -0.25)] {
            let c: Vec<f32> = (0..16).map(|i| i as f32).collect();
            let mut out = vec![0.0; 32];
            widen(&c, &mut out, true, on_luma);
            for (x, v) in out.iter().enumerate().take(26).skip(4) {
                assert!((v - (first + x as f32 * 0.5)).abs() < 1e-5, "{x}: {v}");
            }
        }
    }

    #[test]
    fn encoding_and_converting_back_returns_the_picture() {
        let (w, h) = (64u32, 36u32);
        let rgb = |x: u32, y: u32| {
            let (u, v) = (x as f32 / 63.0, y as f32 / 35.0);
            [0.1 + 0.8 * u, 0.9 - 0.5 * v, 0.2 + 0.6 * u * v]
        };
        let code = |c: f32| (c * 65535.0 + 0.5) as u16;
        let rgba: Vec<u16> = (0..h)
            .flat_map(|y| (0..w).map(move |x| rgb(x, y)))
            .flat_map(|[r, g, b]| [code(r), code(g), code(b), u16::MAX])
            .collect();
        for (format, limit) in [
            ("yuv422p10le", 0.004),
            ("yuv420p10le", 0.006),
            ("yuv420p", 0.02),
        ] {
            let f = YuvFormat::parse(format, "tv", "left", REC709).unwrap();
            let back = f.to_image(&f.encode(&rgba, w, h), w, h);
            for y in 2..h - 2 {
                for x in 4..w - 4 {
                    let (got, want) = (back.at(x, y), rgb(x, y));
                    for c in 0..3 {
                        let d = (got[c] - want[c]).abs();
                        assert!(d < limit, "{format} {x},{y}: {got:?} {want:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn dither_keeps_the_average_and_exact_codes() {
        let all = (0..64).map(|i| dither(i % 8, i / 8));
        assert!((all.clone().sum::<f32>() / 64.0 - 0.5).abs() < 1e-6);
        assert!(all.clone().all(|d| (100.0 + d) as u8 == 100));
        let mut sorted: Vec<_> = all.collect();
        sorted.sort_by(f32::total_cmp);
        assert!(sorted.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn unusual_formats_are_left_to_ffmpeg() {
        for f in ["nv12", "yuva444p12le", "gbrp10le", "yuv410p", "yuv422p10be"] {
            assert!(YuvFormat::parse(f, "tv", "", REC709).is_none(), "{f}");
        }
    }
}
