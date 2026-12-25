//! The frame structure of ProRes (SMPTE RDD 36), for coding on a GPU. Slices are
//! independent of each other, and every frame stands alone.

/// Quantized values are read in this order within a block, given as the place
/// `v * 8 + u` of each.
pub const SCAN: [u8; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 20, 13, 6, 7, 14, 21, 28,
    29, 22, 15, 23, 30, 31, 32, 33, 40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44, 51, 58,
    59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// One color component of a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Part {
    /// Where its code is within the frame, in bytes.
    pub start: u32,
    pub len: u32,
    /// Its first macroblock, counted in rows from the top left.
    pub first: u32,
    pub macroblocks: u32,
}

/// Everything about a frame but its code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameLayout {
    pub width: u32,
    pub height: u32,
    /// Chroma in full width.
    pub full_chroma: bool,
    /// Weights of luma and chroma by place in the block.
    pub weights: [[u8; 64]; 2],
    /// Bits of an alpha sample, or 0.
    pub alpha: u32,
    /// Y, Cb, Cr and alpha of every slice.
    pub parts: Vec<[Part; 4]>,
    /// The quantizer scale of every slice.
    pub scales: Vec<u16>,
}

impl FrameLayout {
    pub fn macroblocks(&self) -> [u32; 2] {
        [self.width.div_ceil(16), self.height.div_ceil(16)]
    }

    /// Read a frame's headers. `None` when it is damaged or interlaced, which is
    /// left to FFmpeg.
    pub fn parse(data: &[u8]) -> Option<Self> {
        let byte = |i: usize| data.get(i).copied();
        let short = |i: usize| Some(u16::from_be_bytes([byte(i)?, byte(i + 1)?]));
        if data.get(4..8)? != b"icpf" {
            return None;
        }
        let head = 8;
        let picture = head + short(head)? as usize;
        let version = byte(head + 3)?;
        let (width, height) = (short(head + 8)? as u32, short(head + 10)? as u32);
        let flags = byte(head + 12)?;
        let (chroma, interlaced) = (flags >> 6, flags >> 2 & 3);
        let alpha = byte(head + 17)? as u32 & 15;
        if version > 1 || width == 0 || height == 0 || interlaced != 0 || alpha > 2 || chroma < 2 {
            return None;
        }
        let loaded = byte(head + 19)?;
        let mut at = head + 20;
        let mut matrix = |present: bool, other: [u8; 64]| {
            if !present {
                return Some(other);
            }
            let m = data.get(at..at + 64)?.try_into().ok();
            at += 64;
            m
        };
        let luma = matrix(loaded & 2 != 0, [4; 64])?;
        let weights = [luma, matrix(loaded & 1 != 0, luma)?];

        let table = picture + (byte(picture)? >> 3) as usize;
        let slice = 1u32 << (byte(picture + 7)? >> 4 & 3);
        let mut out = Self {
            width,
            height,
            full_chroma: chroma == 3,
            weights,
            alpha: alpha * 8,
            parts: Vec::new(),
            scales: Vec::new(),
        };
        let [across, down] = out.macroblocks();
        let widths: Vec<u32> = slices(across, slice).collect();
        let count = widths.len() * down as usize;
        let mut start = table + count * 2;
        let places = (0..down).flat_map(|row| {
            widths.iter().scan(row * across, |x, w| {
                *x += w;
                Some((*x - w, *w))
            })
        });
        for (i, (first, macroblocks)) in places.enumerate() {
            let size = short(table + i * 2)? as usize;
            let head = (byte(start)? >> 3) as usize;
            let (y, cb) = (short(start + 2)? as usize, short(start + 4)? as usize);
            let rest = size.checked_sub(head + y + cb)?;
            // Its size is only told when alpha follows.
            let cr = match head {
                8.. => short(start + 6)? as usize,
                _ => rest,
            };
            let a = rest.checked_sub(cr)?;
            if start + size > data.len() {
                return None;
            }
            let part = |offset: usize, len: usize| Part {
                start: (start + head + offset) as u32,
                len: len as u32,
                first,
                macroblocks,
            };
            out.parts.push([
                part(0, y),
                part(y, cb),
                part(y + cb, cr),
                part(y + cb + cr, a),
            ]);
            out.scales.push(match byte(start + 1)? as u16 {
                0 => return None,
                q if q > 128 => 128 + 4 * (q - 128),
                q => q,
            });
            start += size;
        }
        Some(out)
    }
}

/// Widths of the slices in a row of macroblocks.
pub fn slices(mut across: u32, mut width: u32) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        if across == 0 {
            return None;
        }
        while width > across {
            width /= 2;
        }
        across -= width;
        Some(width)
    })
}

/// Bytes ahead of the slice table in frames written here.
pub const HEADER: usize = 8 + 148 + 8;

/// Slices in a frame written here, whose slices are eight macroblocks wide.
pub fn slice_count([across, down]: [u32; 2]) -> u32 {
    (across / 8 + (across % 8).count_ones()) * down
}

/// How strongly each step size quantizes, as `(weight, scale)`, the weight in
/// quarters. The scale stays at 1 while the weights alone tell sizes apart more
/// finely.
pub const STEPS: [(u8, u8); 40] = [
    (16, 1),
    (17, 1),
    (18, 1),
    (19, 1),
    (20, 1),
    (21, 1),
    (22, 1),
    (23, 1),
    (24, 1),
    (26, 1),
    (28, 1),
    (30, 1),
    (32, 1),
    (34, 1),
    (36, 1),
    (40, 1),
    (44, 1),
    (48, 1),
    (52, 1),
    (56, 1),
    (64, 1),
    (72, 1),
    (80, 1),
    (88, 1),
    (96, 1),
    (112, 1),
    (128, 1),
    (144, 1),
    (160, 1),
    (112, 2),
    (128, 2),
    (160, 2),
    (112, 4),
    (160, 4),
    (112, 8),
    (160, 8),
    (160, 16),
    (160, 32),
    (160, 64),
    (160, 128),
];

/// The weight matrix of a step size: fine detail is coarser by up to a half.
pub fn weights(step: usize) -> [u8; 64] {
    let w = STEPS[step].0 as usize;
    // In 96ths, rounded.
    std::array::from_fn(|i| ((w * (24 + (i / 8 + i % 8).saturating_sub(2)) + 48) / 96) as u8)
}

/// The size in bytes that a frame may take, without its alpha: that of 4:2:2 HQ, or
/// half as much again with chroma in full width. Small pictures have more detail for
/// their size.
pub fn budget([across, down]: [u32; 2], full_chroma: bool) -> u32 {
    let macroblocks = across * down;
    let bits = match macroblocks {
        0..=1620 => 1500,
        1621..=3600 => 1020,
        _ => 900,
    };
    let bits = if full_chroma { bits * 3 / 2 } else { bits };
    macroblocks * bits / 8 + HEADER as u32
}

/// The most that alpha can add to a frame, in bytes: 18 bits for every pixel.
pub fn most_alpha([across, down]: [u32; 2]) -> u32 {
    across * down * 256 / 8 * 18
}

/// Everything ahead of the slice table of a frame of `len` bytes: 4:4:4 with alpha
/// of 16 bits if it is `clear`, and else 4:2:2. `colors` are the code points of the
/// primaries, transfer function and matrix.
pub fn header(size: [u32; 2], step: usize, len: u32, colors: [u8; 3], clear: bool) -> [u8; HEADER] {
    let mut h = [0; HEADER];
    let mut put = |at: usize, bytes: &[u8]| h[at..at + bytes.len()].copy_from_slice(bytes);
    let short = |v: u32| (v as u16).to_be_bytes();
    put(0, &len.to_be_bytes());
    put(4, b"icpf");
    put(8, &short(148));
    put(12, b"crsp");
    put(16, &short(size[0]));
    put(18, &short(size[1]));
    // The version, chroma, and bits of alpha; progressive.
    put(11, &[clear as u8]);
    put(20, &[if clear { 0xc0 } else { 0x80 }]);
    put(22, &colors);
    put(25, &[if clear { 2 } else { 0 }]);
    // Both weight matrices follow.
    put(27, &[3]);
    put(28, &weights(step));
    put(92, &weights(step));
    put(156, &[8 << 3]);
    put(157, &(len - 156).to_be_bytes());
    put(161, &short(slice_count(size.map(|v| v.div_ceil(16)))));
    put(163, &[3 << 4]);
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_cut_like_in_the_standard() {
        assert_eq!(slices(45, 8).collect::<Vec<_>>(), [8, 8, 8, 8, 8, 4, 1]);
        assert_eq!(slices(7, 4).collect::<Vec<_>>(), [4, 2, 1]);
    }

    #[test]
    fn the_scan_visits_every_place() {
        let mut seen = SCAN.to_vec();
        seen.sort();
        assert!(seen.iter().enumerate().all(|(i, v)| i == *v as usize));
    }

    #[test]
    fn damaged_frames_are_refused() {
        assert_eq!(FrameLayout::parse(&[]), None);
        let mut data = vec![0u8; 400];
        data[4..8].copy_from_slice(b"icpf");
        assert_eq!(FrameLayout::parse(&data), None);
        data[9] = 20;
        data[16..20].copy_from_slice(&[0, 64, 0, 64]);
        data[20] = 0x80;
        assert_eq!(FrameLayout::parse(&data), None);
    }
}
