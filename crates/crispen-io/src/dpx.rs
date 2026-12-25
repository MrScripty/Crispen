//! SMPTE 268M DPX, the formats film scanners and VFX pipelines exchange:
//! RGB and RGBA at 8, 10, 12 and 16 bits, and grey at all but 10.

use crispen_core::color::ColorSpace;
use rayon::prelude::*;

use crate::{Picture, PixelBuffer};

const HEADER: usize = 2048;

pub fn decode(b: &[u8]) -> Result<Picture, String> {
    let big = match b.get(..4) {
        Some(b"SDPX") => true,
        Some(b"XPDS") => false,
        _ => return Err("not a DPX file".into()),
    };
    if b.len() < HEADER {
        return Err("the header is cut short".into());
    }
    let u16_at = |i: usize| {
        let v = [b[i], b[i + 1]];
        if big {
            u16::from_be_bytes(v)
        } else {
            u16::from_le_bytes(v)
        }
    };
    let u32_at = |i: usize| {
        let v = [b[i], b[i + 1], b[i + 2], b[i + 3]];
        if big {
            u32::from_be_bytes(v)
        } else {
            u32::from_le_bytes(v)
        }
    };
    let (width, height) = (u32_at(772), u32_at(776));
    let (descriptor, transfer, bits, packing) = (b[800], b[801], b[803], u16_at(804));
    if u16_at(806) != 0 {
        return Err("run-length encoded DPX is not supported".into());
    }
    let channels = match descriptor {
        6 if bits != 10 => 1usize,
        50 => 3,
        51 => 4,
        d => return Err(format!("DPX element type {d} is not supported")),
    };
    let start = match u32_at(808) {
        0 | u32::MAX => u32_at(4),
        v => v,
    } as usize;
    if width == 0 || height == 0 || width > 1 << 16 || height > 1 << 16 {
        return Err("the image dimensions are invalid".into());
    }
    let samples = width as usize * channels;
    let line = match (bits, packing) {
        (8, _) => samples.next_multiple_of(4),
        (10, 1 | 2) => samples.div_ceil(3) * 4,
        (12, 1 | 2) | (16, _) => (samples * 2).next_multiple_of(4),
        _ => {
            return Err(format!(
                "{bits}-bit DPX with packing {packing} is not supported"
            ));
        }
    };
    let data = b
        .get(start..)
        .filter(|d| d.len() >= line * height as usize)
        .ok_or("the image data is cut short")?;
    let max = (1u32 << bits) - 1;
    // Code values keep their exact ratio to full scale.
    let widen = |v: u32| ((v * 65535 + max / 2) / max) as u16;
    let mut pixels = Vec::with_capacity(width as usize * height as usize);
    for row in data.chunks_exact(line).take(height as usize) {
        let pair = |i: usize| {
            let v = [row[i * 2], row[i * 2 + 1]];
            (if big {
                u16::from_be_bytes(v)
            } else {
                u16::from_le_bytes(v)
            }) as u32
        };
        let sample = |i: usize| match bits {
            8 => row[i] as u32,
            10 => {
                let at = i / 3 * 4;
                let v = [row[at], row[at + 1], row[at + 2], row[at + 3]];
                let word = if big {
                    u32::from_be_bytes(v)
                } else {
                    u32::from_le_bytes(v)
                };
                let pad = if packing == 1 { 2 } else { 0 };
                (word >> (20 + pad - 10 * (i as u32 % 3))) & 1023
            }
            12 if packing == 1 => pair(i) >> 4,
            12 => pair(i) & 4095,
            _ => pair(i),
        };
        for x in 0..width as usize {
            let at = |c: usize| widen(sample(x * channels + c));
            pixels.push([
                at(0),
                at(1 % channels),
                at(2 % channels),
                if channels == 4 { at(3) } else { u16::MAX },
            ]);
        }
    }
    let space = match transfer {
        1 | 3 => "cineon".parse().ok(),
        2 => Some(ColorSpace::LINEAR_SRGB),
        5 | 6 => "rec709".parse().ok(),
        _ => None,
    };
    Ok(Picture {
        width,
        height,
        pixels: PixelBuffer::U16(pixels),
        space,
    })
}

/// 10-bit RGB, big endian, filled to 32 bits: the most widely read variant.
pub fn encode(width: u32, height: u32, pixels: &[[u16; 4]], space: ColorSpace) -> Vec<u8> {
    let size = HEADER + pixels.len() * 4;
    let mut b = vec![0xFFu8; HEADER];
    let mut put = |at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
    put(0, b"SDPX");
    put(4, &(HEADER as u32).to_be_bytes());
    put(8, b"V2.0\0\0\0\0");
    put(16, &(size as u32).to_be_bytes());
    put(20, &1u32.to_be_bytes());
    put(24, &1664u32.to_be_bytes());
    put(28, &384u32.to_be_bytes());
    put(32, &0u32.to_be_bytes());
    put(36, &[0; 100]);
    put(136, &[0; 24]);
    put(160, b"Crispen");
    put(167, &[0; 493]);
    put(768, &0u16.to_be_bytes());
    put(770, &1u16.to_be_bytes());
    put(772, &width.to_be_bytes());
    put(776, &height.to_be_bytes());
    let code = match space {
        s if s == ColorSpace::LINEAR_SRGB => 2,
        s if s.to_string() == "cineon" => 1,
        s if s.to_string() == "rec709" => 6,
        _ => 0,
    };
    // Element 0: unsigned, 0..1023, RGB, 10 bits, method A, not compressed.
    put(780, &0u32.to_be_bytes());
    put(784, &0u32.to_be_bytes());
    put(792, &1023u32.to_be_bytes());
    put(800, &[50, code, code, 10]);
    put(804, &1u16.to_be_bytes());
    put(806, &0u16.to_be_bytes());
    put(808, &(HEADER as u32).to_be_bytes());
    put(812, &0u32.to_be_bytes());
    put(816, &0u32.to_be_bytes());
    b.resize(size, 0);
    const PART: usize = 1 << 14;
    let words = b[HEADER..].as_chunks_mut::<4>().0.par_chunks_mut(PART);
    words.zip(pixels.par_chunks(PART)).for_each(|(to, from)| {
        for (to, p) in to.iter_mut().zip(from) {
            let q = |v: u16| (v as u32 * 1023 + 32767) / 65535;
            *to = (q(p[0]) << 22 | q(p[1]) << 12 | q(p[2]) << 2).to_be_bytes();
        }
    });
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ten_bit_codes_round_trip() {
        let px: Vec<[u16; 4]> = (0..1023u32)
            .map(|v| {
                [
                    (v * 65535 / 1023) as u16,
                    0,
                    u16::MAX - (v * 65535 / 1023) as u16,
                    u16::MAX,
                ]
            })
            .collect();
        let bytes = encode(341, 3, &px, ColorSpace::SRGB);
        let got = decode(&bytes).unwrap();
        let PixelBuffer::U16(p) = &got.pixels else {
            panic!()
        };
        let code = |v: u16| (v as u32 * 1023 + 32767) / 65535;
        for (a, b) in px.iter().zip(p) {
            assert_eq!(a.map(code), b.map(code));
        }
        assert!(decode(&bytes[..3000]).is_err());
        assert!(decode(b"SDPX").is_err());
    }
}
