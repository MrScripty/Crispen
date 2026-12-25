//! Writers for TIFF and PNG that use every core, since a frame at full size and
//! 16 bits is 50 MB.

use std::io;

use flate2::{Compress, Compression, FlushCompress, Status};
use rayon::prelude::*;

/// Finished rows of a picture, in the byte order of the file.
struct Rows {
    data: Vec<u8>,
    /// Bytes in a row, and in a pixel.
    row: usize,
    pixel: usize,
}

/// What the pixels of a file consist of.
#[derive(Clone, Copy)]
pub(crate) enum Pixels<'a> {
    U8(&'a [[u8; 4]]),
    U16(&'a [[u16; 4]]),
}

impl Pixels<'_> {
    fn bits(self) -> u16 {
        match self {
            Self::U8(_) => 8,
            Self::U16(_) => 16,
        }
    }

    /// Pack the first `channels` of every pixel.
    fn rows(self, width: u32, channels: usize, big: bool) -> Rows {
        let width = width as usize;
        let pixel = channels * self.bits() as usize / 8;
        let row = width * pixel;
        let data = match self {
            Self::U8(p) => pack(p, width, row, |p, to| {
                to.copy_from_slice(&p[..to.len()]);
            }),
            Self::U16(p) => pack(p, width, row, |p, to| {
                for (to, v) in to.as_chunks_mut::<2>().0.iter_mut().zip(p) {
                    *to = if big {
                        v.to_be_bytes()
                    } else {
                        v.to_le_bytes()
                    };
                }
            }),
        };
        Rows { data, row, pixel }
    }
}

fn pack<T: Sync>(
    pixels: &[[T; 4]],
    width: usize,
    row: usize,
    convert: impl Fn(&[T; 4], &mut [u8]) + Sync,
) -> Vec<u8> {
    let mut data = vec![0; pixels.len() / width.max(1) * row];
    if !data.is_empty() {
        let rows = data.par_chunks_mut(row).zip(pixels.par_chunks(width));
        rows.for_each(|(to, from)| {
            let to = to.chunks_exact_mut(row / width);
            to.zip(from).for_each(|(to, p)| convert(p, to));
        });
    }
    data
}

/// An uncompressed TIFF, as its head and its rows. The fourth channel is alpha.
pub(crate) fn tiff(
    [width, height]: [u32; 2],
    pixels: Pixels,
    alpha: bool,
    profile: Option<&[u8]>,
) -> io::Result<[Vec<u8>; 2]> {
    const ROWS: u32 = 64;
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    let channels = if alpha { 4 } else { 3 };
    let rows = pixels.rows(width, channels, false);
    let strips = height.div_ceil(ROWS);
    let strip = rows.row as u64 * ROWS as u64;
    let total = rows.data.len() as u64;
    let shorts = |v: &[u16]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let long = |v: u32| v.to_le_bytes().to_vec();

    let mut tags: Vec<(u16, u16, Vec<u8>)> = vec![
        (256, LONG, long(width)),
        (257, LONG, long(height)),
        (258, SHORT, shorts(&vec![pixels.bits(); channels])),
        // Not compressed; red, green and blue.
        (259, SHORT, shorts(&[1])),
        (262, SHORT, shorts(&[2])),
        // Filled in below, once the place of the rows is known.
        (273, LONG, vec![0; strips as usize * 4]),
        (277, SHORT, shorts(&[channels as u16])),
        (278, LONG, long(ROWS)),
        (279, LONG, vec![0; strips as usize * 4]),
        (284, SHORT, shorts(&[1])),
        (339, SHORT, shorts(&vec![1; channels])),
    ];
    if alpha {
        // Colors are not multiplied by it.
        tags.insert(10, (338, SHORT, shorts(&[2])));
    }
    if let Some(p) = profile {
        const UNDEFINED: u16 = 7;
        tags.push((34675, UNDEFINED, p.to_vec()));
    }
    // Values of more than four bytes follow the directory, then the rows.
    let directory = 8 + 2 + tags.len() * 12 + 4;
    let far = |v: &Vec<u8>| {
        if v.len() > 4 {
            v.len().next_multiple_of(2)
        } else {
            0
        }
    };
    let first = directory + tags.iter().map(|t| far(&t.2)).sum::<usize>();
    if first as u64 + total > u32::MAX as u64 {
        return Err(io::Error::other("TIFF files end at 4 GB"));
    }
    for i in 0..strips as u64 {
        let at = i as usize * 4..i as usize * 4 + 4;
        let start = i * strip;
        tags[5].2[at.clone()].copy_from_slice(&(first as u32 + start as u32).to_le_bytes());
        let size = strip.min(total - start) as u32;
        tags[8].2[at].copy_from_slice(&size.to_le_bytes());
    }
    let mut out = Vec::with_capacity(first);
    out.extend(b"II*\0\x08\0\0\0");
    out.extend((tags.len() as u16).to_le_bytes());
    let mut behind = Vec::new();
    for (tag, kind, value) in tags {
        let size = match kind {
            SHORT => 2,
            LONG => 4,
            _ => 1,
        };
        out.extend(tag.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend((value.len() as u32 / size).to_le_bytes());
        if value.len() > 4 {
            out.extend((directory as u32 + behind.len() as u32).to_le_bytes());
            behind.extend(value);
            behind.resize(behind.len().next_multiple_of(2), 0);
        } else {
            out.extend(&value);
            out.resize(out.len() + 4 - value.len(), 0);
        }
    }
    out.extend([0; 4]);
    out.extend(behind);
    Ok([out, rows.data])
}

pub(crate) fn png(
    [width, height]: [u32; 2],
    pixels: Pixels,
    alpha: bool,
    profile: Option<&[u8]>,
) -> io::Result<Vec<u8>> {
    /// Parts of about this size are compressed on their own.
    const PART: usize = 512 << 10;
    let rows = pixels.rows(width, if alpha { 4 } else { 3 }, true);
    let count = (PART / rows.row.max(1)).clamp(1, height.max(1) as usize);
    let parts = (0..height as usize).into_par_iter().step_by(count);
    let parts: Vec<_> = parts
        .map(|from| {
            let filtered = filter(&rows, from..(from + count).min(height as usize));
            let last = from + count >= height as usize;
            let sum = simd_adler32::adler32(&filtered.as_slice());
            Ok((deflate(&filtered, last)?, sum, filtered.len()))
        })
        .collect::<io::Result<_>>()?;

    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut head = [width, height].map(u32::to_be_bytes).concat();
    head.extend([pixels.bits() as u8, if alpha { 6 } else { 2 }, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &[&head]);
    if let Some(p) = profile {
        let sum = simd_adler32::adler32(&p).to_be_bytes();
        let data = deflate(p, true)?;
        chunk(&mut out, b"iCCP", &[b"icc\0\0", &ZLIB, &data, &sum]);
    }
    let sum = parts
        .iter()
        .fold(1, |sum, (_, own, len)| joined(sum, *own, *len));
    let count = parts.len();
    for (i, (data, ..)) in parts.iter().enumerate() {
        let start: &[u8] = if i == 0 { &ZLIB } else { &[] };
        let sum = sum.to_be_bytes();
        let end: &[u8] = if i + 1 == count { &sum } else { &[] };
        chunk(&mut out, b"IDAT", &[start, data, end]);
    }
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// What starts a zlib stream that was compressed fast.
const ZLIB: [u8; 2] = [0x78, 0x01];

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], parts: &[&[u8]]) {
    let size: usize = parts.iter().map(|p| p.len()).sum();
    out.extend((size as u32).to_be_bytes());
    let from = out.len();
    out.extend(kind);
    parts.iter().for_each(|p| out.extend(*p));
    let sum = crc32fast::hash(&out[from..]);
    out.extend(sum.to_be_bytes());
}

/// The Adler-32 sum of two pieces of data after each other, from their own.
fn joined(a: u32, b: u32, b_len: usize) -> u32 {
    const M: u64 = 65521;
    let halves = |v: u32| ((v & 0xffff) as u64, (v >> 16) as u64);
    let ((a1, a2), (b1, b2)) = (halves(a), halves(b));
    let one = (a1 + b1 + M - 1) % M;
    let two = (a2 + b2 + (b_len as u64 % M) * (a1 + M - 1)) % M;
    (two as u32) << 16 | one as u32
}

/// Compress without looking at other parts. All but the last end on a whole byte
/// so that the next one can follow.
fn deflate(data: &[u8], last: bool) -> io::Result<Vec<u8>> {
    let flush = match last {
        true => FlushCompress::Finish,
        false => FlushCompress::Sync,
    };
    // Data that does not shrink grows by a few bytes for every block.
    let mut room = data.len() + data.len() / 8 + 256;
    loop {
        // Everything has to fit at once: called again after its output was full, the
        // encoder hands out what was waiting, but does not finish the rest.
        let mut c = Compress::new(Compression::fast(), false);
        let mut out = Vec::with_capacity(room);
        let status = c.compress_vec(data, &mut out, flush)?;
        let taken = c.total_in() as usize == data.len();
        if status == Status::StreamEnd || !last && taken && out.len() < out.capacity() {
            return Ok(out);
        }
        room *= 2;
    }
}

/// Rows as differences from their surroundings, each with the filter that makes
/// them smallest in front.
fn filter(rows: &Rows, range: std::ops::Range<usize>) -> Vec<u8> {
    let (n, bpp) = (rows.row, rows.pixel);
    let row = |y: usize| &rows.data[y * n..(y + 1) * n];
    let empty = vec![0; n];
    let mut out = Vec::with_capacity(range.len() * (n + 1));
    let mut best = vec![0; n];
    let mut trial = vec![0; n];
    for y in range {
        let up = if y == 0 { &empty } else { row(y - 1) };
        let now = row(y);
        let (first, rest) = now.split_at(bpp.min(n));
        let left = &now[..rest.len()];
        let (up_first, up_rest) = up.split_at(first.len());
        let corner = &up[..rest.len()];
        let mut least = u64::MAX;
        let mut chosen = 0;
        for kind in 0..5u8 {
            let (head, tail) = trial.split_at_mut(first.len());
            let around = left.iter().zip(up_rest).zip(corner);
            let all = tail.iter_mut().zip(rest).zip(around);
            for ((t, v), u) in head.iter_mut().zip(first).zip(up_first) {
                *t = match kind {
                    0 | 1 => *v,
                    2 | 4 => v.wrapping_sub(*u),
                    _ => v.wrapping_sub(u / 2),
                };
            }
            match kind {
                0 => tail.copy_from_slice(rest),
                1 => all.for_each(|((t, v), ((l, _), _))| *t = v.wrapping_sub(*l)),
                2 => all.for_each(|((t, v), ((_, u), _))| *t = v.wrapping_sub(*u)),
                3 => all.for_each(|((t, v), ((l, u), _))| {
                    *t = v.wrapping_sub(((*l as u16 + *u as u16) / 2) as u8);
                }),
                _ => all.for_each(|((t, v), ((l, u), c))| *t = v.wrapping_sub(paeth(*l, *u, *c))),
            }
            let size = trial.iter().map(|v| (*v as i8).unsigned_abs() as u64).sum();
            if size < least {
                (least, chosen) = (size, kind);
                std::mem::swap(&mut best, &mut trial);
            }
        }
        out.push(chosen);
        out.extend(&best);
    }
    out
}

fn paeth(left: u8, up: u8, corner: u8) -> u8 {
    let [l, u, c] = [left, up, corner].map(i16::from);
    let (pl, pu, pc) = ((u - c).abs(), (l - c).abs(), (l + u - 2 * c).abs());
    if pl <= pu && pl <= pc {
        left
    } else if pu <= pc {
        up
    } else {
        corner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smooth and rough areas, so that every filter is used.
    fn picture(w: u32, h: u32) -> Vec<[u16; 4]> {
        let v = |i: u32, k: u32| {
            let (x, y) = (i % w, i / w);
            let rough = i.wrapping_mul(2654435761 + k) >> 16;
            let smooth = x * 97 * k + y * 211;
            (if (x / 16 + y / 8).is_multiple_of(3) {
                rough
            } else {
                smooth
            }) as u16
        };
        (0..w * h)
            .map(|i| [v(i, 1), v(i, 2), v(i, 3), v(i, 4)])
            .collect()
    }

    #[test]
    fn data_that_hardly_shrinks_stays_whole() {
        let mut x = 1u32;
        let mut random = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        // Shrinks to a little more than half, or not at all, in many lengths.
        for (values, size) in [17, 18, 256]
            .into_iter()
            .flat_map(|v| (1..40).map(move |n| (v, n * 13_000)))
        {
            let data: Vec<u8> = (0..size).map(|_| (random() % values) as u8).collect();
            for last in [false, true] {
                let packed = deflate(&data, last).unwrap();
                let mut got = Vec::with_capacity(size + 1000);
                flate2::Decompress::new(false)
                    .decompress_vec(&packed, &mut got, flate2::FlushDecompress::Sync)
                    .unwrap();
                assert!(got == data, "{values} values: {} of {size}", got.len());
            }
        }
    }

    #[test]
    fn other_decoders_read_every_pixel() {
        for (w, h) in [(1, 1), (3, 200), (701, 333)] {
            let wide = picture(w, h);
            let narrow: Vec<_> = wide.iter().map(|p| p.map(|v| (v >> 8) as u8)).collect();
            for alpha in [true, false] {
                let opaque = |p: &[u16; 4]| [p[0], p[1], p[2], if alpha { p[3] } else { 65535 }];
                let joined = |size, p: Pixels, alpha, profile: Option<&[u8]>| {
                    tiff(size, p, alpha, profile).map(|parts| parts.concat())
                };
                for write in [joined, png] {
                    let file = write([w, h], Pixels::U16(&wide), alpha, None).unwrap();
                    let got = image::load_from_memory(&file).unwrap();
                    assert_eq!(got.color().has_alpha(), alpha);
                    assert_eq!(got.color().bits_per_pixel(), if alpha { 64 } else { 48 });
                    let want: Vec<u16> = wide.iter().flat_map(opaque).collect();
                    assert!(got.into_rgba16().into_raw() == want, "{w}×{h}, {alpha}");

                    let file = write([w, h], Pixels::U8(&narrow), alpha, None).unwrap();
                    let got = image::load_from_memory(&file).unwrap().into_rgba8();
                    let want = |p: &[u8; 4]| [p[0], p[1], p[2], if alpha { p[3] } else { 255 }];
                    let want: Vec<u8> = narrow.iter().flat_map(want).collect();
                    assert!(got.into_raw() == want, "{w}×{h}, {alpha}, 8 bits");
                }
            }
        }
    }
}
