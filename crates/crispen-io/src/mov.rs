//! QuickTime files with ProRes: where their frames lie, so that they can be read
//! without FFmpeg, and a stream of coded frames for FFmpeg to pack.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crispen_core::color::hdr::Mastering;

use crate::hdr;

/// Tables larger than this are not from a sane file.
const MOST: u64 = 1 << 28;

/// Position and size of every frame of the first video track.
#[derive(Debug)]
pub(crate) struct Frames {
    file: File,
    places: Vec<(u64, u32)>,
}

impl Frames {
    /// `None` when the file is fragmented, edited or of another kind.
    pub fn open(path: &Path) -> Option<Self> {
        let mut file = File::open(path).ok()?;
        let moov = movie(&mut file)?;
        let places = atoms(&moov)
            .filter(|(kind, _)| *kind == b"trak")
            .find_map(|(_, trak)| {
                let media = find(trak, b"mdia")?;
                (find(media, b"hdlr")?.get(8..12)? == b"vide").then_some((trak, media))
            })
            .and_then(|(trak, media)| places(trak, media))?;
        Some(Self { file, places })
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    pub fn read(&mut self, frame: u32) -> Option<Vec<u8>> {
        let &(at, size) = self.places.get(frame as usize)?;
        self.file.seek(SeekFrom::Start(at)).ok()?;
        let mut data = Vec::with_capacity(size as usize);
        let got = (&mut self.file).take(size as u64).read_to_end(&mut data);
        (got.ok()? == size as usize).then_some(data)
    }
}

fn movie(file: &mut File) -> Option<Vec<u8>> {
    let end = file.metadata().ok()?.len();
    let mut at = 0u64;
    while at + 8 <= end {
        file.seek(SeekFrom::Start(at)).ok()?;
        let mut head = [0u8; 16];
        let wide = (end - at).min(16) as usize;
        file.read_exact(&mut head[..wide]).ok()?;
        let (mut size, mut skip) = (u32::from_be_bytes(*head.first_chunk()?) as u64, 8);
        if size == 1 {
            (size, skip) = (u64::from_be_bytes(*head.last_chunk()?), 16);
        } else if size == 0 {
            size = end - at;
        }
        if size < skip {
            return None;
        }
        if head[4..8] == *b"moov" {
            let len = (size - skip).min(end - at);
            if len > MOST {
                return None;
            }
            file.seek(SeekFrom::Start(at + skip)).ok()?;
            let mut data = vec![0; len as usize];
            file.read_exact(&mut data).ok()?;
            return Some(data);
        }
        at = at.checked_add(size)?;
    }
    None
}

/// The atoms in the body of another one.
fn atoms(mut data: &[u8]) -> impl Iterator<Item = (&[u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(*data.first_chunk()?) as usize;
        let kind = data.get(4..8)?.try_into().ok()?;
        let body = data.get(8..size)?;
        data = &data[size..];
        Some((kind, body))
    })
}

fn find<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    atoms(data).find(|(k, _)| *k == kind).map(|(_, body)| body)
}

/// The big-endian words of a table behind its version, and `skip` more words.
fn words(data: &[u8], skip: usize) -> Option<impl Iterator<Item = u32>> {
    let words = data.get(4 + skip * 4..)?.as_chunks::<4>().0;
    Some(words.iter().map(|w| u32::from_be_bytes(*w)))
}

fn places(trak: &[u8], media: &[u8]) -> Option<Vec<(u64, u32)>> {
    // An edit may leave out or repeat frames.
    if let Some(edits) = find(trak, b"edts").and_then(|e| find(e, b"elst")) {
        let mut w = words(edits, 0)?;
        let (count, _, start) = (w.next()?, w.next()?, w.next()?);
        if edits.first() != Some(&0) || count != 1 || start != 0 {
            return None;
        }
    }
    let table = find(find(media, b"minf")?, b"stbl")?;
    let sizes = find(table, b"stsz")?;
    let mut w = words(sizes, 0)?;
    let (same, count) = (w.next()?, w.next()? as usize);
    if count as u64 > MOST {
        return None;
    }
    let sizes: Vec<u32> = match same {
        0 => w.take(count).collect(),
        _ => vec![same; count],
    };
    if count == 0 || sizes.len() != count {
        return None;
    }
    let chunks: Vec<u64> = match find(table, b"stco") {
        Some(t) => words(t, 1)?.map(u64::from).collect(),
        None => {
            let t = find(table, b"co64")?.get(8..)?.as_chunks::<8>().0;
            t.iter().map(|w| u64::from_be_bytes(*w)).collect()
        }
    };
    // Each entry: first chunk, counted from 1, and frames in every chunk from it on.
    let runs: Vec<u32> = words(find(table, b"stsc")?, 1)?.collect();
    let runs = runs.as_chunks::<3>().0;
    let mut run = 0;
    let mut sizes = sizes.into_iter();
    let mut out = Vec::with_capacity(count);
    for (i, start) in chunks.iter().enumerate() {
        while runs.get(run + 1).is_some_and(|r| r[0] as usize <= i + 1) {
            run += 1;
        }
        let mut at = *start;
        for size in sizes.by_ref().take(runs.get(run)?[1] as usize) {
            out.push((at, size));
            at = at.checked_add(size as u64)?;
        }
    }
    (out.len() == count).then_some(out)
}

/// An atom, given what is in it.
fn atom(kind: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
    let body = parts.concat();
    let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
    out.extend(kind);
    out.extend(body);
    out
}

/// Big-endian words.
fn be(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_be_bytes()).collect()
}

/// The matrix of a picture that is not moved or turned.
const UPRIGHT: [u32; 9] = [1 << 16, 0, 0, 0, 1 << 16, 0, 0, 0, 1 << 30];

/// A video of ProRes frames, 422 HQ or 4444 with alpha, sent one after the other.
pub(crate) struct Fragments {
    /// Units of time in a second, and in a frame.
    time: [u32; 2],
    clear: bool,
    sent: u32,
}

impl Fragments {
    pub fn new(fps: f64, clear: bool) -> Self {
        Self {
            time: rate(fps),
            clear,
            sent: 0,
        }
    }

    /// What comes ahead of the first frame. `colors` are its code points.
    pub fn start(
        &self,
        [width, height]: [u32; 2],
        colors: [u8; 3],
        hdr: Option<&Mastering>,
    ) -> Vec<u8> {
        let second = self.time[0];
        let names = colors.map(u16::from).map(u16::to_be_bytes).concat();
        let color = atom(b"colr", &[b"nclc", &names]);
        let mut entry = vec![0; 78];
        // Which data reference, the size, 72 dots an inch, frames, and depth.
        entry[7] = 1;
        entry[24..26].copy_from_slice(&(width as u16).to_be_bytes());
        entry[26..28].copy_from_slice(&(height as u16).to_be_bytes());
        entry[28..36].copy_from_slice(&be(&[72 << 16; 2]));
        entry[41] = 1;
        let depth = if self.clear { 32 } else { 24 };
        entry[74..78].copy_from_slice(&[0, depth, 0xff, 0xff]);
        let light = hdr.and_then(hdr::light);
        let extra = [
            hdr.map_or(Vec::new(), |m| atom(b"mdcv", &[&hdr::display(m)])),
            light.map_or(Vec::new(), |l| atom(b"clli", &[&l])),
        ]
        .concat();
        let kind = if self.clear { b"ap4h" } else { b"apch" };
        let entry = atom(kind, &[&entry, &color, &extra]);
        let empty = |kind| atom(kind, &[&be(&[0, 0])]);
        let table = atom(
            b"stbl",
            &[
                &atom(b"stsd", &[&be(&[0, 1]), &entry]),
                &empty(b"stts"),
                &empty(b"stsc"),
                &atom(b"stsz", &[&be(&[0, 0, 0])]),
                &empty(b"stco"),
            ],
        );
        let here = atom(b"dref", &[&be(&[0, 1]), &atom(b"url ", &[&be(&[1])])]);
        let info = atom(
            b"minf",
            &[
                &atom(b"vmhd", &[&be(&[1, 0, 0])]),
                &atom(b"dinf", &[&here]),
                &table,
            ],
        );
        let media = atom(
            b"mdia",
            &[
                &atom(b"mdhd", &[&be(&[0, 0, 0, second, 0, 0x55c4 << 16])]),
                &atom(b"hdlr", &[&be(&[0]), b"mhlrvide", &[0; 13]]),
                &info,
            ],
        );
        let track = atom(
            b"tkhd",
            &[
                &be(&[3, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
                &be(&UPRIGHT),
                &be(&[width << 16, height << 16]),
            ],
        );
        let movie = atom(
            b"mvhd",
            &[
                &be(&[0, 0, 0, second, 0, 1 << 16, 1 << 24, 0, 0]),
                &be(&UPRIGHT),
                &be(&[0, 0, 0, 0, 0, 0, 2]),
            ],
        );
        let more = atom(b"mvex", &[&atom(b"trex", &[&be(&[0, 1, 1, 0, 0, 0])])]);
        [
            atom(b"ftyp", &[b"qt  ", &be(&[0x200]), b"qt  "]),
            atom(b"moov", &[&movie, &atom(b"trak", &[&track, &media]), &more]),
        ]
        .concat()
    }

    pub fn frame(&mut self, data: &[u8]) -> Vec<u8> {
        let [_, long] = self.time;
        let time = (self.sent as u64 * long as u64).to_be_bytes();
        self.sent += 1;
        // Offsets count from this fragment; the frame follows the header of `mdat`.
        let fragment = |offset: u32| {
            let run = be(&[0x301, 1, offset, long, data.len() as u32]);
            let track = [
                atom(b"tfhd", &[&be(&[0x20000, 1])]),
                atom(b"tfdt", &[&be(&[1 << 24]), &time]),
                atom(b"trun", &[&run]),
            ];
            atom(
                b"moof",
                &[
                    &atom(b"mfhd", &[&be(&[0, self.sent])]),
                    &atom(b"traf", &[&track.concat()]),
                ],
            )
        };
        let head = fragment(0).len() as u32 + 8;
        let mut out = fragment(head);
        out.reserve(data.len() + 8);
        out.extend((data.len() as u32 + 8).to_be_bytes());
        out.extend(b"mdat");
        out.extend(data);
        out
    }
}

/// A frame rate as units of time in a second and in a frame.
pub(crate) fn rate(fps: f64) -> [u32; 2] {
    let near = |v: f64| (v - v.round()).abs() < 1e-3;
    if near(fps) {
        [fps.round() as u32 * 1000, 1000]
    } else if near(fps * 1.001) {
        [(fps * 1.001).round() as u32 * 1000, 1001]
    } else {
        [(fps * 1000.0).round() as u32, 1000]
    }
}

#[cfg(test)]
mod tests {
    use super::rate;

    #[test]
    fn frame_rates_are_kept_exactly() {
        assert_eq!(rate(24.0), [24000, 1000]);
        assert_eq!(rate(24000.0 / 1001.0), [24000, 1001]);
        assert_eq!(rate(59.94006), [60000, 1001]);
        assert_eq!(rate(23.98), [23980, 1000]);
        assert_eq!(rate(12.5), [12500, 1000]);
    }
}
