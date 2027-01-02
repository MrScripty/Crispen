//! QuickTime and MP4 files: where the frames of ProRes, H.264 and H.265 lie, so that they
//! can be read without FFmpeg, and a stream of ProRes frames for FFmpeg to pack.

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
        let (trak, media) = video(&moov)?;
        if edit(trak)?.is_some_and(|e| e.start != 0) {
            return None;
        }
        let places = places(table(media)?)?;
        Some(Self { file, places })
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    pub fn read(&mut self, frame: u32) -> Option<Vec<u8>> {
        let mut data = Vec::new();
        read(&mut self.file, *self.places.get(frame as usize)?, &mut data)?;
        Some(data)
    }
}

/// Replace `data` by what lies there.
fn read(file: &mut File, (at, size): (u64, u32), data: &mut Vec<u8>) -> Option<()> {
    data.clear();
    data.reserve(size as usize);
    file.seek(SeekFrom::Start(at)).ok()?;
    let got = file.take(size as u64).read_to_end(data);
    (got.ok()? == size as usize).then_some(())
}

/// H.264 or H.265: where the coded frames lie, which frame each one shows, and which need
/// no others.
#[derive(Debug)]
pub(crate) struct Groups {
    file: File,
    places: Vec<(u64, u32)>,
    shows: Vec<u32>,
    /// Frames that need no others and where they are among the coded ones, both rising.
    keys: Vec<[u32; 2]>,
    /// Bytes that tell how long a unit is.
    length: usize,
    /// What a decoder has to know first, as units of a byte stream.
    head: Vec<u8>,
    coded: Vec<u8>,
}

/// Comes ahead of every unit in a byte stream.
const START: [u8; 4] = [0, 0, 0, 1];

impl Groups {
    /// `None` when the file is fragmented, edited or of another kind, or if its frames do
    /// not follow each other at this rate.
    pub fn open(path: &Path, fps: f64) -> Option<Self> {
        let mut file = File::open(path).ok()?;
        let moov = movie(&mut file)?;
        let (trak, media) = video(&moov)?;
        let table = table(media)?;
        let places = places(table)?;
        let count = places.len();
        let second = clock(find(media, b"mdhd")?)? as f64;
        let times = times(table, count)?;
        let mut order: Vec<u32> = (0..count as u32).collect();
        order.sort_by_key(|i| times[*i as usize]);
        let first = times[order[0] as usize];
        let even = |(n, i): (usize, &u32)| {
            let at = (times[*i as usize] - first) as f64 / second * fps;
            (at - n as f64).abs() < 0.3
        };
        if !order.iter().enumerate().all(even) {
            return None;
        }
        if let Some(e) = edit(trak)? {
            // It may only tell where the first frame is.
            let whole = clock(find(&moov, b"mvhd")?)? as f64;
            let frames = e.length as f64 / whole * fps;
            if e.start as i64 != first || e.length != 0 && frames < count as f64 - 0.5 {
                return None;
            }
        }
        let mut shows = vec![0; count];
        for (n, i) in order.iter().enumerate() {
            shows[*i as usize] = n as u32;
        }
        let mut keys: Vec<[u32; 2]> = match find(table, b"stss") {
            Some(t) => words(t, 1)?
                .map(|n| {
                    let i = n.checked_sub(1)?;
                    Some([*shows.get(i as usize)?, i])
                })
                .collect::<Option<_>>()?,
            None => shows.iter().zip(0..).map(|(n, i)| [*n, i]).collect(),
        };
        keys.sort_unstable();
        if keys.first()?[1] != 0 || !keys.is_sorted_by_key(|k| k[1]) {
            return None;
        }
        let (length, head) = settings(table)?;
        Some(Self {
            file,
            places,
            shows,
            keys,
            length,
            head,
            coded: Vec::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    /// Where to begin among the coded frames to see this one. The first ones of some
    /// cameras are shown before the key frame that they refer to.
    pub fn start(&self, frame: u32) -> usize {
        let after = self.keys.partition_point(|k| k[0] <= frame);
        self.keys[after.max(1) - 1][1] as usize
    }

    /// The frame that one of the coded ones shows.
    pub fn shows(&self, coded: usize) -> u32 {
        self.shows[coded]
    }

    /// Units of a byte stream; `head` puts those first that a decoder has to know.
    pub fn read(&mut self, coded: usize, head: bool, out: &mut Vec<u8>) -> Option<()> {
        let place = *self.places.get(coded)?;
        read(&mut self.file, place, &mut self.coded)?;
        out.clear();
        out.reserve(self.coded.len() + self.head.len() + 64);
        if head {
            out.extend(&self.head);
        }
        let mut rest = &self.coded[..];
        while !rest.is_empty() {
            let size = rest.get(..self.length)?;
            let size = size.iter().fold(0, |n, b| n << 8 | *b as usize);
            out.extend(START);
            out.extend(rest.get(self.length..)?.get(..size)?);
            rest = &rest[self.length + size..];
        }
        Some(())
    }
}

/// When each coded frame is shown, in the units of its track.
fn times(table: &[u8], count: usize) -> Option<Vec<i64>> {
    let runs = |t| {
        let w: Vec<u32> = words(t, 1)?.collect();
        let runs = w.as_chunks::<2>().0.to_vec().into_iter();
        // No more than there are frames, whatever the file says.
        Some(runs.flat_map(move |[n, v]| std::iter::repeat_n(v, (n as usize).min(count))))
    };
    let mut at = 0i64;
    let mut times: Vec<i64> = runs(find(table, b"stts")?)?
        .take(count)
        .map(|long| {
            at += long as i64;
            at - long as i64
        })
        .collect();
    if times.len() != count {
        return None;
    }
    if let Some(t) = find(table, b"ctts") {
        let mut known = 0;
        for (time, later) in times.iter_mut().zip(runs(t)?) {
            // Negative in newer files.
            *time += later as i32 as i64;
            known += 1;
        }
        if known != count {
            return None;
        }
    }
    Some(times)
}

/// The length of the numbers ahead of units, and the units that describe the video.
fn settings(table: &[u8]) -> Option<(usize, Vec<u8>)> {
    let list = find(table, b"stsd")?;
    if words(list, 0)?.next()? != 1 {
        return None;
    }
    let (_, entry) = atoms(list.get(8..)?).next()?;
    let inside = entry.get(78..)?;
    let mut head = Vec::new();
    // Units of one kind, each after its length. Gives what follows them.
    let mut take = |count: usize, mut rest| -> Option<&[u8]> {
        for _ in 0..count {
            let (size, more): (&[u8; 2], _) = <[u8]>::split_first_chunk(rest)?;
            let (unit, more) = more.split_at_checked(u16::from_be_bytes(*size).into())?;
            head.extend(START);
            head.extend(unit);
            rest = more;
        }
        Some(rest)
    };
    let length = if let Some(c) = find(inside, b"hvcC") {
        let mut rest = c.get(23..)?;
        for _ in 0..c[22] {
            let count = u16::from_be_bytes(*rest.get(1..)?.first_chunk()?);
            rest = take(count.into(), rest.get(3..)?)?;
        }
        c[21] & 3
    } else {
        let c = find(inside, b"avcC")?;
        let rest = take((c.get(5)? & 31).into(), c.get(6..)?)?;
        let (count, rest) = rest.split_first()?;
        take((*count).into(), rest)?;
        c[4] & 3
    };
    Some((length as usize + 1, head))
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

/// The first video track, and its `mdia`.
fn video(moov: &[u8]) -> Option<(&[u8], &[u8])> {
    let mut tracks = atoms(moov).filter(|(kind, _)| *kind == b"trak");
    tracks.find_map(|(_, trak)| {
        let media = find(trak, b"mdia")?;
        (find(media, b"hdlr")?.get(8..12)? == b"vide").then_some((trak, media))
    })
}

fn table(media: &[u8]) -> Option<&[u8]> {
    find(find(media, b"minf")?, b"stbl")
}

/// Units in a second, from `mvhd` or `mdhd`.
fn clock(head: &[u8]) -> Option<u32> {
    let skip = if *head.first()? == 1 { 4 } else { 2 };
    words(head, skip)?.next().filter(|n| *n > 0)
}

struct Edit {
    /// In units of the whole file.
    length: u32,
    /// In units of the track.
    start: u32,
}

/// Which part of a track is shown, if it says so. `None` if there are several, as an edit
/// may leave out or repeat frames.
fn edit(trak: &[u8]) -> Option<Option<Edit>> {
    let Some(edits) = find(trak, b"edts").and_then(|e| find(e, b"elst")) else {
        return Some(None);
    };
    let mut w = words(edits, 0)?;
    let (count, length, start) = (w.next()?, w.next()?, w.next()?);
    let one = edits.first() == Some(&0) && count == 1 && start != u32::MAX;
    one.then_some(Some(Edit { length, start }))
}

fn places(table: &[u8]) -> Option<Vec<(u64, u32)>> {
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
    // All of them must have the same description.
    if runs.iter().any(|r| r[2] != 1) {
        return None;
    }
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
