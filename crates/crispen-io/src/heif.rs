//! HEIF pictures: HEIC from phones, HIF from cameras, and AVIF. The container is read
//! here, and FFmpeg decodes the tiles in it.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;
use std::process::Stdio;

use crispen_core::color::{ColorSpace, Gamut, Transfer};
use crispen_core::yuv::YuvFormat;
use image::metadata::Orientation;
use image::{DynamicImage, ImageBuffer, Rgba};
use rayon::prelude::*;

use crate::still::{divided, finish};
use crate::video::{Process, ffmpeg, tool};
use crate::{IoError, Picture, decode_error, file_error};

type Result<T> = std::result::Result<T, String>;

/// Whether a file starts like one of these.
pub(crate) fn is_heif(start: &[u8]) -> bool {
    start.get(4..8) == Some(b"ftyp")
}

pub(crate) fn load(path: &Path) -> std::result::Result<Picture, IoError> {
    let bytes = std::fs::read(path).map_err(|e| file_error(path, e))?;
    let file = Container::read(&bytes).map_err(|e| decode_error(path, e))?;
    file.picture(path)
}

/// Bytes that are taken from the front.
#[derive(Clone, Copy)]
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n).ok_or("the file is cut short")?;
        self.0 = b;
        Ok(a)
    }

    /// A big-endian number of up to eight bytes.
    fn number(&mut self, bytes: usize) -> Result<u64> {
        let all = self.take(bytes)?.iter();
        Ok(all.fold(0, |v, b| v << 8 | *b as u64))
    }

    fn version_and_flags(&mut self) -> Result<(u64, u64)> {
        Ok((self.number(1)?, self.number(3)?))
    }

    /// The name and content of the next box.
    fn next_box(&mut self) -> Result<Option<([u8; 4], Bytes<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let size = self.number(4)?;
        let name = *self.take(4)?.first_chunk().expect("four bytes");
        let size = match size {
            0 => self.0.len() as u64,
            1 => self.number(8)?.saturating_sub(16),
            n => n.saturating_sub(8),
        };
        let content = self.take(usize::try_from(size).unwrap_or(usize::MAX))?;
        Ok(Some((name, Bytes(content))))
    }
}

/// Numbers that say what colors mean, as in ISO/IEC 23091-2.
#[derive(Clone, Copy)]
struct Codes {
    primaries: u64,
    transfer: u64,
    matrix: u64,
    full_range: bool,
}

const UNKNOWN: u64 = 2;

/// Bytes of coded data, and pixels of a picture.
const LARGEST: usize = 1 << 30;

#[derive(Clone, Copy)]
enum Property<'a> {
    Hevc(&'a [u8]),
    Av1(&'a [u8]),
    Profile(&'a [u8]),
    Codes(Codes),
    /// Quarter turns to the left.
    Turn(u64),
    /// Left and right change places, or else top and bottom.
    Mirror(bool),
    /// Width, height and offsets of the center, as fractions.
    Crop([f64; 4]),
    Alpha,
    Other([u8; 4]),
}

impl<'a> Property<'a> {
    fn read(name: [u8; 4], mut b: Bytes<'a>) -> Result<Self> {
        Ok(match &name {
            b"hvcC" => Self::Hevc(b.0),
            b"av1C" => Self::Av1(b.0),
            b"colr" => match b.take(4)? {
                b"nclx" => Self::Codes(Codes {
                    primaries: b.number(2)?,
                    transfer: b.number(2)?,
                    matrix: b.number(2)?,
                    full_range: b.number(1)? & 0x80 != 0,
                }),
                b"prof" | b"rICC" => Self::Profile(b.0),
                _ => Self::Other(name),
            },
            b"irot" => Self::Turn(b.number(1)? & 3),
            b"imir" => Self::Mirror(b.number(1)? & 1 == 1),
            b"clap" => {
                let mut fraction = || {
                    let part = |v: u64| f64::from(v as u32 as i32);
                    let (a, b) = (part(b.number(4)?), part(b.number(4)?));
                    let v = a / b;
                    v.is_finite()
                        .then_some(v)
                        .ok_or_else(|| "the crop is invalid".to_owned())
                };
                Self::Crop([fraction()?, fraction()?, fraction()?, fraction()?])
            }
            b"auxC" => {
                b.version_and_flags()?;
                let kind = b.0.split(|v| *v == 0).next().unwrap_or_default();
                const ALPHA: [&[u8]; 2] = [
                    b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha",
                    b"urn:mpeg:hevc:2015:auxid:1",
                ];
                if ALPHA.contains(&kind) {
                    Self::Alpha
                } else {
                    Self::Other(name)
                }
            }
            _ => Self::Other(name),
        })
    }
}

#[derive(Default)]
struct Item<'a> {
    kind: [u8; 4],
    data: Vec<&'a [u8]>,
    /// With whether a reader has to understand each.
    properties: Vec<(Property<'a>, bool)>,
}

impl Item<'_> {
    fn bytes(&self) -> Result<Vec<u8>> {
        // Parts may overlap, so a small file can claim any amount.
        match self.data.iter().map(|d| d.len()).sum::<usize>() {
            0 => Err("a part of the picture is missing".into()),
            n if n > LARGEST => Err("the picture is too large".into()),
            _ => Ok(self.data.concat()),
        }
    }
}

/// Several items that an item points to, and what for.
struct Link {
    kind: [u8; 4],
    from: u64,
    to: Vec<u64>,
}

struct Container<'a> {
    primary: u64,
    items: BTreeMap<u64, Item<'a>>,
    links: Vec<Link>,
}

impl<'a> Container<'a> {
    fn read(file: &'a [u8]) -> Result<Self> {
        let mut boxes = Bytes(file);
        let mut meta = loop {
            match boxes.next_box()? {
                Some((name, b)) if &name == b"meta" => break b,
                Some(_) => {}
                None => return Err("the file holds no still picture".into()),
            }
        };
        meta.version_and_flags()?;
        let mut parts = BTreeMap::new();
        while let Some((name, b)) = meta.next_box()? {
            parts.entry(name).or_insert(b);
        }
        let part = |name: &[u8; 4]| parts.get(name).copied();
        let need = |name| part(name).ok_or("the file holds no still picture");

        let mut b = need(b"pitm")?;
        let long = b.version_and_flags()?.0 > 0;
        let primary = b.number(if long { 4 } else { 2 })?;

        let mut items = BTreeMap::new();
        let mut b = need(b"iinf")?;
        let long = b.version_and_flags()?.0 > 0;
        b.number(if long { 4 } else { 2 })?;
        while let Some((_, mut b)) = b.next_box()? {
            let version = b.version_and_flags()?.0;
            if version < 2 {
                continue;
            }
            let id = b.number(if version > 2 { 4 } else { 2 })?;
            b.number(2)?;
            let kind = *b.take(4)?.first_chunk().expect("four bytes");
            let item = Item {
                kind,
                ..Item::default()
            };
            items.insert(id, item);
        }
        let inside = part(b"idat").map_or(&[][..], |b| b.0);
        locations(need(b"iloc")?, file, inside, &mut items)?;
        properties(need(b"iprp")?, &mut items)?;
        let links = part(b"iref").map_or(Ok(Vec::new()), links)?;
        Ok(Self {
            primary,
            items,
            links,
        })
    }

    fn item(&self, id: u64) -> Result<&Item<'a>> {
        let item = self
            .items
            .get(&id)
            .ok_or("a part of the picture is missing")?;
        // Properties that change the picture may not be ignored.
        for (p, essential) in &item.properties {
            if let (Property::Other(name), true) = (p, essential) {
                let name = name.escape_ascii();
                return Err(format!("the picture uses {name}, which is not supported"));
            }
        }
        Ok(item)
    }

    fn linked(&self, kind: &[u8; 4], from: u64) -> &[u64] {
        let mut all = self.links.iter();
        all.find(|l| &l.kind == kind && l.from == from)
            .map_or(&[], |l| &l.to)
    }

    fn picture(&self, path: &Path) -> std::result::Result<Picture, IoError> {
        let failed = |e: String| decode_error(path, e);
        let item = self.item(self.primary).map_err(failed)?;
        let sheet = self.sheet(self.primary).map_err(failed)?;
        let find = |f: fn(&Property<'a>) -> bool| {
            let first = sheet.tiles.first().map(|t| &t.properties);
            let mut all = item.properties.iter().chain(first.into_iter().flatten());
            all.find(|(p, _)| f(p)).map(|(p, _)| *p)
        };
        let codes = match find(|p| matches!(p, Property::Codes(_))) {
            Some(Property::Codes(c)) => Some(c),
            _ => None,
        };
        let profile = match find(|p| matches!(p, Property::Profile(_))) {
            Some(Property::Profile(p)) => Some(p.to_vec()),
            _ => None,
        };
        let planes = sheet.decode(path)?;
        let codes = planes.codes(codes);
        let mut pixels = planes.colors(codes).map_err(failed)?;
        let size = planes.size;

        let mut others = self.items.iter().filter(|(id, item)| {
            let alpha = |p: &(Property, bool)| matches!(p.0, Property::Alpha);
            item.properties.iter().any(alpha) && self.linked(b"auxl", **id).contains(&self.primary)
        });
        let alpha = others.next().map(|(id, _)| *id);
        if let Some(id) = alpha {
            let alpha = self.sheet(id).map_err(failed)?.decode(path)?;
            if alpha.size != size {
                let e = "transparency of another size is not supported";
                return Err(decode_error(path, e));
            }
            alpha.put_alpha(&mut pixels);
        }
        let flat = pixels.into_flattened();
        let [w, h] = size.map(|v| v as u32);
        let image = ImageBuffer::<Rgba<u16>, _>::from_raw(w, h, flat);
        let mut image = DynamicImage::ImageRgba16(image.expect("one value per channel"));
        if alpha.is_some_and(|a| self.linked(b"prem", self.primary).contains(&a)) {
            image = divided(image);
        }
        for (p, _) in &item.properties {
            image = changed(image, p);
        }
        let space = codes.space();
        Ok(finish(
            image,
            Orientation::NoTransforms,
            profile,
            Some(space),
        ))
    }

    /// The tiles that make up an item.
    fn sheet(&self, id: u64) -> Result<Sheet<'_, 'a>> {
        let item = self.item(id)?;
        if &item.kind != b"grid" {
            return Ok(Sheet {
                tiles: vec![item],
                columns: 1,
                size: None,
            });
        }
        let data = item.bytes()?;
        let mut b = Bytes(&data);
        b.number(1)?;
        let long = b.number(1)? & 1 == 1;
        let (rows, columns) = (b.number(1)? + 1, b.number(1)? + 1);
        let mut side = || Ok::<_, String>(b.number(if long { 4 } else { 2 })? as usize);
        let size = Some([side()?, side()?]);
        let ids = self.linked(b"dimg", id);
        if ids.len() as u64 != rows * columns {
            return Err("tiles of the picture are missing".into());
        }
        Ok(Sheet {
            tiles: ids.iter().map(|id| self.item(*id)).collect::<Result<_>>()?,
            columns: columns as usize,
            size,
        })
    }
}

/// Turn, mirror or crop a picture.
fn changed(mut image: DynamicImage, by: &Property) -> DynamicImage {
    match *by {
        Property::Turn(1) => image.apply_orientation(Orientation::Rotate270),
        Property::Turn(2) => image.apply_orientation(Orientation::Rotate180),
        Property::Turn(3) => image.apply_orientation(Orientation::Rotate90),
        Property::Mirror(true) => image.apply_orientation(Orientation::FlipHorizontal),
        Property::Mirror(false) => image.apply_orientation(Orientation::FlipVertical),
        Property::Crop([w, h, x, y]) => {
            let part = |full: u32, size: f64, offset: f64| {
                let size = size.round().clamp(1.0, full as f64);
                let from = offset + (full as f64 - size) / 2.0;
                (
                    from.round().clamp(0.0, full as f64 - size) as u32,
                    size as u32,
                )
            };
            let (x, w) = part(image.width(), w, x);
            let (y, h) = part(image.height(), h, y);
            return image.crop_imm(x, y, w, h);
        }
        _ => {}
    }
    image
}

/// Find the data of every item.
fn locations<'a>(
    mut b: Bytes<'a>,
    file: &'a [u8],
    inside: &'a [u8],
    items: &mut BTreeMap<u64, Item<'a>>,
) -> Result<()> {
    let version = b.version_and_flags()?.0;
    let sizes = b.number(2)?;
    let [offset, length, base, index] = [12, 8, 4, 0].map(|s| (sizes >> s & 15) as usize);
    if [offset, length, base, index].iter().any(|s| *s > 8) {
        return Err("the list of items is damaged".into());
    }
    let wide = if version > 1 { 4 } else { 2 };
    for _ in 0..b.number(wide)? {
        let id = b.number(wide)?;
        let method = if version > 0 { b.number(2)? & 15 } else { 0 };
        let other_file = b.number(2)? != 0;
        let base = b.number(base)?;
        let mut data = Vec::new();
        for _ in 0..b.number(2)? {
            if version > 0 {
                b.number(index)?;
            }
            let (from, length) = (b.number(offset)?, b.number(length)?);
            let source = if method == 1 { inside } else { file };
            let from = usize::try_from(base.saturating_add(from)).unwrap_or(usize::MAX);
            let rest = source.get(from..).ok_or("the file is cut short")?;
            data.push(match length {
                0 => rest,
                n => Bytes(rest).take(usize::try_from(n).unwrap_or(usize::MAX))?,
            });
        }
        // Items elsewhere stay without data, which matters only if they are used.
        if let Some(item) = items.get_mut(&id)
            && method < 2
            && !other_file
        {
            item.data = data;
        }
    }
    Ok(())
}

/// Give every item its properties.
fn properties<'a>(mut b: Bytes<'a>, items: &mut BTreeMap<u64, Item<'a>>) -> Result<()> {
    let mut all = Vec::new();
    while let Some((name, mut b)) = b.next_box()? {
        if &name == b"ipco" {
            while let Some((name, b)) = b.next_box()? {
                all.push(Property::read(name, b)?);
            }
        } else if &name == b"ipma" {
            let (version, flags) = b.version_and_flags()?;
            let index = if flags & 1 == 1 { 2 } else { 1 };
            let top = 1 << (index * 8 - 1);
            for _ in 0..b.number(4)? {
                let id = b.number(if version > 0 { 4 } else { 2 })?;
                for _ in 0..b.number(1)? {
                    let v = b.number(index)?;
                    let property = (v & (top - 1)).checked_sub(1);
                    let property = property.and_then(|i| all.get(i as usize));
                    if let (Some(item), Some(p)) = (items.get_mut(&id), property) {
                        item.properties.push((*p, v & top != 0));
                    }
                }
            }
        }
    }
    Ok(())
}

fn links(mut b: Bytes) -> Result<Vec<Link>> {
    let wide = if b.version_and_flags()?.0 > 0 { 4 } else { 2 };
    let mut all = Vec::new();
    while let Some((kind, mut b)) = b.next_box()? {
        let from = b.number(wide)?;
        let to = (0..b.number(2)?).map(|_| b.number(wide));
        let to = to.collect::<Result<_>>()?;
        all.push(Link { kind, from, to });
    }
    Ok(all)
}

/// Tiles in rows from the top left.
struct Sheet<'i, 'a> {
    tiles: Vec<&'i Item<'a>>,
    columns: usize,
    /// Of the picture, if it is not that of its only tile.
    size: Option<[usize; 2]>,
}

impl Sheet<'_, '_> {
    /// One stream with every tile as a picture that needs no other, and its kind.
    fn stream(&self) -> Result<(&'static str, Vec<u8>, usize)> {
        let mut out = Vec::new();
        let mut first = 0;
        let mut kinds = Vec::new();
        for tile in &self.tiles {
            let mut settings = tile.properties.iter().map(|(p, _)| p);
            let settings = settings.find(|p| matches!(p, Property::Hevc(_) | Property::Av1(_)));
            let data = tile.bytes()?;
            kinds.push(match (&tile.kind, settings) {
                (b"hvc1", Some(Property::Hevc(c))) => {
                    put_hevc(c, &data, &mut out)?;
                    "hevc"
                }
                (b"av01", Some(Property::Av1(c))) => {
                    // A temporal delimiter ahead of each. The settings are repeated
                    // for files that keep them out of the picture.
                    out.extend([0x12, 0]);
                    out.extend(c.get(4..).unwrap_or_default());
                    // Without the one that the picture may start with.
                    out.extend(data.strip_prefix(&[0x12, 0]).unwrap_or(&data));
                    "obu"
                }
                (kind, _) => {
                    let kind = kind.escape_ascii();
                    return Err(format!("pictures of the kind {kind} are not supported"));
                }
            });
            if first == 0 {
                first = out.len();
            }
            if out.len() > LARGEST {
                return Err("the picture is too large".into());
            }
        }
        if kinds.iter().any(|k| *k != kinds[0]) {
            return Err("the picture mixes codecs".into());
        }
        Ok((kinds[0], out, first))
    }

    fn decode(&self, path: &Path) -> std::result::Result<Planes, IoError> {
        let failed = |e: String| decode_error(path, e);
        let (kind, stream, first) = self.stream().map_err(failed)?;
        let about = ["-v", "error", "-show_streams", "-of", "json"];
        let mut probe = tool("ffprobe", "CRISPEN_FFPROBE");
        probe.args(about).args(["-f", kind, "-i", "pipe:0"]);
        let mut decode = ffmpeg();
        decode.args(["-f", kind, "-i", "pipe:0", "-fps_mode", "passthrough"]);
        decode.args(["-f", "rawvideo", "pipe:1"]);
        let (about, data) = rayon::join(
            || through(path, probe, &stream[..first]),
            || through(path, decode, &stream),
        );
        let about: serde_json::Value =
            serde_json::from_slice(&about?).map_err(|e| decode_error(path, e))?;
        Planes::assemble(self, kind, &about["streams"][0], &data?).map_err(failed)
    }
}

/// Send bytes through a program.
fn through(
    path: &Path,
    mut command: std::process::Command,
    input: &[u8],
) -> std::result::Result<Vec<u8>, IoError> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut process = Process::spawn(command)?;
    let mut stdin = process.child.stdin.take().expect("stdin is piped");
    let mut stdout = process.child.stdout.take().expect("stdout is piped");
    let mut out = Vec::new();
    let read = std::thread::scope(|s| {
        // A program that knows enough stops reading, which is no failure.
        s.spawn(move || drop(stdin.write_all(input)));
        stdout.by_ref().take(8 << 30).read_to_end(&mut out)
    });
    drop(stdout);
    let ended = process.child.wait();
    if read.is_err() || !ended.is_ok_and(|s| s.success()) {
        return Err(decode_error(path, process.message()));
    }
    Ok(out)
}

/// Add the parameter sets and slices of a tile, each after a start code.
fn put_hevc(settings: &[u8], data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    const START: [u8; 4] = [0, 0, 0, 1];
    let mut b = Bytes(settings);
    b.take(21)?;
    let length = (b.number(1)? & 3) as usize + 1;
    for _ in 0..b.number(1)? {
        b.number(1)?;
        for _ in 0..b.number(2)? {
            let size = b.number(2)? as usize;
            out.extend(START);
            out.extend(b.take(size)?);
        }
    }
    let mut b = Bytes(data);
    while !b.0.is_empty() {
        let size = b.number(length)? as usize;
        out.extend(START);
        out.extend(b.take(size)?);
    }
    // The end of a sequence, so that the next tile does not depend on this one.
    out.extend(START);
    out.extend([36 << 1, 1]);
    Ok(())
}

/// A picture as it is coded.
struct Planes {
    size: [usize; 2],
    layout: YuvFormat,
    data: Vec<u8>,
    /// What the coded picture says about itself.
    codes: Codes,
}

impl Planes {
    fn assemble(sheet: &Sheet, kind: &str, about: &serde_json::Value, data: &[u8]) -> Result<Self> {
        let text = |k: &str| about[k].as_str().unwrap_or("");
        let side = |k: &str| {
            let v = about[k].as_u64().filter(|v| (1..=1 << 16).contains(v));
            v.map(|v| v as usize).ok_or("the picture cannot be decoded")
        };
        let (tw, th) = (side("width")?, side("height")?);
        let format = text("pix_fmt");
        let name = format
            .replacen("yuvj", "yuv", 1)
            .replacen("gbrp", "yuv444p", 1);
        let grey = name.strip_prefix("gray").map(|d| format!("yuv444p{d}"));
        let location = match (text("chroma_location"), kind) {
            ("" | "unspecified" | "unknown", "obu") => "center",
            (l, _) => l,
        };
        let full = format.starts_with("yuvj") || text("color_range") == "pc";
        let layout = YuvFormat::parse(
            grey.as_ref().unwrap_or(&name),
            if full { "pc" } else { "tv" },
            location,
            [0.0; 2],
        )
        .ok_or_else(|| format!("pictures in {format} are not supported"))?;

        let columns = sheet.columns;
        let rows = sheet.tiles.len() / columns;
        let [w, h] = sheet.size.unwrap_or([tw, th]);
        // Every tile is needed, and all together fill the picture.
        let fits = |n: usize, tile: usize, all: usize| (n - 1) * tile < all && all <= n * tile;
        let even = |half: bool, n: usize, tile: usize| !half || n == 1 || tile.is_multiple_of(2);
        if !fits(columns, tw, w)
            || !fits(rows, th, h)
            || !even(layout.half[0], columns, tw)
            || !even(layout.half[1], rows, th)
            || w * h > LARGEST
        {
            return Err("the tiles do not fit the picture".into());
        }
        let step = if layout.depth > 8 { 2 } else { 1 };
        let ([cw, ch], [tcw, tch]) = (layout.chroma_size(w, h), layout.chroma_size(tw, th));
        let tile_bytes = match grey {
            Some(_) => tw * th * step,
            None => layout.bytes(tw, th),
        };
        if data.len() != tile_bytes * sheet.tiles.len() {
            return Err("parts of the picture cannot be decoded".into());
        }
        let mut out = vec![0u8; layout.bytes(w, h)];
        let (luma, chroma) = out.split_at_mut(w * h * step);
        let (cb, cr) = chroma.split_at_mut(cw * ch * step);
        let tiled = |to: &mut [u8], [w, _h]: [usize; 2], [tw, th]: [usize; 2], start: usize| {
            to.par_chunks_mut(w * step)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, part) in row.chunks_mut(tw * step).enumerate() {
                        let tile = y / th * columns + x;
                        let from = tile * tile_bytes + start + y % th * tw * step;
                        part.copy_from_slice(&data[from..from + part.len()]);
                    }
                });
        };
        tiled(luma, [w, h], [tw, th], 0);
        if grey.is_some() {
            let middle = 1u16 << (layout.depth - 1);
            for c in chroma.chunks_exact_mut(step) {
                c.copy_from_slice(&middle.to_le_bytes()[..step]);
            }
        } else {
            tiled(cb, [cw, ch], [tcw, tch], tw * th * step);
            tiled(cr, [cw, ch], [tcw, tch], (tw * th + tcw * tch) * step);
        }
        let code = |names: &[(&str, u64)], key: &str| {
            let mut all = names.iter();
            all.find(|(n, _)| *n == text(key)).map_or(UNKNOWN, |n| n.1)
        };
        let codes = Codes {
            primaries: code(
                &[
                    ("bt709", 1),
                    ("bt2020", 9),
                    ("smpte431", 11),
                    ("smpte432", 12),
                ],
                "color_primaries",
            ),
            transfer: code(
                &[
                    ("bt709", 1),
                    ("gamma22", 4),
                    ("smpte170m", 6),
                    ("linear", 8),
                    ("iec61966-2-1", 13),
                    ("bt2020-10", 14),
                    ("bt2020-12", 15),
                    ("smpte2084", 16),
                    ("arib-std-b67", 18),
                ],
                "color_transfer",
            ),
            matrix: code(
                &[
                    ("gbr", 0),
                    ("bt709", 1),
                    ("fcc", 4),
                    ("bt470bg", 5),
                    ("smpte170m", 6),
                    ("smpte240m", 7),
                    ("ycgco", 8),
                    ("bt2020nc", 9),
                    ("bt2020c", 10),
                ],
                "color_space",
            ),
            full_range: full,
        };
        Ok(Self {
            size: [w, h],
            layout,
            data: out,
            codes,
        })
    }

    /// What the file says about the colors, completed by the coded picture.
    fn codes(&self, given: Option<Codes>) -> Codes {
        let own = self.codes;
        let Some(given) = given else { return own };
        let or = |a, b| if a == UNKNOWN { b } else { a };
        Codes {
            primaries: or(given.primaries, own.primaries),
            transfer: or(given.transfer, own.transfer),
            matrix: or(given.matrix, own.matrix),
            full_range: given.full_range,
        }
    }

    fn colors(&self, codes: Codes) -> Result<Vec<[u16; 4]>> {
        let weights = match codes.matrix {
            0 => None,
            1 => Some([0.2126, 0.0722]),
            4 => Some([0.30, 0.11]),
            // What the standard assumes if nothing is said.
            UNKNOWN | 5 | 6 => Some([0.299, 0.114]),
            7 => Some([0.212, 0.087]),
            9 => Some([0.2627, 0.0593]),
            n => return Err(format!("the color matrix {n} is not supported")),
        };
        let [w, h] = self.size;
        let layout = YuvFormat {
            weights: weights.unwrap_or_default(),
            full_range: codes.full_range,
            ..self.layout
        };
        if weights.is_some() {
            let image = layout.to_image(&self.data, w as u32, h as u32);
            let code = |v: f32| (v * 65535.0).round() as u16;
            return Ok(image.pixels.par_iter().map(|p| p.map(code)).collect());
        }
        // Green, blue and red.
        if layout.half != [false; 2] {
            return Err("red, green and blue of different sizes are not supported".into());
        }
        let level = self.levels(codes.full_range);
        let pixel = |i: usize| [level(i + 2 * w * h), level(i), level(i + w * h), u16::MAX];
        Ok((0..w * h).into_par_iter().map(pixel).collect())
    }

    /// Transparency always has the full range, whatever its stream says.
    fn put_alpha(&self, pixels: &mut [[u16; 4]]) {
        let level = self.levels(true);
        let all = pixels.par_iter_mut().enumerate();
        all.for_each(|(i, p)| p[3] = level(i));
    }

    /// Reads a sample as a part of full scale.
    fn levels(&self, full: bool) -> impl Fn(usize) -> u16 + Sync {
        let depth = self.layout.depth;
        let (black, white) = if full {
            (0.0, ((1u32 << depth) - 1) as f32)
        } else {
            let unit = (1u32 << (depth - 8)) as f32;
            (16.0 * unit, 235.0 * unit)
        };
        let data = &self.data;
        move |i| {
            let v = if depth > 8 {
                u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]) as f32
            } else {
                data[i] as f32
            };
            ((v - black) / (white - black) * 65535.0).round() as u16
        }
    }
}

impl Codes {
    /// The color space, which a profile overrules.
    fn space(self) -> ColorSpace {
        ColorSpace {
            gamut: match self.primaries {
                9 => Gamut::Rec2020,
                11 => Gamut::P3Dci,
                12 => Gamut::P3D65,
                _ => Gamut::Rec709,
            },
            transfer: match self.transfer {
                // As for video.
                1 | 6 | 14 | 15 => Transfer::Gamma24,
                4 => Transfer::Gamma22,
                8 => Transfer::Linear,
                16 => Transfer::Pq,
                18 => Transfer::Hlg,
                _ => Transfer::Srgb,
            },
        }
    }
}
