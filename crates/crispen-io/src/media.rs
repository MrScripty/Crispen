use std::path::{Path, PathBuf};

use crispen_braw::{RawInfo, RawSettings};
use crispen_core::color::ColorSpace;
use crispen_core::yuv::YuvFormat;
use serde::Serialize;

use crate::braw::{BrawReader, SPACE};
use crate::still::{extension, load_layer};
use crate::video::{VideoReader, probe};
use crate::{IoError, Picture, decode_error, file_error};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaKind {
    Still,
    Sequence,
    Video,
    /// A 3D scene, drawn rather than decoded.
    Scene,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MediaInfo {
    pub path: PathBuf,
    pub kind: MediaKind,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: f64,
    /// Of the first frame. Numbered stills count their numbers at 24 fps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timecode: Option<String>,
    pub codec: String,
    pub bits: u32,
    /// The encoding named by the file itself, when it names one.
    pub tagged_space: Option<ColorSpace>,
    /// Camera raw that can be developed in different ways.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<RawInfo>,
}

impl MediaInfo {
    /// The file's own tag, or the convention for its type.
    pub fn assumed_space(&self) -> ColorSpace {
        self.tagged_space.unwrap_or(ColorSpace::SRGB)
    }
}

enum Reader {
    Files(Vec<PathBuf>),
    Video(Box<VideoReader>),
    Braw(Box<BrawReader>),
}

/// An opened still, numbered image sequence or video.
pub struct Media {
    info: MediaInfo,
    reader: Reader,
    /// Layer of an OpenEXR file; empty for the main picture.
    layer: String,
    /// Decoded while opening, so the first read costs nothing.
    first: Option<Picture>,
}

pub(crate) const VIDEO: [&str; 14] = [
    "mov", "mp4", "m4v", "mxf", "mkv", "avi", "webm", "mts", "m2ts", "ts", "mpg", "mpeg", "ogv",
    "3gp",
];

impl Media {
    /// Open a file. A sequence is named by its pattern: `shot.####.exr` or
    /// `shot.%04d.exr`.
    pub fn open(path: &Path) -> Result<Self, IoError> {
        Self::open_layer(path, "")
    }

    /// Layers and single channels that an OpenEXR still or sequence has besides
    /// its main picture. Other files have none.
    pub fn layers(path: &Path) -> Result<Vec<String>, IoError> {
        if extension(path) != "exr" {
            return Ok(Vec::new());
        }
        match pattern(path) {
            Some(p) => crate::exr_file::layers(&expand(path, p)?.1[0]),
            None => crate::exr_file::layers(path),
        }
    }

    /// The layers with the objects seen at a point of a frame, in fractions of
    /// width and height. Only renders with Cryptomattes know them.
    pub fn objects_at(path: &Path, frame: u32, at: [f32; 2]) -> Result<Vec<String>, IoError> {
        if extension(path) != "exr" {
            return Ok(Vec::new());
        }
        let file = match pattern(path) {
            Some(p) => {
                let files = expand(path, p)?.1;
                let frame = (frame as usize).min(files.len() - 1);
                files[frame].clone()
            }
            None => path.to_owned(),
        };
        crate::exr_file::objects_at(&file, at)
    }

    /// Open one of the [`Self::layers`] of a file as a picture.
    pub fn open_layer(path: &Path, layer: &str) -> Result<Self, IoError> {
        let is_video = VIDEO.contains(&extension(path).as_str()) || extension(path) == "braw";
        if is_video && !layer.is_empty() {
            return Err(decode_error(path, "only OpenEXR files have layers"));
        }
        if VIDEO.contains(&extension(path).as_str()) {
            std::fs::metadata(path).map_err(|e| file_error(path, e))?;
            let p = probe(path)?;
            let info = MediaInfo {
                path: path.to_owned(),
                kind: MediaKind::Video,
                width: p.width,
                height: p.height,
                frames: p.frames,
                fps: p.fps,
                timecode: p.timecode.clone(),
                codec: p.codec.clone(),
                bits: p.bits,
                tagged_space: Some(p.space),
                raw: None,
            };
            let reader = Reader::Video(Box::new(VideoReader::new(path, p)));
            return Ok(Self {
                info,
                reader,
                layer: String::new(),
                first: None,
            });
        }
        if extension(path) == "braw" {
            std::fs::metadata(path).map_err(|e| file_error(path, e))?;
            let reader = BrawReader::open(path)?;
            let clip = reader.info();
            let info = MediaInfo {
                path: path.to_owned(),
                kind: MediaKind::Video,
                width: clip.width,
                height: clip.height,
                frames: clip.frames,
                fps: clip.fps,
                timecode: clip.timecode.clone(),
                codec: "Blackmagic RAW".into(),
                bits: 12,
                tagged_space: Some(SPACE),
                raw: Some(clip.raw.clone()),
            };
            return Ok(Self {
                info,
                reader: Reader::Braw(Box::new(reader)),
                layer: String::new(),
                first: None,
            });
        }
        let (kind, (number, files)) = match pattern(path) {
            Some(p) => (MediaKind::Sequence, expand(path, p)?),
            None => (MediaKind::Still, (None, vec![path.to_owned()])),
        };
        let first = load_layer(&files[0], layer)?;
        let info = MediaInfo {
            path: path.to_owned(),
            kind,
            width: first.width,
            height: first.height,
            frames: files.len() as u32,
            fps: 24.0,
            timecode: number.and_then(as_timecode),
            codec: extension(path),
            bits: first.pixels.bits(),
            tagged_space: first.space,
            raw: None,
        };
        Ok(Self {
            info,
            reader: Reader::Files(files),
            layer: layer.to_owned(),
            first: Some(first),
        })
    }

    pub fn info(&self) -> &MediaInfo {
        &self.info
    }

    /// Read a frame as the camera recorded it.
    pub fn read(&mut self, frame: u32) -> Result<Picture, IoError> {
        self.develop(frame, &RawSettings::default())
    }

    /// A ProRes frame as it is in the file, for a decoder that runs elsewhere, and
    /// what its colors mean. `None` for everything else.
    pub fn coded(&mut self, frame: u32) -> Option<(YuvFormat, Vec<u8>)> {
        match &mut self.reader {
            Reader::Video(r) => r.coded(frame),
            _ => None,
        }
    }

    /// Read a frame, developing camera raw with other settings. They have no
    /// meaning for other files.
    pub fn develop(&mut self, frame: u32, raw: &RawSettings) -> Result<Picture, IoError> {
        let frames = self.info.frames;
        if frame >= frames {
            return Err(IoError::NoSuchFrame { frame, frames });
        }
        match &mut self.reader {
            Reader::Video(r) => r.read(frame),
            Reader::Braw(r) => r.read(frame, raw),
            Reader::Files(files) => {
                if frame == 0
                    && let Some(p) = self.first.take()
                {
                    return Ok(p);
                }
                let path = &files[frame as usize];
                let p = load_layer(path, &self.layer)?;
                if (p.width, p.height) != (self.info.width, self.info.height) {
                    return Err(decode_error(
                        path,
                        "this frame's size differs from the sequence",
                    ));
                }
                Ok(p)
            }
        }
    }
}

/// `(prefix, digits, suffix)` of a frame-number pattern in the file name.
fn pattern(path: &Path) -> Option<(String, usize, String)> {
    let name = path.file_name()?.to_str()?;
    if let Some(start) = name.find('#') {
        let digits = name[start..].chars().take_while(|c| *c == '#').count();
        return Some((name[..start].into(), digits, name[start + digits..].into()));
    }
    let start = name.find("%0")?;
    let end = start + name[start..].find('d')?;
    let digits = name[start + 2..end].parse().ok()?;
    Some((name[..start].into(), digits, name[end + 1..].into()))
}

/// The first number, and every file matching the pattern in numeric order.
fn expand(
    path: &Path,
    (prefix, digits, suffix): (String, usize, String),
) -> Result<(Option<u64>, Vec<PathBuf>), IoError> {
    let folder = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let mut found: Vec<(u64, PathBuf)> = std::fs::read_dir(folder)
        .map_err(|e| file_error(folder, e))?
        .filter_map(|e| {
            let name = e.ok()?.file_name();
            let number = name
                .to_str()?
                .strip_prefix(&prefix)?
                .strip_suffix(&suffix)?;
            let valid = number.len() >= digits && number.bytes().all(|b| b.is_ascii_digit());
            Some((number.parse().ok().filter(|_| valid)?, folder.join(&name)))
        })
        .collect();
    found.sort();
    if found.is_empty() {
        return Err(decode_error(path, "no files match this pattern"));
    }
    let first = found[0].0;
    Ok((Some(first), found.into_iter().map(|(_, p)| p).collect()))
}

fn as_timecode(frame: u64) -> Option<String> {
    let (s, f) = (frame / 24, frame % 24);
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    (h < 100).then(|| format!("{h:02}:{m:02}:{s:02}:{f:02}"))
}
