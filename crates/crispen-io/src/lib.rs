//! Reading and writing the files a grade starts from and ends in.
//!
//! Most stills are decoded in pure Rust. Video, HEIC and AVIF go through the `ffmpeg`
//! and `ffprobe` programs, found on `PATH` or through `CRISPEN_FFMPEG` and
//! `CRISPEN_FFPROBE`. Blackmagic RAW needs Blackmagic's own library, see
//! `crispen-braw`. Everything else works without either.

mod braw;
mod camera;
mod cuda;
mod dpx;
mod exr_file;
mod find;
mod hdr;
mod heif;
pub mod icc;
mod media;
mod mov;
mod nvdec;
mod nvenc;
mod raster;
mod running;
mod sound;
mod split;
mod still;
mod tiff_file;
mod video;

pub use crispen_braw::{RawInfo, RawSettings};
pub use find::{find_media, is_media};
pub use media::{Media, MediaInfo, MediaKind};
pub use sound::SoundPart;
pub use still::{StillFormat, decode_rgba8, encode_rgba8, load, save};
pub use video::{Audio, VideoFormat, VideoOptions, VideoWriter, code_points, ffmpeg_available};

use crispen_core::Image;
use crispen_core::color::ColorSpace;
use crispen_core::yuv::YuvFormat;

/// RGBA pixels at the precision of the file they came from.
#[derive(Debug, Clone, PartialEq)]
pub enum PixelBuffer {
    U8(Vec<[u8; 4]>),
    U16(Vec<[u16; 4]>),
    F32(Vec<[f32; 4]>),
    /// 16 bits a channel, developed from Blackmagic RAW.
    Braw(crispen_braw::Pixels),
    /// Planes of a video frame, converted when they are used.
    Yuv(YuvFormat, Vec<u8>),
}

impl PixelBuffer {
    /// Whether this holds exactly `width` × `height` pixels.
    pub fn fits(&self, width: u32, height: u32) -> bool {
        let (w, h) = (width as usize, height as usize);
        match self {
            Self::U8(p) => p.len() == w * h,
            Self::U16(p) => p.len() == w * h,
            Self::F32(p) => p.len() == w * h,
            Self::Braw(p) => p.len() == w * h,
            Self::Yuv(f, data) => data.len() == f.bytes(w, h),
        }
    }

    pub fn bits(&self) -> u32 {
        match self {
            Self::U8(_) => 8,
            Self::U16(_) | Self::Braw(_) => 16,
            Self::F32(_) => 32,
            Self::Yuv(f, _) => f.depth,
        }
    }
}

/// One decoded picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub pixels: PixelBuffer,
    /// What the file says about its encoding, if anything.
    pub space: Option<ColorSpace>,
}

fn unorm16(p: &[u16; 4]) -> [f32; 4] {
    p.map(|v| v as f32 / 65535.0)
}

impl Picture {
    pub fn to_image(&self) -> Image {
        let pixels = match &self.pixels {
            PixelBuffer::U8(p) => p.iter().map(|p| p.map(|v| v as f32 / 255.0)).collect(),
            PixelBuffer::U16(p) => p.iter().map(unorm16).collect(),
            PixelBuffer::Braw(p) => p.iter().map(unorm16).collect(),
            PixelBuffer::F32(p) => p.clone(),
            PixelBuffer::Yuv(f, data) => return f.to_image(data, self.width, self.height),
        };
        Image {
            width: self.width,
            height: self.height,
            pixels,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    #[error("{path}: {source}")]
    File {
        path: String,
        source: std::io::Error,
    },
    #[error("{path}: {message}")]
    Decode { path: String, message: String },
    #[error("{path}: {message}")]
    Encode { path: String, message: String },
    #[error("{0}: this file type is not supported")]
    Unsupported(String),
    #[error("frame {frame} is outside the clip's {frames} frames")]
    NoSuchFrame { frame: u32, frames: u32 },
    #[error("video needs {0}, which could not be started; install FFmpeg or set {1}")]
    MissingTool(&'static str, &'static str),
}

pub(crate) fn file_error(path: &std::path::Path, source: std::io::Error) -> IoError {
    IoError::File {
        path: path.display().to_string(),
        source,
    }
}

pub(crate) fn decode_error(path: &std::path::Path, message: impl ToString) -> IoError {
    IoError::Decode {
        path: path.display().to_string(),
        message: message.to_string(),
    }
}

pub(crate) fn encode_error(path: &std::path::Path, message: impl ToString) -> IoError {
    IoError::Encode {
        path: path.display().to_string(),
        message: message.to_string(),
    }
}
