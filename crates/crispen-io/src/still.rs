use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crispen_core::color::ColorSpace;
use image::codecs::jpeg;
use image::metadata::Orientation;
use image::{ColorType, DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, ImageReader};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::raster::{self, Pixels};
use crate::{
    IoError, Picture, PixelBuffer, decode_error, dpx, encode_error, exr_file, file_error, heif,
    icc, tiff_file,
};

/// File formats for finished frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StillFormat {
    Png8,
    Png16,
    Tiff8,
    Tiff16,
    Jpeg,
    /// OpenEXR with half-float channels.
    Exr16,
    Exr32,
    Dpx10,
}

impl StillFormat {
    pub const ALL: [Self; 8] = [
        Self::Png8,
        Self::Png16,
        Self::Tiff8,
        Self::Tiff16,
        Self::Jpeg,
        Self::Exr16,
        Self::Exr32,
        Self::Dpx10,
    ];

    pub fn extension(self) -> &'static str {
        match self {
            Self::Png8 | Self::Png16 => "png",
            Self::Tiff8 | Self::Tiff16 => "tif",
            Self::Jpeg => "jpg",
            Self::Exr16 | Self::Exr32 => "exr",
            Self::Dpx10 => "dpx",
        }
    }

    /// Bits per channel that [`save`] expects: 8, 16 or 32 (float).
    pub fn bits(self) -> u32 {
        match self {
            Self::Png8 | Self::Tiff8 | Self::Jpeg => 8,
            Self::Png16 | Self::Tiff16 | Self::Dpx10 => 16,
            Self::Exr16 | Self::Exr32 => 32,
        }
    }

    /// The usual choice for a file name's extension.
    pub fn for_path(path: &Path) -> Option<Self> {
        Some(match extension(path).as_str() {
            "png" => Self::Png16,
            "tif" | "tiff" => Self::Tiff16,
            "jpg" | "jpeg" => Self::Jpeg,
            "exr" => Self::Exr16,
            "dpx" => Self::Dpx10,
            _ => return None,
        })
    }
}

pub(crate) fn extension(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

/// Decode a single picture.
pub fn load(path: &Path) -> Result<Picture, IoError> {
    match extension(path).as_str() {
        "exr" => exr_file::load(path),
        "dpx" => {
            let bytes = std::fs::read(path).map_err(|e| file_error(path, e))?;
            dpx::decode(&bytes).map_err(|e| decode_error(path, e))
        }
        "png" | "jpg" | "jpeg" | "jpe" | "tif" | "tiff" | "webp" | "bmp" | "tga" | "hdr"
        | "ppm" | "pgm" | "pnm" | "pam" => load_common(path),
        "heic" | "heif" | "hif" | "avif" => {
            let mut start = [0; 8];
            File::open(path)
                .and_then(|mut f| f.read_exact(&mut start))
                .map_err(|e| file_error(path, e))?;
            // Phones and programs sometimes give a JPEG this name.
            if heif::is_heif(&start) {
                heif::load(path)
            } else {
                load_common(path)
            }
        }
        #[cfg(feature = "oiio")]
        _ => load_oiio(path),
        #[cfg(not(feature = "oiio"))]
        _ => Err(IoError::Unsupported(path.display().to_string())),
    }
}

/// Read a layer of an OpenEXR file, or with an empty name the main picture.
pub(crate) fn load_layer(path: &Path, layer: &str) -> Result<Picture, IoError> {
    if layer.is_empty() {
        return load(path);
    }
    if extension(path) != "exr" {
        return Err(decode_error(path, "only OpenEXR files have layers"));
    }
    exr_file::load_layer(path, layer)
}

fn load_common(path: &Path) -> Result<Picture, IoError> {
    let mut reader = ImageReader::open(path)
        .and_then(ImageReader::with_guessed_format)
        .map_err(|e| file_error(path, e))?;
    // Medium-format scans exceed the library's default allowance.
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(8 << 30);
    reader.limits(limits);
    if reader.format() == Some(image::ImageFormat::Tiff) {
        return tiff_file::load(path, reader);
    }
    let hdr = reader.format() == Some(image::ImageFormat::Hdr);
    let mut decoder = reader.into_decoder().map_err(|e| decode_error(path, e))?;
    let profile = decoder.icc_profile().ok().flatten();
    let orientation = decoder.orientation().map_err(|e| decode_error(path, e))?;
    let image = DynamicImage::from_decoder(decoder).map_err(|e| decode_error(path, e))?;
    let other = hdr.then_some(ColorSpace::LINEAR_SRGB);
    Ok(finish(image, orientation, profile, other))
}

/// A decoded file as a picture. `other` is its color space if it has no profile.
pub(crate) fn finish(
    mut image: DynamicImage,
    orientation: Orientation,
    profile: Option<Vec<u8>>,
    other: Option<ColorSpace>,
) -> Picture {
    image.apply_orientation(orientation);
    let (width, height) = (image.width(), image.height());
    let mut pixels = match image.color() {
        ColorType::L8 | ColorType::La8 | ColorType::Rgb8 | ColorType::Rgba8 => {
            PixelBuffer::U8(group(image.into_rgba8().into_raw()))
        }
        ColorType::L16 | ColorType::La16 | ColorType::Rgb16 | ColorType::Rgba16 => {
            PixelBuffer::U16(group(image.into_rgba16().into_raw()))
        }
        _ => PixelBuffer::F32(group(image.into_rgba32f().into_raw())),
    };
    let space = match profile {
        Some(p) => icc::identify(&p).or_else(|| {
            let (converted, space) = icc::convert(&p, &pixels)?;
            pixels = PixelBuffer::F32(converted);
            Some(space)
        }),
        None => other,
    };
    Picture {
        width,
        height,
        pixels,
        space,
    }
}

/// Colors that are no longer multiplied by alpha.
pub(crate) fn divided(image: DynamicImage) -> DynamicImage {
    let mut image = image.into_rgba32f();
    let pixels = image.as_flat_samples_mut().samples;
    pixels.par_chunks_mut(4).for_each(|p| {
        if p[3] > 0.0 {
            let a = p[3];
            p[..3].iter_mut().for_each(|v| *v /= a);
        }
    });
    DynamicImage::ImageRgba32F(image)
}

fn group<T: Copy>(flat: Vec<T>) -> Vec<[T; 4]> {
    flat.as_chunks::<4>().0.to_vec()
}

#[cfg(feature = "oiio")]
fn load_oiio(path: &Path) -> Result<Picture, IoError> {
    let input = crispen_oiio::OiioImageInput::open(path).map_err(|e| decode_error(path, e))?;
    let space = input
        .color_space()
        .and_then(|s| match s.to_lowercase().as_str() {
            "linear" | "scene_linear" | "lin_srgb" | "lin_rec709" => Some(ColorSpace::LINEAR_SRGB),
            "srgb" => Some(ColorSpace::SRGB),
            "acescg" => Some(ColorSpace::ACESCG),
            // Camera raw, see `crispen-oiio`.
            "aces" => "aces2065-1".parse().ok(),
            _ => None,
        });
    let pixels = input.read_rgba_f32().map_err(|e| decode_error(path, e))?;
    Ok(Picture {
        width: input.width(),
        height: input.height(),
        pixels: PixelBuffer::F32(pixels),
        space,
    })
}

/// Encode a picture whose code values are in `space`. The file appears under
/// its name only once it is complete.
pub fn save(
    path: &Path,
    format: StillFormat,
    width: u32,
    height: u32,
    pixels: &PixelBuffer,
    space: ColorSpace,
) -> Result<(), IoError> {
    if !pixels.fits(width, height)
        || pixels.bits() != format.bits()
        || matches!(pixels, PixelBuffer::Yuv(..) | PixelBuffer::Braw(_))
    {
        return Err(encode_error(path, "the pixel data does not fit the format"));
    }
    let partial = partial_path(path);
    let result = write(&partial, format, width, height, pixels, space)
        .and_then(|()| std::fs::rename(&partial, path).map_err(|e| file_error(path, e)));
    if result.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    result
}

/// A sibling name for unfinished output, unique to this process.
pub(crate) fn partial_path(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!(".{}.partial-{name}", std::process::id()))
}

fn write(
    path: &Path,
    format: StillFormat,
    width: u32,
    height: u32,
    pixels: &PixelBuffer,
    space: ColorSpace,
) -> Result<(), IoError> {
    if let PixelBuffer::F32(p) = pixels {
        return exr_file::save(path, width, height, p, format == StillFormat::Exr16, space);
    }
    let file = File::create(path).map_err(|e| file_error(path, e))?;
    let mut file = BufWriter::new(file);
    encode(&mut file, format, width, height, pixels, space)
        .and_then(|()| Ok(file.flush()?))
        .map_err(|e| encode_error(path, e))
}

/// Width, height and pixels of a small PNG or JPEG picture in memory.
pub fn decode_rgba8(bytes: &[u8]) -> Result<(u32, u32, Vec<[u8; 4]>), IoError> {
    let fail = |e: image::ImageError| decode_error(Path::new("preview"), e);
    let mut reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| fail(e.into()))?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(64 << 20);
    reader.limits(limits);
    let image = reader.decode().map_err(fail)?;
    let (w, h) = (image.width(), image.height());
    Ok((w, h, group(image.into_rgba8().into_raw())))
}

/// Encode an 8-bit picture in memory, for sending instead of storing.
pub fn encode_rgba8(
    format: StillFormat,
    width: u32,
    height: u32,
    pixels: Vec<[u8; 4]>,
    space: ColorSpace,
) -> Result<Vec<u8>, IoError> {
    let mut out = std::io::Cursor::new(Vec::new());
    encode(
        &mut out,
        format,
        width,
        height,
        &PixelBuffer::U8(pixels),
        space,
    )
    .map_err(|e| encode_error(Path::new("preview"), e))?;
    Ok(out.into_inner())
}

fn encode(
    mut file: impl Write,
    format: StillFormat,
    width: u32,
    height: u32,
    pixels: &PixelBuffer,
    space: ColorSpace,
) -> image::ImageResult<()> {
    let opaque = match pixels {
        PixelBuffer::U8(p) => p.par_iter().all(|p| p[3] == u8::MAX),
        PixelBuffer::U16(p) => p.par_iter().all(|p| p[3] == u16::MAX),
        PixelBuffer::F32(_) | PixelBuffer::Yuv(..) | PixelBuffer::Braw(_) => false,
    };
    let size = [width, height];
    let profile = icc::build(space);
    let raster = match pixels {
        PixelBuffer::U8(p) => Pixels::U8(p),
        PixelBuffer::U16(p) => Pixels::U16(p),
        PixelBuffer::F32(_) | PixelBuffer::Yuv(..) | PixelBuffer::Braw(_) => {
            unreachable!("float pictures are written as OpenEXR and video frames are refused")
        }
    };
    let bytes = match (format, raster) {
        (StillFormat::Dpx10, Pixels::U16(p)) => dpx::encode(width, height, p, space),
        (StillFormat::Jpeg, Pixels::U8(p)) => {
            let rgb: Vec<u8> = p.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
            let mut e = jpeg::JpegEncoder::new_with_quality(&mut file, 95);
            if let Some(p) = profile {
                e.set_icc_profile(p)
                    .map_err(image::ImageError::Unsupported)?;
            }
            return e.encode(&rgb, width, height, ExtendedColorType::Rgb8);
        }
        (StillFormat::Png8 | StillFormat::Png16, p) => {
            raster::png(size, p, !opaque, profile.as_deref())?
        }
        (_, p) => {
            let [head, rows] = raster::tiff(size, p, !opaque, profile.as_deref())?;
            file.write_all(&head)?;
            rows
        }
    };
    Ok(file.write_all(&bytes)?)
}
