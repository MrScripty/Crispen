//! TIFF files. The `image` crate reads most of them. Kinds that it refuses, and tags
//! that it does not look at, are handled here.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use image::metadata::Orientation;
use image::{DynamicImage, ImageBuffer, ImageReader};
use rayon::prelude::*;
use tiff::ColorType;
use tiff::decoder::{Decoder, DecodingResult, Limits};
use tiff::tags::Tag;

use crate::still::finish;
use crate::{IoError, Picture, decode_error, file_error};

pub(crate) fn load(path: &Path, reader: ImageReader<BufReader<File>>) -> Result<Picture, IoError> {
    let failed = |e: tiff::TiffError| decode_error(path, e);
    let file = File::open(path).map_err(|e| file_error(path, e))?;
    let mut d = Decoder::new(BufReader::new(file)).map_err(failed)?;
    let mut limits = Limits::default();
    limits.decoding_buffer_size = 8 << 30;
    limits.intermediate_buffer_size = 8 << 30;
    d = d.with_limits(limits);
    let profile = d.get_tag_u8_vec(Tag::IccProfile).ok();
    let number = |d: &mut Decoder<_>, tag| {
        let numbers = d.find_tag_unsigned_vec::<u16>(tag).ok().flatten();
        numbers.and_then(|n| n.first().copied())
    };
    let orientation = number(&mut d, Tag::Orientation)
        .and_then(|v| Orientation::from_exif(u8::try_from(v).ok()?))
        .unwrap_or(Orientation::NoTransforms);
    // Colors were multiplied by the first extra channel.
    let multiplied = number(&mut d, Tag::ExtraSamples) == Some(1);
    let mut image = match unusual(&mut d).map_err(failed)? {
        Some(image) => image,
        None => {
            let decoder = reader.into_decoder().map_err(|e| decode_error(path, e))?;
            DynamicImage::from_decoder(decoder).map_err(|e| decode_error(path, e))?
        }
    };
    if multiplied && image.color().has_alpha() {
        image = divided(image);
    }
    Ok(finish(image, orientation, profile, None))
}

/// Read what the `image` crate does not: floats of 16 bits, grey floats, and colors
/// as brightness and differences. `None` for all other files.
fn unusual(d: &mut Decoder<BufReader<File>>) -> tiff::TiffResult<Option<DynamicImage>> {
    const FLOAT: u16 = 3;
    let color = d.colortype()?;
    let format = d.find_tag_unsigned_vec::<u16>(Tag::SampleFormat)?;
    let float = format.is_some_and(|f| f.first() == Some(&FLOAT));
    let apart = d.find_tag_unsigned::<u16>(Tag::PlanarConfiguration)? == Some(2);
    let channels = match color {
        ColorType::YCbCr(8) => 3,
        ColorType::Gray(16 | 32) if float => 1,
        ColorType::GrayA(16 | 32) if float => 2,
        ColorType::RGB(16) if float => 3,
        ColorType::RGBA(16) if float => 4,
        _ => return Ok(None),
    };
    if apart && channels > 1 {
        return Ok(None);
    }
    let (w, h) = d.dimensions()?;
    let values: Vec<f32> = match d.read_image()? {
        DecodingResult::U8(v) => {
            let rgb = v.as_chunks::<3>().0.iter().flat_map(|p| from_ycc(*p));
            return Ok(ImageBuffer::from_raw(w, h, rgb.collect()).map(DynamicImage::ImageRgb8));
        }
        DecodingResult::F16(v) => v.iter().map(|v| v.to_f32()).collect(),
        DecodingResult::F32(v) => v,
        _ => return Ok(None),
    };
    let pixel = |p: &[f32]| match channels {
        1 => [p[0], p[0], p[0], 1.0],
        2 => [p[0], p[0], p[0], p[1]],
        3 => [p[0], p[1], p[2], 1.0],
        _ => [p[0], p[1], p[2], p[3]],
    };
    let rgba = values.chunks_exact(channels).flat_map(pixel).collect();
    Ok(ImageBuffer::from_raw(w, h, rgba).map(DynamicImage::ImageRgba32F))
}

/// The colors of JPEG, which such files hold.
fn from_ycc([y, cb, cr]: [u8; 3]) -> [u8; 3] {
    let (y, cb, cr) = (y as f32, cb as f32 - 128.0, cr as f32 - 128.0);
    [
        y + 1.402 * cr,
        y - 0.344_136 * cb - 0.714_136 * cr,
        y + 1.772 * cb,
    ]
    .map(|v| v.round().clamp(0.0, 255.0) as u8)
}

/// Colors that are no longer multiplied by alpha.
fn divided(image: DynamicImage) -> DynamicImage {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::{self, Pixels};
    use crate::still::load;

    /// Write an ordinary file, but with other values in some of its tags.
    fn read(name: &str, pixels: Pixels, alpha: bool, tags: &[(u16, u16)]) -> crate::Image {
        let [mut head, rows] = raster::tiff([3, 1], pixels, alpha, None).unwrap();
        for (tag, value) in tags {
            let entries = head[10..].as_chunks_mut::<12>().0;
            let entry = entries
                .iter_mut()
                .find(|e| e[..2] == tag.to_le_bytes())
                .unwrap();
            let count = u32::from_le_bytes(*entry[4..].first_chunk().unwrap()) as usize;
            let far = u32::from_le_bytes(*entry[8..].first_chunk().unwrap()) as usize;
            if count > 2 {
                head[far..far + count * 2].copy_from_slice(&value.to_le_bytes().repeat(count));
            } else {
                entry[8..8 + count * 2].copy_from_slice(&value.to_le_bytes().repeat(count));
            }
        }
        let dir = std::env::temp_dir();
        let path = dir.join(format!("crispen-{}-{name}.tif", std::process::id()));
        std::fs::write(&path, [head, rows].concat()).unwrap();
        let got = load(&path);
        std::fs::remove_file(&path).unwrap();
        got.unwrap().to_image()
    }

    #[test]
    fn unusual_kinds_are_read() {
        const FORMAT: (u16, u16) = (339, 3);
        let half = |v: f32| half::f16::from_f32(v).to_bits();
        let light = [[0.25, 1.5, -0.5, 1.0], [4.0, 0.0, 0.125, 0.5], [0.5; 4]];
        let halves = light.map(|p| p.map(half));
        let got = read("half", Pixels::U16(&halves), true, &[FORMAT]);
        assert_eq!(got.pixels, light);

        // Colors that alpha was multiplied into.
        let soft = [[100u8, 50, 0, 100], [40, 40, 40, 80], [0; 4]];
        let got = read("soft", Pixels::U8(&soft), true, &[(338, 1)]);
        let want = [[1.0, 0.5, 0.0], [0.5; 3], [0.0; 3]];
        for (got, want) in got.pixels.iter().zip(want) {
            assert!((0..3).all(|c| (got[c] - want[c]).abs() < 1e-6), "{got:?}");
        }
    }

    #[test]
    fn brightness_and_differences_become_colors() {
        assert_eq!(from_ycc([90, 128, 128]), [90; 3]);
        assert_eq!(from_ycc([76, 85, 255]), [254, 0, 0]);
    }
}
