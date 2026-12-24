use std::path::Path;

use crispen_core::color::{ColorSpace, Gamut, Transfer};
use exr::prelude::attribute::Chromaticities;
use exr::prelude::*;
use half::f16;
use rayon::prelude::*;

use crate::{IoError, Picture, PixelBuffer, decode_error, encode_error, file_error};

/// The layer a channel belongs to, and which of red, green, blue and alpha it
/// is there. A channel that is none of these is a layer of its own.
fn place(part: Option<&Text>, channel: &Text, vectors: bool) -> (String, Option<usize>) {
    let mut name = channel.to_string();
    if let Some(part) = part.map(Text::to_string)
        && !part.is_empty()
        && !name.starts_with(&format!("{part}."))
    {
        name = format!("{part}.{name}");
    }
    let (layer, last) = name.rsplit_once('.').unwrap_or(("", &name));
    let slot = match last.to_ascii_uppercase().as_str() {
        "R" | "RED" => 0,
        "G" | "GREEN" => 1,
        "B" | "BLUE" => 2,
        "A" | "ALPHA" => 3,
        // Vectors such as normals; elsewhere Y is luminance and Z depth.
        "X" if vectors => 0,
        "Y" if vectors => 1,
        "Z" if vectors => 2,
        _ => return (name, None),
    };
    (layer.to_owned(), Some(slot))
}

/// Whether these channels hold vectors in X, Y and Z.
fn has_vectors<'a>(mut names: impl Iterator<Item = &'a Text>) -> bool {
    names.any(|n| {
        let n = n.to_string().to_ascii_uppercase();
        n == "X" || n.ends_with(".X")
    })
}

/// What [`load_layer`] can read besides the main picture.
pub fn layers(path: &Path) -> std::result::Result<Vec<String>, IoError> {
    let file = std::fs::File::open(path).map_err(|e| file_error(path, e))?;
    let meta = MetaData::read_from_buffered(std::io::BufReader::new(file), false)
        .map_err(|e| decode_error(path, e))?;
    let mut found: Vec<String> = Vec::new();
    for h in &meta.headers {
        let vectors = has_vectors(h.channels.list.iter().map(|c| &c.name));
        let part = h.own_attributes.layer_name.as_ref();
        for c in &h.channels.list {
            let (layer, _) = place(part, &c.name, vectors);
            if !layer.is_empty() && !found.contains(&layer) {
                found.push(layer);
            }
        }
    }
    Ok(found)
}

/// Read one of [`layers`]. A single channel becomes a grey picture.
pub fn load_layer(path: &Path, wanted: &str) -> std::result::Result<Picture, IoError> {
    let image = read_all_flat_layers_from_file(path).map_err(|e| decode_error(path, e))?;
    for part in &image.layer_data {
        let list = &part.channel_data.list;
        let vectors = has_vectors(list.iter().map(|c| &c.name));
        let mut slots = [None; 4];
        for c in list {
            match place(part.attributes.layer_name.as_ref(), &c.name, vectors) {
                (layer, Some(i)) if layer == wanted => slots[i] = Some(c),
                (layer, None) if layer == wanted => slots = [Some(c); 4],
                _ => {}
            }
        }
        if slots.iter().any(Option::is_some) {
            return assemble(path, &image.attributes, part, slots);
        }
    }
    let known = layers(path)?.join(", ");
    let known = if known.is_empty() { "none" } else { &known };
    let e = format!("there is no layer `{wanted}`; the file has: {known}");
    Err(decode_error(path, e))
}

pub fn load(path: &Path) -> std::result::Result<Picture, IoError> {
    let image = read_first_flat_layer_from_file(path).map_err(|e| decode_error(path, e))?;
    let layer = &image.layer_data;
    let channels = &layer.channel_data.list;
    // "R" or a layered name such as "beauty.R"; a lone "Y" is a grey image.
    let find = |name: &str| {
        channels.iter().find(|c| c.name.eq(name)).or_else(|| {
            let suffix = format!(".{name}");
            channels
                .iter()
                .find(|c| c.name.to_string().ends_with(&suffix))
        })
    };
    let grey = find("Y");
    let rgb = [find("R").or(grey), find("G").or(grey), find("B").or(grey)];
    let [Some(r), Some(g), Some(b)] = rgb else {
        return Err(decode_error(
            path,
            "the file has no RGB or luminance channels",
        ));
    };
    let slots = [Some(r), Some(g), Some(b), find("A")];
    assemble(path, &image.attributes, layer, slots)
}

/// Place channels in the picture. Missing colors are black, missing alpha opaque.
fn assemble(
    path: &Path,
    attributes: &ImageAttributes,
    layer: &Layer<AnyChannels<FlatSamples>>,
    slots: [Option<&AnyChannel<FlatSamples>>; 4],
) -> std::result::Result<Picture, IoError> {
    if slots.iter().flatten().any(|c| c.sampling != Vec2(1, 1)) {
        return Err(decode_error(
            path,
            "subsampled color channels are not supported",
        ));
    }
    let value = |c: &AnyChannel<FlatSamples>, i: usize| match &c.sample_data {
        FlatSamples::F16(v) => v[i].to_f32(),
        FlatSamples::F32(v) => v[i],
        FlatSamples::U32(v) => v[i] as f32,
    };

    // The stored region may be smaller or larger than the picture.
    let window = attributes.display_window;
    let (dw, dh) = (window.size.width(), window.size.height());
    let (sw, sh) = (layer.size.width(), layer.size.height());
    let shift = layer.attributes.layer_position - window.position;
    if dw == 0 || dh == 0 || dw.saturating_mul(dh) > 1 << 30 {
        return Err(decode_error(path, "the image dimensions are invalid"));
    }
    let mut pixels = vec![[0.0f32; 4]; dw * dh];
    pixels.par_chunks_mut(dw).enumerate().for_each(|(y, row)| {
        let sy = y as i64 - shift.y() as i64;
        if sy < 0 || sy >= sh as i64 {
            return;
        }
        for (x, out) in row.iter_mut().enumerate() {
            let sx = x as i64 - shift.x() as i64;
            if sx >= 0 && sx < sw as i64 {
                let i = sy as usize * sw + sx as usize;
                let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
                let or = [0.0, 0.0, 0.0, 1.0];
                *out = std::array::from_fn(|k| finite(slots[k].map_or(or[k], |c| value(c, i))));
            }
        }
    });
    let gamut = attributes.chromaticities.map_or(Some(Gamut::Rec709), |c| {
        let have = [c.red, c.green, c.blue, c.white].map(|v| [v.x(), v.y()]);
        Gamut::ALL.iter().copied().find(|g| {
            let want = chromaticities(*g);
            have.iter()
                .flatten()
                .zip(want.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 2e-3)
        })
    });
    Ok(Picture {
        width: dw as u32,
        height: dh as u32,
        pixels: PixelBuffer::F32(pixels),
        space: gamut.map(|gamut| ColorSpace {
            gamut,
            transfer: Transfer::Linear,
        }),
    })
}

fn chromaticities(g: Gamut) -> [[f32; 2]; 4] {
    g.primaries().map(|p| p.map(|v| v as f32))
}

pub fn save(
    path: &Path,
    width: u32,
    height: u32,
    pixels: &[[f32; 4]],
    half: bool,
    space: ColorSpace,
) -> std::result::Result<(), IoError> {
    let size = (width as usize, height as usize);
    let at = |p: Vec2<usize>| pixels[p.y() * size.0 + p.x()];
    let [red, green, blue, white] = chromaticities(space.gamut).map(|v| Vec2(v[0], v[1]));
    let chroma = Chromaticities {
        red,
        green,
        blue,
        white,
    };
    macro_rules! write_as {
        ($convert:expr) => {{
            let channels = SpecificChannels::rgba(|p: Vec2<usize>| {
                let [r, g, b, a] = at(p).map($convert);
                (r, g, b, a)
            });
            let mut image = Image::from_channels(size, channels);
            image.attributes.chromaticities = Some(chroma);
            image.layer_data.encoding.compression = Compression::ZIP16;
            image.write().to_file(path)
        }};
    }
    let result = if half {
        write_as!(|v: f32| f16::from_f32(v.clamp(-65504.0, 65504.0)))
    } else {
        write_as!(|v: f32| v)
    };
    result.map_err(|e| encode_error(path, e))
}
