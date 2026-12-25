use std::collections::BTreeMap;
use std::path::Path;

use crispen_core::color::{ColorSpace, Gamut, Transfer, gamut};
use crispen_core::math::{apply, inverse, mul, to_f32};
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
    let attributes = meta.headers.iter();
    let attributes = attributes.flat_map(|h| {
        h.own_attributes
            .other
            .iter()
            .chain(&h.shared_attributes.other)
    });
    for c in cryptomattes(path, attributes) {
        found.extend(
            c.objects
                .iter()
                .map(|(name, _)| format!("{}/{name}", c.name)),
        );
    }
    Ok(found)
}

/// Which objects a renderer wrote mattes for, all in a few shared channels
/// (Cryptomatte, by Psyop).
struct Cryptomatte {
    name: String,
    /// Names with the bits of the number that stands for them.
    objects: Vec<(String, u32)>,
}

fn cryptomattes<'a>(
    path: &Path,
    attributes: impl Iterator<Item = (&'a Text, &'a AttributeValue)>,
) -> Vec<Cryptomatte> {
    let texts: BTreeMap<String, String> = attributes
        .filter_map(|(k, v)| match v {
            AttributeValue::Text(t) => Some((k.to_string(), t.to_string())),
            _ => None,
        })
        .filter(|(k, _)| k.starts_with("cryptomatte/"))
        .collect();
    let names = texts
        .iter()
        .filter_map(|(k, v)| Some((k.strip_suffix("/name")?, v)));
    names
        .filter_map(|(key, name)| {
            let beside = || {
                // Only a plain name: a picture must not make us open anything else.
                let file = Path::new(texts.get(&format!("{key}/manif_file"))?);
                (file.file_name()? == file.as_os_str())
                    .then(|| std::fs::read_to_string(path.with_file_name(file)).ok())?
            };
            let list = texts.get(&format!("{key}/manifest")).cloned();
            let list = list.or_else(beside)?;
            let list: BTreeMap<String, String> = serde_json::from_str(&list).ok()?;
            let object =
                |(name, id): (String, String)| Some((name, u32::from_str_radix(&id, 16).ok()?));
            Some(Cryptomatte {
                name: name.clone(),
                objects: list.into_iter().filter_map(object).collect(),
            })
        })
        .collect()
}

type Part = Layer<AnyChannels<FlatSamples>>;

type Parts = Image<Layers<AnyChannels<FlatSamples>>>;

fn of_image(path: &Path, image: &Parts) -> Vec<Cryptomatte> {
    // Often only the first part says what the others hold.
    let parts = image.layer_data.iter().flat_map(|p| &p.attributes.other);
    cryptomattes(path, parts.chain(&image.attributes.other))
}

/// A part that is laid out like all of them, and pairs of channels that say
/// which objects a pixel shows and how much of each.
type Ranks<'a> = (&'a Part, Vec<[&'a AnyChannel<FlatSamples>; 2]>);

fn ranks<'a>(image: &'a Parts, name: &str) -> Option<Ranks<'a>> {
    let mut found: BTreeMap<String, [Option<&AnyChannel<FlatSamples>>; 4]> = BTreeMap::new();
    let mut first: Option<&Part> = None;
    for part in &image.layer_data {
        let layout = |p: &Part| (p.size, p.attributes.layer_position);
        for c in &part.channel_data.list {
            let (layer, slot) = place(part.attributes.layer_name.as_ref(), &c.name, false);
            let digits = layer.len().checked_sub(2);
            let digits = digits.and_then(|n| layer.split_at_checked(n));
            let (Some((head, rank)), Some(slot)) = (digits, slot) else {
                continue;
            };
            let own = head == name || head.ends_with(&format!(".{name}"));
            if own
                && rank.bytes().all(|b| b.is_ascii_digit())
                && layout(first.get_or_insert(part)) == layout(part)
            {
                found.entry(rank.to_owned()).or_default()[slot] = Some(c);
            }
        }
    }
    let pairs = found
        .into_values()
        .flat_map(|c| [[c[0], c[1]], [c[2], c[3]]]);
    let pairs = pairs.filter_map(|[id, share]| Some([id?, share?]));
    Some((first?, pairs.collect()))
}

/// The layers of [`layers`] that hold the objects seen at a point, in fractions
/// of width and height: the one that covers most of it from each set.
pub fn objects_at(path: &Path, at: [f32; 2]) -> std::result::Result<Vec<String>, IoError> {
    let image = read_all_flat_layers_from_file(path).map_err(|e| decode_error(path, e))?;
    let window = image.attributes.display_window;
    let mut found = Vec::new();
    for c in of_image(path, &image) {
        let Some((part, ranks)) = ranks(&image, &c.name) else {
            continue;
        };
        let shift = part.attributes.layer_position - window.position;
        let place = |v: f32, size: usize, shift: i32, stored: usize| {
            let v = (v * size as f32).floor() as i64 - i64::from(shift);
            usize::try_from(v).ok().filter(|v| *v < stored)
        };
        let x = place(at[0], window.size.width(), shift.x(), part.size.width());
        let y = place(at[1], window.size.height(), shift.y(), part.size.height());
        let (Some(x), Some(y)) = (x, y) else { continue };
        let i = y * part.size.width() + x;
        let seen = ranks.into_iter();
        let seen = seen.map(|[id, share]| (sample(id, i).to_bits(), sample(share, i)));
        let most = seen
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|m| m.1 > 0.0);
        let object = most.and_then(|(id, _)| c.objects.iter().find(|o| o.1 == id));
        found.extend(object.map(|(name, _)| format!("{}/{name}", c.name)));
    }
    Ok(found)
}

/// Read one of [`layers`]. A single channel becomes a grey picture.
pub fn load_layer(path: &Path, wanted: &str) -> std::result::Result<Picture, IoError> {
    let image = read_all_flat_layers_from_file(path).map_err(|e| decode_error(path, e))?;
    for c in of_image(path, &image) {
        let own = wanted.strip_prefix(&c.name);
        let own = own.and_then(|w| w.strip_prefix('/'));
        let id = own.and_then(|w| c.objects.iter().find(|o| o.0 == w));
        let (Some((_, id)), Some((part, ranks))) = (id, ranks(&image, &c.name)) else {
            continue;
        };
        return assemble(path, &image.attributes, part, |i| {
            let shares = ranks.iter().filter(|r| sample(r[0], i).to_bits() == *id);
            let share = shares.fold(0.0, |s, r| s + sample(r[1], i));
            [share, share, share, 1.0]
        });
    }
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
            return assemble(path, &image.attributes, part, colors(slots));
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
    assemble(path, &image.attributes, layer, colors(slots))
}

fn sample(c: &AnyChannel<FlatSamples>, i: usize) -> f32 {
    match &c.sample_data {
        FlatSamples::F16(v) => v[i].to_f32(),
        FlatSamples::F32(v) => v[i],
        FlatSamples::U32(v) => v[i] as f32,
    }
}

/// Reads colors. Missing ones are black, missing alpha opaque.
fn colors<'a>(
    slots: [Option<&'a AnyChannel<FlatSamples>>; 4],
) -> impl Fn(usize) -> [f32; 4] + Sync + 'a {
    move |i| {
        let or = [0.0, 0.0, 0.0, 1.0];
        std::array::from_fn(|k| slots[k].map_or(or[k], |c| sample(c, i)))
    }
}

/// Place the stored pixels in the picture.
fn assemble(
    path: &Path,
    attributes: &ImageAttributes,
    layer: &Part,
    color: impl Fn(usize) -> [f32; 4] + Sync,
) -> std::result::Result<Picture, IoError> {
    let mut channels = layer.channel_data.list.iter();
    if channels.any(|c| c.sampling != Vec2(1, 1)) {
        return Err(decode_error(
            path,
            "subsampled color channels are not supported",
        ));
    }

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
                *out = color(i).map(|v| if v.is_finite() { v } else { 0.0 });
            }
        }
    });
    let gamut = attributes.chromaticities.map_or(Gamut::Rec709, |c| {
        let have = [c.red, c.green, c.blue, c.white].map(|v| [v.x(), v.y()]);
        let near = |g: &Gamut| {
            let want = chromaticities(*g);
            let mut pairs = have.iter().flatten().zip(want.iter().flatten());
            pairs.all(|(a, b)| (a - b).abs() < 2e-3)
        };
        if let Some(known) = Gamut::ALL.iter().copied().find(near) {
            return known;
        }
        let Some(matrix) = to_rec2020(have) else {
            return Gamut::Rec709;
        };
        pixels.par_iter_mut().for_each(|p| {
            [p[0], p[1], p[2]] = apply(&matrix, [p[0], p[1], p[2]]);
        });
        Gamut::Rec2020
    });
    Ok(Picture {
        width: dw as u32,
        height: dh as u32,
        pixels: PixelBuffer::F32(pixels),
        space: Some(ColorSpace {
            gamut,
            transfer: Transfer::Linear,
        }),
    })
}

/// From colors with these primaries and white. `None` if they span nothing.
fn to_rec2020(primaries: [[f32; 2]; 4]) -> Option<[f32; 9]> {
    let given = primaries.map(|p| p.map(f64::from));
    let [r, g, b, white] = given;
    let area = (g[0] - r[0]) * (b[1] - r[1]) - (g[1] - r[1]) * (b[0] - r[0]);
    // Not a number is neither.
    if !(area.abs() > 1e-3 && white[1] > 1e-3) {
        return None;
    }
    let adapted = mul(
        &gamut::adaptation(gamut::xy_to_xyz(white), gamut::xy_to_xyz(gamut::D65)),
        &gamut::rgb_to_xyz(given),
    );
    let m = to_f32(&mul(&inverse(&Gamut::Rec2020.to_xyz_d65()), &adapted));
    m.iter()
        .all(|v| v.is_finite() && v.abs() < 100.0)
        .then_some(m)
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
