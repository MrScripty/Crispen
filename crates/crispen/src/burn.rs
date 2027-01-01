//! Text and pictures burned into exports: timecode for an edit, a name on a copy for review.

use ab_glyph::{Font, FontRef, GlyphId, PxScale, ScaleFont};
use crispen_core::Image;
use crispen_core::color::{ColorSpace, Transfer};
use crispen_core::edl;
use crispen_core::math::apply;
use crispen_io::PixelBuffer;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::{Error, Result};

/// The font of burned-in text, and of the optional interface.
pub static FONT: &[u8] = include_bytes!("../assets/UbuntuSans.ttf");

/// What an export shows on top of its pictures.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BurnIn {
    pub texts: Vec<BurnText>,
    pub picture: Option<BurnPicture>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BurnText {
    /// May hold [`FIELDS`] in braces.
    pub text: String,
    pub place: Place,
    /// Height of the letters as a part of the picture's.
    pub size: f32,
    pub opacity: f32,
    /// Opacity of the black behind the letters.
    pub backing: f32,
}

impl Default for BurnText {
    fn default() -> Self {
        Self {
            text: String::new(),
            place: Place::default(),
            size: 0.035,
            opacity: 1.0,
            backing: 0.5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BurnPicture {
    pub path: PathBuf,
    pub place: Place,
    /// Height as a part of the picture's.
    pub size: f32,
    pub opacity: f32,
}

impl Default for BurnPicture {
    fn default() -> Self {
        Self {
            path: PathBuf::new(),
            place: Place::TopRight,
            size: 0.1,
            opacity: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Place {
    TopLeft,
    Top,
    TopRight,
    Left,
    Center,
    Right,
    BottomLeft,
    #[default]
    Bottom,
    BottomRight,
}

impl Place {
    /// Left and top edge of something of this size, a little away from the edges.
    pub fn corner(self, [w, h]: [f32; 2], of: [f32; 2]) -> [f32; 2] {
        let margin = of[1] * 0.03;
        let n = self as usize;
        let at = |k: usize, size: f32, whole: f32| match k {
            0 => margin,
            1 => (whole - size) * 0.5,
            _ => whole - size - margin,
        };
        [at(n % 3, w, of[0]), at(n / 3, h, of[1])]
    }
}

/// What text can tell about the frame: the timecode in the file, the one in the exported
/// film, the clip's name, and the number of the frame in the file, counted from 0.
pub const FIELDS: [&str; 4] = ["timecode", "film", "clip", "frame"];

/// Where a frame comes from.
#[derive(Debug, Clone, Default)]
pub struct Facts<'a> {
    pub clip: &'a str,
    pub frame: u32,
    /// Timecode at which the file starts.
    pub start: Option<&'a str>,
    pub fps: f64,
    /// The frame's place in the exported film and the film's frame rate.
    pub film: (u32, f64),
}

impl BurnText {
    /// The text for one frame.
    pub fn fill(&self, f: &Facts) -> String {
        let mut out = String::new();
        let mut rest = self.text.as_str();
        while let Some((before, after)) = rest.split_once('{') {
            out += before;
            let Some((name, after)) = after.split_once('}') else {
                out.push('{');
                rest = after;
                continue;
            };
            let start = f.start.unwrap_or("00:00:00:00");
            match name {
                "timecode" => {
                    let n = edl::frames_at(start, f.fps).unwrap_or(0) + f.frame;
                    let code = edl::timecode(n, f.fps, start.contains(';'));
                    out += &code.unwrap_or_default();
                }
                "film" => {
                    let hour = edl::frames_at("01:00:00:00", f.film.1).unwrap_or(0);
                    out += &edl::timecode(hour + f.film.0, f.film.1, false).unwrap_or_default();
                }
                "clip" => out += f.clip,
                "frame" => out += &f.frame.to_string(),
                other => {
                    out.push('{');
                    out += other;
                    out.push('}');
                }
            }
            rest = after;
        }
        out + rest
    }
}

impl BurnIn {
    pub fn is_empty(&self) -> bool {
        self.picture.is_none() && self.texts.iter().all(|t| t.text.trim().is_empty())
    }

    fn check(&self) -> Result<()> {
        let fail = |e: String| Err(Error::Invalid(format!("burn-in: {e}")));
        for t in &self.texts {
            for name in t.text.split('{').skip(1).filter_map(|s| s.split_once('}')) {
                if !FIELDS.contains(&name.0) {
                    let known = FIELDS.join(", ");
                    return fail(format!("there is no {{{}}}, only {known}", name.0));
                }
            }
        }
        let texts = self.texts.iter();
        let texts = texts.map(|t| (t.size, [t.opacity, t.backing], [0.005, 0.5]));
        let picture = self.picture.iter();
        let picture = picture.map(|p| (p.size, [p.opacity; 2], [0.005, 1.0]));
        for (size, parts, [low, high]) in texts.chain(picture) {
            if !(low..=high).contains(&size) {
                return fail(format!("`size` goes from {low} to {high}"));
            }
            if parts.iter().any(|p| !(0.0..=1.0).contains(p)) {
                return fail("`opacity` and `backing` go from 0 to 1".into());
            }
        }
        Ok(())
    }
}

/// A piece of picture that is laid over an export.
pub(crate) struct Patch {
    /// The text, and the size of the whole picture, that it was made for.
    made_for: (String, [usize; 2]),
    pub at: [usize; 2],
    pub size: [usize; 2],
    /// Colors times opacity, and opacity.
    pub pixels: Vec<[f32; 4]>,
    #[cfg(feature = "gpu")]
    pub ready: Option<crispen_gpu::Source>,
}

impl Patch {
    /// Something clear at this place, as far as it lies in the picture.
    fn new(made_for: (String, [usize; 2]), [x, y]: [f32; 2], [w, h]: [f32; 2]) -> Self {
        let of = made_for.1;
        let edge = |v: f32, most: usize| (v.round().max(0.0) as usize).min(most);
        let at = [edge(x, of[0]), edge(y, of[1])];
        let size = [
            edge(x.round() + w, of[0]) - at[0],
            edge(y.round() + h, of[1]) - at[1],
        ];
        Self {
            made_for,
            at,
            size,
            pixels: vec![[0.0; 4]; size[0] * size[1]],
            #[cfg(feature = "gpu")]
            ready: None,
        }
    }

    /// Lay a color that is already multiplied by its opacity over the pixel at this place
    /// of the whole picture.
    fn lay(&mut self, [x, y]: [i64; 2], color: [f32; 4]) {
        let [x, y] = [x - self.at[0] as i64, y - self.at[1] as i64];
        if x >= 0 && y >= 0 && (x as usize) < self.size[0] && (y as usize) < self.size[1] {
            let p = &mut self.pixels[y as usize * self.size[0] + x as usize];
            *p = over(*p, color);
        }
    }

    fn lay_on(&self, picture: &mut PixelBuffer, width: usize) {
        for (j, row) in self.pixels.chunks_exact(self.size[0].max(1)).enumerate() {
            let start = (self.at[1] + j) * width + self.at[0];
            let places = start..start + row.len();
            match picture {
                PixelBuffer::U8(p) => {
                    for (p, c) in p[places].iter_mut().zip(row) {
                        let v = over(p.map(|v| v as f32 / 255.0), *c);
                        *p = v.map(|v| (v * 255.0).round() as u8);
                    }
                }
                PixelBuffer::U16(p) => {
                    for (p, c) in p[places].iter_mut().zip(row) {
                        let v = over(p.map(|v| v as f32 / 65535.0), *c);
                        *p = v.map(|v| (v * 65535.0).round() as u16);
                    }
                }
                PixelBuffer::F32(p) => {
                    for (p, c) in p[places].iter_mut().zip(row) {
                        *p = over(*p, *c);
                    }
                }
                _ => unreachable!("exports are read back as RGBA"),
            }
        }
    }
}

fn over(below: [f32; 4], c: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|i| below[i] * (1.0 - c[3]) + c[i])
}

/// Draws the same things on every frame of an export.
pub(crate) struct Burner {
    what: BurnIn,
    font: FontRef<'static>,
    /// The code values of white and black.
    white: f32,
    black: f32,
    logo: Option<Image>,
    /// Of the logo and the texts. What stays the same is drawn once.
    patches: Vec<Option<Patch>>,
}

/// White of text in units of 100 cd/m². In HDR it is as bright as paper, not as the sun.
fn white(t: Transfer) -> f32 {
    if t.is_hdr_display() { 2.03 } else { 1.0 }
}

impl Burner {
    pub fn new(what: BurnIn, space: ColorSpace) -> Result<Self> {
        what.check()?;
        let logo = match &what.picture {
            None => None,
            Some(p) => {
                let file = crispen_io::load(&p.path)?;
                let from = file.space.unwrap_or(ColorSpace::SRGB);
                let mut image = file.to_image();
                let to_own = from.gamut.convert_to(space.gamut);
                let to_own = to_own.as_flattened().iter().map(|v| *v as f32);
                let to_own: Vec<f32> = to_own.collect();
                let bright = white(space.transfer);
                for p in &mut image.pixels {
                    let [r, g, b, a] = *p;
                    let light = [r, g, b].map(|v| from.transfer.decode(v));
                    let light = apply(&to_own, light).map(|v| v.max(0.0) * bright);
                    let code = light.map(|v| space.transfer.encode(v) * a);
                    *p = [code[0], code[1], code[2], a];
                }
                Some(image)
            }
        };
        Ok(Self {
            patches: (0..=what.texts.len()).map(|_| None).collect(),
            what,
            font: FontRef::try_from_slice(FONT).expect("the bundled font is valid"),
            white: space.transfer.encode(white(space.transfer)),
            black: space.transfer.encode(0.0),
            logo,
        })
    }

    /// What lies over this frame of an export of this size.
    pub fn patches(
        &mut self,
        size: [u32; 2],
        facts: &Facts,
    ) -> impl Iterator<Item = &mut Patch> + use<'_> {
        let of = size.map(|v| v as usize);
        for i in 0..self.patches.len() {
            let text = match i.checked_sub(1) {
                Some(i) => self.what.texts[i].fill(facts),
                None => String::new(),
            };
            let wanted = (text, of);
            if self.patches[i]
                .as_ref()
                .is_some_and(|p| p.made_for == wanted)
            {
                continue;
            }
            let new = match i.checked_sub(1) {
                Some(i) => self.write(&self.what.texts[i], wanted),
                None => self.scale_logo(wanted),
            };
            self.patches[i] = new.filter(|p| !p.pixels.is_empty());
        }
        self.patches.iter_mut().flatten()
    }

    /// Draw on pixels of the export.
    pub fn draw(&mut self, picture: &mut PixelBuffer, size: [u32; 2], facts: &Facts) {
        for p in self.patches(size, facts) {
            p.lay_on(picture, size[0] as usize);
        }
    }

    fn scale_logo(&self, made_for: (String, [usize; 2])) -> Option<Patch> {
        let (image, p) = (self.logo.as_ref()?, self.what.picture.as_ref()?);
        let of = made_for.1.map(|v| v as f32);
        let h = (p.size * of[1]).round().max(1.0);
        let from = [image.width as usize, image.height as usize];
        let k = from[1] as f32 / h;
        let w = (from[0] as f32 / k).round().max(1.0);
        let corner = p.place.corner([w, h], of).map(f32::round);
        // Enough samples that none of the picture is left out.
        let n = (k.ceil() as usize).clamp(1, 16);
        let sample = |x: f32, y: f32| {
            let (x, y) = ((x - 0.5).max(0.0), (y - 0.5).max(0.0));
            let (i, j) = (x as usize, y as usize);
            let (s, t) = (x - i as f32, y - j as f32);
            let at = |i: usize, j: usize| {
                image.pixels[j.min(from[1] - 1) * from[0] + i.min(from[0] - 1)]
            };
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
            std::array::from_fn(|k| {
                let top: f32 = a[k] + (b[k] - a[k]) * s;
                let low = c[k] + (d[k] - c[k]) * s;
                top + (low - top) * t
            })
        };
        let mut patch = Patch::new(made_for, corner, [w, h]);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let mut sum = [0.0; 4];
                for j in 0..n {
                    for i in 0..n {
                        let place =
                            |v: usize, i: usize| (v as f32 + (i as f32 + 0.5) / n as f32) * k;
                        let s: [f32; 4] = sample(place(x, i), place(y, j));
                        (0..4).for_each(|c| sum[c] += s[c]);
                    }
                }
                let at = [corner[0] as i64 + x as i64, corner[1] as i64 + y as i64];
                patch.lay(at, sum.map(|v| v / (n * n) as f32 * p.opacity));
            }
        }
        Some(patch)
    }

    fn write(&self, t: &BurnText, made_for: (String, [usize; 2])) -> Option<Patch> {
        if made_for.0.trim().is_empty() {
            return None;
        }
        let of = made_for.1.map(|v| v as f32);
        let scale = PxScale::from(t.size * of[1]);
        let font = self.font.as_scaled(scale);
        let digit = |c: char| font.h_advance(font.glyph_id(c));
        // Digits of one width, so that running numbers do not jitter.
        let wide = ('0'..='9').map(digit).fold(0.0, f32::max);
        let line = font.height();
        let mut glyphs: Vec<(GlyphId, f32, f32)> = Vec::new();
        let (mut width, mut rows) = (0f32, 0);
        for text in made_for.0.lines() {
            let mut x = 0.0;
            for c in text.chars() {
                let g = font.glyph_id(c);
                let own = font.h_advance(g);
                let room = if c.is_ascii_digit() { wide } else { own };
                glyphs.push((g, x + (room - own) * 0.5, rows as f32 * line));
                x += room;
            }
            width = width.max(x);
            rows += 1;
        }
        // Also keeps letters that reach out of their place.
        let pad = line * 0.25;
        let whole = [
            (width + pad * 2.0).ceil(),
            (rows as f32 * line + pad).ceil(),
        ];
        let [x, y] = t.place.corner(whole, of).map(f32::round);
        let mut patch = Patch::new(made_for, [x, y], whole);
        let [r, g, b] = [self.black * t.backing; 3];
        patch.pixels.fill([r, g, b, t.backing]);
        let top = y + pad * 0.5 + font.ascent();
        for (id, gx, gy) in glyphs {
            let place = ab_glyph::point(x + pad + gx, top + gy);
            let glyph = id.with_scale_and_position(scale, place);
            let Some(shape) = self.font.outline_glyph(glyph) else {
                continue;
            };
            let b = shape.px_bounds();
            shape.draw(|i, j, v| {
                let at = [b.min.x as i64 + i as i64, b.min.y as i64 + j as i64];
                let v = v.clamp(0.0, 1.0) * t.opacity;
                patch.lay(at, [self.white * v, self.white * v, self.white * v, v]);
            });
        }
        Some(patch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(text: &str) -> BurnText {
        BurnText {
            text: text.into(),
            ..BurnText::default()
        }
    }

    #[test]
    fn text_tells_where_a_frame_is_from() {
        let facts = Facts {
            clip: "A001.mov",
            frame: 30,
            start: Some("10:00:00:00"),
            fps: 24.0,
            film: (25, 25.0),
        };
        let say = |t: &str| text(t).fill(&facts);
        assert_eq!(say("{timecode} {film}"), "10:00:01:06 01:00:01:00");
        assert_eq!(say("{clip}, {frame}: for {you"), "A001.mov, 30: for {you");
        let bare = Facts {
            start: None,
            ..facts
        };
        assert_eq!(text("{timecode}").fill(&bare), "00:00:01:06");
    }

    #[test]
    fn mistakes_are_refused() {
        let new = |t: BurnText| {
            let what = BurnIn {
                texts: vec![t],
                picture: None,
            };
            Burner::new(what, ColorSpace::SRGB).map(drop)
        };
        assert!(new(text("{timecode}")).is_ok());
        assert!(new(text("{tiemcode}")).is_err());
        let big = BurnText {
            size: 2.0,
            ..text("a")
        };
        assert!(new(big).is_err());
        let gone = BurnPicture {
            path: "/nowhere/logo.png".into(),
            ..BurnPicture::default()
        };
        let what = BurnIn {
            texts: Vec::new(),
            picture: Some(gone),
        };
        assert!(Burner::new(what, ColorSpace::SRGB).is_err());
    }
}
