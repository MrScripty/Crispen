//! Pictures that a host program renders itself and hands over in memory, with
//! what it knows about the objects in them.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crispen_core::Image;
use crispen_core::color::ColorSpace;
use crispen_io::{MediaInfo, MediaKind};

use crate::{Error, Result, Session, not_found};

const PREFIX: &str = "live:";

pub(crate) fn is_live(path: &Path) -> bool {
    path.to_str().is_some_and(|p| p.starts_with(PREFIX))
}

/// What a host program shows at the moment, such as its own 3D view.
#[derive(Clone)]
pub struct LivePicture {
    pub color: LiveColor,
    /// The encoding of `color`; for a renderer usually a linear one.
    pub space: ColorSpace,
    pub objects: Option<LiveObjects>,
}

#[derive(Clone)]
pub enum LiveColor {
    Image(Arc<Image>),
    /// A texture on the device of [`Engine::on_gpu`](crate::Engine::on_gpu),
    /// used without copying. Hand it over again after drawing to it.
    #[cfg(feature = "gpu")]
    Texture(crispen_gpu::Source),
}

/// Which object each pixel shows.
#[derive(Clone)]
pub struct LiveObjects {
    /// Row by row from the upper left corner. With several samples a pixel, those
    /// of one pixel follow each other; mattes then have smooth edges.
    pub numbers: Arc<[u32]>,
    pub samples: u32,
    /// Grades belong to the names. Several numbers may share one; numbers without
    /// a name are background.
    pub names: Vec<(u32, String)>,
}

/// A checked picture.
#[derive(Clone)]
pub(crate) struct Live {
    pub info: MediaInfo,
    pub color: LiveColor,
    objects: Option<LiveObjects>,
}

impl Live {
    fn new(path: PathBuf, mut p: LivePicture) -> Result<Self> {
        let [width, height] = match &p.color {
            LiveColor::Image(i) => [i.width, i.height],
            #[cfg(feature = "gpu")]
            LiveColor::Texture(s) => [s.width, s.height],
        };
        let count = width as usize * height as usize;
        let wrong = |what: &str| Err(Error::Invalid(format!("{}: {what}", path.display())));
        if count == 0 {
            return wrong("the picture is empty");
        }
        #[cfg_attr(not(feature = "gpu"), expect(irrefutable_let_patterns))]
        if let LiveColor::Image(i) = &mut p.color {
            if i.pixels.len() != count {
                return wrong("the pixels do not match the size");
            }
            // One bad pixel would spread through every blur.
            if i.pixels.iter().flatten().any(|v| !v.is_finite()) {
                let values = Arc::make_mut(i).pixels.iter_mut().flatten();
                values.filter(|v| !v.is_finite()).for_each(|v| *v = 0.0);
            }
        }
        if let Some(o) = &p.objects {
            if o.samples == 0 || Some(o.numbers.len()) != count.checked_mul(o.samples as usize) {
                return wrong("there must be `samples` object numbers for each pixel");
            }
            if o.names.iter().any(|(_, n)| n.is_empty()) {
                return wrong("an object has an empty name");
            }
        }
        let info = MediaInfo {
            path,
            kind: MediaKind::Still,
            width,
            height,
            frames: 1,
            fps: 24.0,
            timecode: None,
            codec: "live picture".into(),
            bits: 32,
            tagged_space: Some(p.space),
            raw: None,
        };
        Ok(Self {
            info,
            color: p.color,
            objects: p.objects,
        })
    }

    pub fn names(&self) -> Vec<String> {
        let names = self.objects.iter().flat_map(|o| &o.names);
        let mut names: Vec<_> = names.map(|(_, n)| n.clone()).collect();
        names.sort();
        names.dedup();
        names
    }

    pub fn check(&self, layer: &str) -> Result<()> {
        if layer.is_empty() || self.names().iter().any(|n| n == layer) {
            return Ok(());
        }
        Err(not_found("object", layer))
    }

    /// How much of each pixel an object covers. One that is not in the picture at
    /// the moment covers nothing.
    pub fn matte(&self, layer: &str) -> Vec<[u16; 4]> {
        let Some(o) = &self.objects else {
            let count = self.info.width as usize * self.info.height as usize;
            return vec![[0, 0, 0, u16::MAX]; count];
        };
        let own: Vec<u32> = o
            .names
            .iter()
            .filter(|(_, n)| n == layer)
            .map(|(i, _)| *i)
            .collect();
        let share = |pixel: &[u32]| {
            let hit = pixel.iter().filter(|n| own.contains(n)).count() as f32;
            let v = (hit / pixel.len() as f32 * 65535.0).round() as u16;
            [v, v, v, u16::MAX]
        };
        o.numbers.chunks(o.samples as usize).map(share).collect()
    }

    /// The object that covers most of a pixel.
    pub fn at(&self, at: [f32; 2]) -> Option<String> {
        let o = self.objects.as_ref()?;
        if at.iter().any(|v| !(0.0..1.0).contains(v)) {
            return None;
        }
        let x = (at[0] * self.info.width as f32) as usize;
        let y = (at[1] * self.info.height as f32) as usize;
        let samples = o.samples as usize;
        let first = (y * self.info.width as usize + x) * samples;
        let pixel = &o.numbers[first..first + samples];
        let name = |i: &u32| o.names.iter().find(|(n, _)| n == i).map(|(_, n)| n);
        let seen = pixel.iter().filter_map(name);
        let most = seen.max_by_key(|n| pixel.iter().filter(|i| name(i) == Some(*n)).count());
        most.cloned()
    }
}

impl Session {
    /// Show a picture that the host program rendered, and again whenever it
    /// changes. Returns the path that stands for it: [`import`](Self::import) it
    /// once to get a clip, which then always shows the latest picture. Its objects
    /// are graded with [`grade_layer`](Self::grade_layer) and found with
    /// [`rendered_objects`](Self::rendered_objects).
    pub fn set_live(&mut self, name: &str, picture: LivePicture) -> Result<PathBuf> {
        let plain = |c: char| c.is_alphanumeric() || "-_ ".contains(c);
        if name.is_empty() || !name.chars().all(plain) {
            let e = "a live picture's name needs letters, digits, spaces, - or _";
            return Err(Error::Invalid(e.into()));
        }
        let path = PathBuf::from(format!("{PREFIX}{name}"));
        self.engine.set_live(Live::new(path.clone(), picture)?);
        self.touch();
        Ok(path)
    }
}
