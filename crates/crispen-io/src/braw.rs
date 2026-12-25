use std::path::{Path, PathBuf};

use crispen_braw::{Clip, ClipInfo, Device, RawSettings};
use crispen_core::color::{ColorSpace, Gamut, Transfer};

use crate::{IoError, Picture, PixelBuffer, decode_error};

pub(crate) const SPACE: ColorSpace = ColorSpace {
    gamut: Gamut::BmdWg5,
    transfer: Transfer::BmdFilm5,
};

pub(crate) struct BrawReader {
    path: PathBuf,
    clip: Clip,
    device: Device,
}

impl BrawReader {
    pub fn open(path: &Path) -> Result<Self, IoError> {
        let open = |device| Clip::open(path, device).map(|c| (c, device));
        let (clip, device) = open(Device::Fastest)
            .or_else(|_| open(Device::Cpu))
            .map_err(|e| decode_error(path, e))?;
        Ok(Self {
            path: path.to_owned(),
            clip,
            device,
        })
    }

    pub fn info(&self) -> &ClipInfo {
        self.clip.info()
    }

    pub fn read(&mut self, frame: u32, raw: &RawSettings) -> Result<Picture, IoError> {
        raw.check().map_err(|e| decode_error(&self.path, e))?;
        let mut pixels = self.clip.read(frame, raw);
        if let Err(crispen_braw::BrawError::Failed { .. }) = &pixels
            && self.device == Device::Fastest
            && let Ok(clip) = Clip::open(&self.path, Device::Cpu)
        {
            // For example because the GPU ran out of memory.
            (self.clip, self.device) = (clip, Device::Cpu);
            pixels = self.clip.read(frame, raw);
        }
        Ok(Picture {
            width: self.info().width,
            height: self.info().height,
            pixels: PixelBuffer::Braw(pixels.map_err(|e| decode_error(&self.path, e))?),
            space: Some(SPACE),
        })
    }
}
