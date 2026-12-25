use std::path::Path;

use crate::{BrawError, ClipInfo, Device, Pixels, RawSettings};

/// Blackmagic RAW is read on Linux only.
pub enum Clip {}

impl Clip {
    pub fn open(_: &Path, _: Device) -> Result<Self, BrawError> {
        Err(BrawError::Unusable("it is only supported on Linux".into()))
    }

    pub fn info(&self) -> &ClipInfo {
        match *self {}
    }

    pub fn read(&mut self, _: u32, _: &RawSettings) -> Result<Pixels, BrawError> {
        match *self {}
    }
}
