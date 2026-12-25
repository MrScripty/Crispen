//! Blackmagic RAW clips, decoded by Blackmagic's own library.
//!
//! The library is not part of Crispen. It is loaded when the first clip is
//! opened, from DaVinci Resolve, Blackmagic RAW Player, Blackmagic's SDK or
//! the folder in `CRISPEN_BRAW`. Pictures are always Blackmagic Film
//! Generation 5 in Blackmagic Wide Gamut, whatever the camera was set to.

mod pixels;
pub use pixels::Pixels;

use serde::{Deserialize, Serialize};

#[cfg(target_os = "linux")]
mod abi;
#[cfg(target_os = "linux")]
mod clip;
#[cfg(target_os = "linux")]
pub use clip::Clip;

#[cfg(not(target_os = "linux"))]
mod absent;
#[cfg(not(target_os = "linux"))]
pub use absent::Clip;

#[derive(Debug, Clone, thiserror::Error)]
pub enum BrawError {
    #[error(
        "Blackmagic RAW needs Blackmagic's library, which was not found; install Blackmagic RAW Player or DaVinci Resolve, or set CRISPEN_BRAW to the folder that holds it"
    )]
    NotInstalled,
    #[error("the Blackmagic RAW library cannot be used: {0}")]
    Unusable(String),
    #[error("{action} failed with code {code:#010x}")]
    Failed { action: &'static str, code: u32 },
    #[error("{0}")]
    Setting(String),
}

/// Where to decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// An NVIDIA GPU when there is one, otherwise the CPU.
    Fastest,
    Cpu,
}

/// How the sensor data is developed. `None` is what the camera recorded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RawSettings {
    /// White balance in kelvin, 2000 to 50000.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kelvin: Option<u32>,
    /// Green to magenta, -50 to 50.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tint: Option<i16>,
    /// Stops, -5 to 5.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f32>,
    /// One of the clip's own list.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iso: Option<u32>,
    /// Rebuild highlights that clipped in some of the colors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub highlight_recovery: Option<bool>,
}

impl RawSettings {
    pub fn check(&self) -> Result<(), BrawError> {
        let bad = |what: &str| Err(BrawError::Setting(what.into()));
        if self.kelvin.is_some_and(|v| !(2000..=50000).contains(&v)) {
            return bad("white balance goes from 2000 to 50000 kelvin");
        }
        if self.tint.is_some_and(|v| !(-50..=50).contains(&v)) {
            return bad("tint goes from -50 to 50");
        }
        if self.exposure.is_some_and(|v| !(-5.0..=5.0).contains(&v)) {
            return bad("exposure goes from -5 to 5 stops");
        }
        Ok(())
    }
}

/// What the camera recorded.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RawInfo {
    pub camera: String,
    pub kelvin: u32,
    pub tint: i16,
    pub exposure: f32,
    pub iso: u32,
    /// Choices for [`RawSettings::iso`].
    pub isos: Vec<u32>,
    pub highlight_recovery: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClipInfo {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: f64,
    /// Of the first frame.
    pub timecode: Option<String>,
    pub raw: RawInfo,
}
