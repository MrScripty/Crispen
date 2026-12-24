//! A color space is a gamut plus a transfer function.
//!
//! Spaces serialize as text: a preset id such as `"arri-logc3"`, or
//! `"<gamut>/<transfer>"` for any other pairing.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::gamut::Gamut;
use super::transfer::Transfer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorSpace {
    pub gamut: Gamut,
    pub transfer: Transfer,
}

/// A named, commonly used pairing.
#[derive(Debug, Clone, Copy)]
pub struct Preset {
    pub id: &'static str,
    pub label: &'static str,
    pub space: ColorSpace,
}

const fn preset(id: &'static str, label: &'static str, gamut: Gamut, transfer: Transfer) -> Preset {
    Preset {
        id,
        label,
        space: ColorSpace { gamut, transfer },
    }
}

pub const PRESETS: &[Preset] = &[
    preset("srgb", "sRGB", Gamut::Rec709, Transfer::Srgb),
    preset(
        "rec709",
        "Rec.709 Gamma 2.4",
        Gamut::Rec709,
        Transfer::Gamma24,
    ),
    preset(
        "rec709-g22",
        "Rec.709 Gamma 2.2",
        Gamut::Rec709,
        Transfer::Gamma22,
    ),
    preset(
        "rec709-scene",
        "Rec.709 (Scene)",
        Gamut::Rec709,
        Transfer::Rec709Camera,
    ),
    preset(
        "linear-srgb",
        "Linear Rec.709",
        Gamut::Rec709,
        Transfer::Linear,
    ),
    preset("display-p3", "Display P3", Gamut::P3D65, Transfer::Srgb),
    preset(
        "p3-d65",
        "P3-D65 Gamma 2.6",
        Gamut::P3D65,
        Transfer::Gamma26,
    ),
    preset(
        "p3-dci",
        "P3-DCI Gamma 2.6",
        Gamut::P3Dci,
        Transfer::Gamma26,
    ),
    preset(
        "rec2020",
        "Rec.2020 Gamma 2.4",
        Gamut::Rec2020,
        Transfer::Gamma24,
    ),
    preset(
        "linear-rec2020",
        "Linear Rec.2020",
        Gamut::Rec2020,
        Transfer::Linear,
    ),
    preset("rec2100-pq", "Rec.2100 PQ", Gamut::Rec2020, Transfer::Pq),
    preset("rec2100-hlg", "Rec.2100 HLG", Gamut::Rec2020, Transfer::Hlg),
    preset("p3-d65-pq", "P3-D65 PQ", Gamut::P3D65, Transfer::Pq),
    preset(
        "adobe-rgb",
        "Adobe RGB (1998)",
        Gamut::AdobeRgb,
        Transfer::Gamma22,
    ),
    preset(
        "prophoto",
        "ProPhoto RGB",
        Gamut::ProPhoto,
        Transfer::Gamma18,
    ),
    preset("aces2065-1", "ACES2065-1", Gamut::AcesAp0, Transfer::Linear),
    preset("acescg", "ACEScg", Gamut::AcesAp1, Transfer::Linear),
    preset("acescc", "ACEScc", Gamut::AcesAp1, Transfer::AcesCc),
    preset("acescct", "ACEScct", Gamut::AcesAp1, Transfer::AcesCct),
    preset(
        "davinci-wg-intermediate",
        "DaVinci WG / Intermediate",
        Gamut::DavinciWg,
        Transfer::DavinciIntermediate,
    ),
    preset(
        "davinci-wg-linear",
        "DaVinci WG / Linear",
        Gamut::DavinciWg,
        Transfer::Linear,
    ),
    preset(
        "arri-logc3",
        "ARRI LogC3 / WG3",
        Gamut::ArriWg3,
        Transfer::LogC3,
    ),
    preset(
        "arri-logc4",
        "ARRI LogC4 / WG4",
        Gamut::ArriWg4,
        Transfer::LogC4,
    ),
    preset(
        "s-log2",
        "S-Log2 / S-Gamut",
        Gamut::SGamut3,
        Transfer::SLog2,
    ),
    preset(
        "s-log3",
        "S-Log3 / S-Gamut3",
        Gamut::SGamut3,
        Transfer::SLog3,
    ),
    preset(
        "s-log3-cine",
        "S-Log3 / S-Gamut3.Cine",
        Gamut::SGamut3Cine,
        Transfer::SLog3,
    ),
    preset(
        "red-log3g10",
        "RED Log3G10 / RWG",
        Gamut::RedWg,
        Transfer::Log3G10,
    ),
    preset("v-log", "V-Log / V-Gamut", Gamut::VGamut, Transfer::VLog),
    preset(
        "canon-log2",
        "Canon Log 2 / Cinema Gamut",
        Gamut::CanonCinema,
        Transfer::CanonLog2,
    ),
    preset(
        "canon-log3",
        "Canon Log 3 / Cinema Gamut",
        Gamut::CanonCinema,
        Transfer::CanonLog3,
    ),
    preset("f-log", "F-Log / F-Gamut", Gamut::Rec2020, Transfer::FLog),
    preset(
        "f-log2",
        "F-Log2 / F-Gamut",
        Gamut::Rec2020,
        Transfer::FLog2,
    ),
    preset(
        "f-log2-c",
        "F-Log2 C / F-Gamut C",
        Gamut::FGamutC,
        Transfer::FLog2,
    ),
    preset(
        "hlg-scene",
        "HLG camera footage",
        Gamut::Rec2020,
        Transfer::HlgScene,
    ),
    preset("n-log", "N-Log / N-Gamut", Gamut::Rec2020, Transfer::NLog),
    preset(
        "bmd-film5",
        "Blackmagic Film Gen 5 / WG",
        Gamut::BmdWg5,
        Transfer::BmdFilm5,
    ),
    preset(
        "apple-log",
        "Apple Log / Rec.2020",
        Gamut::Rec2020,
        Transfer::AppleLog,
    ),
    preset("d-log", "D-Log / D-Gamut", Gamut::DjiD, Transfer::DLog),
    preset(
        "cineon",
        "Cineon / Rec.709",
        Gamut::Rec709,
        Transfer::Cineon,
    ),
];

impl ColorSpace {
    pub const SRGB: Self = Self {
        gamut: Gamut::Rec709,
        transfer: Transfer::Srgb,
    };
    pub const LINEAR_SRGB: Self = Self {
        gamut: Gamut::Rec709,
        transfer: Transfer::Linear,
    };
    pub const ACESCG: Self = Self {
        gamut: Gamut::AcesAp1,
        transfer: Transfer::Linear,
    };
    pub const DAVINCI: Self = Self {
        gamut: Gamut::DavinciWg,
        transfer: Transfer::DavinciIntermediate,
    };

    pub fn preset(&self) -> Option<&'static Preset> {
        PRESETS.iter().find(|p| p.space == *self)
    }

    pub fn id(&self) -> String {
        match self.preset() {
            Some(p) => p.id.to_owned(),
            None => format!("{}/{}", self.gamut.id(), self.transfer.id()),
        }
    }

    pub fn label(&self) -> String {
        match self.preset() {
            Some(p) => p.label.to_owned(),
            None => format!("{} / {}", self.gamut.label(), self.transfer.label()),
        }
    }
}

impl fmt::Display for ColorSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id())
    }
}

/// The text named neither a preset nor a known gamut/transfer pair.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown color space `{0}`; use a preset id or \"<gamut>/<transfer>\"")]
pub struct UnknownColorSpace(pub String);

impl FromStr for ColorSpace {
    type Err = UnknownColorSpace;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some(p) = PRESETS.iter().find(|p| p.id == s) {
            return Ok(p.space);
        }
        s.split_once('/')
            .and_then(|(g, t)| {
                Some(ColorSpace {
                    gamut: *Gamut::ALL.iter().find(|x| x.id() == g)?,
                    transfer: *Transfer::ALL.iter().find(|x| x.id() == t)?,
                })
            })
            .ok_or_else(|| UnknownColorSpace(s.to_owned()))
    }
}

impl Serialize for ColorSpace {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.id())
    }
}

impl<'de> Deserialize<'de> for ColorSpace {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip_for_presets_and_pairs() {
        for p in PRESETS {
            assert_eq!(p.id.parse::<ColorSpace>().unwrap(), p.space);
        }
        let odd = ColorSpace {
            gamut: Gamut::ArriWg4,
            transfer: Transfer::Pq,
        };
        assert_eq!(odd.id().parse::<ColorSpace>().unwrap(), odd);
        assert!("nope".parse::<ColorSpace>().is_err());
    }
}
