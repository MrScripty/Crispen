//! ICC profiles for RGB display spaces: recognizing the ones embedded in
//! pictures and embedding them in what we write.

use crispen_core::color::{ColorSpace, Gamut, Transfer, gamut};
use crispen_core::math::{Mat3, apply, inverse, mul, to_f32};
use rayon::prelude::*;

use crate::PixelBuffer;

/// PCS illuminant.
const D50: [f64; 2] = [0.345_702_9, 0.358_538_6];

/// Curves of cameras are missing: a profile tells how a finished picture looks.
const CURVES: [Transfer; 7] = [
    Transfer::Srgb,
    Transfer::Gamma22,
    Transfer::Gamma18,
    Transfer::Gamma24,
    Transfer::Gamma26,
    Transfer::Linear,
    Transfer::DavinciIntermediate,
];

fn to_pcs(g: Gamut) -> Mat3 {
    mul(
        &gamut::adaptation(gamut::xy_to_xyz(gamut::D65), gamut::xy_to_xyz(D50)),
        &g.to_xyz_d65(),
    )
}

/// How a channel becomes light.
enum Curve {
    /// Values at even distances, from 0 to 1.
    Table(Vec<f64>),
    Gamma(f64),
    /// `(a x + b)^g + e` from `d` on, and `c x + f` below, in the order g to f.
    Formula([f64; 7]),
}

impl Curve {
    fn read(tag: &[u8]) -> Option<Self> {
        let short = |i: usize| Some(u16::from_be_bytes(tag.get(i..i + 2)?.try_into().ok()?));
        match tag.get(..4)? {
            b"curv" => {
                let n = u32::from_be_bytes(tag.get(8..12)?.try_into().ok()?) as usize;
                match n {
                    0 => Some(Self::Gamma(1.0)),
                    1 => Some(Self::Gamma(short(12)? as f64 / 256.0)),
                    _ => {
                        let codes = tag.get(12..n.checked_mul(2)?.checked_add(12)?)?;
                        let code = |b: &[u8; 2]| u16::from_be_bytes(*b) as f64 / 65535.0;
                        Some(Self::Table(codes.as_chunks().0.iter().map(code).collect()))
                    }
                }
            }
            b"para" => {
                let p = |i: usize| fixed(tag, 12 + i * 4);
                let [g, a, b] = [p(0), p(1), p(2)];
                Some(match short(8)? {
                    0 => Self::Gamma(g?),
                    1 => Self::Formula([g?, a?, b?, 0.0, -b? / a?, 0.0, 0.0]),
                    2 => Self::Formula([g?, a?, b?, 0.0, -b? / a?, p(3)?, p(3)?]),
                    3 => Self::Formula([g?, a?, b?, p(3)?, p(4)?, 0.0, 0.0]),
                    4 => Self::Formula([g?, a?, b?, p(3)?, p(4)?, p(5)?, p(6)?]),
                    _ => return None,
                })
            }
            _ => None,
        }
    }

    fn at(&self, x: f64) -> f64 {
        match self {
            Self::Table(t) => {
                let p = x.clamp(0.0, 1.0) * (t.len() - 1) as f64;
                let i = (p as usize).min(t.len() - 2);
                t[i] + (t[i + 1] - t[i]) * (p - i as f64)
            }
            Self::Gamma(g) => x.max(0.0).powf(*g),
            Self::Formula([g, a, b, c, d, e, f]) => {
                if x >= *d {
                    (a * x + b).max(0.0).powf(*g) + e
                } else {
                    c * x + f
                }
            }
        }
    }
}

/// An RGB profile made of primaries and curves.
struct Profile {
    to_pcs: Mat3,
    curves: [Curve; 3],
}

fn fixed(b: &[u8], i: usize) -> Option<f64> {
    Some(i32::from_be_bytes(b.get(i..i + 4)?.try_into().ok()?) as f64 / 65536.0)
}

impl Profile {
    fn read(profile: &[u8]) -> Option<Self> {
        let u32_at = |i: usize| Some(u32::from_be_bytes(profile.get(i..i + 4)?.try_into().ok()?));
        if profile.get(16..20)? != b"RGB " {
            return None;
        }
        let tag = |name: &[u8; 4]| {
            (0..u32_at(128)?.min(200) as usize).find_map(|i| {
                let at = 132 + i * 12;
                (profile.get(at..at + 4)? == name).then_some(())?;
                let (start, len) = (u32_at(at + 4)? as usize, u32_at(at + 8)? as usize);
                profile.get(start..start.checked_add(len)?)
            })
        };
        let mut to_pcs = [[0.0; 3]; 3];
        for (c, name) in [b"rXYZ", b"gXYZ", b"bXYZ"].into_iter().enumerate() {
            let t = tag(name)?;
            for (r, row) in to_pcs.iter_mut().enumerate() {
                row[c] = fixed(t, 8 + r * 4)?;
            }
        }
        let curve = |name| Curve::read(tag(name)?);
        let curves = [curve(b"rTRC")?, curve(b"gTRC")?, curve(b"bTRC")?];
        Some(Self { to_pcs, curves })
    }

    /// The gamut and transfer function that it describes, if it is a usual one.
    fn name(&self) -> Option<ColorSpace> {
        let distance = |g: Gamut| {
            let w = to_pcs(g);
            (0..9)
                .map(|i| (w[i / 3][i % 3] - self.to_pcs[i / 3][i % 3]).abs())
                .fold(0.0, f64::max)
        };
        let gamut = *Gamut::ALL
            .iter()
            .min_by(|a, b| distance(**a).total_cmp(&distance(**b)))?;
        if distance(gamut) > 0.006 {
            return None;
        }
        let error = |t: Transfer| {
            let points = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8];
            let off = |x: f64, c: &Curve| (t.decode(x as f32) as f64 - c.at(x)).abs();
            let all = self.curves.iter().flat_map(|c| points.map(|x| off(x, c)));
            all.fold(0.0, f64::max)
        };
        let transfer = *CURVES
            .iter()
            .min_by(|a, b| error(**a).total_cmp(&error(**b)))?;
        (error(transfer) < 0.01).then_some(ColorSpace { gamut, transfer })
    }
}

/// The preset or gamut/transfer pair a matrix profile describes.
pub fn identify(profile: &[u8]) -> Option<ColorSpace> {
    Profile::read(profile)?.name()
}

/// Convert a picture whose profile is none of the usual ones into a color space that
/// holds all of its colors. `None` for profiles that are not made of primaries and
/// curves.
pub(crate) fn convert(profile: &[u8], pixels: &PixelBuffer) -> Option<(Vec<[f32; 4]>, ColorSpace)> {
    const WIDE: ColorSpace = ColorSpace {
        gamut: Gamut::ProPhoto,
        transfer: Transfer::Srgb,
    };
    let p = Profile::read(profile)?;
    let matrix = to_f32(&mul(&inverse(&to_pcs(WIDE.gamut)), &p.to_pcs));
    let to_wide = |light: [f32; 3], alpha: f32| {
        let [r, g, b] = apply(&matrix, light).map(|v| WIDE.transfer.encode(v));
        [r, g, b, alpha]
    };
    let table = |top: usize| {
        p.curves.each_ref().map(|c| {
            let light = |v| c.at(v as f64 / top as f64) as f32;
            (0..=top).map(light).collect::<Vec<_>>()
        })
    };
    let out = match pixels {
        PixelBuffer::U8(px) => {
            let t = table(255);
            let light = |p: &[u8; 4]| std::array::from_fn(|c| t[c][p[c] as usize]);
            let all = px.par_iter();
            all.map(|p| to_wide(light(p), p[3] as f32 / 255.0))
                .collect()
        }
        PixelBuffer::U16(px) => {
            let t = table(65535);
            let light = |p: &[u16; 4]| std::array::from_fn(|c| t[c][p[c] as usize]);
            let all = px.par_iter();
            all.map(|p| to_wide(light(p), p[3] as f32 / 65535.0))
                .collect()
        }
        PixelBuffer::F32(px) => {
            let light = |v: &[f32; 4]| std::array::from_fn(|c| p.curves[c].at(v[c] as f64) as f32);
            px.par_iter().map(|p| to_wide(light(p), p[3])).collect()
        }
        PixelBuffer::Yuv(..) | PixelBuffer::Braw(_) => return None,
    };
    Some((out, WIDE))
}

/// A version 2 matrix profile, or `None` for encodings ICC cannot express.
pub fn build(space: ColorSpace) -> Option<Vec<u8>> {
    if space.transfer.is_scene_referred() || space.transfer.is_hdr_display() {
        return None;
    }
    let s15 = |v: f64| ((v * 65536.0).round() as i32).to_be_bytes();
    let xyz = |v: [f64; 3]| {
        let mut b = b"XYZ \0\0\0\0".to_vec();
        v.iter().for_each(|v| b.extend(s15(*v)));
        b
    };
    let m = to_pcs(space.gamut);
    let column = |c: usize| xyz([m[0][c], m[1][c], m[2][c]]);
    let mut curve = b"curv\0\0\0\0".to_vec();
    curve.extend(1024u32.to_be_bytes());
    for i in 0..1024 {
        let v = space.transfer.decode(i as f32 / 1023.0).clamp(0.0, 1.0);
        curve.extend(((v * 65535.0 + 0.5) as u16).to_be_bytes());
    }
    let label = space.label();
    let label = label.trim();
    let mut desc = b"desc\0\0\0\0".to_vec();
    desc.extend((label.len() as u32 + 1).to_be_bytes());
    desc.extend(label.as_bytes());
    // Terminator, then empty Unicode and ScriptCode names.
    desc.extend([0; 1 + 4 + 4 + 2 + 1 + 67]);
    let tags: [(&[u8; 4], Vec<u8>); 7] = [
        (b"desc", desc),
        (b"cprt", b"text\0\0\0\0Public domain\0".to_vec()),
        (b"wtpt", xyz([0.964_2, 1.0, 0.824_9])),
        (b"rXYZ", column(0)),
        (b"gXYZ", column(1)),
        (b"bXYZ", column(2)),
        (b"rTRC", curve),
    ];
    let count = tags.len() + 2;
    let mut table = (count as u32).to_be_bytes().to_vec();
    let mut data = Vec::new();
    let base = 128 + 4 + count * 12;
    for (name, bytes) in &tags {
        let at = (base + data.len()) as u32;
        // All three channels share one curve.
        let names: &[&[u8; 4]] = if *name == b"rTRC" {
            &[b"rTRC", b"gTRC", b"bTRC"]
        } else {
            &[name]
        };
        for n in names {
            table.extend(*n);
            table.extend(at.to_be_bytes());
            table.extend((bytes.len() as u32).to_be_bytes());
        }
        data.extend(bytes);
        data.resize(data.len().next_multiple_of(4), 0);
    }
    let mut out = vec![0u8; 128];
    let size = (base + data.len()) as u32;
    out[..4].copy_from_slice(&size.to_be_bytes());
    out[8..12].copy_from_slice(&[2, 0x40, 0, 0]);
    out[12..24].copy_from_slice(b"mntrRGB XYZ ");
    for (i, v) in [2026u16, 1, 1, 0, 0, 0].into_iter().enumerate() {
        out[24 + i * 2..26 + i * 2].copy_from_slice(&v.to_be_bytes());
    }
    out[36..40].copy_from_slice(b"acsp");
    for (i, v) in [0.964_2, 1.0, 0.824_9].into_iter().enumerate() {
        out[68 + i * 4..72 + i * 4].copy_from_slice(&s15(v));
    }
    out.extend(table);
    out.extend(data);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_profiles_are_recognized() {
        for id in [
            "srgb",
            "display-p3",
            "adobe-rgb",
            "rec709",
            "prophoto",
            "rec2020",
        ] {
            let s: ColorSpace = id.parse().unwrap();
            assert_eq!(identify(&build(s).unwrap()), Some(s), "{id}");
        }
        assert!(build("rec2100-pq".parse().unwrap()).is_none());
        assert_eq!(identify(&[0; 200]), None);
    }

    #[test]
    fn unusual_profiles_are_applied() {
        // A profile whose red and green are swapped, and with a curve of its own.
        let mut p = build(ColorSpace::SRGB).unwrap();
        let named = |p: &[u8], name: &[u8]| p.windows(4).position(|w| w == name).unwrap();
        let (r, g) = (named(&p, b"rXYZ"), named(&p, b"gXYZ"));
        p[r..r + 4].copy_from_slice(b"gXYZ");
        p[g..g + 4].copy_from_slice(b"rXYZ");
        assert_eq!(identify(&p), None);
        let from = [[200u8, 90, 40, 255], [128, 128, 128, 51]];
        let (got, space) = convert(&p, &PixelBuffer::U8(from.to_vec())).unwrap();
        let back = mul(
            &inverse(&Gamut::Rec709.to_xyz_d65()),
            &mul(
                &gamut::adaptation(
                    gamut::xy_to_xyz(space.gamut.primaries()[3]),
                    gamut::xy_to_xyz(gamut::D65),
                ),
                &gamut::rgb_to_xyz(space.gamut.primaries()),
            ),
        );
        for (got, from) in got.iter().zip(from) {
            let light = [got[0], got[1], got[2]].map(|v| space.transfer.decode(v));
            let code = apply(&to_f32(&back), light).map(|v| Transfer::Srgb.encode(v) * 255.0);
            for (code, want) in code.iter().zip([from[1], from[0], from[2]]) {
                assert!((code - want as f32).abs() < 0.3, "{code} instead of {want}");
            }
            assert_eq!(got[3], from[3] as f32 / 255.0);
        }
        assert!(convert(&[0; 200], &PixelBuffer::U8(from.to_vec())).is_none());
    }
}
