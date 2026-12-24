//! ICC profiles for RGB display spaces: recognizing the ones embedded in
//! pictures and embedding them in what we write.

use crispen_core::color::{ColorSpace, Gamut, Transfer, gamut};
use crispen_core::math::{Mat3, mul};

/// PCS illuminant.
const D50: [f64; 2] = [0.345_702_9, 0.358_538_6];

const CURVES: [Transfer; 8] = [
    Transfer::Srgb,
    Transfer::Gamma22,
    Transfer::Gamma18,
    Transfer::Gamma24,
    Transfer::Gamma26,
    Transfer::Rec709Camera,
    Transfer::Linear,
    Transfer::DavinciIntermediate,
];

fn to_pcs(g: Gamut) -> Mat3 {
    mul(
        &gamut::adaptation(gamut::xy_to_xyz(gamut::D65), gamut::xy_to_xyz(D50)),
        &g.to_xyz_d65(),
    )
}

/// The preset or gamut/transfer pair a matrix profile describes.
pub fn identify(profile: &[u8]) -> Option<ColorSpace> {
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
    let fixed = |b: &[u8], i: usize| {
        Some(i32::from_be_bytes(b.get(i..i + 4)?.try_into().ok()?) as f64 / 65536.0)
    };
    let mut m = [[0.0; 3]; 3];
    for (c, name) in [b"rXYZ", b"gXYZ", b"bXYZ"].into_iter().enumerate() {
        let t = tag(name)?;
        for (r, row) in m.iter_mut().enumerate() {
            row[c] = fixed(t, 8 + r * 4)?;
        }
    }
    let distance = |g: Gamut| {
        let w = to_pcs(g);
        (0..9)
            .map(|i| (w[i / 3][i % 3] - m[i / 3][i % 3]).abs())
            .fold(0.0, f64::max)
    };
    let gamut = *Gamut::ALL
        .iter()
        .min_by(|a, b| distance(**a).total_cmp(&distance(**b)))?;
    if distance(gamut) > 0.006 {
        return None;
    }
    let trc = tag(b"gTRC")?;
    let decode = |x: f64| -> Option<f64> {
        match trc.get(..4)? {
            b"curv" => {
                let n = u32::from_be_bytes(trc.get(8..12)?.try_into().ok()?) as usize;
                let at = |i: usize| {
                    let b = trc.get(12 + i * 2..14 + i * 2)?;
                    Some(u16::from_be_bytes(b.try_into().ok()?) as f64)
                };
                match n {
                    0 => Some(x),
                    1 => Some(x.powf(at(0)? / 256.0)),
                    _ => {
                        let p = x * (n - 1) as f64;
                        let i = (p as usize).min(n - 2);
                        Some((at(i)? + (at(i + 1)? - at(i)?) * (p - i as f64)) / 65535.0)
                    }
                }
            }
            b"para" => {
                let kind = u16::from_be_bytes(trc.get(8..10)?.try_into().ok()?);
                let p = |i: usize| fixed(trc, 12 + i * 4);
                let g = p(0)?;
                match kind {
                    0 => Some(x.powf(g)),
                    3 | 4 => {
                        let (e, f) = if kind == 4 {
                            (p(5)?, p(6)?)
                        } else {
                            (0.0, 0.0)
                        };
                        Some(if x >= p(4)? {
                            (p(1)? * x + p(2)?).powf(g) + e
                        } else {
                            p(3)? * x + f
                        })
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    };
    let points = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8];
    let mut have = [0.0; 6];
    for (h, x) in have.iter_mut().zip(points) {
        *h = decode(x)?;
    }
    let error = |t: Transfer| {
        let e = points
            .iter()
            .zip(have)
            .map(|(x, h)| (t.decode(*x as f32) as f64 - h).abs());
        e.fold(0.0, f64::max)
    };
    let transfer = *CURVES
        .iter()
        .min_by(|a, b| error(**a).total_cmp(&error(**b)))?;
    (error(transfer) < 0.01).then_some(ColorSpace { gamut, transfer })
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
}
