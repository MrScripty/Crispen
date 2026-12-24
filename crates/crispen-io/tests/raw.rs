//! Camera raw, with a small DNG made here: a sensor whose primaries are those
//! of sRGB, half grey and half orange.

use crispen_core::ColorSpace;
use crispen_core::math::{apply, to_f32};
use crispen_io::{PixelBuffer, load};

const SIZE: usize = 128;
const GREY: [f32; 3] = [0.2; 3];
const ORANGE: [f32; 3] = [0.4, 0.2, 0.1];

fn dng() -> Vec<u8> {
    // XYZ to linear sRGB, which is what the "camera" records.
    let matrix = [
        3.2406, -1.5372, -0.4986, -0.9689, 1.8758, 0.0415, 0.0557, -0.2040, 1.0570,
    ];
    let mut strip = Vec::new();
    for y in 0..SIZE {
        for x in 0..SIZE {
            let c = [[0, 1], [1, 2]][y % 2][x % 2];
            let v = if x < SIZE / 2 { GREY[c] } else { ORANGE[c] };
            strip.extend(((v * 60000.0) as u16).to_le_bytes());
        }
    }
    let short = |v: &[u16]| {
        (
            3u16,
            v.len(),
            v.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    };
    let long = |v: u32| (4u16, 1, v.to_le_bytes().to_vec());
    let byte = |v: &[u8]| (1u16, v.len(), v.to_vec());
    let text = |v: &str| (2u16, v.len() + 1, [v.as_bytes(), &[0]].concat());
    let ratio = |kind: u16, v: &[f64]| {
        let pair = |v: &f64| {
            [
                ((v * 10000.0).round() as i32).to_le_bytes(),
                10000i32.to_le_bytes(),
            ]
        };
        (
            kind,
            v.len(),
            v.iter().flat_map(pair).flatten().collect::<Vec<u8>>(),
        )
    };
    let n = SIZE as u32;
    let data_at = 8u32;
    let tags: Vec<(u16, (u16, usize, Vec<u8>))> = vec![
        (254, long(0)),
        (256, long(n)),
        (257, long(n)),
        (258, short(&[16])),
        (259, short(&[1])),
        (262, short(&[32803])),
        (271, text("Test")),
        (272, text("Test Sensor")),
        (273, long(data_at)),
        (274, short(&[1])),
        (277, short(&[1])),
        (278, long(n)),
        (279, long(strip.len() as u32)),
        (284, short(&[1])),
        (33421, short(&[2, 2])),
        (33422, byte(&[0, 1, 1, 2])),
        (50706, byte(&[1, 4, 0, 0])),
        (50708, text("Test Sensor")),
        (50714, short(&[0])),
        (50717, short(&[60000])),
        (50721, ratio(10, &matrix)),
        (50728, ratio(5, &[1.0; 3])),
        (50778, short(&[21])),
    ];
    let mut out = [b"II".as_slice(), &42u16.to_le_bytes(), &[0; 4]].concat();
    out.extend(strip);
    let directory = out.len() as u32;
    out[4..8].copy_from_slice(&directory.to_le_bytes());
    let mut extra_at = directory + 2 + tags.len() as u32 * 12 + 4;
    let mut extra = Vec::new();
    out.extend((tags.len() as u16).to_le_bytes());
    for (tag, (kind, count, mut value)) in tags {
        out.extend(tag.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend((count as u32).to_le_bytes());
        if value.len() <= 4 {
            value.resize(4, 0);
            out.extend(value);
        } else {
            value.resize(value.len().next_multiple_of(2), 0);
            out.extend(extra_at.to_le_bytes());
            extra_at += value.len() as u32;
            extra.extend(value);
        }
    }
    out.extend([0; 4]);
    out.extend(extra);
    out
}

#[test]
fn camera_raw_is_scene_linear_with_true_colors() {
    let path = std::env::temp_dir().join(format!("crispen-raw-{}.dng", std::process::id()));
    std::fs::write(&path, dng()).unwrap();
    let picture = load(&path);
    std::fs::remove_file(&path).unwrap();
    let picture = picture.unwrap();
    let space: ColorSpace = "aces2065-1".parse().unwrap();
    assert_eq!(picture.space, Some(space));
    let PixelBuffer::F32(px) = &picture.pixels else {
        panic!("raw files hold more than 8 bits");
    };
    let to_ap0 = to_f32(&ColorSpace::SRGB.gamut.convert_to(space.gamut));
    for (x, color) in [(SIZE / 4, GREY), (SIZE * 3 / 4, ORANGE)] {
        let got = px[SIZE / 2 * picture.width as usize + x];
        // A full sensor is 2.22 times the light of a white object.
        let want = apply(&to_ap0, color).map(|v| v / 0.45);
        for c in 0..3 {
            let error = (got[c] / want[c] - 1.0).abs();
            assert!(error < 0.02, "{color:?}: {got:?}, not {want:?}");
        }
    }
}
