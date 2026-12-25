//! Conversions compared with those of Blackmagic's own library.

use crispen_core::color::transfer::encode_rgb;
use crispen_core::color::{ColorSpace, Gamut, Transfer};
use crispen_core::math::mul_vec;

#[test]
fn camera_encodings_agree_with_blackmagic() {
    let text = include_str!("data/blackmagic.csv");
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let spaces: Vec<ColorSpace> = lines
        .next()
        .unwrap()
        .split(',')
        .map(|name| {
            let (gamut, transfer) = name.split_once(' ').unwrap();
            ColorSpace {
                gamut: *Gamut::ALL.iter().find(|g| g.id() == gamut).unwrap(),
                transfer: *Transfer::ALL.iter().find(|t| t.id() == transfer).unwrap(),
            }
        })
        .collect();
    let mut colors = 0;
    for line in lines {
        let values: Vec<[f64; 3]> = line
            .split(',')
            .map(|c| {
                let v: Vec<f64> = c.split(' ').map(|v| v.parse().unwrap()).collect();
                v.try_into().unwrap()
            })
            .collect();
        colors += 1;
        for (space, theirs) in spaces.iter().zip(&values) {
            let light = mul_vec(&spaces[0].gamut.convert_to(space.gamut), values[0]);
            let mut ours = light.map(|v| v as f32);
            let mut limit = 1e-4;
            match space.transfer {
                // They leave out the 0.9 with which Canon turns reflectance
                // into signal. With it, 18% grey is at Canon's 39.8%.
                Transfer::CanonLog2 => ours = ours.map(|v| v * 0.9),
                // Their adaptation to the white of ACES differs slightly.
                _ if matches!(space.gamut, Gamut::AcesAp0 | Gamut::AcesAp1) => limit = 3e-3,
                _ => {}
            }
            let ours = encode_rgb(&space.transfer.params(), ours);
            for (a, b) in ours.iter().zip(theirs) {
                let error = (*a as f64 - b).abs();
                assert!(error < limit, "{}: {ours:?} {theirs:?}", space.id());
            }
        }
    }
    assert_eq!(colors, 60);
}
