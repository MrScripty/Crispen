//! Runs on the clip in `CRISPEN_BRAW_CLIP`, since none can be made here.

use std::path::PathBuf;

use crispen_braw::{BrawError, Clip, Device, RawSettings};

fn clip() -> Option<PathBuf> {
    let path = std::env::var_os("CRISPEN_BRAW_CLIP").map(PathBuf::from);
    if path.is_none() {
        eprintln!("skipped: CRISPEN_BRAW_CLIP is not set");
    }
    path
}

/// Scene light of a Blackmagic Film Generation 5 code.
fn light(code: u16) -> f64 {
    let y = code as f64 / 65535.0;
    if y < 0.13388378 {
        return (y - 0.09246575) / 8.283605932402494;
    }
    ((y - 0.5300133392291939) / 0.08692876065491224).exp() - 0.005494072432257808
}

#[test]
fn frames_are_the_same_however_they_are_reached() {
    let Some(path) = clip() else { return };
    let shot = RawSettings::default();
    let mut c = Clip::open(&path, Device::Fastest).unwrap();
    let last = c.info().frames.min(12) - 1;
    let all: Vec<_> = (0..=last).map(|f| c.read(f, &shot).unwrap()).collect();
    for f in [last, 0, last / 2, last / 2 + 1, last / 2 + 2, 1] {
        assert!(all[f as usize] == c.read(f, &shot).unwrap(), "frame {f}");
    }
    assert!(c.read(c.info().frames, &shot).is_err());
    // Pictures may outlive their clip.
    drop(c);
    assert!(all[0].iter().all(|p| p[3] == u16::MAX));

    // The GPU and the CPU develop alike.
    let mut cpu = Clip::open(&path, Device::Cpu).unwrap();
    let other = cpu.read(0, &shot).unwrap();
    let far = all[0].iter().zip(other.iter());
    let far = far.filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 256));
    assert!(far.count() * 1000 < other.len());
}

#[test]
fn settings_change_the_picture_and_unknown_ones_are_refused() {
    let Some(path) = clip() else { return };
    let mut c = Clip::open(&path, Device::Fastest).unwrap();
    let shot = c.info().raw.clone();
    assert!(shot.isos.contains(&shot.iso) && shot.kelvin >= 2000);
    let mean = |c: &mut Clip, s: RawSettings| {
        let px = c.read(0, &s).unwrap();
        // Only what stays well inside the range in all of them.
        let n = px.len() as f64;
        [0, 1, 2].map(|i| px.iter().map(|p| light(p[i]).min(0.4)).sum::<f64>() / n)
    };
    let normal = mean(&mut c, RawSettings::default());
    let exposure = Some(shot.exposure - 1.0);
    let darker = mean(
        &mut c,
        RawSettings {
            exposure,
            ..Default::default()
        },
    );
    assert!(darker[1] < normal[1] * 0.75 && darker[1] > normal[1] * 0.45);
    let kelvin = Some(shot.kelvin + 3000);
    let warmer = mean(
        &mut c,
        RawSettings {
            kelvin,
            ..Default::default()
        },
    );
    assert!(warmer[0] / warmer[2] > normal[0] / normal[2] * 1.05);

    let iso = Some(shot.isos.iter().max().unwrap() + 1);
    let bad = c.read(
        0,
        &RawSettings {
            iso,
            ..Default::default()
        },
    );
    assert!(matches!(bad, Err(BrawError::Setting(_))));
    let tint = Some(51);
    let bad = c.read(
        0,
        &RawSettings {
            tint,
            ..Default::default()
        },
    );
    assert!(matches!(bad, Err(BrawError::Setting(_))));
    assert_eq!(normal, mean(&mut c, RawSettings::default()));
}

#[test]
fn files_that_are_not_clips_are_refused() {
    let dir = std::env::temp_dir().join(format!("crispen-braw-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut files = vec![
        ("empty.braw", Vec::new()),
        ("noise.braw", vec![0xA5; 100_000]),
    ];
    if let Some(path) = clip() {
        use std::io::Read as _;
        let mut start = vec![0; 3_000_000];
        let mut f = std::fs::File::open(path).unwrap();
        f.read_exact(&mut start).unwrap();
        files.push(("cut.braw", start));
    }
    for (name, data) in files {
        std::fs::write(dir.join(name), data).unwrap();
        assert!(
            Clip::open(&dir.join(name), Device::Fastest).is_err(),
            "{name}"
        );
    }
    assert!(Clip::open(&dir.join("missing.braw"), Device::Cpu).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}
