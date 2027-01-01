//! Checks Crispen's color math against OpenColorIO's built-in transforms, an
//! independent implementation of the published camera and ACES formulas.

use std::io::Write as _;

use crispen_core::color::{Aces1Peak, ColorSpace, Gamut};
use crispen_core::engine::{cpu, plan::plan};
use crispen_core::*;
use crispen_ocio::{OcioConfig, OcioCpuProcessor};

/// (our preset, OCIO style, whether both sides adapt white with Bradford).
const CAMERAS: &[(&str, &str, bool)] = &[
    ("acescg", "ACEScg_to_ACES2065-1", true),
    ("acescct", "ACEScct_to_ACES2065-1", true),
    ("acescc", "ACEScc_to_ACES2065-1", true),
    (
        "arri-logc3",
        "ARRI_ALEXA-LOGC-EI800-AWG_to_ACES2065-1",
        false,
    ),
    ("arri-logc4", "ARRI_LOGC4_to_ACES2065-1", false),
    ("s-log3", "SONY_SLOG3-SGAMUT3_to_ACES2065-1", false),
    (
        "s-log3-cine",
        "SONY_SLOG3-SGAMUT3.CINE_to_ACES2065-1",
        false,
    ),
    ("red-log3g10", "RED_LOG3G10-RWG_to_ACES2065-1", true),
    ("v-log", "PANASONIC_VLOG-VGAMUT_to_ACES2065-1", true),
    ("canon-log2", "CANON_CLOG2-CGAMUT_to_ACES2065-1", false),
    ("canon-log3", "CANON_CLOG3-CGAMUT_to_ACES2065-1", false),
    ("apple-log", "APPLE_LOG_to_ACES2065-1", false),
];

const DISPLAYS: &[(&str, &str)] = &[
    ("srgb", "DISPLAY - CIE-XYZ-D65_to_sRGB"),
    ("rec709", "DISPLAY - CIE-XYZ-D65_to_REC.1886-REC.709"),
    ("rec2020", "DISPLAY - CIE-XYZ-D65_to_REC.1886-REC.2020"),
    ("p3-d65", "DISPLAY - CIE-XYZ-D65_to_G2.6-P3-D65"),
    ("rec2100-pq", "DISPLAY - CIE-XYZ-D65_to_REC.2100-PQ"),
    (
        "rec2100-hlg",
        "DISPLAY - CIE-XYZ-D65_to_REC.2100-HLG-1000nit",
    ),
];

/// OCIO processor for a chain of built-in transforms, or `None` when the
/// linked OCIO predates one of them.
fn ocio(styles: &[&str]) -> Option<OcioCpuProcessor> {
    let chain: String = styles
        .iter()
        .map(|s| format!("        - !<BuiltinTransform> {{style: \"{s}\"}}\n"))
        .collect();
    let text = format!(
        "ocio_profile_version: 2\nroles: {{default: from}}\nfile_rules:\n  - !<Rule> {{name: Default, colorspace: from}}\n\
         displays:\n  d:\n    - !<View> {{name: v, colorspace: from}}\ncolorspaces:\n  \
         - !<ColorSpace>\n    name: from\n    to_scene_reference: !<GroupTransform>\n      children:\n{chain}  \
         - !<ColorSpace>\n    name: to\n"
    );
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("crispen-oracle-{}-{n}.ocio", std::process::id()));
    std::fs::File::create(&path)
        .unwrap()
        .write_all(text.as_bytes())
        .unwrap();
    let p = OcioConfig::from_file(&path).and_then(|c| c.processor("from", "to")?.cpu_f32());
    let _ = std::fs::remove_file(&path);
    match p {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!(
                "not covered by this OpenColorIO: {} ({e})",
                styles.join(" + ")
            );
            None
        }
    }
}

fn crispen(colors: &[[f32; 3]], source: ColorSpace, output: &OutputTransform) -> Vec<[f32; 3]> {
    let px = colors.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect();
    let src = Image::from_pixels(colors.len() as u32, 1, px).unwrap();
    let (g, luts) = (NodeGraph::default(), LutLibrary::default());
    let size = [src.width, 1];
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&g],
        luts: &luts,
        source_size: size,
        output_size: size,
        source_space: source,
        timeline: ColorSpace::DAVINCI,
        output,
        output_lut: None,
        dead: &[],
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame: 0,
        view: View::Final,
        frames: 1,
        keep_timeline: false,
    };
    let out = cpu::render(&plan(&rq).unwrap(), &src);
    out.pixels.iter().map(|p| [p[0], p[1], p[2]]).collect()
}

#[test]
fn camera_encodings_decode_like_ocio() {
    let mut covered = 0;
    for &(ours, theirs, same_adaptation) in CAMERAS {
        let Some(oracle) = ocio(&[theirs]) else {
            continue;
        };
        covered += 1;
        let mut codes: Vec<[f32; 3]> = (4..=38).map(|i| [i as f32 / 40.0; 3]).collect();
        codes.extend([[0.6, 0.4, 0.4], [0.35, 0.55, 0.4], [0.4, 0.42, 0.6]]);
        let out = OutputTransform {
            space: "aces2065-1".parse().unwrap(),
            tone_map: ToneMap::None,
            ..Default::default()
        };
        let got = crispen(&codes, ours.parse().unwrap(), &out);
        for (code, got) in codes.iter().zip(got) {
            let mut want = *code;
            oracle.apply_pixel(&mut want);
            let neutral = code[0] == code[1] && code[1] == code[2];
            // CAT02 and Bradford differ by about a percent on saturated colors.
            let slack = if neutral || same_adaptation {
                1e-3
            } else {
                0.03
            };
            let level = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            for c in 0..3 {
                let d = (got[c] - want[c]).abs();
                assert!(
                    d <= slack * level + 2e-5,
                    "{ours} {code:?}: {got:?}, OCIO {want:?}"
                );
            }
        }
    }
    assert!(covered >= 9, "only {covered} encodings were compared");
}

#[test]
fn display_encodings_match_ocio() {
    let colors = [
        [0.0; 3],
        [0.18; 3],
        [0.5; 3],
        [0.95; 3],
        [0.4, 0.3, 0.2],
        [0.1, 0.5, 0.3],
        [0.2, 0.2, 0.7],
    ];
    for &(ours, theirs) in DISPLAYS {
        let Some(oracle) = ocio(&["UTILITY - ACES-AP1_to_CIE-XYZ-D65_BFD", theirs]) else {
            continue;
        };
        let out = OutputTransform {
            space: ours.parse().unwrap(),
            tone_map: ToneMap::None,
            gamut_compress: false,
            ..Default::default()
        };
        for (c, got) in colors
            .iter()
            .zip(crispen(&colors, ColorSpace::ACESCG, &out))
        {
            let mut want = *c;
            oracle.apply_pixel(&mut want);
            for k in 0..3 {
                let d = (got[k] - want[k].clamp(0.0, 1.0)).abs();
                assert!(d < 6e-4, "{ours} {c:?}: {got:?}, OCIO {want:?}");
            }
        }
    }
}

#[test]
fn aces_output_transforms_match_ocio() {
    let mut colors: Vec<[f32; 3]> = (-9..=6).map(|s| [0.18 * 2f32.powi(s); 3]).collect();
    for scale in [0.05, 0.3, 1.0, 4.0] {
        for c in [
            [1.0, 0.2, 0.1],
            [0.2, 0.9, 0.3],
            [0.1, 0.2, 1.0],
            [0.9, 0.7, 0.5],
            [0.8, 0.8, 0.1],
        ] {
            colors.push(c.map(|v: f32| v * scale));
        }
    }
    let cases = [
        (Aces1Peak::SdrVideo, "SDR-VIDEO_1.0", DISPLAYS[1]),
        (Aces1Peak::SdrCinema, "SDR-CINEMA_1.0", DISPLAYS[3]),
        (
            Aces1Peak::Nits1000,
            "HDR-VIDEO-1000nit-15nit-REC2020lim_1.1",
            DISPLAYS[4],
        ),
        (
            Aces1Peak::Nits2000,
            "HDR-VIDEO-2000nit-15nit-REC2020lim_1.1",
            DISPLAYS[4],
        ),
        (
            Aces1Peak::Nits4000,
            "HDR-VIDEO-4000nit-15nit-REC2020lim_1.1",
            DISPLAYS[4],
        ),
    ];
    let light = |v: f32| v.powf(2.4);
    let mut covered = 0;
    let mut worst = 0.0f32;
    for (peak, style, (display, encoding)) in cases {
        let style = format!("ACES-OUTPUT - ACES2065-1_to_CIE-XYZ-D65 - {style}");
        let Some(oracle) = ocio(&["ACEScg_to_ACES2065-1", &style, encoding]) else {
            continue;
        };
        covered += 1;
        let out = OutputTransform {
            space: display.parse().unwrap(),
            tone_map: ToneMap::Aces1 { peak },
            ..Default::default()
        };
        assert_eq!(ColorSpace::ACESCG.gamut, Gamut::AcesAp1);
        for (c, got) in colors
            .iter()
            .zip(crispen(&colors, ColorSpace::ACESCG, &out))
        {
            let mut want = *c;
            oracle.apply_pixel(&mut want);
            for k in 0..3 {
                let want_k = want[k].clamp(0.0, 1.0);
                // The encodings magnify rounding in black: OpenColorIO 2.5 gives
                // 0.0003 where the curve ends at 0.
                if light(got[k]).max(light(want_k)) < 1e-8 {
                    continue;
                }
                let d = (got[k] - want_k).abs();
                worst = worst.max(d);
                assert!(d < 2e-4, "{peak:?} {c:?}: {got:?}, OCIO {want:?}");
            }
        }
    }
    println!("largest ACES difference: {worst}");
    assert_eq!(covered, 5);
}
