//! An OpenColorIO view used as the project output.

use crispen::core::ColorSpace;
use crispen::io::{PixelBuffer, StillFormat, save};
use crispen::{FrameOptions, Session, ocio_views};

const CONFIG: &str = "ocio_profile_version: 2
search_path: \"\"
roles:
  aces_interchange: ap0
  default: ap0
  scene_linear: ap0
file_rules:
  - !<Rule> {name: Default, colorspace: ap0}
displays:
  Monitor:
    - !<View> {name: Power, colorspace: out}
active_displays: []
active_views: []
colorspaces:
  - !<ColorSpace>
    name: ap0
    isdata: false
  - !<ColorSpace>
    name: out
    isdata: false
    from_scene_reference: !<CDLTransform> {slope: [0.5, 0.5, 0.5], power: [0.45, 0.45, 0.45], style: asc}
";

#[test]
fn the_view_shapes_the_output() {
    let dir = std::env::temp_dir().join(format!("crispen-ocio-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (config, media) = (dir.join("config.ocio"), dir.join("grey.exr"));
    std::fs::write(&config, CONFIG).unwrap();
    let levels = [0.02f32, 0.18, 0.9, 1.6];
    let px = levels.iter().map(|v| [*v, *v, *v, 1.0]).collect();
    let acescg: ColorSpace = "acescg".parse().unwrap();
    save(
        &media,
        StillFormat::Exr32,
        4,
        1,
        &PixelBuffer::F32(px),
        acescg,
    )
    .unwrap();

    assert_eq!(
        ocio_views(Some(&config)).unwrap(),
        [("Monitor".to_owned(), vec!["Power".to_owned()])]
    );
    let mut s = Session::new();
    let clip = s.import(&media, None).unwrap();
    s.use_ocio_view(Some(&config), "Monitor", "Power", ColorSpace::SRGB)
        .unwrap();
    let f = s.render(clip, 0, &FrameOptions::default()).unwrap();
    let out = s.read(&f).unwrap();
    for (i, v) in levels.iter().enumerate() {
        let want = (v * 0.5).powf(0.45);
        let got = out.at(i as u32, 0);
        assert!(
            (0..3).all(|c| (got[c] - want).abs() < 0.002),
            "{v}: {got:?}, expected {want}"
        );
    }
    assert!(
        s.use_ocio_view(Some(&config), "Monitor", "Nope", ColorSpace::SRGB)
            .is_err()
    );
    std::fs::remove_dir_all(dir).unwrap();
}
