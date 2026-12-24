//! A host program hands over its own renders and object numbers, and grades them.

use std::path::Path;
use std::sync::Arc;

use crispen::core::{ColorSpace, Image};
use crispen::*;

const SIZE: [u32; 2] = [8, 4];

fn flat(v: f32) -> Arc<Image> {
    Arc::new(Image {
        width: SIZE[0],
        height: SIZE[1],
        pixels: vec![[v, v, v, 1.0]; 32],
    })
}

/// Car on the left, road on the right, and a column in between that has half of
/// each. Two numbers belong to the car.
fn objects() -> LiveObjects {
    let samples = (0..32).flat_map(|i| match i % 8 {
        0..=1 => [7, 7],
        2 => [9, 9],
        3 => [7, 5],
        _ => [5, 5],
    });
    LiveObjects {
        numbers: samples.collect(),
        samples: 2,
        names: vec![(7, "Car".into()), (9, "Car".into()), (5, "Road".into())],
    }
}

fn picture(color: LiveColor) -> LivePicture {
    LivePicture {
        color,
        space: ColorSpace::LINEAR_SRGB,
        objects: Some(objects()),
    }
}

fn row(s: &mut Session, clip: ClipId) -> Vec<f32> {
    let f = s.render(clip, 0, &FrameOptions::default()).unwrap();
    let i = s.read(&f).unwrap();
    (0..8).map(|x| i.at(x, 1)[0]).collect()
}

fn grade_the_car(mut s: Session, color: impl Fn(f32) -> LiveColor) {
    let path = s.set_live("view port", picture(color(0.1))).unwrap();
    let clip = s.import(&path, None).unwrap();
    let before = row(&mut s, clip);
    assert_eq!(s.matte_layers(&path).unwrap(), ["Car", "Road"]);
    let seen = |s: &mut Session, x| s.rendered_objects(clip, 0, [x, 0.5]).unwrap();
    assert_eq!(seen(&mut s, 0.3), ["Car"]);
    assert_eq!(seen(&mut s, 0.9), ["Road"]);
    let node = s.grade_layer(clip, "Car").unwrap();
    s.edit_node(Target::clip(clip), node, None, |c| {
        c.hdr.global.exposure = 1.0;
    })
    .unwrap();
    let after = row(&mut s, clip);
    for x in 0..3 {
        assert!(after[x] > before[x] + 0.05, "{x}: {after:?}");
    }
    assert!(after[3] > before[3] + 0.02 && after[3] < after[0] - 0.02);
    assert_eq!(after[4..], before[4..]);

    // The next picture gets the same grade, whatever is in it.
    let revision = s.revision();
    let mut next = picture(color(0.2));
    s.set_live("view port", next.clone()).unwrap();
    assert!(s.revision() > revision);
    assert!(row(&mut s, clip)[0] > after[0] + 0.05);
    next.objects = None;
    s.set_live("view port", next).unwrap();
    let plain = row(&mut s, clip);
    assert_eq!(plain[0], plain[7]);

    assert!(s.grade_layer(clip, "Train").is_err());
    assert!(s.import(Path::new("live:other"), None).is_err());
}

#[test]
fn a_host_can_grade_objects_in_its_own_pictures() {
    let s = Session::with_engine(Engine::on_cpu());
    grade_the_car(s, |v| LiveColor::Image(flat(v)));
}

#[cfg(feature = "gpu")]
#[test]
fn a_host_can_share_textures() {
    use crispen::gpu::{Context, Pixels, Renderer};
    let ctx = match Context::headless() {
        Ok(c) => c,
        Err(e) if std::env::var_os("CRISPEN_REQUIRE_GPU").is_some() => panic!("{e}"),
        Err(e) => return eprintln!("skipped: {e}"),
    };
    let s = || Session::with_engine(Engine::on_gpu(&ctx));
    grade_the_car(s(), |v| LiveColor::Image(flat(v)));
    let host = Renderer::new(&ctx);
    let texture = |v| host.upload(SIZE[0], SIZE[1], Pixels::F32(&flat(v).pixels));
    grade_the_car(s(), |v| LiveColor::Texture(texture(v).unwrap()));
}

#[test]
fn wrong_pictures_are_refused() {
    let mut s = Session::with_engine(Engine::on_cpu());
    let good = || picture(LiveColor::Image(flat(0.1)));
    assert!(s.set_live("a/b", good()).is_err());
    let mut short = good();
    short.objects.as_mut().unwrap().samples = 1;
    assert!(s.set_live("a", short).is_err());
    let mut bad = (*flat(0.1)).clone();
    bad.pixels[0][0] = f32::NAN;
    let path = s
        .set_live("a", picture(LiveColor::Image(Arc::new(bad.clone()))))
        .unwrap();
    let clip = s.import(&path, None).unwrap();
    assert!(row(&mut s, clip).iter().all(|v| v.is_finite()));
    bad.pixels.pop();
    let bad = picture(LiveColor::Image(Arc::new(bad)));
    assert!(s.set_live("a", bad).is_err());
}
