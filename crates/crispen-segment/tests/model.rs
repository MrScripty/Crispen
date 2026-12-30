//! Runs the real models. Needs their files; see "Objects, faces and depth" in the README.

use crispen_segment::*;

fn models() -> Option<std::path::PathBuf> {
    let folder = std::env::var_os("CRISPEN_MODELS");
    if folder.is_none() {
        eprintln!("skipped: CRISPEN_MODELS is not set");
    }
    folder.map(Into::into)
}

#[test]
fn files_are_required_and_checked() {
    let folder = std::env::temp_dir().join(format!("crispen-segment-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let missing = Model::open(&folder).err().unwrap();
    assert!(matches!(missing, SegmentError::Missing(_)), "{missing}");
    for network in [Network::Small, Network::Large] {
        let e = Model::open_with(&folder, network, |_| panic!("there is no file"));
        assert!(matches!(e.err(), Some(SegmentError::Missing(_))));
    }
    std::fs::create_dir(folder.join("sam2.1_small")).unwrap();
    std::fs::write(
        folder.join("sam2.1_small/vision_encoder.onnx"),
        b"something else",
    )
    .unwrap();
    let missing = DepthModel::open(&folder).err().unwrap();
    assert!(matches!(missing, SegmentError::Missing(_)), "{missing}");
    let wrong = Model::open(&folder).err().unwrap();
    assert!(matches!(wrong, SegmentError::WrongFile(_)), "{wrong}");
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn a_disc_is_outlined_and_followed() {
    let Some(folder) = models() else {
        return;
    };
    let model = Model::open(&folder).unwrap();
    let disc = |cx: f32, x: usize, y: usize| {
        let at = |v: usize| v as f32 / SIDE as f32;
        (at(x) - cx).hypot(at(y) - 0.5) < 0.15
    };
    let look = |cx: f32| {
        let pixel = |x, y| {
            if disc(cx, x, y) {
                [0.8, 0.3, 0.2]
            } else {
                [0.3, 0.4, 0.45]
            }
        };
        model.view(1, &pixel).unwrap()
    };
    let check = |outline: &[f32], cx: f32| {
        let wrong: f32 = outline
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let step = SIDE / GRID;
                let (x, y) = (i % GRID * step + step / 2, i / GRID * step + step / 2);
                (v - disc(cx, x, y) as u8 as f32).abs()
            })
            .sum();
        let area = std::f32::consts::PI * (0.15 * GRID as f32).powi(2);
        assert!(wrong / area < 0.08, "{} of the disc is wrong", wrong / area);
    };
    let (a, b) = (look(0.4), look(0.43));
    let click = Point {
        at: [0.4, 0.5],
        exclude: false,
    };
    let first = select(&[click], &mut |p| model.outlines(&a, p)).unwrap();
    check(&first, 0.4);
    let mut follower = Follower::new(0, model.looks(&a).as_ref(), first);
    let mut next = |frame, view: &View| {
        let looks = model.looks(view);
        let ask = |p: &Prompt| model.outlines(view, p);
        let still = |o: &[f32]| o.to_vec();
        follower.next(frame, looks.as_ref(), still, &ask).unwrap()
    };
    let found = next(1, &b);
    assert_eq!(found.len(), 1);
    check(&found[0].1, 0.43);
    // Out of the picture, and back in another place.
    let (gone, back) = (look(9.0), look(0.75));
    assert!(next(2, &gone).is_empty());
    let found: Vec<_> = (3..=6).flat_map(|f| next(f, &back)).collect();
    let frames: Vec<_> = found.iter().map(|f| f.0).collect();
    assert_eq!(frames, [2, 3, 4, 5, 6]);
    assert!(found[0].1.iter().all(|v| *v == 0.0));
    check(&found[4].1, 0.75);
}

#[test]
fn a_floor_comes_nearer_towards_the_bottom() {
    let Some(folder) = models() else {
        return;
    };
    let model = DepthModel::open(&folder).unwrap();
    // A checkered floor under a plain sky.
    let pixel = |x: usize, y: usize| {
        let [x, y] = [x, y].map(|v| (v as f32 + 0.5) / model.side() as f32);
        let below = y - 0.45;
        if below <= 0.0 {
            return [0.55, 0.7, 0.9];
        }
        let tile = ((x - 0.5) / below * 2.0).floor() + (0.6 / below).floor();
        if tile.rem_euclid(2.0) < 1.0 {
            [0.75, 0.7, 0.6]
        } else {
            [0.25, 0.2, 0.2]
        }
    };
    let near = model.depth(1, &pixel).unwrap();
    let row =
        |y: usize| near[y * DEPTH_GRID..][..DEPTH_GRID].iter().sum::<f32>() / DEPTH_GRID as f32;
    let rows = [0.2, 0.6, 0.75, 0.95].map(|y| row((y * DEPTH_GRID as f32) as usize));
    assert!(rows.is_sorted(), "{rows:?}");
}

#[test]
fn nothing_is_taken_for_a_face() {
    let Some(folder) = models() else {
        return;
    };
    let model = FaceModel::open(&folder).unwrap();
    assert_eq!(model.faces(&|_, _| [0.4, 0.5, 0.6]).unwrap(), []);
}
