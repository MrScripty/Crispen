//! OpenFX nodes in a session, with the plug-in from `crispen-ofx`'s own tests.
#![cfg(target_os = "linux")]

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crispen::core::{ColorSpace, Image};
use crispen::io::{PixelBuffer, StillFormat, save};
use crispen::openfx::Registry;
use crispen::*;
use serde_json::json;

const ID: &str = "org.crispen.test.gain";

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn session(name: &str) -> (Dir, Session, ClipId) {
    session_with(name, &[])
}

fn session_with(name: &str, defines: &[&str]) -> (Dir, Session, ClipId) {
    let dir = std::env::temp_dir().join(format!("crispen-fx-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/../crispen-ofx/tests/plugin.c");
    let status = Command::new("cc")
        .args(["-shared", "-fPIC", "-w", "-O1"])
        .args(defines)
        .args([source, "-o"])
        .arg(dir.join("test.ofx"))
        .status()
        .unwrap();
    assert!(status.success());
    let (w, h) = (200u32, 100u32);
    let pixels = (0..w * h)
        .map(|i| [(i % w) as f32 / w as f32, 0.25, 0.125, 1.0])
        .collect();
    let image = dir.join("a.exr");
    let space = ColorSpace::LINEAR_SRGB;
    save(
        &image,
        StillFormat::Exr32,
        w,
        h,
        &PixelBuffer::F32(pixels),
        space,
    )
    .unwrap();
    let registry = Arc::new(Registry::with_paths(vec![dir.clone()]));
    let mut s = Session::with_engine(Engine::new().with_plugins(registry));
    let clip = s.import(&image, None).unwrap();
    (Dir(dir), s, clip)
}

fn timeline(s: &mut Session, clip: ClipId, node: u32, size: u32) -> Arc<Image> {
    let mut o = FrameOptions::fit(size, size).view(FrameView::Node {
        scope: Scope::Clip,
        node,
    });
    o.timeline_signal = true;
    let f = s.render(clip, 0, &o).unwrap();
    s.read(&f).unwrap()
}

#[test]
fn an_effect_is_a_node_like_any_other() {
    let (dir, mut s, clip) = session("node");
    let t = Target::clip(clip);
    let fx = s.add_effect(t, None, ID).unwrap();
    s.set_params(t, fx, &json!({"gain": 0.5, "shift": 40}), None)
        .unwrap();
    let before = timeline(&mut s, clip, 1, 200);
    let after = timeline(&mut s, clip, fx, 200);
    let (a, b) = (before.at(60, 50), after.at(100, 50));
    assert!((a[0] * 0.5 - b[0]).abs() < 1e-3, "{a:?} {b:?}");
    // A smaller preview shows the same picture.
    let small = timeline(&mut s, clip, fx, 100);
    let c = small.at(50, 25);
    assert!((b[0] - c[0]).abs() < 5e-3, "{b:?} {c:?}");

    // Only valid settings are stored, and each change can be undone.
    let revision = s.revision();
    assert!(s.set_params(t, fx, &json!({"gian": 1}), None).is_err());
    assert!(s.set_params(t, fx, &json!({"gain": "x"}), None).is_err());
    assert!(s.add_effect(t, None, "missing").is_err());
    assert_eq!(s.revision(), revision);
    s.set_params(t, fx, &json!({"gain": null}), None).unwrap();
    let effect = |s: &Session| {
        let g = &s.project().grade(t).unwrap().graph;
        g.node(fx).unwrap().effect().unwrap().params.clone()
    };
    assert_eq!(effect(&s).len(), 1);
    s.undo();
    assert_eq!(effect(&s)["gain"], json!(0.5));

    // A table cannot hold an effect.
    assert_eq!(s.bake_lut(clip, 0, 17, None).unwrap().1, ["effects"]);

    // Saved with the project, and run by exports.
    let file = dir.0.join("p.crispen");
    s.save(&file).unwrap();
    s.open(&file).unwrap();
    assert_eq!(effect(&s)["shift"], json!(40));
    let render = |s: &mut Session| {
        let f = s.render(clip, 0, &FrameOptions::default()).unwrap();
        s.read(&f).unwrap()
    };
    let shown = render(&mut s);
    s.export_frame(clip, 0, &dir.0.join("out.exr"), None, false)
        .unwrap();
    assert!(shown.at(100, 50)[0] > 0.0);

    // A failure names the plug-in and what it said.
    s.set_params(t, fx, &json!({"mode": "fail", "note": "no film"}), None)
        .unwrap();
    let e = s
        .render(clip, 0, &FrameOptions::default())
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains(ID) && e.contains("no film"), "{e}");
}

#[test]
fn a_sequence_export_runs_effects_on_its_own_thread() {
    let (dir, mut s, clip) = session("export");
    let t = Target::clip(clip);
    let fx = s.add_effect(t, None, ID).unwrap();
    s.set_params(t, fx, &json!({"tint": [0.1, 0.0, 0.0]}), None)
        .unwrap();
    let job = s
        .start_export(ExportRequest {
            clip,
            followed_by: Vec::new(),
            path: dir.0.join("out.####.exr"),
            format: ExportFormat::Still(StillFormat::Exr32),
            range: None,
            output: None,
            fit: None,
            eyes: Eyes::default(),
            light: LightInfo::Unknown,
            burn_in: BurnIn::default(),
            at_speed: false,
            overwrite: false,
        })
        .unwrap();
    while matches!(job.status().state, JobState::Running) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        matches!(job.status().state, JobState::Done),
        "{:?}",
        job.status()
    );
}

/// Five frames, each brighter by a tenth.
fn film(dir: &Dir) -> PathBuf {
    for f in 0..5 {
        let level = 0.1 + 0.1 * f as f32;
        let pixels = PixelBuffer::F32(vec![[level, level, level, 1.0]; 64 * 32]);
        let file = dir.0.join(format!("film.{f:04}.exr"));
        let space = ColorSpace::LINEAR_SRGB;
        save(&file, StillFormat::Exr32, 64, 32, &pixels, space).unwrap();
    }
    dir.0.join("film.####.exr")
}

#[test]
fn an_effect_gets_its_key_and_other_frames_and_gives_a_key() {
    let (dir, mut s, _) = session_with("keyer", &["-DKEYER"]);
    let clip = s.import(&film(&dir), None).unwrap();
    let info = s.media_info(clip).unwrap();
    assert_eq!(info.frames, 5);
    let t = Target::clip(clip);
    // The first node selects the left half.
    let shape = json!({"kind": "linear", "softness": [0.0, 0.0, 0.0, 0.0]});
    let window = json!({"windows": [{"shape": shape, "center": [0.25, 0.5], "size": [0.25, 1.0]}]});
    s.set_params(t, 1, &window, None).unwrap();
    let fx = s.add_effect(t, None, "org.crispen.test.keyer").unwrap();
    s.set_params(t, fx, &json!({"reach": 1}), None).unwrap();
    let o = FrameOptions::default();
    let e = s.render(clip, 2, &o).err().unwrap().to_string();
    assert!(e.contains("needs a key"), "{e}");
    s.edit_graph(t, |g| g.connect_key(Some(1), fx)).unwrap();

    let mut look = |frame: u32, node: u32, matte: bool| {
        let scope = Scope::Clip;
        let view = match matte {
            true => FrameView::Matte { scope, node },
            false => FrameView::Node { scope, node },
        };
        let mut o = FrameOptions::default().view(view);
        o.timeline_signal = true;
        let f = s.render(clip, frame, &o).unwrap();
        s.read(&f).unwrap().at(10, 16)[0]
    };
    // The mean of the frames around it, of which the first has only one.
    let plain: Vec<f32> = (0..5).map(|f| look(f, 1, false)).collect();
    for (frame, want) in [
        (2, (plain[1] + plain[2] + plain[3]) / 3.0),
        (0, (plain[0] + plain[1]) / 2.0),
    ] {
        let got = look(frame, fx, false);
        assert!((got - want).abs() < 2e-3, "{frame}: {got} {want}");
    }
    assert!(look(2, fx, true) > 0.99, "its alpha is the node's key");
}

#[test]
fn a_slow_effect_does_not_hold_up_a_quick_picture_and_runs_only_once() {
    let slow = Duration::from_millis(2500);
    let (_dir, mut s, clip) = session_with("slow", &["-DKEYER", "-DSLOW=2500"]);
    let t = Target::clip(clip);
    s.set_params(t, 1, &json!({"primaries": {"saturation": 1.2}}), None)
        .unwrap();
    let fx = s.add_effect(t, None, "org.crispen.test.keyer").unwrap();
    s.edit_graph(t, |g| g.connect_key(Some(1), fx)).unwrap();
    s.edit_graph(t, |g| g.connect_alpha(Some(fx))).unwrap();
    s.add_node(t, None, NodePlacement::After).unwrap();

    let time = |s: &mut Session, o: &FrameOptions| {
        let began = Instant::now();
        let f = s.render(clip, 0, o).unwrap();
        (began.elapsed(), s.read(&f).unwrap())
    };
    let quick = FrameOptions {
        quick: true,
        ..FrameOptions::default()
    };
    // Compile what the first picture needs.
    s.render(clip, 0, &FrameOptions::default().view(FrameView::Ungraded))
        .unwrap();
    let (took, _) = time(&mut s, &quick);
    assert!(took < slow, "{took:?}");
    assert!(s.engine().unfinished() && s.engine().working());
    let end = Instant::now() + 20 * slow;
    let ready = loop {
        let (took, picture) = time(&mut s, &quick);
        if !s.engine().unfinished() {
            break picture;
        }
        assert!(took < slow, "{took:?}");
        assert!(Instant::now() < end, "it never gets ready");
        std::thread::sleep(Duration::from_millis(20));
    };
    // The same picture as when waiting for it, and it was not worked out again.
    let (took, waited) = time(&mut s, &FrameOptions::default());
    assert!(took < slow, "{took:?}");
    assert!(ready == waited);
    // Nor is it for a change after the effect, but it is for one before it.
    let last = s.project().grade(t).unwrap().graph.output;
    for (node, again) in [(last, false), (1, true)] {
        s.set_params(t, node, &json!({"primaries": {"saturation": 0.7}}), None)
            .unwrap();
        let (took, _) = time(&mut s, &FrameOptions::default());
        assert_eq!(took >= slow, again, "{node}: {took:?}");
    }
}
