//! OpenFX nodes in a session, with the plug-in from `crispen-ofx`'s own tests.
#![cfg(target_os = "linux")]

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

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
    let dir = std::env::temp_dir().join(format!("crispen-fx-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/../crispen-ofx/tests/plugin.c");
    let status = Command::new("cc")
        .args(["-shared", "-fPIC", "-w", "-O1", source, "-o"])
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
