//! Runs a real plug-in, compiled from `plugin.c`, through the public API.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use crispen_ofx::{Effects, Job, KeyUse, More, OfxError, ParamKind, Registry};
use serde_json::json;

const ID: &str = "org.crispen.test.gain";

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn install(name: &str) -> (Dir, Arc<Registry>) {
    install_as(name, &[])
}

fn install_as(name: &str, defines: &[&str]) -> (Dir, Arc<Registry>) {
    let root = std::env::temp_dir().join(format!("crispen-ofx-{name}-{}", std::process::id()));
    let bin = root.join("Test.ofx.bundle/Contents/Linux-x86-64");
    std::fs::create_dir_all(&bin).unwrap();
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/plugin.c");
    let status = Command::new("cc")
        .args(["-shared", "-fPIC", "-w", "-O1"])
        .args(defines)
        .args([source, "-o"])
        .arg(bin.join("Test.ofx"))
        .status()
        .unwrap();
    assert!(status.success());
    std::fs::write(root.join("broken.ofx"), "not a library").unwrap();
    let registry = Arc::new(Registry::with_paths(vec![root.clone()]));
    (Dir(root), registry)
}

fn job(w: u32, h: u32, scale: f64) -> Job {
    Job {
        size: [w, h],
        scale,
        frame: 7,
        frames: 10,
        fps: 24.0,
    }
}

#[test]
#[cfg(target_os = "linux")]
fn plug_ins_are_described_and_run() {
    let (_dir, registry) = install("run");
    let list = registry.list();
    assert_eq!(list.len(), 1);
    let p = &list[0];
    assert_eq!(
        (p.id.as_str(), p.label.as_str(), p.group.as_str()),
        (ID, "Test gain", "Tests")
    );
    let kinds: Vec<_> = p.params.iter().map(|p| (p.name.as_str(), p.kind)).collect();
    assert_eq!(
        kinds,
        [
            ("gain", ParamKind::Number),
            ("tint", ParamKind::Color),
            ("shift", ParamKind::Integer),
            ("mode", ParamKind::Choice),
            ("note", ParamKind::Text),
        ]
    );
    assert_eq!(
        (&p.params[0].default, p.params[0].range),
        (&json!(1.0), Some([0.0, 4.0]))
    );
    assert_eq!((p.key, p.other_frames), (KeyUse::Ignored, false));
    assert_eq!(p.params[3].options, ["work", "fail"]);
    assert_eq!(registry.refused()[0].0, "broken.ofx");

    let mut fx = Effects::new(registry);
    let picture: Vec<[f32; 4]> = (0..64 * 32)
        .map(|i| [(i % 64) as f32, (i / 64) as f32, 0.25, 0.5])
        .collect();
    let at = |p: &[[f32; 4]], x: usize, y: usize| p[y * 64 + x];
    let params = BTreeMap::from([
        ("gain".to_owned(), json!(2.0)),
        ("tint".to_owned(), json!([0.0, 100.0, 0.0])),
        ("shift".to_owned(), json!(8)),
    ]);
    let mut out = picture.clone();
    fx.run(ID, &params, &job(64, 32, 1.0), &More::default(), &mut out)
        .unwrap();
    assert_eq!(at(&out, 20, 3), [24.0, 106.0, 0.5, 1.0]);
    assert_eq!(at(&out, 20, 31)[2], 9.0, "the first row is the bottom one");
    // At half size the same setting moves half as many pixels.
    let mut out = picture.clone();
    fx.run(ID, &params, &job(64, 32, 0.5), &More::default(), &mut out)
        .unwrap();
    assert_eq!(at(&out, 20, 3)[0], 32.0);
    // More settings than are kept running, forwards and back.
    for gain in [1, 2, 3, 4, 1, 3, 2, 0, 2] {
        let mut out = picture.clone();
        let params = BTreeMap::from([("gain".to_owned(), json!(gain))]);
        fx.run(ID, &params, &job(64, 32, 1.0), &More::default(), &mut out)
            .unwrap();
        assert_eq!(at(&out, 20, 3)[0], 20.0 * gain as f32);
    }
}

#[test]
#[cfg(target_os = "linux")]
fn mistakes_and_failures_are_explained() {
    let (_dir, registry) = install("fail");
    let mut fx = Effects::new(registry);
    let mut pixels = vec![[0.5; 4]; 16];
    let mut run = |id: &str, name: &str, v: serde_json::Value| {
        let params = BTreeMap::from([(name.to_owned(), v)]);
        fx.run(id, &params, &job(4, 4, 1.0), &More::default(), &mut pixels)
            .unwrap_err()
    };
    // It could be in the file that did not load.
    let missing = run("nothing", "gain", json!(1));
    assert!(matches!(missing, OfxError::NotFound(..)));
    let text = missing.to_string();
    assert!(
        text.contains("`nothing`") && text.contains("broken.ofx ("),
        "{text}"
    );
    assert!(matches!(
        run(ID, "gian", json!(1)),
        OfxError::UnknownParam(_)
    ));
    assert!(matches!(
        run(ID, "gain", json!("much")),
        OfxError::BadValue { .. }
    ));
    assert!(matches!(
        run(ID, "tint", json!([1, 2])),
        OfxError::BadValue { .. }
    ));
    assert!(matches!(
        run(ID, "mode", json!("other")),
        OfxError::BadValue { .. }
    ));
    let params = BTreeMap::from([
        ("mode".to_owned(), json!("fail")),
        ("note".to_owned(), json!("out of film")),
    ]);
    let e = fx
        .run(ID, &params, &job(4, 4, 1.0), &More::default(), &mut pixels)
        .unwrap_err();
    assert_eq!(e.to_string(), "Render failed: frame 7: out of film");
    assert_eq!(pixels[0], [0.5; 4], "a failure leaves the picture alone");
}

#[test]
#[cfg(target_os = "linux")]
fn effects_running_at_once_keep_their_own_messages() {
    let (_dir, registry) = install("at-once");
    let registry = &registry;
    std::thread::scope(|threads| {
        for n in 0..8 {
            let mut fx = Effects::new(registry.clone());
            threads.spawn(move || {
                let note = format!("note {n}");
                let params = BTreeMap::from([
                    ("mode".to_owned(), json!("fail")),
                    ("note".to_owned(), json!(note)),
                ]);
                for _ in 0..300 {
                    let mut pixels = vec![[0.5; 4]; 16];
                    let e = fx.run(ID, &params, &job(4, 4, 1.0), &More::default(), &mut pixels);
                    let want = format!("Render failed: frame 7: {note}");
                    assert_eq!(e.unwrap_err().to_string(), want);
                }
            });
        }
    });
}

#[test]
#[cfg(target_os = "linux")]
fn keys_and_other_frames_reach_a_plug_in_and_its_alpha_comes_back() {
    const KEYER: &str = "org.crispen.test.keyer";
    let (_dir, registry) = install_as("keyer", &["-DKEYER"]);
    let p = &registry.list()[0];
    assert_eq!((p.key, p.other_frames), (KeyUse::Required, true));

    let mut fx = Effects::new(registry);
    let reach = |n: i32| BTreeMap::from([("reach".to_owned(), json!(n))]);
    let job = job(8, 4, 1.0);
    let frames = |fx: &mut Effects, n| fx.frames(KEYER, &reach(n), &job, true);
    assert!(frames(&mut fx, 0).unwrap().is_empty());
    // The clip ends with frame 9.
    assert_eq!(frames(&mut fx, 3).unwrap(), [4, 5, 6, 8, 9]);
    let long = Job {
        frames: 100,
        frame: 50,
        ..job
    };
    let e = fx.frames(KEYER, &reach(17), &long, true).unwrap_err();
    assert!(e.to_string().contains("32"), "{e}");

    let picture = |v: f32| vec![[v, 2.0 * v, 0.25, 1.0]; 32];
    // More of the picture belongs to the subject further down.
    let key: Vec<_> = (0..32)
        .map(|i| [0.0, 0.0, 0.0, (i / 8) as f32 / 4.0])
        .collect();
    let (before, after) = (picture(0.1), picture(0.6));
    let more = More {
        key: Some(&key),
        others: &[(6, &before), (8, &after)],
    };
    let mut out = picture(0.2);
    fx.run(KEYER, &reach(1), &job, &more, &mut out).unwrap();
    assert_eq!(out[0], [0.0; 4]);
    for (row, alpha) in [(1, 0.25), (3, 0.75)] {
        let (got, want) = (out[row * 8 + 5], [0.3, 0.6, 0.25, alpha]);
        assert!((0..4).all(|c| (got[c] - want[c]).abs() < 1e-6), "{got:?}");
    }
    let e = fx.run(KEYER, &reach(0), &job, &More::default(), &mut out);
    assert!(e.unwrap_err().to_string().contains("key"));
}
