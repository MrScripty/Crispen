//! Color scripts against a C++ compiler, which decides what they mean.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crispen_core::Image;
use crispen_core::script::Script;

const SIZE: [u32; 2] = [41, 33];

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/scripts")
}

/// Different numbers at every place, the same each time.
fn picture() -> Image {
    let mut p = Image::new(SIZE[0], SIZE[1]);
    let mut seed = 7u32;
    for c in p.pixels.iter_mut() {
        *c = std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        });
    }
    p
}

/// What a C++ compiler makes of the script, or nothing without one.
fn judged(name: &str, p: &Image) -> Option<Vec<[f32; 3]>> {
    let out = std::env::temp_dir().join(format!("crispen-{}-{name}", std::process::id()));
    let code = format!("#include \"oracle.hpp\"\n#include \"{name}.dctl\"\nRUN\n");
    let build = Command::new("c++")
        .args([
            "-std=c++17",
            "-O1",
            "-ffp-contract=off",
            "-w",
            "-x",
            "c++",
            "-I",
        ])
        .arg(folder())
        .arg("-o")
        .arg(&out)
        .arg("-")
        .stdin(Stdio::piped())
        .spawn();
    let mut build = match build {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => panic!("{e}"),
    };
    let input = build.stdin.take();
    input.unwrap().write_all(code.as_bytes()).unwrap();
    assert!(build.wait().unwrap().success(), "{name} is not valid C++");
    let mut run = Command::new(&out)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut bytes = Vec::new();
    bytes.extend([p.width, p.height].iter().flat_map(|v| v.to_ne_bytes()));
    bytes.extend(p.pixels.iter().flatten().flat_map(|v| v.to_ne_bytes()));
    let mut stdin = run.stdin.take().unwrap();
    let send = std::thread::spawn(move || stdin.write_all(&bytes));
    let done = run.wait_with_output().unwrap();
    send.join().unwrap().unwrap();
    let _ = std::fs::remove_file(&out);
    assert!(done.status.success());
    let floats: Vec<f32> = done
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Some(floats.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

#[test]
fn scripts_mean_what_a_compiler_says() {
    let p = picture();
    for name in ["arithmetic", "flow", "memory", "functions", "neighbours"] {
        let script = Script::open(&folder().join(format!("{name}.dctl")));
        let script = script.unwrap_or_else(|e| panic!("{e}"));
        let ours = script.render(&p, None, 1, &BTreeMap::new());
        let Some(theirs) = judged(name, &p) else {
            eprintln!("skipped: no C++ compiler");
            return;
        };
        assert_eq!(theirs.len(), ours.pixels.len());
        for (i, (a, b)) in ours.pixels.iter().zip(&theirs).enumerate() {
            for c in 0..3 {
                let b = if b[c].is_finite() { b[c] } else { 0.0 };
                let near = (a[c] - b).abs() <= 1e-6 + b.abs() * 1e-5;
                let (x, y) = (i as u32 % SIZE[0], i as u32 / SIZE[0]);
                assert!(near, "{name} at {x}, {y}: {a:?} instead of {:?}", theirs[i]);
            }
        }
    }
}
