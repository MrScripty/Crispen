//! List plug-ins and run each one with its defaults on a test picture:
//! `cargo run -p crispen-ofx --example plugins -- [FOLDER…]`

use std::collections::BTreeMap;
use std::sync::Arc;

use crispen_ofx::{Effects, Job, Registry};

fn main() {
    let paths: Vec<_> = std::env::args_os().skip(1).map(Into::into).collect();
    let registry = if paths.is_empty() {
        Registry::system().clone()
    } else {
        Arc::new(Registry::with_paths(paths))
    };
    let mut effects = Effects::new(registry.clone());
    let (w, h) = (320u32, 180u32);
    let job = Job {
        size: [w, h],
        scale: 1.0,
        frame: 0,
        frames: 1,
        fps: 24.0,
    };
    for p in registry.list() {
        let picture: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                [
                    (i % w) as f32 / w as f32,
                    (i / w) as f32 / h as f32,
                    0.3,
                    1.0,
                ]
            })
            .collect();
        let mut out = picture.clone();
        let result = effects.run(&p.id, &BTreeMap::new(), &job, &Default::default(), &mut out);
        let changed = out.iter().zip(&picture).filter(|(a, b)| a != b).count();
        println!("{} “{}”: {} parameters", p.id, p.label, p.params.len());
        match result {
            Ok(()) => println!("  ran and changed {changed} of {} pixels", out.len()),
            Err(e) => println!("  {e}"),
        }
    }
    for (name, why) in registry.refused() {
        println!("{name}: not usable: {why}");
    }
}
