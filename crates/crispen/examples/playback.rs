//! Time decoding and grading of every frame in order, as during playback:
//! `cargo run --release --example playback -- clip.mov [width height] [params]`
//! where `params` is a JSON patch for the node, for example a noise reduction.

use std::time::Instant;

use crispen::{FrameOptions, Session, Target};

fn main() -> crispen::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut s = Session::new();
    let clip = s.import(args[0].as_ref(), None)?;
    let look = serde_json::json!({"primaries": {"contrast": 1.1, "saturation": 1.2}, "curves": {"master": [[0, 0], [0.4, 0.38], [1, 1]]}});
    s.set_params(Target::clip(clip), 1, &look, None)?;
    if let Some(patch) = args.iter().find(|a| a.starts_with('{')) {
        let patch = serde_json::from_str(patch).expect("params are JSON");
        s.set_params(Target::clip(clip), 1, &patch, None)?;
    }
    let size: Vec<u32> = args[1..].iter().filter_map(|a| a.parse().ok()).collect();
    let o = match size[..] {
        [w, h] => FrameOptions::fit(w, h),
        _ => FrameOptions::default(),
    };
    let info = s.media_info(clip)?;
    // Opening files and reserving memory is over after a few frames.
    let skip = (info.frames / 4).min(24);
    for frame in 0..skip {
        s.render(clip, frame, &o)?;
    }
    let start = Instant::now();
    let mut slowest = 0.0f64;
    let mut last = None;
    for frame in skip..info.frames {
        let t = Instant::now();
        last = Some(s.render(clip, frame, &o)?);
        slowest = slowest.max(t.elapsed().as_secs_f64());
    }
    // Rendering only queues work; reading a frame waits for all of it.
    last.map(|f| s.read(&f)).transpose()?;
    let seconds = start.elapsed().as_secs_f64();
    let n = info.frames - skip;
    let fps = n as f64 / seconds;
    println!(
        "{}×{} {}: {n} frames, {fps:.1} per second, slowest {:.0} ms",
        info.width,
        info.height,
        info.codec,
        slowest * 1e3
    );
    Ok(())
}
