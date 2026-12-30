//! Time how fast an object is followed:
//! `CRISPEN_MODELS=folder cargo run --release --features objects --example follow -- clip.mov x y [frames] [better]`
//! where `x` and `y` place the object on the first frame, from 0 to 1.

use std::time::{Duration, Instant};

use crispen::core::grade::ObjectPoint;
use crispen::{JobState, Session, Target};

fn main() -> crispen::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize| args.get(i).and_then(|a| a.parse::<f32>().ok());
    let mut s = Session::new();
    let clip = s.import(args[0].as_ref(), None)?;
    let at = Target::clip(clip);
    let point = ObjectPoint {
        x: number(1).unwrap_or(0.5),
        y: number(2).unwrap_or(0.5),
        exclude: false,
    };
    let better = args.last().is_some_and(|a| a == "better");
    s.edit_node(at, 1, None, |c| c.object.better = better)?;
    let long = Duration::from_secs(3600);
    println!(
        "{:?}",
        s.select_object(at, 1, 0, &[point], false)?.wait(long).state
    );
    let last = s.media_info(clip)?.frames - 1;
    let last = last.min(number(3).unwrap_or(200.0) as u32);
    let job = s.track_object(at, 1, 0, last)?;
    // Opening the file and preparing the network is over after ten frames.
    let mut first = None;
    let end = loop {
        let now = job.wait(Duration::from_millis(5));
        if first.is_none() && now.done >= 10 {
            first = Some((Instant::now(), now.done));
        }
        if now.state != JobState::Running {
            break now;
        }
    };
    let (start, before) = first.unwrap_or((Instant::now(), 0));
    let seconds = start.elapsed().as_secs_f32().max(1e-6);
    let speed = (end.done - before) as f32 / seconds;
    println!(
        "{:?}: {} frames, {speed:.1} per second",
        end.state, end.done
    );
    Ok(())
}
