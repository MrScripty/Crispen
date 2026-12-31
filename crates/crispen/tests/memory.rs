//! A full graphics card is an error like any other, and work goes on once there is room.
#![cfg(feature = "gpu")]

use std::sync::Arc;

use crispen::core::{ColorSpace, Image};
use crispen::gpu::{Context, GpuError, wgpu};
use crispen::{ClipId, Engine, Error, FrameOptions, LiveColor, LivePicture, Session};

/// A device that takes this many hundredths of the free memory for all of it.
fn small_card(hundredths: u8) -> Option<Context> {
    let mut d = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
    d.memory_budget_thresholds.for_resource_creation = Some(hundredths);
    // Software renderers count the memory of the whole computer, which is in use.
    let ctx = Context::new(wgpu::Instance::new(d), None);
    ctx.inspect_err(|e| eprintln!("skipped: {e}")).ok()
}

fn picture(width: u32, height: u32) -> LivePicture {
    let pixels = vec![[0.25, 0.5, 0.75, 1.0]; width as usize * height as usize];
    let image = Image {
        width,
        height,
        pixels,
    };
    LivePicture {
        color: LiveColor::Image(Arc::new(image)),
        space: ColorSpace::LINEAR_SRGB,
        objects: None,
    }
}

/// Render, measure and read the small picture.
fn look(s: &mut Session, small: ClipId) -> Result<Vec<u8>, Error> {
    let frame = s.render(small, 0, &FrameOptions::fit(320, 180))?;
    let measured = s.engine().measure_on_gpu(&frame, ColorSpace::SRGB);
    let pixels = s.read_rgba8(&frame)?;
    measured.map(|_| pixels).ok_or(GpuError::OutOfMemory.into())
}

/// A session with little more memory than the small picture needs. How many hundredths
/// that is depends on what other programs use.
fn small_session() -> Option<(Session, ClipId, Vec<u8>)> {
    let mut hundredths = 1;
    loop {
        let mut s = Session::with_engine(Engine::on_gpu(&small_card(hundredths)?));
        let small = s.set_live("small", picture(320, 180)).unwrap();
        let small = s.import(&small, None).unwrap();
        // Twice, as buffers are kept for the next time.
        match look(&mut s, small).and_then(|_| look(&mut s, small)) {
            Ok(pixels) => return Some((s, small, pixels)),
            Err(e) if hundredths == 20 => panic!("a fifth is not enough: {e}"),
            Err(_) => hundredths += 1,
        }
    }
}

#[test]
fn a_full_graphics_card_is_reported_and_work_goes_on() {
    let Some((mut s, small, before)) = small_session() else {
        return;
    };
    let large = s.set_live("large", picture(8192, 4096)).unwrap();
    let large = s.import(&large, None).unwrap();
    for _ in 0..3 {
        match s.render(large, 0, &FrameOptions::fit(320, 180)) {
            Err(Error::Gpu(GpuError::OutOfMemory)) => {}
            Err(e) => panic!("another error: {e}"),
            Ok(_) => return eprintln!("skipped: this driver does not tell how much memory it has"),
        }
        assert_eq!(look(&mut s, small).unwrap(), before);
    }
}
