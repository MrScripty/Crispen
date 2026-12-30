//! A full graphics card is an error like any other, and work goes on once there is room.
#![cfg(feature = "gpu")]

use std::sync::Arc;

use crispen::core::{ColorSpace, Image};
use crispen::gpu::{Context, GpuError, wgpu};
use crispen::{Engine, Error, FrameOptions, LiveColor, LivePicture, Session};

/// A device that takes a hundredth of the memory for all of it.
fn small_card() -> Option<Context> {
    let mut d = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
    d.memory_budget_thresholds.for_resource_creation = Some(1);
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

#[test]
fn a_full_graphics_card_is_reported_and_work_goes_on() {
    let Some(ctx) = small_card() else { return };
    let mut s = Session::with_engine(Engine::on_gpu(&ctx));
    let small = s.set_live("small", picture(320, 180)).unwrap();
    let large = s.set_live("large", picture(8192, 4096)).unwrap();
    let [small, large] = [small, large].map(|p| s.import(&p, None).unwrap());
    let o = FrameOptions::fit(320, 180);
    let before = s.render(small, 0, &o).unwrap();
    let before = s.read_rgba8(&before).unwrap();
    for _ in 0..3 {
        match s.render(large, 0, &o) {
            Err(Error::Gpu(GpuError::OutOfMemory)) => {}
            Err(e) => panic!("another error: {e}"),
            Ok(_) => return eprintln!("skipped: this driver does not tell how much memory it has"),
        }
        let after = s.render(small, 0, &o).unwrap();
        assert!(
            s.engine()
                .measure_on_gpu(&after, ColorSpace::SRGB)
                .is_some()
        );
        assert_eq!(s.read_rgba8(&after).unwrap(), before);
    }
}
