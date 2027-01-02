//! Drives the real interface with synthetic input, without a window. Set
//! `CRISPEN_SHOTS` to a directory to keep a picture of every step.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use crispen::core::bands::FalseColor;
use crispen::core::color::{ColorSpace, LightSource, Transfer};
use crispen::core::grade::{
    Corrector, Flare, GhostShape, KeyShape, QualifierMode, Reflection, Reflections, SkyKind,
    StylizeKind, TrailKind, WindowShape,
};
use crispen::gpu::{Context, wgpu};
use crispen::io::{PixelBuffer, StillFormat, save};
use crispen::{Clip, ClipFilter, Engine, FrameOptions, Keeper, MarkColor, Session, Target};
use crispen_rpc::{Shared, lock};
use crispen_ui::Shell;
use crispen_ui::app::Ask;
use crispen_ui::ui::{Input, Key, Mods};

/// The switch beside Play.
const EDIT: [f32; 2] = [328.0, 519.0];
const SIZE: [u32; 2] = [1680, 980];

struct Desk {
    shell: Shell,
    ctx: Context,
    target: wgpu::Texture,
    input: Input,
    session: Shared,
    dir: PathBuf,
    /// Pixels to a point. More of them leave the window less room.
    scale: f32,
}

/// A scene with a sky, ground, a lit sphere, chips and a grey scale, in linear
/// light with highlights far above white.
fn scene(shift: f32) -> (u32, u32, Vec<[f32; 4]>) {
    let (w, h) = (960u32, 540u32);
    let mix = |a: [f32; 3], b: [f32; 3], t: f32| {
        [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t.clamp(0.0, 1.0))
    };
    let mut px = Vec::new();
    for j in 0..h {
        for i in 0..w {
            let (x, y) = (i as f32 / h as f32, j as f32 / h as f32);
            let mut c = mix([0.10, 0.22, 0.55], [0.9, 0.62, 0.38], y / 0.6);
            let sun = (-((x - 1.35 - shift).powi(2) + (y - 0.36).powi(2)) * 90.0).exp();
            c = [c[0] + 14.0 * sun, c[1] + 9.0 * sun, c[2] + 4.0 * sun];
            if y > 0.6 {
                let ripple = 0.5 + 0.5 * ((x * 60.0).sin() * (y * 90.0).sin());
                c = mix([0.05, 0.09, 0.03], [0.16, 0.2, 0.06], ripple * (1.3 - y));
            }
            let (dx, dy) = ((x - 0.55 - shift) / 0.2, (y - 0.52) / 0.2);
            let d = dx * dx + dy * dy;
            if d < 1.0 {
                let n = (1.0 - d).sqrt();
                let light = (dx * 0.55 - dy * 0.5 + n * 0.67).max(0.0);
                let skin = [0.42, 0.21, 0.13];
                c = [0, 1, 2].map(|k| skin[k] * (0.06 + 1.5 * light) + 1.8 * light.powi(40));
            }
            if (0.84..0.95).contains(&y) {
                let k = (x / 1.7778 * 16.0) as usize;
                c = if k < 8 {
                    [
                        [0.30, 0.03, 0.03],
                        [0.03, 0.18, 0.04],
                        [0.03, 0.05, 0.33],
                        [0.45, 0.35, 0.03],
                        [0.30, 0.05, 0.25],
                        [0.03, 0.25, 0.33],
                        [0.42, 0.21, 0.13],
                        [0.14, 0.08, 0.05],
                    ][k]
                } else {
                    [0.18 * 2f32.powi(k as i32 - 13); 3]
                };
            }
            px.push([c[0], c[1], c[2], 1.0]);
        }
    }
    (w, h, px)
}

fn screen(ctx: &Context, format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

impl Desk {
    fn new(name: &str) -> Option<Self> {
        let ctx = match Context::headless() {
            Ok(c) => c,
            Err(e) if std::env::var_os("CRISPEN_REQUIRE_GPU").is_some() => panic!("{e}"),
            Err(_) => return None,
        };
        Some(Self::with(ctx, name))
    }

    fn with(ctx: Context, name: &str) -> Self {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let target = screen(&ctx, format);
        // Tests run at once, and each deletes its folder at the end.
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed);
        let folder = format!("crispen-ui-{name}-{}-{count}", std::process::id());
        let dir = std::env::temp_dir().join(folder);
        std::fs::create_dir_all(&dir).unwrap();
        let engine = Engine::on_gpu(&ctx);
        #[cfg(feature = "ofx")]
        let engine = {
            let registry = crispen::openfx::Registry::with_paths(vec![dir.clone()]);
            engine.with_plugins(Arc::new(registry))
        };
        let session: Shared = Arc::new(Mutex::new(Session::with_engine(engine)));
        let mut shell = Shell::new(&ctx, format, session.clone());
        shell.app.grades = dir.join("grades");
        Self {
            shell,
            ctx,
            target,
            input: Input::default(),
            session,
            dir,
            scale: 1.0,
        }
    }

    /// Install the plug-in from the tests of `crispen-ofx`.
    #[cfg(all(feature = "ofx", target_os = "linux"))]
    fn build_plugin(&self, defines: &[&str]) {
        let source = concat!(env!("CARGO_MANIFEST_DIR"), "/../crispen-ofx/tests/plugin.c");
        let built = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-w", "-O1"])
            .args(defines)
            .args([source, "-o"])
            .arg(self.dir.join("test.ofx"))
            .status()
            .unwrap();
        assert!(built.success());
    }

    fn frame(&mut self) {
        self.input.time += 1.0 / 60.0;
        let view = self.target.create_view(&Default::default());
        self.shell.frame(&self.input, &view, SIZE, self.scale);
        (self.input.pressed, self.input.released, self.input.wheel) = ([false; 3], [false; 3], 0.0);
        self.input.keys.clear();
        self.input.text.clear();
    }
    fn settle(&mut self) {
        (0..24).for_each(|_| self.frame());
    }
    fn button(&mut self, b: usize, down: bool) {
        self.input.down[b] = down;
        (if down {
            &mut self.input.pressed
        } else {
            &mut self.input.released
        })[b] = true;
        self.frame();
    }
    fn click(&mut self, x: f32, y: f32) {
        self.input.time += 1.0;
        self.input.mouse = [x, y];
        self.frame();
        self.button(0, true);
        self.button(0, false);
        self.frame();
        self.frame();
    }
    /// Right-click, and choose from the menu of `count` lines.
    fn choose(&mut self, at: [f32; 2], count: usize, line: usize) {
        self.input.mouse = at;
        self.frame();
        self.button(1, true);
        self.button(1, false);
        let height = count as f32 * 24.0 + 8.0;
        let below = SIZE[1] as f32 - at[1] - 6.0;
        let top = at[1] + if height <= below { 2.0 } else { -2.0 - height };
        self.click(at[0] + 42.0, top + 4.0 + 24.0 * line as f32 + 12.0);
    }
    fn drag(&mut self, from: [f32; 2], to: [f32; 2]) {
        self.input.time += 1.0;
        self.input.mouse = from;
        self.frame();
        self.button(0, true);
        for i in 1..=8 {
            let t = i as f32 / 8.0;
            self.input.mouse = [0, 1].map(|k| from[k] + (to[k] - from[k]) * t);
            self.frame();
        }
        self.button(0, false);
        self.frame();
    }
    fn key(&mut self, k: Key, mods: Mods) {
        // The modifiers are already released again when the frame is drawn.
        self.input.keys.push((k, mods));
        self.frame();
        self.frame();
    }
    fn import(&mut self, files: &[PathBuf]) {
        let s = self.session.clone();
        self.shell
            .app
            .use_files(&mut lock(&s), Ask::Import, files)
            .unwrap();
        self.settle();
    }
    fn grade(&self) -> Corrector {
        let app = &self.shell.app;
        let s = lock(&self.session);
        let t = Target {
            clip: app.clip.unwrap(),
            scope: app.scope,
        };
        s.project()
            .grade(t)
            .unwrap()
            .graph
            .corrector(app.node)
            .unwrap()
            .clone()
    }
    /// The target's contents, `texel` bytes a pixel.
    fn bytes(&self, texel: u32) -> Vec<u8> {
        let row = (SIZE[0] * texel).next_multiple_of(256);
        let d = &self.ctx.device;
        let buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * SIZE[1]) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut e = d.create_command_encoder(&Default::default());
        e.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            self.target.size(),
        );
        self.ctx.queue.submit([e.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap();
        data.chunks(row as usize)
            .flat_map(|r| r[..(SIZE[0] * texel) as usize].to_vec())
            .collect()
    }
    fn pixels(&self) -> Vec<[u8; 4]> {
        self.bytes(4).as_chunks::<4>().0.to_vec()
    }
    fn shot(&mut self, name: &str) {
        let Some(dir) = std::env::var_os("CRISPEN_SHOTS").map(PathBuf::from) else {
            return;
        };
        self.settle();
        let px = PixelBuffer::U8(self.pixels());
        save(
            &dir.join(format!("{name}.png")),
            StillFormat::Png8,
            SIZE[0],
            SIZE[1],
            &px,
            ColorSpace::SRGB,
        )
        .unwrap();
    }
}

impl Drop for Desk {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn exr(dir: &std::path::Path, name: &str, shift: f32) -> PathBuf {
    let path = dir.join(name);
    let (w, h, px) = scene(shift);
    let acescg: ColorSpace = "acescg".parse().unwrap();
    save(
        &path,
        StillFormat::Exr16,
        w,
        h,
        &PixelBuffer::F32(px),
        acescg,
    )
    .unwrap();
    path
}

#[test]
fn every_panel_draws_and_edits_reach_the_project() {
    let Some(mut d) = Desk::new("panels") else {
        return;
    };
    d.frame();
    d.shot("00-empty");
    let a = exr(&d.dir, "sunset.exr", 0.0);
    let b = exr(&d.dir, "wide.exr", 0.12);
    d.import(&[a, b]);
    d.shell.app.select_clip(1);
    d.settle();
    d.shot("01-wheels");
    for (i, name) in ["wheels", "bars", "log", "hdr", "mixer", "slice"]
        .iter()
        .enumerate()
    {
        d.shell.app.primary = i;
        d.shell.app.secondary = i;
        d.shell.app.left_tab = i.min(3);
        d.shot(&format!("02-{i}-{name}"));
    }
    d.shell.app.primary = 6;
    d.shot("02-6-space");

    // For HDR the colors of P3 can be chosen, and the peak.
    let clip = d.shell.app.clip.unwrap();
    {
        let mut s = lock(&d.session);
        let patch = serde_json::json!({"transform": {"to": "rec2100-pq"}});
        s.set_params(Target::clip(clip), 1, &patch, None).unwrap();
    }
    d.settle();
    d.click(410.0, 874.0);
    d.shot("02-6-limit");
    d.click(410.0, 935.0);
    d.settle();
    let limit = |d: &Desk| d.grade().transform.and_then(|t| t.gamut_limit);
    d.shot("02-6-limited");
    assert_eq!(limit(&d), Some(crispen::core::color::Gamut::P3D65));
    assert!(lock(&d.session).undo() && lock(&d.session).undo());
    d.settle();

    // From the light of a bulb to a temperature. The list opens upward.
    d.click(85.0, 825.0);
    d.shot("02-6-lights");
    d.click(85.0, 255.0);
    let light = |d: &Desk| {
        (
            d.grade().adaptation.from.light,
            d.grade().adaptation.to.light,
        )
    };
    assert_eq!(light(&d), (LightSource::A, LightSource::D65));
    lock(&d.session)
        .set_params(
            Target::clip(1),
            1,
            &serde_json::json!({"adaptation": {"to": {"light": "temperature"}},
                "contrast_pop": {"amount": 0.4, "low": 0.0}}),
            None,
        )
        .unwrap();
    d.shell.app.secondary = 7;
    d.shot("02-6-adapted");
    lock(&d.session).undo();
    lock(&d.session).undo();
    assert_eq!(d.grade(), Corrector::default());
    for i in 6..11 {
        d.shell.app.primary = 0;
        d.shell.app.secondary = i;
        d.shot(&format!("03-{i}"));
    }
    d.shell.app.secondary = 9;
    for i in 0..4 {
        d.shell.app.framing = i;
        d.shot(&format!("04-{i}-sizing"));
    }
    d.shell.app.lightbox = true;
    d.shot("04-lightbox");
    // The second picture of the first row.
    d.settle();
    d.click(340.0, 120.0);
    assert_eq!(d.shell.app.clip, Some(2));
    d.key(Key::Escape, Mods::default());
    assert!(!d.shell.app.lightbox);
    d.shell.app.select_clip(1);
    d.settle();
    let right = d.dir.join("wide.exr");
    let eye = crispen::Stereo {
        right,
        ..Default::default()
    };
    lock(&d.session).set_stereo(1, Some(eye), None).unwrap();
    d.shell.app.framing = 4;
    d.shot("04-stereo");
    lock(&d.session).undo();
    // "All clips in one file" shows how the clip sits in the edit.
    d.shell.app.left_tab = 3;
    d.click(100.0, 160.0);
    d.shot("04-export-what");
    d.click(100.0, 232.0);
    d.shot("04-joined");
    d.drag([200.0, 289.0], [240.0, 289.0]);
    let speed = lock(&d.session).project().clips[0].placement.speed;
    assert!(speed != 1.0, "the speed was dragged");
    d.shell.app.primary = 1;
    d.shell.app.secondary = 2;
    d.shell.app.warp_grid = 1;
    d.shot("05-chroma-luma");
    d.shell.app.secondary = 8;
    d.shot("05-key");
    d.shell.app.primary = 3;
    d.shell.app.hdr_added = true;
    d.click(50.0, 701.0);
    d.frame();
    d.click(140.0, 701.0);
    d.frame();
    d.click(30.0, 701.0);
    d.frame();
    let zones = d.grade().hdr.extra;
    assert_eq!(
        zones.iter().map(|z| z.above).collect::<Vec<_>>(),
        [false, true]
    );
    d.shot("05-added-zones");
    d.key(Key::Char('z'), ctrl());
    d.key(Key::Char('z'), ctrl());
    d.key(Key::Char('z'), ctrl());
    assert_eq!(
        d.grade(),
        Corrector::default(),
        "looking around must not change the grade"
    );
}

#[test]
fn unsaved_work_is_offered_after_a_crash() {
    let Some(mut d) = Desk::new("recovery") else {
        return;
    };
    let copies = d.dir.join("copies");
    let file = exr(&d.dir, "a.exr", 0.0);
    d.shell.app.keep_copies(Keeper::new(&copies).unwrap());
    d.import(&[file]);
    let written = || {
        let folders = std::fs::read_dir(&copies).unwrap().flatten();
        (folders.map(|f| f.path().join("copy.crispen"))).any(|f| f.exists())
    };
    for _ in 0..200 {
        d.frame();
        if written() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(written(), "a copy within seconds");
    d.settle();

    // The program ends without closing.
    let dir = d.dir.clone();
    let Some(mut next) = Desk::new("recovered") else {
        return;
    };
    next.shell.app.keep_copies(Keeper::new(&copies).unwrap());
    next.settle();
    assert!(lock(&next.session).project().clips.is_empty());
    let none = Keeper::new(&copies).unwrap();
    assert!(none.lost().is_empty(), "still held by the first");
    d.shell
        .app
        .keep_copies(Keeper::new(&dir.join("others")).unwrap());
    next.shell.app.keep_copies(Keeper::new(&copies).unwrap());
    next.settle();
    next.shot("60-recovery");
    next.click(1458.0, 51.0);
    next.settle();
    {
        let s = lock(&next.session);
        assert_eq!(s.project().clips.len(), 1);
        assert!(s.is_modified(), "until the user saves it");
    }
    next.shot("61-recovered");
}

#[test]
fn a_full_graphics_card_leaves_the_window_usable() {
    // This device takes a hundredth of the memory for all of it.
    let mut d = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
    d.memory_budget_thresholds.for_resource_creation = Some(1);
    let Ok(ctx) = Context::new(wgpu::Instance::new(d), None) else {
        return eprintln!("skipped: no graphics card with memory of its own");
    };
    let watch = ctx.watch();
    let mut d = Desk::with(ctx.clone(), "full");
    if ctx.check(watch).is_err() {
        return eprintln!("skipped: the graphics card is full");
    }
    let size = [8192, 4096];
    let image = crispen::core::Image {
        width: size[0],
        height: size[1],
        pixels: vec![[0.2, 0.4, 0.6, 1.0]; (size[0] * size[1]) as usize],
    };
    let large = {
        let mut s = lock(&d.session);
        let large = crispen::LivePicture {
            color: crispen::LiveColor::Image(Arc::new(image)),
            space: ColorSpace::LINEAR_SRGB,
            objects: None,
        };
        s.set_live("large", large).unwrap()
    };
    let small = exr(&d.dir, "a.exr", 0.0);
    d.import(&[small]);
    d.settle();
    let before = d.pixels();
    lock(&d.session).import(&large, None).unwrap();
    d.settle();
    d.click(166.0, 590.0);
    d.settle();
    // It tries again from time to time.
    for _ in 0..3 {
        d.input.time += 3.0;
        d.settle();
    }
    d.shot("62-full");
    assert!(ctx.check(watch).is_err(), "it did not fit");
    d.click(56.0, 590.0);
    d.settle();
    d.shot("63-usable");
    // Apart from the clip that came in, and the dither.
    let close = |(a, b): &(&[u8; 4], &[u8; 4])| (0..4).all(|i| a[i].abs_diff(b[i]) < 4);
    let same = d.pixels().iter().zip(&before).filter(close).count();
    assert!(same * 100 > before.len() * 98, "{same} of {}", before.len());
}

#[test]
fn a_trimmed_clip_plays_only_what_it_uses() {
    let Some(mut d) = Desk::new("trim") else {
        return;
    };
    let files: Vec<_> = (0..20)
        .map(|n| exr(&d.dir, &format!("run.{n:04}.exr"), n as f32 * 0.01))
        .collect();
    d.import(&files);
    d.settle();
    let range = |d: &Desk| lock(&d.session).project().clips[0].range;
    d.shell.app.frame = 5;
    d.key(Key::Char('i'), Mods::default());
    d.shell.app.frame = 12;
    d.key(Key::Char('o'), Mods::default());
    d.frame();
    assert_eq!(range(&d), Some([5, 12]));
    d.key(Key::Home, Mods::default());
    assert_eq!(d.shell.app.frame, 5);
    d.key(Key::Left, Mods::default());
    assert_eq!(d.shell.app.frame, 5);
    d.key(Key::End, Mods::default());
    d.key(Key::Right, Mods::default());
    assert_eq!(d.shell.app.frame, 12);
    d.shot("06-trimmed");
    let alt = Mods {
        alt: true,
        ..Mods::default()
    };
    d.key(Key::Char('x'), alt);
    d.frame();
    assert_eq!(range(&d), None);
}

fn ctrl() -> Mods {
    Mods {
        ctrl: true,
        ..Mods::default()
    }
}

#[test]
fn nodes_are_copied_and_shared() {
    let Some(mut d) = Desk::new("share") else {
        return;
    };
    let (a, b) = (exr(&d.dir, "a.exr", 0.0), exr(&d.dir, "b.exr", 0.1));
    d.import(&[a, b]);
    d.shell.app.select_clip(1);
    d.settle();
    // One printer point up on red, then to the other clip through the clipboard.
    d.shell.app.primary = 1;
    d.settle();
    d.shot("07-printer-points");
    let gain = |c: &mut Corrector| c.primaries.gain.master = 1.3;
    let first = Target::clip(1);
    lock(&d.session).edit_node(first, 1, None, gain).unwrap();
    d.key(Key::Char('c'), ctrl());
    d.frame();
    d.shell.app.select_clip(2);
    d.key(Key::Char('v'), ctrl());
    d.frame();
    d.settle();
    assert_eq!(d.grade().primaries.gain.master, 1.3);
    for clip in [1, 2] {
        lock(&d.session)
            .share_node(Target::clip(clip), 1, Some("Look"))
            .unwrap();
    }
    d.settle();
    d.shot("08-shared");
    // A chroma and luma point dragged in one clip shows up in the other.
    d.shell.app.secondary = 2;
    d.shell.app.warp_grid = 1;
    d.settle();
    d.drag([847.0, 814.0], [860.0, 800.0]);
    let points = d.grade().warper.chroma_luma[0].points.clone();
    assert_eq!(points.len(), 1, "{points:?}");
    let s = lock(&d.session);
    let other = s
        .project()
        .grade(first)
        .unwrap()
        .graph
        .corrector(1)
        .unwrap();
    assert_eq!(other.warper.chroma_luma[0].points, points);
    drop(s);
    // Clicking the plane pins a color, dragging it moves the pin's target.
    d.shell.app.warp_grid = 3;
    d.settle();
    d.drag([847.0, 814.0], [860.0, 800.0]);
    let pins = d.grade().warper.pins.clone();
    assert_eq!(pins.len(), 1, "{pins:?}");
    assert!(pins[0].dx > 0.0 && pins[0].dy > 0.0, "{pins:?}");
    d.shot("08-pins");
}

#[test]
fn a_patch_finds_its_place_and_can_be_moved() {
    let Some(mut d) = Desk::new("patch") else {
        return;
    };
    let file = exr(&d.dir, "day.exr", 0.0);
    d.import(&[file]);
    // A round window, dragged onto the sun, then the Key tab and "Find place".
    d.click(893.0, 635.0);
    d.click(713.0, 670.0);
    d.settle();
    d.drag([742.0, 283.0], [938.0, 222.0]);
    let [cx, cy] = d.grade().windows[0].center;
    d.click(1100.0, 635.0);
    d.settle();
    d.click(865.0, 889.0);
    d.settle();
    let found = d.grade().patch;
    assert!(found.enabled && found.source != [0.1, 0.0], "{found:?}");
    d.shot("33-patch");
    // Drag the other place to the left.
    let [x, y] = [cx + found.source[0], cy + found.source[1]];
    let at = [365.0 + x * 754.0, 71.0 + y * 424.0];
    d.drag(at, [at[0] - 30.0, at[1]]);
    let moved = d.grade().patch.source[0] - found.source[0];
    assert!((moved + 30.0 / 754.0).abs() < 0.01, "{moved}");
}

#[test]
fn a_color_is_picked_for_others_to_come_closer_to() {
    let Some(mut d) = Desk::new("even") else {
        return;
    };
    let file = exr(&d.dir, "day.exr", 0.0);
    d.import(&[file]);
    // The Slice tab, "Pick color", then the ball in the picture.
    d.click(245.0, 635.0);
    d.click(60.0, 922.0);
    d.settle();
    d.click(590.0, 290.0);
    d.settle();
    let e = d.grade().even_out;
    assert!(e.color[0] > 1.5 * e.color[2], "{e:?}");
    assert_eq!((e.hue, e.saturation, e.luminance), (0.5, 0.5, 0.0));
    d.shot("32-even-out");
}

#[test]
fn light_rays_come_from_where_they_are_dragged() {
    let Some(mut d) = Desk::new("rays") else {
        return;
    };
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    d.click(415.0, 635.0);

    d.drag([122.0, 700.0], [150.0, 700.0]);
    let r = d.grade().rays;
    assert!(r.amount > 0.5, "{r:?}");
    lock(&d.session)
        .set_params(
            Target::clip(1),
            1,
            &serde_json::json!({"rays": {"amount": 1.5, "threshold": 0.5, "shimmer": 0.7}}),
            None,
        )
        .unwrap();
    d.settle();
    // From the top of the picture to where the sun is.
    d.drag([742.0, 71.0], [936.0, 222.0]);
    d.settle();
    d.shot("32-light-rays");
    let [x, y] = d.grade().rays.position;
    assert!(
        (x - 0.757).abs() < 0.03 && (y - 0.356).abs() < 0.03,
        "{x} {y}"
    );
    d.click(560.0, 697.0);
    assert!(d.grade().rays.parallel);
    d.shot("32-parallel-rays");
}

#[test]
fn lights_get_stars() {
    let Some(mut d) = Desk::new("starburst") else {
        return;
    };
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    d.click(415.0, 635.0);
    d.click(215.0, 668.0);
    d.drag([122.0, 700.0], [150.0, 700.0]);
    let s = d.grade().starburst;
    assert!(s.amount > 5.0, "{s:?}");
    d.settle();
    d.shot("34-starburst");
}

#[test]
fn reflections_are_chosen_and_edited() {
    let Some(mut d) = Desk::new("reflections") else {
        return;
    };
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    d.click(415.0, 635.0);
    d.click(350.0, 668.0);
    // The third look.
    d.click(320.0, 697.0);
    let l = d.grade().reflections;
    assert_eq!((l.amount, &l.elements), (1.0, &Reflections::looks()[2].1));
    d.settle();
    d.shot("35-reflections");
    // One more, and then without the first.
    d.click(538.0, 852.0);
    d.click(90.0, 852.0);
    d.click(606.0, 852.0);
    let e = d.grade().reflections.elements;
    assert_eq!(e.len(), 3);
    assert_eq!((&e[0], &e[2]), (&l.elements[1], &Reflection::default()));
}

#[test]
fn sizes_of_texture_are_softened_together_and_alone() {
    let Some(mut d) = Desk::new("texture") else {
        return;
    };
    let a = exr(&d.dir, "stone.exr", 0.0);
    d.import(&[a]);
    d.click(1002.0, 635.0);
    d.drag([755.0, 917.0], [766.0, 917.0]);
    let bands = d.grade().repair.bands;
    assert!((0.002..0.01).contains(&bands), "{bands}");
    d.click(1043.0, 669.0);
    d.drag([1094.5, 867.0], [1120.0, 867.0]);
    let coarse = d.grade().texture.coarse;
    assert!((0.4..0.6).contains(&coarse), "{coarse}");
    d.drag([1100.0, 747.0], [1070.0, 747.0]);
    let t = d.grade().texture;
    assert!((-0.7..-0.4).contains(&t.tiny), "{t:?}");
    assert!((t.coarse - t.tiny - coarse).abs() < 0.01, "{t:?}");
    d.settle();
    d.shot("34-texture");
    // Detail of the original comes back, at the end of the left column.
    d.input.mouse = [760.0, 800.0];
    d.input.wheel = -20.0;
    d.settle();
    d.drag([752.0, 872.0], [777.0, 872.0]);
    d.settle();
    d.shot("34a-original");
    let back = d.grade().original_detail;
    assert!((0.5..1.5).contains(&back.amount), "{back:?}");
    // Color has sizes of its own.
    d.click(1172.0, 695.0);
    d.drag([1094.5, 771.0], [1060.0, 771.0]);
    let with_color = d.grade().texture;
    assert!(
        with_color.apart && with_color.color[0] < -0.5,
        "{with_color:?}"
    );
    assert_eq!(with_color.sizes(), t.sizes());
    d.settle();
    d.shot("34b-texture-of-color");
    d.click(990.0, 695.0);
    assert!(!d.grade().texture.apart);
    // The arrow resets it, and the blur is back behind its name.
    d.click(1206.0, 669.0);
    assert_eq!(d.grade().texture, Default::default());
    d.click(985.0, 669.0);
    d.drag([1044.0, 697.0], [1070.0, 697.0]);
    assert!(d.grade().blur.blur[0] > 0.0);
}

#[test]
fn the_camera_blurs_and_cells_hide() {
    let Some(mut d) = Desk::new("camera-blur") else {
        return;
    };
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    d.click(995.0, 635.0);
    d.click(1107.0, 669.0);
    d.drag([1100.0, 751.0], [1130.0, 751.0]);
    let m = d.grade().camera_blur;
    assert!(m.zoom > 0.1, "{m:?}");
    d.settle();
    d.shot("36-camera-blur");
    d.click(1171.0, 669.0);
    d.drag([1042.0, 699.0], [1090.0, 699.0]);
    d.settle();
    d.shot("38-camera-shake");
    let shake = d.grade().camera_shake;
    assert!(shake.pan > 0.01 && shake.tilt == 0.0, "{shake:?}");
}

#[test]
fn a_lens_is_tilted_below_what_fits_in_the_palette() {
    let Some(mut d) = Desk::new("tilt") else {
        return;
    };
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    d.shell.app.secondary = 7;
    d.drag([1042.0, 863.0], [1080.0, 863.0]);
    assert!(d.grade().lens_blur.radius > 0.01);
    d.input.mouse = [1080.0, 800.0];
    d.input.wheel = -194.0 / 48.0;
    d.settle();
    d.click(985.0, 789.0);
    d.settle();
    d.shot("37-tilted-lens");
    let lens = d.grade().lens_blur;
    assert!(lens.tilt && !lens.by_depth, "{lens:?}");
    // Below it a style is chosen, which shows its own settings.
    d.click(1077.0, 862.0);
    d.click(985.0, 784.0);
    d.settle();
    d.shot("37b-styles");
    let style = d.grade().stylize;
    assert!(
        style.kind == StylizeKind::Sketch && style.angle == 40.0,
        "{style:?}"
    );
    // Then other frames of the clip.
    d.input.mouse = [1080.0, 800.0];
    d.input.wheel = -169.0 / 48.0;
    d.settle();
    d.click(1077.0, 838.0);
    d.click(985.0, 892.0);
    // All copies show the same frame, each turned a little more.
    d.click(1127.0, 934.0);
    d.drag([1180.0, 958.0], [1230.0, 958.0]);
    d.settle();
    d.shot("37c-trails");
    let t = d.grade().trails;
    assert!(
        t.kind == TrailKind::Trails && t.same_frame && t.turn > 1.0,
        "{t:?}"
    );
    // At the end, a frame around the picture.
    d.input.mouse = [1080.0, 800.0];
    d.input.wheel = -20.0;
    d.settle();
    // Purple beside bright things goes.
    d.drag([1060.0, 837.0], [1138.0, 837.0]);
    d.settle();
    d.shot("37d-halos");
    let h = d.grade().halos;
    assert!(h.is_active() && h.green == 0.0, "{h:?}");
    d.input.mouse = [1080.0, 800.0];
    d.input.wheel = 121.0 / 48.0;
    d.settle();
    // It is saved badly.
    d.click(955.0, 885.0);
    d.settle();
    d.shot("37d-jpeg");
    assert!(d.grade().compression.enabled);
    d.input.mouse = [1080.0, 800.0];
    d.input.wheel = 73.0 / 48.0;
    d.settle();
    // The picture comes from an old tape.
    d.click(1077.0, 908.0);
    d.shot("37d-sets");
    d.click(1077.0, 830.0);
    d.settle();
    d.shot("37d-tape");
    let t = d.grade().tv;
    assert!(t.enabled && t.dropouts > 0.0 && t.curve == 0.0, "{t:?}");
    // Its own settings show below.
    d.input.mouse = [1080.0, 800.0];
    d.input.wheel = -216.0 / 48.0;
    d.settle();
    d.shot("37d-settings");
    d.input.wheel = 216.0 / 48.0;
    d.settle();
    d.click(1144.0, 716.0);
    d.shot("37d-shapes");
    d.click(1144.0, 494.0);
    d.settle();
    d.shot("37d-frame");
    let g = d.grade().gate;
    assert!(g.enabled && g.ratio == 4.0 / 3.0, "{g:?}");
    // And a drawn sky, with more settings than fit at once.
    d.input.mouse = [1080.0, 800.0];
    d.input.wheel = -20.0;
    d.settle();
    d.click(1077.0, 958.0);
    d.click(1077.0, 928.0);
    d.settle();
    d.shot("37e-sky");
    assert_eq!(d.grade().sky.kind, SkyKind::Drawn);
    d.input.mouse = [1080.0, 800.0];
    d.input.wheel = -20.0;
    d.settle();
    d.shot("37f-sky-end");
}

#[test]
fn dead_pixels_are_found_and_marked() {
    let Some(mut d) = Desk::new("dead-pixels") else {
        return;
    };
    // The camera pans, and two of its pixels are stuck.
    let files: Vec<_> = (1..=8)
        .map(|i| {
            let path = d.dir.join(format!("shot.{i:04}.exr"));
            let (w, h, mut px) = scene(0.0);
            px.chunks_mut(w as usize)
                .for_each(|row| row.rotate_left(i * 37));
            for at in [[200, 60], [610, 345]] {
                px[(at[1] * w + at[0]) as usize] = [4.0, 0.2, 3.0, 1.0];
            }
            let acescg: ColorSpace = "acescg".parse().unwrap();
            let px = PixelBuffer::F32(px);
            save(&path, StillFormat::Exr16, w, h, &px, acescg).unwrap();
            path
        })
        .collect();
    d.import(&files);
    let clip = d.shell.app.clip.unwrap();
    let known = |d: &Desk| {
        lock(&d.session)
            .project()
            .clip(clip)
            .unwrap()
            .dead_pixels
            .len()
    };
    d.shell.app.secondary = 9;
    d.shell.app.framing = 3;
    d.settle();
    d.click(773.0, 896.0);
    d.frame();
    d.shot("38-dead-pixels-search");
    (0..20).for_each(|_| d.frame());
    assert_eq!(known(&d), 2);
    // Marking shows where they are, and a click on one no longer covers it.
    d.click(1006.0, 896.0);
    d.settle();
    d.shot("37-dead-pixels");
    let at = [200.5, 60.5].map(|v| v * 754.0 / 960.0);
    d.click(365.0 + at[0], 71.0 + at[1]);
    d.settle();
    assert_eq!(known(&d), 1);
    d.click(1110.0, 872.0);
    d.settle();
    assert_eq!(known(&d), 0);
}

#[test]
fn a_lens_flare_and_its_reflections_are_edited() {
    let Some(mut d) = Desk::new("flare") else {
        return;
    };
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    d.click(415.0, 635.0);
    d.click(480.0, 669.0);
    // The second look, then its place in the picture.
    d.click(245.0, 697.0);
    let clean = Flare::looks()[1].1.clone();
    assert_eq!(
        d.grade().flare,
        Flare {
            amount: 1.0,
            ..clean
        }
    );
    d.settle();
    d.drag([365.0 + 0.25 * 754.0, 71.0 + 0.25 * 424.0], [936.0, 222.0]);
    d.settle();
    d.shot("33-flare");
    let f = d.grade().flare;
    assert!((f.position[0] - 0.757).abs() < 0.03, "{:?}", f.position);
    // One more reflection, a ring of rays.
    d.click(538.0, 877.0);
    d.click(270.0, 904.0);
    let g = d.grade().flare.ghosts;
    assert_eq!((g.len(), g[2].shape), (3, GhostShape::Corona));
    d.click(606.0, 877.0);
    assert_eq!(d.grade().flare.ghosts.len(), 2);
    d.shot("33-flare-changed");
}

#[test]
fn a_film_look_is_chosen_and_changed() {
    let Some(mut d) = Desk::new("film") else {
        return;
    };
    let file = exr(&d.dir, "day.exr", 0.0);
    d.import(&[file]);
    // The Film tab, then the first look.
    d.click(377.0, 635.0);
    d.click(65.0, 670.0);
    d.settle();
    let look = d.grade();
    assert!(look.film.richness > 0.0 && look.grain.amount > 0.0 && look.glow.amount > 0.0);
    d.shot("31-film");
    d.click(585.0, 670.0);
    assert_eq!(d.grade(), Corrector::default());
}

#[test]
fn a_picture_is_pulled_by_pins_in_the_viewer() {
    let Some(mut d) = Desk::new("distort") else {
        return;
    };
    let file = exr(&d.dir, "day.exr", 0.0);
    d.import(&[file]);
    (d.shell.app.secondary, d.shell.app.framing) = (9, 5);
    d.settle();
    // A click holds a place, and a drag pulls another one.
    d.click(900.0, 250.0);
    d.drag([600.0, 290.0], [640.0, 240.0]);
    let pins = d.grade().distort.pins;
    assert_eq!(pins.len(), 2);
    assert_eq!(pins[0].from, pins[0].to);
    let by = [0, 1].map(|k| pins[1].to[k] - pins[1].from[k]);
    assert!(by[0] > 0.04 && by[1] < -0.08, "{pins:?}");
    d.settle();
    d.shot("38-distort");
    // The next one takes hold of what the others moved there, so nothing jumps.
    d.click(700.0, 250.0);
    let pins = d.grade().distort.pins;
    assert!(pins.len() == 3 && pins[2].from != pins[2].to, "{pins:?}");
    d.input.mouse = [640.0, 240.0];
    d.frame();
    d.button(1, true);
    d.button(1, false);
    d.frame();
    let pins = d.grade().distort.pins;
    assert!(pins.len() == 2 && pins[0].from == pins[0].to, "{pins:?}");
    // Shift draws lines on from the last pin.
    d.input.mods.shift = true;
    d.click(700.0, 380.0);
    d.click(820.0, 330.0);
    d.input.mods.shift = false;
    d.settle();
    d.shot("38b-lines");
    let pins = d.grade().distort.pins;
    assert_eq!(
        pins.iter().map(|p| p.joined).collect::<Vec<_>>(),
        [false, false, true, true]
    );
    // Without its first pin the rest stays a line.
    d.input.mouse = [700.0, 250.0];
    d.frame();
    d.button(1, true);
    d.button(1, false);
    d.frame();
    let pins = d.grade().distort.pins;
    assert_eq!(
        pins.iter().map(|p| p.joined).collect::<Vec<_>>(),
        [false, false, true]
    );
    // All that ripples offer is reached by scrolling.
    let (s, app) = (d.session.clone(), &d.shell.app);
    let star = serde_json::json!({"distort": {"kind": "ripples", "shape": "star", "shine": 0.5}});
    let t = Target::clip(app.clip.unwrap());
    lock(&s).set_params(t, app.node, &star, None).unwrap();
    d.settle();
    d.input.mouse = [700.0, 800.0];
    d.input.wheel = -20.0;
    d.frame();
    d.input.wheel = 0.0;
    d.settle();
    d.shot("38c-ripples");
}

#[test]
fn nodes_are_folded_into_a_compound() {
    let Some(mut d) = Desk::new("compound") else {
        return;
    };
    let file = exr(&d.dir, "day.exr", 0.0);
    d.import(&[file]);
    let clip = lock(&d.session).project().clips[0].id;
    let t = Target::clip(clip);
    {
        let mut s = lock(&d.session);
        for (label, r) in [("Warm", 1.2), ("Print", 0.9)] {
            let n = s.add_node(t, None, crispen::NodePlacement::After).unwrap();
            s.edit_graph(t, |g| {
                g.node_mut(n)?.label = label.into();
                g.corrector_mut(n)?.primaries.gain.r = r;
                Ok(())
            })
            .unwrap();
        }
    }
    d.settle();
    d.shot("28-nodes");
    let graph = |d: &Desk| lock(&d.session).project().grade(t).unwrap().graph.clone();
    // Shift adds the node before it.
    d.click(1590.0, 290.0);
    d.input.mods.shift = true;
    d.click(1463.0, 290.0);
    d.input.mods.shift = false;
    d.shot("28-picked");
    d.key(Key::Char('g'), ctrl());
    d.settle();
    assert_eq!(
        graph(&d).members(1).map(|n| n.id).collect::<Vec<_>>(),
        [2, 3]
    );
    d.shot("29-compound");
    d.click(115.0, 712.0);
    d.shot("30-open-compound");
    // Open, a node of it is graded; closed, the compound is selected.
    assert!(d.shell.app.node == 3);
    d.click(1618.0, 251.0);
    // Off and on again as a whole.
    d.key(Key::Char('d'), ctrl());
    assert!(!graph(&d).compounds[0].enabled && graph(&d).nodes.iter().all(|n| n.enabled));
    d.key(Key::Char('d'), ctrl());
    // A new node goes behind it, not into it.
    let alt = Mods {
        alt: true,
        ..Mods::default()
    };
    d.key(Key::Char('s'), alt);
    assert_eq!(graph(&d).nodes[3].compound, None);
    assert_eq!(graph(&d).nodes[3].inputs, [3]);
}

#[test]
fn a_grade_is_kept_for_other_projects() {
    let Some(mut d) = Desk::new("grades") else {
        return;
    };
    let files = [("day.exr", 0.0), ("night.exr", 0.1)].map(|(n, shift)| exr(&d.dir, n, shift));
    d.import(&files);
    let clips: Vec<_> = lock(&d.session)
        .project()
        .clips
        .iter()
        .map(|c| c.id)
        .collect();
    let red = serde_json::json!({"primaries": {"gain": {"r": 1.6}}});
    let t = Target::clip(clips[0]);
    lock(&d.session).set_params(t, 1, &red, None).unwrap();
    d.shell.app.select_clip(clips[0]);
    d.shell.app.left_tab = 0;
    d.settle();
    // All projects, then Keep.
    d.click(173.0, 82.0);
    d.click(43.0, 112.0);
    d.settle();
    assert_eq!(crispen::saved_grades(&d.shell.app.grades), ["day.exr 1"]);
    d.shell.app.select_clip(clips[1]);
    d.shot("27-saved-grade");
    d.click(118.0, 112.0);
    assert_eq!(d.grade().primaries.gain.r, 1.6);
    // Deleting a file takes two clicks.
    d.click(193.0, 112.0);
    assert_eq!(crispen::saved_grades(&d.shell.app.grades).len(), 1);
    d.click(193.0, 112.0);
    assert!(crispen::saved_grades(&d.shell.app.grades).is_empty());
}

#[test]
fn a_3d_key_takes_a_shape() {
    let Some(mut d) = Desk::new("key-shape") else {
        return;
    };
    let file = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[file]);
    d.click(830.0, 635.0);
    d.click(712.0, 671.0);
    d.drag(at(0.3, 0.72), at(0.6, 0.75));
    d.click(825.0, 671.0);
    d.shot("12-key-modes");
    d.click(800.0, 770.0);
    assert_eq!(d.grade().qualifier.mode, QualifierMode::ThreeD);
    d.click(850.0, 746.0);
    d.shot("12-key-shape");
    let mut tight = d.grade().qualifier.clone();
    tight.set_shape(KeyShape::Tight);
    assert_eq!(d.grade().qualifier, tight);

    // Shift adds a stroke, Ctrl takes one away, a plain one starts over.
    d.click(800.0, 746.0);
    d.input.mods.shift = true;
    d.drag(at(0.3, 0.2), at(0.6, 0.25));
    d.input.mods = Mods {
        ctrl: true,
        ..Mods::default()
    };
    d.drag(at(0.3, 0.5), at(0.6, 0.5));
    d.input.mods = Mods::default();
    d.shot("12-key-strokes");
    let q = d.grade().qualifier;
    let kinds: Vec<_> = q.strokes.iter().map(|s| s.subtract).collect();
    assert_eq!(
        (q.samples.len(), kinds),
        (tight.samples.len(), vec![false, true])
    );
    d.drag(at(0.3, 0.2), at(0.6, 0.25));
    assert!(d.grade().qualifier.strokes.is_empty());
}

#[test]
fn a_key_dragged_to_the_alpha_port_makes_the_picture_transparent() {
    let Some(mut d) = Desk::new("alpha") else {
        return;
    };
    let a = exr(&d.dir, "a.exr", 0.0);
    d.import(&[a]);
    let t = Target::clip(1);
    let window = |c: &mut Corrector| c.windows.push(crispen::core::grade::Window::default());
    lock(&d.session).edit_node(t, 1, None, window).unwrap();
    d.settle();
    let alpha = |d: &Desk| lock(&d.session).project().grade(t).unwrap().graph.alpha;
    d.drag([1515.0, 317.0], [1665.0, 317.0]);
    d.shot("09-alpha");
    assert_eq!(alpha(&d), Some(1));
    d.click(1665.0, 317.0);
    assert_eq!(alpha(&d), None);
}

#[test]
fn a_green_screen_is_keyed_and_cut_out() {
    let Some(mut d) = Desk::new("screen") else {
        return;
    };
    // The scene's sky and ground become a screen, unevenly lit.
    let (w, h, mut px) = scene(0.0);
    for (i, p) in px.iter_mut().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        let off = [x as f32 / h as f32 - 0.55, y as f32 / h as f32 - 0.52];
        if off[0].hypot(off[1]) >= 0.2 {
            let light = 1.0 - 0.6 * x as f32 / w as f32;
            *p = [0.03 * light, 0.35 * light, 0.06 * light, 1.0];
        }
    }
    let path = d.dir.join("screen.exr");
    let space = ColorSpace::LINEAR_SRGB;
    save(
        &path,
        StillFormat::Exr16,
        w,
        h,
        &PixelBuffer::F32(px),
        space,
    )
    .unwrap();
    d.import(&[path]);
    d.click(830.0, 635.0);
    d.click(825.0, 671.0);
    d.click(800.0, 794.0);
    assert!(d.grade().screen.enabled && !d.grade().qualifier.enabled);
    d.shot("12-screen");
    // "Cut out".
    d.click(937.0, 726.0);
    d.shot("12-screen-cut");
    let t = Target::clip(1);
    let alpha = |d: &Desk| lock(&d.session).project().grade(t).unwrap().graph.alpha;
    assert_eq!(alpha(&d), Some(1));
    // "Pick screen" and a click on it.
    d.click(712.0, 671.0);
    let [x, y] = at(0.8, 0.3);
    d.click(x, y);
    let [r, g, b] = d.grade().screen.color;
    assert!(g > 2.0 * r.max(b), "{r} {g} {b}");
    // Another kind of key turns it off.
    d.click(825.0, 671.0);
    d.click(800.0, 770.0);
    assert_eq!(d.grade().despill.amount, 0.0);
}

/// Picture position in the viewer at this window size, from fractions.
fn at(x: f32, y: f32) -> [f32; 2] {
    [365.0 + x * 754.0, 71.0 + y * 424.0]
}

/// The window colors the picture as the library does.
fn false_colors_agree(d: &mut Desk, scale: FalseColor) {
    d.settle();
    let window = d.pixels();
    let mut s = lock(&d.session);
    let clip = s.project().clips[0].id;
    let options = FrameOptions {
        output: scale.output(),
        ..FrameOptions::default()
    };
    let frame = s.render(clip, 0, &options).unwrap();
    let picture = s.read(&frame).unwrap();
    let (mut same, mut all) = (0, 0);
    // The sky between the windows that are drawn over it.
    for (i, j) in (50..64).flat_map(|i| (2..58).map(move |j| (i, j))) {
        let [u, v] = [i, j].map(|k| k as f32 / 100.0);
        let [x, y] = at(u, v).map(|k| k as usize);
        let seen = window[y * SIZE[0] as usize + x];
        let c = picture.bilinear(u * picture.width as f32, v * picture.height as f32);
        let (want, _) = scale.show([c[0], c[1], c[2]]);
        let near = |k: usize| (seen[k] as f32 - want[k] * 255.0).abs() < 4.0;
        all += 1;
        same += (0..3).all(near) as u32;
    }
    // Borders between bands are softened on screen.
    assert!(same * 100 > all * 97, "{scale:?}: {same} of {all}");
}

#[test]
fn grading_with_the_mouse() {
    let Some(mut d) = Desk::new("mouse") else {
        return;
    };
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    let undo_depth = |d: &Desk| lock(&d.session).revision();

    // A drag on the gain wheel toward red is one undo step.
    d.drag([404.0, 811.0], [440.0, 811.0]);
    let g = d.grade().primaries.gain;
    assert!(g.r > 1.05 && g.g < 1.0 && g.b < 1.0, "{g:?}");
    assert!(
        (g.r + g.g + g.b - 3.0).abs() < 1e-3,
        "balance keeps the mean: {g:?}"
    );
    d.key(
        Key::Char('z'),
        Mods {
            ctrl: true,
            ..Mods::default()
        },
    );
    assert_eq!(d.grade(), Corrector::default());
    d.key(
        Key::Char('z'),
        Mods {
            ctrl: true,
            shift: true,
            ..Mods::default()
        },
    );
    assert_eq!(d.grade().primaries.gain, g);

    // Type an exact contrast; keys must not reach shortcuts meanwhile.
    d.click(355.0, 700.0);
    d.input.text.push_str("1.25");
    d.frame();
    d.input.keys.push((Key::Enter, Mods::default()));
    d.frame();
    d.frame();
    assert_eq!(d.grade().primaries.contrast, 1.25);

    // Shape the master curve with two points, then remove one.
    d.drag([760.0, 890.0], [760.0, 915.0]);
    d.drag([950.0, 740.0], [950.0, 715.0]);
    let points = d.grade().curves.master.points;
    assert_eq!(points.len(), 4, "{points:?}");
    assert!(points[1][1] < points[1][0] && points[2][1] > points[2][0]);
    d.shot("10-graded");
    d.input.mouse = [950.0, 715.0];
    d.frame();
    d.button(1, true);
    d.button(1, false);
    assert_eq!(d.grade().curves.master.points.len(), 3);

    // Key the green ground and look at its matte.
    d.key(
        Key::Char('s'),
        Mods {
            alt: true,
            ..Mods::default()
        },
    );
    d.frame();
    let second = d.shell.app.node;
    assert_eq!(
        lock(&d.session).project().clips[0]
            .grade()
            .graph
            .nodes
            .len(),
        2
    );
    d.click(830.0, 635.0);
    d.click(712.0, 671.0);
    d.drag(at(0.3, 0.72), at(0.6, 0.75));
    assert!(d.grade().qualifier.enabled);
    d.shell.app.primary = 0;
    d.shot("11-keyed");
    d.click(937.0, 671.0);
    d.shot("12-matte");
    let px = d.pixels();
    let value = |p: [f32; 2]| px[p[1] as usize * SIZE[0] as usize + p[0] as usize][0];
    assert!(value(at(0.5, 0.72)) > 200 && value(at(0.5, 0.1)) < 10);
    d.click(937.0, 671.0);

    // Add a round window and move it on the picture.
    d.click(893.0, 635.0);
    d.click(712.0, 671.0);
    assert_eq!(d.grade().windows.len(), 1);
    d.drag(at(0.5, 0.5), at(0.31, 0.52));
    let w = d.grade().windows[0].clone();
    assert!(
        (w.center[0] - 0.31).abs() < 0.005 && (w.center[1] - 0.52).abs() < 0.005,
        "{w:?}"
    );
    d.shot("13-window");
    // Draw a polygon; the last click closes it.
    d.click(1049.0, 671.0);
    for p in [[0.7, 0.2], [0.85, 0.3], [0.75, 0.55], [0.7, 0.2]] {
        let q = at(p[0], p[1]);
        d.click(q[0], q[1]);
    }
    assert_eq!(d.grade().windows.len(), 2);
    d.shot("14-polygon");
    // Each side of its line is soft by a width of its own. As a curve it stays the same.
    let target = Target::clip(d.shell.app.clip.unwrap());
    let node = d.shell.app.node;
    let soften = |c: &mut Corrector| {
        if let WindowShape::Polygon {
            softness, inside, ..
        } = &mut c.windows[1].shape
        {
            (*inside, *softness) = (0.02, 0.12);
        }
    };
    lock(&d.session)
        .edit_node(target, node, None, soften)
        .unwrap();
    d.settle();
    d.shot("14-soft-sides");
    d.click(1083.0, 785.0);
    assert!(matches!(
        d.grade().windows[1].shape,
        WindowShape::Curve { .. }
    ));
    // A click on the line adds a point, and a right click on it takes it out.
    let points = |d: &Desk| match &d.grade().windows[1].shape {
        WindowShape::Curve { points, .. } => points.len(),
        _ => 0,
    };
    let side = at(0.775, 0.25);
    d.click(side[0], side[1]);
    assert_eq!(points(&d), 4);
    d.input.mouse = side;
    d.button(1, true);
    d.button(1, false);
    assert_eq!(points(&d), 3);

    // Choose false color from a menu, then compare with the ungraded frame.
    d.click(402.0, 49.0);
    d.shot("15-menu");
    d.click(402.0, 49.0 + 13.0 + 4.0 + 24.0 * 1.5);
    d.shot("16-false-color");
    false_colors_agree(&mut d, FalseColor::Levels);
    d.click(402.0, 49.0);
    d.click(402.0, 49.0 + 13.0 + 4.0 + 24.0 * 2.5);
    d.shot("16-exposure");
    false_colors_agree(&mut d, FalseColor::Exposure);
    d.click(402.0, 49.0);
    d.click(402.0, 49.0 + 13.0 + 4.0 + 12.0);
    d.click(520.0, 49.0);
    d.click(520.0, 49.0 + 13.0 + 4.0 + 24.0 * 1.5);
    d.click(1541.0, 635.0);
    d.click(1541.0, 635.0);
    d.shot("17-wipe");

    // Nothing moves a revision while the interface only redraws.
    let before = undo_depth(&d);
    d.settle();
    assert_eq!(undo_depth(&d), before);
    assert_eq!(d.shell.app.node, second);
}

#[test]
fn sequences_play_track_and_animate() {
    let Some(mut d) = Desk::new("motion") else {
        return;
    };
    let files: Vec<_> = (1..=12)
        .map(|i| exr(&d.dir, &format!("shot.{i:04}.exr"), i as f32 * 0.008))
        .collect();
    d.import(&files);
    let clips = lock(&d.session).project().clips.len();
    assert_eq!(clips, 1, "numbered files are one clip");

    let clip = d.shell.app.clip.unwrap();

    // Match the light of all frames to this one, in the Detail tab.
    d.shell.app.secondary = 6;
    d.settle();
    d.click(1004.0, 950.0);
    (0..40).for_each(|_| d.frame());
    d.shot("18-steady-light");
    assert_eq!(d.grade().steady.stops.len(), 12);
    d.click(1206.0, 897.0);
    assert_eq!(d.grade(), Corrector::default());

    // Follow the ball with a window.
    {
        let mut s = lock(&d.session);
        let patch = serde_json::json!({"windows": [{"center": [0.314, 0.52], "size": [0.16, 0.16]}], "primaries": {"saturation": 0.4}});
        s.set_params(Target::clip(clip), 1, &patch, None).unwrap();
    }
    d.shell.app.secondary = 4;
    d.settle();
    d.click(1084.0, 895.0);
    (0..16).for_each(|_| d.frame());
    d.shot("19-tracking");
    let w = d.grade().windows[0].clone();
    assert_eq!(d.shell.app.frame, 11);
    let moved = w.placed(11).center[0] - w.center[0];
    let expected = 11.0 * 0.008 / 1.7778;
    assert!(
        (moved - expected).abs() < 0.004,
        "tracked {moved}, moved {expected}"
    );
    d.shot("20-tracked");

    // Keep the shape at the start; what changes at the end is kept there.
    d.key(Key::Home, Mods::default());
    d.click(993.0, 815.0);
    d.key(Key::End, Mods::default());
    d.drag([1188.0, 704.0], [1228.0, 704.0]);
    let w = d.grade().windows[0].clone();
    let poses: Vec<_> = w.poses.iter().map(|p| p.frame).collect();
    assert_eq!(poses, [0, 11]);
    assert_eq!(w.poses[0].rotation, 0.0);
    assert!(w.poses[1].rotation > 5.0 && w.poses[1].rotation == w.rotation);

    // Key a parameter from its context menu, move on, and change it.
    d.key(Key::Home, Mods::default());
    d.choose([398.0, 957.0], 5, 0);
    d.key(Key::End, Mods::default());
    d.drag([398.0, 957.0], [498.0, 957.0]);
    let keys = lock(&d.session).project().clips[0]
        .grade()
        .animation
        .clone();
    assert_eq!(keys.len(), 1, "{keys:?}");
    assert_eq!(keys[0].path, "primaries.saturation");
    assert_eq!(
        keys[0].keys.iter().map(|k| k.frame).collect::<Vec<_>>(),
        [0, 11]
    );
    d.shot("21-keyframes");

    // Steady the clip with the button in the sizing palette.
    (d.shell.app.secondary, d.shell.app.framing) = (9, 2);
    d.settle();
    d.click(734.0, 725.0);
    (0..60).for_each(|_| d.frame());
    d.shot("22-stabilizer");
    let s = d.session.clone();
    let path = lock(&s).project().clips[0].stabilizer.path.clone();
    assert_eq!(path.len(), 12);

    d.key(Key::Home, Mods::default());
    d.key(Key::Space, Mods::default());
    (0..12).for_each(|_| d.frame());
    assert!(d.shell.app.frame > 2, "playing");
}

#[test]
fn clips_are_flagged_and_frames_marked() {
    let Some(mut d) = Desk::new("marks") else {
        return;
    };
    let mut files: Vec<_> = (1..=12)
        .map(|i| exr(&d.dir, &format!("shot.{i:04}.exr"), 0.0))
        .collect();
    files.extend(["b.exr", "c.exr"].map(|n| exr(&d.dir, n, 0.1)));
    d.import(&files);
    let clip = |d: &Desk, i: usize| Clip::clone(&lock(&d.session).project().clips[i]);
    let ids = [0, 1, 2].map(|i| clip(&d, i).id);
    let shot = (0..3).find(|i| clip(&d, *i).name.contains('#')).unwrap();
    d.shell.app.select_clip(ids[shot]);
    let none = Mods::default();
    let shift = Mods {
        shift: true,
        ..none
    };

    // Two markers, one with a note.
    d.key(Key::Right, shift);
    d.key(Key::Char('m'), none);
    assert_eq!(d.shell.app.info, 2);
    d.click(1500.0, 711.0);
    d.input.text = "sky too bright".into();
    d.frame();
    d.key(Key::Enter, none);
    d.key(Key::Home, none);
    d.key(Key::Right, none);
    d.key(Key::Char('m'), none);
    // The color of the first changes with a click.
    d.click(1247.0, 711.0);
    let marks = clip(&d, shot).markers;
    let frames: Vec<_> = marks.iter().map(|m| m.frame).collect();
    assert_eq!(frames, [1, 10]);
    assert_eq!(marks[1].note, "sky too bright");
    let colors = [marks[0].color, marks[1].color];
    assert_eq!(colors, [MarkColor::Cyan, MarkColor::Blue]);
    d.key(Key::Down, shift);
    assert_eq!(d.shell.app.frame, 10);
    d.key(Key::Up, shift);
    assert_eq!(d.shell.app.frame, 1);

    // Flags, and only the clips that have them.
    d.key(Key::Char('g'), none);
    assert!(clip(&d, shot).flags.contains(&MarkColor::Blue));
    d.shot("25-marks");
    d.shell.app.select_clip(ids[(shot + 1) % 3]);
    d.shell.app.filter = ClipFilter::Flagged;
    d.key(Key::Up, none);
    d.key(Key::Down, none);
    d.shot("25-flagged");
    let mut filter = ClipFilter::Unflagged;
    assert_eq!(filter.clips(lock(&d.session).project()).len(), 2);
    filter = ClipFilter::Marked;
    assert_eq!(filter.clips(lock(&d.session).project()), [ids[shot]]);
    d.shell.app.select_clip(ids[shot]);
    d.key(Key::Char('g'), none);
    assert!(clip(&d, shot).flags.is_empty());
    d.shell.app.filter = ClipFilter::Flag(MarkColor::Blue);
    d.frame();
    let all = ClipFilter::All;
    assert_eq!(d.shell.app.filter, all, "nothing has this color any more");
}

#[test]
fn a_clip_plays_slowly_with_new_frames() {
    let Some(mut d) = Desk::new("slow") else {
        return;
    };
    let file = exr(&d.dir, "a.exr", 0.0);
    d.import(&[file]);
    d.shell.app.left_tab = 3;
    d.settle();
    let place = |d: &Desk| lock(&d.session).project().clips[0].placement;
    d.drag([200.0, 219.0], [100.0, 219.0]);
    assert!(place(&d).speed < 1.0, "{:?}", place(&d));
    d.click(100.0, 243.0);
    d.shot("28-between");
    d.click(60.0, 315.0);
    assert_eq!(place(&d).between, crispen::Between::Motion);
    d.shot("28-slow");
}

#[test]
fn the_edit_plays_as_it_is_exported() {
    let Some(mut d) = Desk::new("reel") else {
        return;
    };
    for (name, offset) in [("a", 0.0), ("b", 0.3)] {
        for n in 0..4 {
            exr(&d.dir, &format!("{name}.{n:04}.exr"), offset);
        }
    }
    let files = ["a.####.exr", "b.####.exr"].map(|n| d.dir.join(n));
    d.import(&files);
    d.settle();
    let clips: Vec<_> = lock(&d.session)
        .project()
        .clips
        .iter()
        .map(|c| c.id)
        .collect();
    d.shell.app.select_clip(clips[0]);
    lock(&d.session)
        .edit(None, |p| {
            p.clip_mut(clips[0])?.placement.speed = 0.5;
            p.clip_mut(clips[1])?.placement.dissolve = 2;
            Ok(())
        })
        .unwrap();
    d.settle();
    d.shot("30-clip");
    let place = |d: &Desk| (d.shell.app.clip, d.shell.app.frame);
    let none = Mods::default();

    // By itself a clip ends with its file.
    d.key(Key::End, none);
    assert_eq!(place(&d), (Some(clips[0]), 3));
    // The edit goes on, slowly and into the next clip.
    d.click(EDIT[0], EDIT[1]);
    d.key(Key::Right, none);
    assert_eq!(place(&d), (Some(clips[0]), 3));
    d.key(Key::Right, none);
    assert_eq!(place(&d), (Some(clips[1]), 0));
    d.settle();
    d.shot("30-dissolve");
    let mixed = d.pixels();
    d.key(Key::End, none);
    assert_eq!(place(&d), (Some(clips[1]), 3));
    d.settle();
    assert!(d.pixels() != mixed);
    d.key(Key::Home, none);
    assert_eq!(place(&d), (Some(clips[0]), 0));
    d.key(Key::Space, none);
    for _ in 0..400 {
        d.frame();
        if d.shell.app.clip == Some(clips[1]) {
            break;
        }
    }
    assert_eq!(d.shell.app.clip, Some(clips[1]), "playing");
    d.key(Key::Space, none);
    d.click(EDIT[0], EDIT[1]);
    d.key(Key::Home, none);
    assert_eq!(place(&d), (Some(clips[1]), 0));
    // A clip that starts later than the cut, in frames.
    lock(&d.session)
        .edit(None, |p| {
            p.clip_mut(clips[0])?.range = Some([3, 3]);
            p.clip_mut(clips[1])?.range = Some([3, 3]);
            Ok(())
        })
        .unwrap();
    d.click(EDIT[0], EDIT[1]);
    d.click(EDIT[0], EDIT[1]);
    assert_eq!(place(&d), (Some(clips[1]), 3));
}

#[test]
fn exports_get_timecode_and_a_watermark() {
    let Some(mut d) = Desk::new("burn") else {
        return;
    };
    let file = exr(&d.dir, "a.exr", 0.0);
    d.import(&[file]);
    d.shell.app.left_tab = 3;
    d.settle();
    let plain = d.pixels();
    d.shot("27-export");
    d.click(17.0, 267.0);
    d.click(128.0, 267.0);
    d.click(150.0, 291.0);
    d.input.text = "For Ana only".into();
    d.frame();
    d.key(Key::Enter, Mods::default());
    d.shot("27-burn-in");
    let b = d.shell.app.burn.clone();
    assert!(b.timecode && b.name, "{b:?}");
    assert_eq!(b.text, "For Ana only");
    let seen = d.pixels();
    let changed = |r: [usize; 4]| {
        let rows = (r[1]..r[3]).flat_map(|y| (r[0]..r[2]).map(move |x| y * SIZE[0] as usize + x));
        rows.filter(|i| plain[*i] != seen[*i]).count()
    };
    // The name, the watermark and the timecode over the picture.
    for place in [
        [365, 71, 600, 110],
        [600, 250, 900, 320],
        [650, 455, 850, 495],
    ] {
        assert!(changed(place) > 200, "{place:?}");
    }
    let path = d.dir.join("out.png");
    let s = d.session.clone();
    d.shell
        .app
        .use_files(&mut lock(&s), Ask::ExportClip, &[path])
        .unwrap();
}

#[test]
fn knobs_and_buttons_of_a_surface_grade() {
    let Some(mut d) = Desk::new("surface") else {
        return;
    };
    let files: Vec<_> = (1..=12)
        .map(|i| exr(&d.dir, &format!("shot.{i:04}.exr"), 0.0))
        .collect();
    d.import(&files);
    let file = d.dir.join("surface.json");
    d.shell.app.surface.open(file.clone()).unwrap();
    let saturation = |d: &Desk| d.grade().primaries.saturation;
    let undo = |d: &Desk| lock(&d.session).undo();

    // An endless knob for the saturation, from the menu of its number.
    d.choose([398.0, 957.0], 5, 3);
    assert_eq!(d.shell.app.info, 3);
    d.shot("23-surface-learning");
    d.shell.app.surface.feed("desk", &[0xb0, 16, 1, 16, 1]);
    d.frame();
    assert_eq!(saturation(&d), 1.0, "finding the knob changes nothing");
    for _ in 0..10 {
        d.shell.app.surface.feed("desk", &[0xb0, 16, 2]);
        d.frame();
    }
    let turned = saturation(&d);
    assert!(turned > 1.02 && turned < 1.3, "{turned}");
    // All of it is one step. After a pause, another begins.
    d.input.time += 2.0;
    d.shell.app.surface.feed("desk", &[0xb0, 16, 127]);
    d.frame();
    assert!(saturation(&d) < turned);
    assert!(undo(&d));
    assert_eq!(saturation(&d), turned);
    assert!(undo(&d));
    assert_eq!(saturation(&d), 1.0);

    // Its button puts the number back.
    d.shell.app.surface.feed("desk", &[0xb0, 16, 20]);
    d.frame();
    d.choose([398.0, 957.0], 5, 4);
    d.shell.app.surface.feed("desk", &[0x90, 32, 127, 32, 0]);
    d.frame();
    assert!(saturation(&d) > 1.0);
    d.shell.app.surface.feed("desk", &[0x90, 32, 127, 32, 0]);
    d.frame();
    assert_eq!(saturation(&d), 1.0);

    // Two knobs are the ball of a color wheel.
    for (line, knob) in [(0, 17), (1, 18)] {
        d.choose([120.0, 800.0], 3, line);
        d.shell.app.surface.feed("desk", &[0xb0, knob, 1, knob, 1]);
        d.frame();
    }
    d.shell
        .app
        .surface
        .feed("desk", &[0xb0, 17, 3, 18, 2, 17, 3]);
    d.frame();
    let lift = d.grade().primaries.lift;
    assert!(lift.r > 0.0 && lift.g > lift.b, "{lift:?}");
    assert!((lift.r + lift.g + lift.b).abs() < 1e-6, "{lift:?}");
    assert!(undo(&d));
    assert_eq!(d.grade(), Corrector::default(), "both are one step");

    // A wheel moves through the clip, a button plays.
    d.shell.app.info = 3;
    d.frame();
    d.click(1560.0, 694.0);
    d.shell.app.surface.feed("desk", &[0xb0, 60, 1, 60, 1]);
    d.frame();
    d.shell.app.surface.feed("desk", &[0xb0, 60, 1, 60, 4]);
    d.frame();
    assert_eq!(d.shell.app.frame, 5);
    d.shell.app.surface.feed("desk", &[0xb0, 60, 127]);
    d.frame();
    assert_eq!(d.shell.app.frame, 4);
    d.shot("24-surface");

    let jobs = d.shell.app.surface.assignments().len();
    assert_eq!(jobs, 5);
    let mut again = crispen_ui::surface::Surface::default();
    again.open(file).unwrap();
    assert_eq!(again.assignments(), d.shell.app.surface.assignments());
}

#[test]
fn agents_and_people_share_one_project() {
    let Some(mut d) = Desk::new("shared") else {
        return;
    };
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    d.shell.app.rpc_port = 0;
    d.click(1590.0, 17.0);
    d.frame();
    let port = d
        .shell
        .app
        .agent_port()
        .expect("the button starts the server");
    let seen = |d: &Desk| d.pixels()[300 * SIZE[0] as usize + 430];
    let before = seen(&d);
    let params =
        serde_json::json!({"clip": 1, "params": {"primaries": {"offset": {"master": 0.1}}}});
    crispen_rpc::call(port, "adjust_node", &params).unwrap();
    d.frame();
    assert_ne!(seen(&d), before, "an agent's edit shows up");
    assert!((d.grade().primaries.offset.master - 0.1).abs() < 1e-6);
    d.click(1590.0, 17.0);
    assert!(d.shell.app.agent_port().is_none());
}

#[test]
#[cfg(all(feature = "ofx", target_os = "linux"))]
fn plug_ins_are_nodes_with_a_panel_of_their_own() {
    let Some(mut d) = Desk::new("plugins") else {
        return;
    };
    d.build_plugin(&[]);
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    let settings = |d: &Desk| {
        let app = &d.shell.app;
        let t = Target::clip(app.clip.unwrap());
        let s = lock(&d.session);
        let graph = &s.project().grade(t).unwrap().graph;
        graph
            .node(app.node)
            .unwrap()
            .effect()
            .map(|e| e.params.clone())
    };
    // Add, then the first entry after the six kinds of corrector node and scripts.
    d.click(1640.0, 49.0);
    d.shot("10-add-menu");
    d.click(1640.0, 66.0 + 24.0 * 7.5);
    d.settle();
    d.shot("11-effect");
    assert_eq!(settings(&d).expect("an effect node is selected").len(), 0);
    // Drag the first slider, `gain`; undo takes the whole drag back.
    d.drag([147.0, 703.0], [200.0, 703.0]);
    let gain = settings(&d).unwrap()["gain"].as_f64().unwrap();
    assert!((1.0..4.0).contains(&gain), "{gain}");
    d.shot("12-effect-changed");
    d.key(
        Key::Char('z'),
        Mods {
            ctrl: true,
            ..Mods::default()
        },
    );
    assert_eq!(settings(&d).unwrap().len(), 0);
    // Keyed at the first frame, later drags change the key.
    let (t, node) = (Target::clip(d.shell.app.clip.unwrap()), d.shell.app.node);
    let keys = |d: &Desk| {
        lock(&d.session)
            .project()
            .grade(t)
            .unwrap()
            .animation
            .clone()
    };
    lock(&d.session)
        .set_keyframe(
            t,
            node,
            "gain",
            0,
            Some(1.0),
            crispen::core::grade::Interpolation::Smooth,
        )
        .unwrap();
    d.settle();
    d.drag([147.0, 703.0], [200.0, 703.0]);
    assert!(keys(&d)[0].keys[0].value > 1.0, "{:?}", keys(&d));
    d.shot("13-effect-keyed");
}

#[test]
fn scripts_are_nodes_with_their_own_controls() {
    let Some(mut d) = Desk::new("scripts") else {
        return;
    };
    let a = exr(&d.dir, "sunset.exr", 0.0);
    d.import(&[a]);
    let file = d.dir.join("Split tone.dctl");
    let text = |more: &str| {
        format!(
            "DEFINE_UI_PARAMS(amount, Amount, DCTLUI_SLIDER_FLOAT, 0.5, 0.0, 1.0, 0.01)
DEFINE_UI_PARAMS(middle, Middle, DCTLUI_SLIDER_FLOAT, 0.4, 0.0, 1.0, 0.01)
DEFINE_UI_PARAMS(mode, Mode, DCTLUI_COMBO_BOX, 0, {{ SOFT, HARD }}, {{ Soft light, Hard light }})
DEFINE_UI_PARAMS(shade, Shadows, DCTLUI_COLOR_PICKER, 0.1, 0.4, 0.6)
DEFINE_UI_PARAMS(light, Highlights, DCTLUI_COLOR_PICKER, 0.9, 0.6, 0.3)
DEFINE_UI_PARAMS(flip, Swap both, DCTLUI_CHECK_BOX, 0)
{more}
__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, float p_R, float p_G, float p_B)
{{
    float y = p_R * 0.2f + p_G * 0.7f + p_B * 0.1f;
    float k = _clampf((y - middle) * (mode == HARD ? 20.0f : 4.0f) + 0.5f, 0.0f, 1.0f);
    float3 c = (flip ? light : shade) * (1.0f - k) + (flip ? shade : light) * k;
    float t = amount * 0.5f;
    return make_float3(p_R + (c.x - 0.5f) * t, p_G + (c.y - 0.5f) * t, p_B + (c.z - 0.5f) * t);
}}"
        )
    };
    std::fs::write(&file, text("")).unwrap();
    lock(&d.session).import_script(&file).unwrap();
    // Add, then what follows the entry that loads another one.
    d.click(1640.0, 49.0);
    d.shot("14-script-menu");
    d.click(1640.0, 66.0 + 24.0 * 7.5);
    d.settle();
    d.shot("15-script");
    let t = Target::clip(d.shell.app.clip.unwrap());
    let node = d.shell.app.node;
    let set = |d: &Desk| {
        let s = lock(&d.session);
        let g = &s.project().grade(t).unwrap().graph;
        g.node(node).unwrap().effect().unwrap().params.clone()
    };
    d.drag([147.0, 703.0], [200.0, 703.0]);
    let amount = set(&d)["amount"].as_f64().unwrap();
    assert!((0.55..1.0).contains(&amount), "{amount}");
    // Written anew, it is read again without losing that.
    let more = "DEFINE_UI_PARAMS(added, Added later, DCTLUI_CHECK_BOX, 1)";
    std::fs::write(&file, text(more)).unwrap();
    let count = |d: &Desk| {
        let s = lock(&d.session);
        s.luts().script("Split tone").unwrap().params.len()
    };
    d.click(527.0, 671.0);
    d.settle();
    d.shot("16-script-reloaded");
    assert_eq!(count(&d), 7);
    assert_eq!(set(&d)["amount"].as_f64().unwrap(), amount);
}

#[test]
#[cfg(all(feature = "ofx", target_os = "linux"))]
fn a_slow_plug_in_does_not_freeze_the_window() {
    use std::time::{Duration, Instant};
    let Some(mut d) = Desk::new("slow") else {
        return;
    };
    d.build_plugin(&["-DKEYER", "-DSLOW=2500"]);
    for f in 0..3 {
        exr(&d.dir, &format!("shot.{f:04}.exr"), 0.0);
    }
    let shot = d.dir.join("shot.####.exr");
    d.import(&[shot]);
    // It leaves only the left half of the picture.
    let t = Target::clip(d.shell.app.clip.unwrap());
    let half = serde_json::json!({"windows": [{
        "shape": {"kind": "linear", "softness": [0.0, 0.0, 0.0, 0.0]},
        "center": [0.25, 0.5], "size": [0.25, 1.0]
    }]});
    let right = |d: &Desk| {
        let [x, y] = at(0.8, 0.3).map(|v| v as usize);
        d.pixels()[y * SIZE[0] as usize + x]
    };
    let before = right(&d);
    {
        let mut s = lock(&d.session);
        s.set_params(t, 1, &half, None).unwrap();
        let fx = s.add_effect(t, None, "org.crispen.test.keyer").unwrap();
        s.edit_graph(t, |g| g.connect_key(Some(1), fx)).unwrap();
    }
    d.frame();
    // Shown without the effect at first, apart from rounding. Had the window waited for the
    // plug-in, it would be there. How long a frame takes says little on a busy machine.
    let now = right(&d);
    let near = (0..4).all(|c| now[c].abs_diff(before[c]) <= 2);
    assert!(near, "{now:?} {before:?}");
    d.shot("26-working");
    let wait_for = |d: &mut Desk, what: &str, done: &dyn Fn(&Desk) -> bool| {
        let end = Instant::now() + Duration::from_secs(60);
        while !done(d) {
            assert!(Instant::now() < end, "{what}");
            std::thread::sleep(Duration::from_millis(5));
            d.frame();
        }
    };
    wait_for(&mut d, "the effect never shows", &|d| {
        right(d)[..3].iter().all(|v| *v < 4)
    });
    // Playback waits for every frame instead of skipping them all.
    d.key(Key::Space, Mods::default());
    for frame in [1, 2] {
        wait_for(&mut d, "playback stands still", &|d| {
            d.shell.app.frame == frame
        });
    }
}

/// What an HDR screen would receive, checked against known light levels.
#[test]
fn hdr_pictures_reach_the_screen_at_their_own_brightness() {
    use crispen::core::color::{OutputTransform, ToneMap};
    use crispen_ui::gfx::HDR_FORMAT;
    let Some(mut d) = Desk::new("hdr") else {
        return;
    };
    // Four patches of linear light, 1.0 being 100 nits.
    let patches = [[0.1; 3], [1.0; 3], [6.0; 3], [3.0, 0.5, 0.2]];
    let px = (0..800 * 450).map(|i| {
        let [r, g, b] = patches[i % 800 / 200];
        [r, g, b, 1.0]
    });
    let path = d.dir.join("patches.exr");
    let space = ColorSpace::LINEAR_SRGB;
    let px = PixelBuffer::F32(px.collect());
    save(&path, StillFormat::Exr32, 800, 450, &px, space).unwrap();
    d.import(&[path]);
    let panel = d.pixels()[620 * SIZE[0] as usize + 300];

    d.target = screen(&d.ctx, HDR_FORMAT);
    d.shell.set_format(HDR_FORMAT);
    d.shell.app.hdr.on = true;
    let half = |b: &[u8]| {
        let h = u16::from_le_bytes([b[0], b[1]]) as u32;
        let (e, m) = ((h >> 10) & 31, (h & 1023) as f32 / 1024.0);
        let v = if e == 0 {
            m * 2f32.powi(-14)
        } else {
            (1.0 + m) * 2f32.powi(e as i32 - 15)
        };
        if h >> 15 == 1 { -v } else { v }
    };
    // In multiples of 80 nits, as scRGB defines it.
    for (output, unit) in [
        ("rec2100-pq", 100.0 / 80.0),
        ("rec2100-hlg", 100.0 / 80.0),
        ("p3-d65", 203.0 / 80.0),
    ] {
        let space: ColorSpace = output.parse().unwrap();
        lock(&d.session)
            .edit(None, |p| {
                p.color.output = OutputTransform {
                    space,
                    tone_map: ToneMap::None,
                    peak_nits: 1000.0,
                    gamut_compress: false,
                    gamut_limit: None,
                };
                Ok(())
            })
            .unwrap();
        d.settle();
        let screen = d.bytes(8);
        let read = |x: f32, y: f32| {
            let i = (y as usize * SIZE[0] as usize + x as usize) * 8;
            [0, 1, 2].map(|c| half(&screen[i + c * 2..]))
        };
        for (i, patch) in patches.iter().enumerate() {
            let [x, y] = at((i as f32 + 0.5) / 4.0, 0.5);
            let got = read(x, y);
            for c in 0..3 {
                // SDR stops at white; its saturated red is checked elsewhere.
                if unit > 2.0 && i > 1 {
                    continue;
                }
                let want = patch[c] * unit;
                let error = (got[c] - want).abs();
                assert!(
                    error < want * 0.02 + 0.004,
                    "{output} {i}: {got:?} not {patch:?} x {unit}"
                );
            }
        }
        // The interface keeps its own brightness, whatever the picture does.
        let ui = read(300.0, 620.0);
        let want = Transfer::Srgb.decode(panel[1] as f32 / 255.0) * 203.0 / 80.0;
        assert!((ui[1] - want).abs() < 0.01, "{ui:?} {want}");
    }
}

#[test]
fn a_color_chart_is_marked_with_four_clicks() {
    use crispen::core::chart::reference;
    use crispen::core::color::Gamut;
    let Some(mut d) = Desk::new("chart") else {
        return;
    };
    // The chart fills the picture, seen by a camera that is too warm.
    let patches = reference(Gamut::Rec709);
    let px = (0..960 * 540).map(|i| {
        let [r, g, b] = patches[i / 960 / 135 * 6 + i % 960 / 160].map(|v| v as f32);
        [r * 0.9, g * 0.6, b * 0.4, 1.0]
    });
    let path = d.dir.join("chart.exr");
    let px = PixelBuffer::F32(px.collect());
    save(
        &path,
        StillFormat::Exr32,
        960,
        540,
        &px,
        ColorSpace::LINEAR_SRGB,
    )
    .unwrap();
    d.import(&[path]);
    d.click(482.0, 671.0);
    for corner in [[0.003, 0.003], [0.997, 0.003], [0.997, 0.997]] {
        let [x, y] = at(corner[0], corner[1]);
        d.click(x, y);
    }
    d.shot("22-chart");
    assert_eq!(d.grade(), Corrector::default());
    let [x, y] = at(0.003, 0.997);
    d.click(x, y);
    d.shot("23-chart-matched");
    assert!(d.grade().color_space.is_some(), "the matrix is in the node");
    let [x, y] = at(0.58, 0.875);
    let [r, g, b, _] = d.pixels()[y as usize * SIZE[0] as usize + x as usize];
    assert!(
        r.abs_diff(g) < 5 && g.abs_diff(b) < 5,
        "grey is {r} {g} {b}"
    );
}

#[cfg(feature = "objects")]
#[test]
fn an_object_is_graded_alone_after_a_click() {
    use crispen::segment::{Candidate, GRID, Prompt, Segment, SegmentError, View};

    /// Takes a tenth of the picture around the first point for the object.
    struct Nearby;
    impl Segment for Nearby {
        fn view(
            &self,
            _: usize,
            _: &(dyn Fn(usize, usize) -> [f32; 3] + Sync),
        ) -> Result<View, SegmentError> {
            Ok(View::Here(Vec::new()))
        }
        fn outlines(&self, _: &View, p: &Prompt) -> Result<Vec<Candidate>, SegmentError> {
            let near = |i: usize, c: f32| ((i as f32 + 0.5) / GRID as f32 - c).abs() < 0.05;
            let [x, y] = p.points[0];
            let inside = |i| near(i % GRID, x) && near(i / GRID, y);
            Ok(vec![Candidate {
                outline: (0..GRID * GRID).map(|i| inside(i) as u8 as f32).collect(),
                score: 1.0,
            }])
        }
    }

    let Some(mut d) = Desk::new("object") else {
        return;
    };
    {
        let mut s = lock(&d.session);
        *s = std::mem::take(&mut *s).with_object_model(Arc::new(Nearby));
    }
    let dir = d.dir.clone();
    d.import(&[exr(&dir, "a.exr", 0.0)]);
    d.shell.app.secondary = 5;
    d.settle();
    d.shot("24-object");
    let before = d.pixels();
    // "Click object", then the sphere.
    d.click(712.0, 671.0);
    let [x, y] = at(0.31, 0.52);
    d.click(x, y);
    let job = lock(&d.session).object_jobs()[0].clone();
    job.wait(std::time::Duration::from_secs(20));
    let (s, app) = (d.session.clone(), &d.shell.app);
    let t = Target::clip(app.clip.unwrap());
    let brighter = serde_json::json!({"primaries": {"offset": {"master": 0.2}}});
    lock(&s).set_params(t, app.node, &brighter, None).unwrap();
    d.settle();
    d.shot("25-object-selected");
    let after = d.pixels();
    let changed = |u: f32, v: f32| {
        let [x, y] = at(u, v);
        let i = y as usize * SIZE[0] as usize + x as usize;
        before[i][0].abs_diff(after[i][0]) > 10
    };
    assert!(changed(0.32, 0.53));
    assert!(!changed(0.5, 0.52) && !changed(0.31, 0.75));
    assert_eq!(d.grade().object.points.len(), 1);
    assert!(!d.grade().object.hair);
    // "Hair" keeps the object.
    d.click(1171.0, 671.0);
    d.settle();
    d.shot("25-object-hair");
    let object = d.grade().object;
    assert!(object.hair && object.points.len() == 1);
    // "Better" finds the same one again.
    d.click(1079.0, 671.0);
    d.settle();
    let jobs = lock(&d.session).object_jobs().len();
    let again = d.grade().object;
    assert!(again.better && again.points == object.points && again.mask != object.mask);
    assert_eq!(jobs, 2);
    d.key(Key::Char('z'), ctrl());
    assert_eq!(d.grade().object, object);
}

#[cfg(feature = "objects")]
#[test]
fn depth_is_found_and_a_light_is_dragged() {
    use crispen::core::grade::LightKind;
    use crispen::segment::{DEPTH_GRID, SeeDepth, SegmentError};

    /// The right side is near.
    struct Slope;
    impl SeeDepth for Slope {
        fn side(&self) -> usize {
            100
        }

        fn depth(
            &self,
            _: usize,
            _: &(dyn Fn(usize, usize) -> [f32; 3] + Sync),
        ) -> Result<Vec<f32>, SegmentError> {
            Ok((0..DEPTH_GRID * DEPTH_GRID)
                .map(|i| (i % DEPTH_GRID) as f32)
                .collect())
        }
    }

    let Some(mut d) = Desk::new("depth") else {
        return;
    };
    {
        let mut s = lock(&d.session);
        *s = std::mem::take(&mut *s).with_depth_model(Arc::new(Slope));
    }
    let dir = d.dir.clone();
    d.import(&[exr(&dir, "a.exr", 0.0)]);
    d.shell.app.secondary = 10;
    d.settle();
    // "Find on frame".
    d.click(727.0, 671.0);
    let job = lock(&d.session).object_jobs()[0].clone();
    job.wait(std::time::Duration::from_secs(20));
    d.settle();
    let before = d.pixels();
    let (s, t) = (d.session.clone(), Target::clip(d.shell.app.clip.unwrap()));
    let light = serde_json::json!({"relight": {
        "enabled": true, "kind": "lamp", "position": [0.3, 0.3], "ambient": 0.2, "strength": 2.0
    }});
    lock(&s).set_params(t, 1, &light, None).unwrap();
    d.settle();
    d.shot("26-relight");
    let after = d.pixels();
    let [x, y] = at(0.9, 0.8);
    let i = y as usize * SIZE[0] as usize + x as usize;
    assert!(
        after[i][0] + 10 < before[i][0],
        "far from the lamp is darker"
    );
    let [from, to] = [at(0.3, 0.3), at(0.6, 0.4)];
    d.drag(from, to);
    let l = d.grade().relight;
    assert_eq!(l.kind, LightKind::Lamp);
    assert!(
        (l.position[0] - 0.6).abs() < 0.02 && (l.position[1] - 0.4).abs() < 0.02,
        "{:?}",
        l.position
    );
}

/// Three boxes on a floor.
fn boxes(dir: &std::path::Path) -> PathBuf {
    use serde_json::json;
    let mut bytes: Vec<u8> = Vec::new();
    // Faces do not share corners, so that they stay flat.
    for axis in 0..3 {
        for side in [-0.5f32, 0.5] {
            let mut face = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
            if side < 0.0 {
                face.reverse();
            }
            for i in [0, 1, 2, 0, 2, 3] {
                let mut p = [0.0; 3];
                p[axis] = side;
                (p[(axis + 1) % 3], p[(axis + 2) % 3]) = (face[i][0], face[i][1]);
                bytes.extend(p.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
    }
    std::fs::write(dir.join("box.bin"), &bytes).unwrap();
    let paint = |rgb: [f32; 3]| {
        json!({"pbrMetallicRoughness": {
            "baseColorFactor": [rgb[0], rgb[1], rgb[2], 1.0],
            "metallicFactor": 0.0, "roughnessFactor": 0.5}})
    };
    let mesh = |m: u32| json!({"primitives": [{"attributes": {"POSITION": 0}, "material": m}]});
    let file = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3]}],
        "nodes": [
            {"name": "Floor", "mesh": 0, "translation": [0.0, -0.55, 0.0], "scale": [6.0, 0.1, 4.0]},
            {"name": "Red box", "mesh": 1, "translation": [-1.4, 0.0, 0.0]},
            {"name": "Green box", "mesh": 2},
            {"name": "Blue box", "mesh": 3, "translation": [1.4, 0.0, 0.0]},
        ],
        "meshes": [mesh(0), mesh(1), mesh(2), mesh(3)],
        "materials": [paint([0.4; 3]), paint([0.6, 0.05, 0.04]), paint([0.05, 0.4, 0.08]),
            paint([0.04, 0.1, 0.6])],
        "buffers": [{"uri": "box.bin", "byteLength": bytes.len()}],
        "bufferViews": [{"buffer": 0, "byteLength": bytes.len()}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 36, "type": "VEC3",
            "min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]}],
    });
    let path = dir.join("boxes.gltf");
    std::fs::write(&path, file.to_string()).unwrap();
    path
}

#[test]
fn a_scene_is_explored_and_its_objects_graded() {
    use crispen::Scope;
    use crispen::scene3d::{Orbit, SceneCamera};
    let Some(mut d) = Desk::new("boxes") else {
        return;
    };
    let path = std::env::var_os("CRISPEN_SCENE").map_or_else(|| boxes(&d.dir), PathBuf::from);
    d.import(&[path]);
    d.shot("08-scene");
    let orbit = |d: &Desk| -> Orbit {
        let s = lock(&d.session);
        let settings = s.project().clips[0].scene.clone().unwrap();
        let SceneCamera::Orbit(o) = settings.camera else {
            panic!("a free camera");
        };
        o
    };
    // The middle of the picture shows the box in the middle.
    let middle = [735.0, 290.0];
    let start = orbit(&d);
    d.drag(middle, [835.0, 290.0]);
    let turned = orbit(&d);
    assert!(turned.yaw < start.yaw - 10.0, "{turned:?}");
    assert_eq!(turned.target, start.target);
    d.input.wheel = 3.0;
    d.frame();
    assert!(orbit(&d).distance < start.distance * 0.8);
    d.key(Key::Char('z'), ctrl());
    d.key(Key::Char('z'), ctrl());
    d.settle();
    assert_eq!(orbit(&d), start);

    d.click(middle[0], middle[1]);
    d.settle();
    d.shot("08-scene-selected");
    // Both ways to grade it are buttons of the panel.
    d.click(60.0, 284.0);
    d.settle();
    assert_eq!(d.shell.app.scope, Scope::Clip);
    let c = d.grade();
    assert_eq!(c.matte.layer, "Green box");
    let node = d.shell.app.node;
    d.click(60.0, 284.0);
    d.settle();
    assert_eq!(d.shell.app.node, node, "the node is used again");
    d.click(172.0, 284.0);
    d.settle();
    let green = lock(&d.session)
        .scene(1)
        .unwrap()
        .named("Green box")
        .unwrap()
        .id;
    assert_eq!(d.shell.app.scope, Scope::Textures(green));
    let t = Target {
        clip: 1,
        scope: d.shell.app.scope,
    };
    lock(&d.session)
        .edit_node(t, 1, None, |c| c.primaries.hue = 120.0)
        .unwrap();
    d.shot("08-scene-textures");
}

#[test]
fn objects_of_a_render_are_picked_in_the_viewer() {
    use crispen::core::Image;
    use crispen::{LiveColor, LiveObjects, LivePicture};
    let Some(mut d) = Desk::new("render") else {
        return;
    };
    let path = std::env::var_os("CRISPEN_RENDER").map_or_else(
        || {
            let (width, height, pixels) = scene(0.0);
            let half = |i: u32| if i % width < width / 2 { 1 } else { 2 };
            let numbers = (0..width * height).map(half).collect();
            let color = Image {
                width,
                height,
                pixels,
            };
            let picture = LivePicture {
                color: LiveColor::Image(Arc::new(color)),
                space: ColorSpace::LINEAR_SRGB,
                objects: Some(LiveObjects {
                    numbers,
                    samples: 1,
                    names: vec![(1, "West".into()), (2, "East".into())],
                }),
            };
            lock(&d.session).set_live("render", picture).unwrap()
        },
        PathBuf::from,
    );
    d.import(&[path]);
    d.click(1101.0, 635.0);
    d.click(784.0, 833.0);
    d.shot("09-render-picking");
    d.click(830.0, 250.0);
    d.settle();
    let matte = d.grade().matte;
    assert!(matte.is_active());
    if std::env::var_os("CRISPEN_RENDER").is_none() {
        assert_eq!(matte.layer, "East");
    }
    let t = Target::clip(1);
    let node = d.shell.app.node;
    lock(&d.session)
        .edit_node(t, node, None, |c| c.primaries.hue = 150.0)
        .unwrap();
    d.shot("09-render-graded");
}

#[test]
fn a_film_is_split_at_its_cuts_and_exported_for_hdr10() {
    let Some(mut d) = Desk::new("cuts") else {
        return;
    };
    // After 5 frames everything is upside down.
    let files: Vec<_> = (1..=10)
        .map(|i| {
            let (w, h, mut px) = scene(0.0);
            if i > 5 {
                px.reverse();
            }
            let path = d.dir.join(format!("film.{i:04}.exr"));
            let px = PixelBuffer::F32(px);
            save(
                &path,
                StillFormat::Exr16,
                w,
                h,
                &px,
                ColorSpace::LINEAR_SRGB,
            )
            .unwrap();
            path
        })
        .collect();
    d.import(&files);
    {
        let mut s = lock(&d.session);
        s.edit(None, |p| {
            p.color.output.space = "rec2100-pq".parse().unwrap();
            Ok::<_, crispen::Error>(())
        })
        .unwrap();
    }
    d.shell.app.left_tab = 3;
    d.settle();
    // "Split at every cut" is the sixth entry.
    d.input.mouse = [55.0, 570.0];
    d.frame();
    d.button(1, true);
    d.button(1, false);
    d.shot("42-clip-menu");
    d.click(120.0, 708.0);
    (0..12).for_each(|_| d.frame());
    d.shot("43-split");
    let ranges: Vec<_> = {
        let s = lock(&d.session);
        s.project().clips.iter().map(|c| c.range).collect()
    };
    assert_eq!(ranges, [Some([0, 4]), Some([5, 9])]);

    if !crispen::io::ffmpeg_available() {
        return;
    }
    d.click(17.0, 339.0);
    let out = d.dir.join("out.mov");
    let s = d.session.clone();
    d.shell
        .app
        .use_files(&mut lock(&s), Ask::ExportClip, std::slice::from_ref(&out))
        .unwrap();
    let job = lock(&s).exports()[0].clone();
    while job.status().state == crispen::JobState::Running {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(job.status().state, crispen::JobState::Done);
    assert!(job.status().light.unwrap().max_cll > 100);
    d.shot("44-hdr10");
}

#[test]
fn every_control_is_reached_in_a_small_window() {
    let Some(mut d) = Desk::new("small") else {
        return;
    };
    let file = exr(&d.dir, "day.exr", 0.0);
    d.import(&[file]);
    // About 1235 by 720 points, close to the least that the window can have.
    d.scale = 1.36;
    d.settle();
    // The tabs without a place are in a menu.
    d.click(855.0, 434.0);
    d.shot("39-small-tabs");
    d.click(855.0, 490.0);
    assert_eq!(d.shell.app.secondary, 8);
    // The last buttons of the qualifier are below the edge.
    d.shell.app.secondary = 3;
    d.settle();
    let green = [760.0, 695.0];
    d.click(green[0], green[1]);
    assert_eq!(d.grade().despill.amount, 0.0);
    d.input.wheel = -20.0;
    d.settle();
    d.shot("39b-small-scrolled");
    d.click(green[0], green[1]);
    assert_eq!(d.grade().despill.amount, 1.0);
}

#[test]
fn the_left_lists_scroll_in_a_small_window() {
    let Some(mut d) = Desk::new("left") else {
        return;
    };
    let path = boxes(&d.dir);
    d.import(&[path]);
    d.scale = 1.36;
    for (tab, name) in [(2, "color"), (3, "export"), (4, "scene")] {
        d.shell.app.left_tab = tab;
        d.settle();
        d.input.mouse = [100.0, 200.0];
        d.input.wheel = -20.0;
        d.settle();
        d.shot(&format!("40-left-{name}"));
    }
    // The last object of the scene is chosen and graded.
    d.click(60.0, 312.0);
    d.click(60.0, 187.0);
    d.settle();
    assert_eq!(d.grade().matte.layer, "Blue box");
    // The switch for colors that the output cannot show.
    d.shell.app.left_tab = 2;
    d.settle();
    let compress = |d: &Desk| lock(&d.session).project().color.output.gamut_compress;
    let before = compress(&d);
    d.click(18.0, 270.0);
    assert_ne!(compress(&d), before);
}
