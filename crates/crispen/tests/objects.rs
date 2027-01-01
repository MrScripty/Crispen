//! Selecting and following objects, with a stand-in for the trained model.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use crispen::core::grade::{Corrector, ObjectPoint};
use crispen::core::{ColorSpace, Image};
use crispen::io::{PixelBuffer, StillFormat, save};
use crispen::segment::{
    Candidate, DEPTH_GRID, FACE_SIDE, Face, FacePart, FindFaces, GRID, Looks, Prompt, SIDE,
    SeeDepth, Segment, SegmentError, View,
};
use crispen::*;
use serde_json::json;

/// Outlines whatever has the color at the first point, and can tell what places look like
/// if it is asked to.
struct ByColor {
    looks: bool,
}

impl Segment for ByColor {
    fn view(
        &self,
        _: usize,
        pixel: &(dyn Fn(usize, usize) -> [f32; 3] + Sync),
    ) -> std::result::Result<View, SegmentError> {
        let step = SIDE / GRID;
        let cell = |i: usize| pixel(i % GRID * step + step / 2, i / GRID * step + step / 2);
        Ok(View::Here((0..GRID * GRID).flat_map(cell).collect()))
    }

    fn outlines(
        &self,
        view: &View,
        prompt: &Prompt,
    ) -> std::result::Result<Vec<Candidate>, SegmentError> {
        let cells = view.here().unwrap().as_chunks::<3>().0;
        let [x, y] = prompt.points[0].map(|v| (v * GRID as f32) as usize);
        let c = cells[y * GRID + x];
        let alike = |p: &[f32; 3]| (0..3).all(|i| (p[i] - c[i]).abs() < 0.1);
        Ok(vec![Candidate {
            outline: cells.iter().map(|p| alike(p) as u8 as f32).collect(),
            score: 0.9,
        }])
    }

    fn looks(&self, view: &View) -> Option<Looks> {
        const PLACES: usize = 64;
        let step = GRID / PLACES;
        let cells = view.here().unwrap().as_chunks::<3>().0;
        let cell = |i: usize| cells[i / PLACES * step * GRID + i % PLACES * step];
        let places = (0..PLACES * PLACES).flat_map(cell).collect();
        self.looks.then(|| Looks::new(PLACES, places)).flatten()
    }
}

const FRAMES: u32 = 8;
/// The ball is hidden from here on.
const GONE: u32 = 6;

struct Scene {
    folder: PathBuf,
}

impl Scene {
    /// A red ball crossing a textured grey wall.
    fn new(name: &str) -> Self {
        Self::paint(name, FRAMES, |n, x, y| {
            ball(n, x, y).then_some([0.7, 0.2, 0.2])
        })
    }

    /// Things in front of the wall, as their color at a place of a frame.
    fn paint(name: &str, frames: u32, thing: impl Fn(u32, f32, f32) -> Option<[f32; 3]>) -> Self {
        let folder =
            std::env::temp_dir().join(format!("crispen-objects-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (w, h) = (320, 180);
        for n in 0..frames {
            let px = (0..w * h).map(|i| {
                let (x, y) = (i % w, i / w);
                let t = 0.04 * ((x / 7 * 5 + y / 5 * 3) % 4) as f32;
                let c = match thing(n, x as f32 + 0.5, y as f32 + 0.5) {
                    Some([r, g, b]) => [r + t * 0.5, g, b],
                    None => [0.4 + t * 0.5; 3],
                };
                let [r, g, b] = c.map(|v: f32| (v * 65535.0) as u16);
                [r, g, b, u16::MAX]
            });
            let px = PixelBuffer::U16(px.collect());
            let path = folder.join(format!("src.{n:04}.png"));
            save(&path, StillFormat::Png16, w, h, &px, ColorSpace::SRGB).unwrap();
        }
        Self { folder }
    }

    fn open(&self) -> (Session, Target) {
        self.open_with(ByColor { looks: false })
    }

    fn open_with(&self, model: ByColor) -> (Session, Target) {
        let mut s = Session::new().with_object_model(Arc::new(model));
        let clip = s.import(&self.folder.join("src.####.png"), None).unwrap();
        (s, Target::clip(clip))
    }
}

impl Drop for Scene {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

fn ball(frame: u32, x: f32, y: f32) -> bool {
    frame < GONE && (x - 80.0 - 12.0 * frame as f32).hypot(y - 90.0) < 30.0
}

fn click(x: f32, y: f32) -> [ObjectPoint; 1] {
    [ObjectPoint {
        x,
        y,
        exclude: false,
    }]
}

fn finish(job: Arc<ObjectJob>) -> ObjectStatus {
    let status = job.wait(Duration::from_secs(60));
    assert_eq!(status.state, JobState::Done);
    status
}

fn matte(s: &mut Session, t: Target, frame: u32) -> Arc<Image> {
    let (scope, node) = (t.scope, 1);
    let o = FrameOptions::default().view(FrameView::Matte { scope, node });
    let f = s.render(t.clip, frame, &o).unwrap();
    s.read(&f).unwrap()
}

/// Part of the ball's area that the matte gets wrong.
fn error(m: &Image, inside: impl Fn(f32, f32) -> bool) -> f32 {
    let (mut wrong, mut area) = (0.0, 0.0);
    for y in 0..m.height {
        for x in 0..m.width {
            let want = inside(x as f32 + 0.5, y as f32 + 0.5) as u8 as f32;
            wrong += (m.at(x, y)[0] - want).abs();
            area += want;
        }
    }
    wrong / area
}

#[test]
fn an_object_is_selected_followed_and_saved() {
    let scene = Scene::new("follow");
    let (mut s, t) = scene.open();
    let node = 1;
    finish(
        s.select_object(t, node, 0, &click(0.25, 0.5), false)
            .unwrap(),
    );
    assert!(error(&matte(&mut s, t, 0), |x, y| ball(0, x, y)) < 0.05);
    // Not followed yet, so other frames are left alone.
    assert!(matte(&mut s, t, 1).pixels.iter().all(|p| p[0] == 0.0));

    let status = finish(s.track_object(t, node, 0, FRAMES - 1).unwrap());
    assert!(status.lost);
    assert_eq!((status.reached, status.done), (GONE - 1, GONE - 1));
    let mask = |s: &Session| {
        let g = &s.project().grade(t).unwrap().graph;
        g.corrector(node).unwrap().object.mask.clone()
    };
    assert_eq!(s.masks().frames(t.clip, &mask(&s)), [[0, GONE - 1]]);
    for f in 1..GONE {
        let e = error(&matte(&mut s, t, f), |x, y| ball(f, x, y));
        assert!(e < 0.05, "frame {f}: {e}");
    }

    let file = scene.folder.join("project.json");
    s.save(&file).unwrap();
    assert!(!s.is_modified());
    let mut again = Session::new();
    again.open(&file).unwrap();
    assert_eq!(*matte(&mut again, t, 3), *matte(&mut s, t, 3));

    // Undo returns to the outlines from before.
    assert!(s.undo());
    assert_eq!(s.masks().frames(t.clip, &mask(&s)), [[0, 0]]);
    assert!(s.undo());
    assert_eq!(mask(&s), "");

    // A damaged outline is reported instead of rendered.
    let text = std::fs::read_to_string(&file).unwrap();
    let at = text.find("\"frames\"").unwrap();
    let start = at + text[at..].find("\"0\": \"").unwrap() + 6;
    std::fs::write(&file, format!("{}AAAA{}", &text[..start], &text[start..])).unwrap();
    let e = again.open(&file).unwrap_err().to_string();
    assert!(e.contains("is damaged"), "{e}");
}

#[test]
fn an_object_is_found_again_after_it_was_out_of_sight() {
    // The ball is away on frames 8 to 11 and returns in another place. A green one
    // rolls by all the time.
    let red = |n: u32, x: f32, y: f32| {
        let at = match n {
            0..8 => 60.0 + 6.0 * n as f32,
            12.. => 220.0,
            _ => return false,
        };
        (x - at).hypot(y - 90.0) < 30.0
    };
    let scene = Scene::paint("return", 18, |n, x, y| {
        let green = (x - 20.0 - 16.0 * n as f32).hypot(y - 150.0) < 20.0;
        let colors = [(red(n, x, y), [0.7, 0.2, 0.2]), (green, [0.2, 0.6, 0.2])];
        colors.into_iter().find_map(|(is, c)| is.then_some(c))
    });
    let (mut s, t) = scene.open_with(ByColor { looks: true });
    finish(
        s.select_object(t, 1, 0, &click(60.0 / 320.0, 0.5), false)
            .unwrap(),
    );
    let status = finish(s.track_object(t, 1, 0, 17).unwrap());
    assert_eq!((status.lost, status.missed), (false, 0));
    assert_eq!((status.done, status.reached), (17, 17));
    for f in 0..18 {
        let m = matte(&mut s, t, f);
        if (8..12).contains(&f) {
            assert!(m.pixels.iter().all(|p| p[0] == 0.0), "frame {f}");
        } else {
            let e = error(&m, |x, y| red(f, x, y));
            assert!(e < 0.05, "frame {f}: {e}");
        }
    }
    let e = s.track_object(t, 1, 9, 17).err().unwrap().to_string();
    assert!(e.contains("out of sight"), "{e}");

    // Where it does not return, the outlines end.
    finish(s.track_object(t, 1, 0, 11).unwrap());
    let status = finish(s.track_object(t, 1, 7, 11).unwrap());
    assert_eq!((status.lost, status.missed), (true, 4));
    assert_eq!(status.reached, 7);
}

/// With the real network and its memory, on the graphics card.
#[cfg(feature = "gpu")]
#[test]
fn the_same_ball_is_found_again_among_others() {
    let Some(folder) = std::env::var_os("CRISPEN_MODELS").map(PathBuf::from) else {
        eprintln!("skipped: CRISPEN_MODELS is not set");
        return;
    };
    if !folder.join("sam2.1_small/model.safetensors").exists() {
        eprintln!("skipped: the file for the memory is not there");
        return;
    }
    let real = |c: gpu::Context| c.adapter.get_info().device_type != gpu::wgpu::DeviceType::Cpu;
    if !gpu::Context::headless().is_ok_and(real) {
        eprintln!("skipped: there is no graphics card");
        return;
    }
    // Red with a white stripe. One with a blue stripe is there all the time.
    let red = |n: u32, x: f32, y: f32| {
        let at = match n {
            0..5 => 60.0 + 6.0 * n as f32,
            9.. => 250.0,
            _ => return None,
        };
        ((x - at).hypot(y - 60.0) < 30.0).then_some((y - 60.0).abs() < 6.0)
    };
    let scene = Scene::paint("memory", 14, |n, x, y| {
        let other = ((x - 150.0).hypot(y - 130.0) < 30.0).then_some((y - 130.0).abs() < 6.0);
        let stripe = red(n, x, y).map(|s| (s, [0.9; 3]));
        let (stripe, color) = stripe.or(other.map(|s| (s, [0.1, 0.2, 0.8])))?;
        Some(if stripe { color } else { [0.7, 0.2, 0.2] })
    });
    let mut s = Session::new();
    let clip = s.import(&scene.folder.join("src.####.png"), None).unwrap();
    let t = Target::clip(clip);
    let on = |y: f32| click(60.0 / 320.0, y / 180.0)[0];
    let at = [on(60.0), on(40.0), on(80.0)];
    for better in [false, true] {
        if better && !folder.join("sam2.1_large/model.safetensors").exists() {
            eprintln!("skipped: the larger network is not there");
            continue;
        }
        let set = |c: &mut Corrector| c.object.better = better;
        s.edit_node(t, 1, None, set).unwrap();
        finish(s.select_object(t, 1, 0, &at, false).unwrap());
        let status = finish(s.track_object(t, 1, 0, 13).unwrap());
        assert_eq!((status.lost, status.missed), (false, 0));
        for f in 0..14 {
            let m = matte(&mut s, t, f);
            if (5..9).contains(&f) {
                assert!(m.pixels.iter().all(|p| p[0] == 0.0), "{better}, frame {f}");
            } else {
                let e = error(&m, |x, y| red(f, x, y).is_some());
                assert!(e < 0.15, "{better}, frame {f}: {e}");
            }
        }
    }
}

#[test]
fn points_are_on_the_framed_picture_and_refine_a_selection() {
    let scene = Scene::new("points");
    let (mut s, t) = scene.open();
    let sizing = json!({"pan": 0.25, "zoom": 1.0, "flip_x": false});
    s.edit(None, |p| {
        p.clip_mut(t.clip)?.sizing = serde_json::from_value(sizing).unwrap();
        Ok(())
    })
    .unwrap();
    // The ball is a quarter of the width further to the right now.
    finish(s.select_object(t, 1, 0, &click(0.5, 0.5), false).unwrap());
    let shifted = |x: f32, y: f32| ball(0, x - 80.0, y);
    assert!(error(&matte(&mut s, t, 0), shifted) < 0.05);

    // Adding a point on the wall covers both.
    finish(s.select_object(t, 1, 0, &click(0.8, 0.2), true).unwrap());
    let object = |s: &Session| {
        let g = &s.project().grade(t).unwrap().graph;
        g.corrector(1).unwrap().object.clone()
    };
    assert_eq!(object(&s).points.len(), 2);
    assert!(matte(&mut s, t, 0).at(260, 30)[0] > 0.9);
    // A correction on another frame keeps the first frame's outline.
    finish(s.select_object(t, 1, 4, &click(0.65, 0.5), true).unwrap());
    assert_eq!(object(&s).points.len(), 1);
    let id = object(&s).mask;
    assert_eq!(s.masks().frames(t.clip, &id), [[0, 0], [4, 4]]);

    for (points, why) in [
        (click(0.1, 0.5), "outside"),
        (click(f32::NAN, 0.5), "outside"),
    ] {
        let e = s.select_object(t, 1, 0, &points, false).err().unwrap();
        assert!(e.to_string().contains(why), "{e}");
    }
    let mut off = click(0.5, 0.5);
    off[0].exclude = true;
    assert!(s.select_object(t, 1, 0, &off, false).is_err());
    assert!(
        s.select_object(t, 1, FRAMES, &click(0.5, 0.5), false)
            .is_err()
    );
    assert!(s.track_object(t, 1, 2, 4).is_err(), "no outline at frame 2");
    assert_eq!(object(&s).mask, id, "refused requests change nothing");
}

/// Red is near, on a scale that jumps from picture to picture.
struct ByRed;

impl SeeDepth for ByRed {
    fn side(&self) -> usize {
        100
    }

    fn depth(
        &self,
        _: usize,
        pixel: &(dyn Fn(usize, usize) -> [f32; 3] + Sync),
    ) -> std::result::Result<Vec<f32>, SegmentError> {
        let at = |i: usize| (i as f32 + 0.5) * 100.0 / DEPTH_GRID as f32;
        let near = |i: usize| {
            let [r, g, _] = pixel(at(i % DEPTH_GRID) as usize, at(i / DEPTH_GRID) as usize);
            5.0 + 3.0 * (r - g)
        };
        Ok((0..DEPTH_GRID * DEPTH_GRID).map(near).collect())
    }
}

#[test]
fn depth_belongs_to_the_media_and_is_saved() {
    let scene = Scene::new("depth");
    let (s, t) = scene.open();
    let mut s = s.with_depth_model(Arc::new(ByRed));
    assert!(s.find_depth(t.clip, 0, FRAMES).is_err());
    assert!(s.find_depth(t.clip, 3, 2).is_err());
    let status = finish(s.find_depth(t.clip, 1, 4).unwrap());
    assert_eq!((status.search, status.done), (Search::Depth, 4));
    let file = s.project().clip(t.clip).unwrap().path.clone();
    assert_eq!(s.masks().depth_frames(&file), [[1, 4]]);
    s.set_params(t, 1, &json!({"depth": {"enabled": true}}), None)
        .unwrap();
    for f in 1..=4 {
        let e = error(&matte(&mut s, t, f), |x, y| ball(f, x, y));
        assert!(e < 0.12, "frame {f}: {e}");
    }
    let empty = |m: &Image| m.pixels.iter().all(|p| p[0] == 0.0);
    assert!(empty(&matte(&mut s, t, 0)), "unknown depth selects nothing");

    // Another clip of the same file has it too, and so does the saved project.
    let twin = Target::clip(s.import(&file, None).unwrap());
    s.set_params(twin, 1, &json!({"depth": {"enabled": true}}), None)
        .unwrap();
    assert!(!empty(&matte(&mut s, twin, 2)));
    let saved = scene.folder.join("p.crispen");
    s.save(&saved).unwrap();
    let mut again = Session::new();
    again.open(&saved).unwrap();
    assert_eq!(again.masks().depth_frames(&file), [[1, 4]]);
    s.clear_depth(t.clip).unwrap();
    assert!(empty(&matte(&mut s, twin, 2)));
}

/// Takes the ball for a face, but looks away the fourth and fifth time.
#[derive(Default)]
struct RedFaced(AtomicU32);

impl FindFaces for RedFaced {
    fn faces(
        &self,
        pixel: &dyn Fn(usize, usize) -> [f32; 3],
    ) -> std::result::Result<Vec<Face>, SegmentError> {
        let red = (0..FACE_SIDE * FACE_SIDE)
            .map(|i| (i % FACE_SIDE, i / FACE_SIDE))
            .filter(|(x, y)| {
                let [r, g, _] = pixel(*x, *y);
                r - g > 0.3
            });
        let [mut l, mut t, mut r, mut b] = [f32::MAX, f32::MAX, 0.0, 0.0];
        for (x, y) in red {
            let (x, y) = (x as f32, y as f32);
            (l, t, r, b) = (l.min(x), t.min(y), r.max(x + 1.0), b.max(y + 1.0));
        }
        let looks_away = [3, 4].contains(&self.0.fetch_add(1, Ordering::Relaxed));
        if l > r || looks_away {
            return Ok(Vec::new());
        }
        let (x, y, u) = ((l + r) * 0.5, (t + b) * 0.5, (b - t) * 0.5 / 1.3);
        let (eyes, mouth) = (y - 0.3 * u, y + 0.7 * u);
        Ok(vec![Face {
            score: 0.9,
            area: [l, t, r, b],
            marks: [
                [x - 0.5 * u, eyes],
                [x + 0.5 * u, eyes],
                [x, y + 0.2 * u],
                [x - 0.4 * u, mouth],
                [x + 0.4 * u, mouth],
            ],
        }])
    }
}

#[test]
fn a_face_is_followed_also_where_it_is_missed() {
    let scene = Scene::new("face");
    let (s, t) = scene.open();
    let mut s = s.with_face_model(Arc::new(RedFaced::default()));
    let all = [0, FRAMES - 1];
    let mut select = |part, at, place| s.select_face(t, 1, part, at, place, all);
    assert!(select(FacePart::Face, FRAMES, None).is_err());
    assert!(select(FacePart::Face, 0, Some([1.5, 0.5])).is_err());
    // Frame 2 is the one missed.
    let status = finish(select(FacePart::Face, 0, None).unwrap());
    assert_eq!((status.done, status.lost), (GONE, false));
    for f in 0..GONE {
        let e = error(&matte(&mut s, t, f), |x, y| ball(f, x, y));
        assert!(e < 0.15, "frame {f}: {e}");
    }
    let mask = s.project().grade(t).unwrap().graph.corrector(1).unwrap();
    let mask = mask.object.mask.clone();
    assert_eq!(s.masks().frames(t.clip, &mask), [[0, GONE - 1]]);

    // Both ways from the middle, at a place; and there is nobody in the corner.
    let place = Some([128.0 / 320.0, 0.5]);
    let status = finish(s.select_face(t, 1, FacePart::Skin, 4, place, all).unwrap());
    assert_eq!(status.done, GONE);
    let skin = matte(&mut s, t, 0);
    assert!(skin.at(80, 90)[0] > 0.9 && skin.at(70, 85)[0] < 0.1);

    // Several parts in one step, each in a node of its own.
    let parts = [FacePart::Skin, FacePart::Eyes, FacePart::Cheeks];
    assert!(s.retouch_face(t, 0, None, [0, 0], &[]).is_err());
    let (job, nodes) = s.retouch_face(t, 0, None, [0, 0], &parts).unwrap();
    assert_eq!(finish(job).done, 1);
    let graph = &s.project().grade(t).unwrap().graph;
    let masks = nodes
        .iter()
        .map(|n| &graph.corrector(*n).unwrap().object.mask);
    let masks: Vec<_> = masks.cloned().collect();
    assert_eq!(graph.node(nodes[2]).unwrap().label, "Cheeks");
    assert!(masks.iter().all(|m| s.masks().get(t.clip, m, 0).is_some()));
    assert!(s.undo());
    assert_eq!(s.project().grade(t).unwrap().graph.nodes.len(), 1);

    let nobody = s.select_face(t, 1, FacePart::Eyes, 0, Some([0.98, 0.02]), all);
    let status = nobody.unwrap().wait(Duration::from_secs(60));
    assert!(
        matches!(status.state, JobState::Failed { .. }),
        "{status:?}"
    );
}
