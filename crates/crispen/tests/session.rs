//! The library's workflow, on whichever device this machine offers.

use std::path::PathBuf;
use std::time::Duration;

use crispen::core::cdl::Cdl;
use crispen::core::grade::*;
use crispen::core::{ColorSpace, Image, Lut, OutputTransform, Steadiness};
use crispen::io::{Media, PixelBuffer, RawSettings, StillFormat, VideoFormat, save};
use crispen::*;
use serde_json::json;

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("crispen-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    /// A numbered 16-bit sequence and its pattern.
    fn sequence(&self, frames: u32, f: impl Fn(u32, u32, u32) -> [f32; 3]) -> PathBuf {
        let (w, h) = (320, 180);
        for n in 0..frames {
            let px = (0..w * h)
                .map(|i| {
                    let [r, g, b] =
                        f(n, i % w, i / w).map(|v| (v.clamp(0.0, 1.0) * 65535.0) as u16);
                    [r, g, b, u16::MAX]
                })
                .collect();
            let path = self.0.join(format!("src.{n:04}.png"));
            save(
                &path,
                StillFormat::Png16,
                w,
                h,
                &PixelBuffer::U16(px),
                ColorSpace::SRGB,
            )
            .unwrap();
        }
        self.0.join("src.####.png")
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn gradient(_: u32, x: u32, y: u32) -> [f32; 3] {
    [x as f32 / 320.0, y as f32 / 180.0, 0.4]
}

fn render(s: &mut Session, clip: ClipId, frame: u32) -> std::sync::Arc<Image> {
    let f = s.render(clip, frame, &FrameOptions::default()).unwrap();
    s.read(&f).unwrap()
}

fn difference(a: &Image, b: &Image) -> f32 {
    a.pixels
        .iter()
        .flatten()
        .zip(b.pixels.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// Rows and columns of a greyscale picture where `f` holds: first and last of each.
fn extent(p: &Image, f: impl Fn(f32) -> bool) -> Option<[usize; 4]> {
    let w = p.width as usize;
    let hits = p.pixels.iter().enumerate().filter(|(_, v)| f(v[1]));
    hits.map(|(i, _)| (i % w, i / w)).fold(None, |e, (x, y)| {
        let [a, b, c, d] = e.unwrap_or([x, x, y, y]);
        Some([a.min(x), b.max(x), c.min(y), d.max(y)])
    })
}

#[test]
fn slow_clips_get_frames_between() {
    let dir = Dir::new("slow");
    let (w, h) = (320, 180);
    // Cloth that moves eight pixels to the right with every frame.
    let cloth = |at: f32| {
        let pixel = |i: usize| {
            let (x, y) = ((i % w) as f32 - at * 8.0, (i / w) as f32);
            let v = [0.0, 0.7, 1.9].map(|k| {
                let wave = (x * 0.31 + k).sin() * (y * 0.23).cos() + (x * 0.13 - y * 0.17).sin();
                0.5 + 0.2 * wave
            });
            [v[0], v[1], v[2], 1.0].map(|v| (v * 65535.0) as u16)
        };
        (0..w * h).map(pixel).collect::<Vec<_>>()
    };
    for n in 0..3 {
        let file = dir.0.join(format!("shot.{n:04}.png"));
        let px = PixelBuffer::U16(cloth(n as f32));
        save(
            &file,
            StillFormat::Png16,
            w as u32,
            h as u32,
            &px,
            ColorSpace::SRGB,
        )
        .unwrap();
    }
    let mut s = Session::new();
    let clip = s.import(&dir.0.join("shot.####.png"), None).unwrap();
    let mut export = |between: Option<Between>| {
        let speed = Placement {
            speed: 0.5,
            between: between.unwrap_or_default(),
            // For a clip on its own these do not count.
            gap: 3,
            ..Placement::default()
        };
        s.edit(None, |p| {
            p.clip_mut(clip)?.placement = speed;
            Ok(())
        })
        .unwrap();
        let name = format!("{between:?}.####.png");
        let job = s.start_export(ExportRequest {
            clip,
            followed_by: Vec::new(),
            path: dir.0.join(&name),
            format: ExportFormat::Still(StillFormat::Png16),
            range: None,
            output: None,
            fit: None,
            eyes: Eyes::default(),
            light: LightInfo::Unknown,
            burn_in: BurnIn::default(),
            at_speed: between.is_some(),
            overwrite: false,
        });
        let job = job.unwrap();
        while job.status().state == JobState::Running {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(job.status().state, JobState::Done);
        let mut film = Media::open(&dir.0.join(&name)).unwrap();
        let count = film.info().frames;
        let off = move |n: u32, at: f32| {
            let got = film.read(n).unwrap().to_image().pixels;
            let wanted = cloth(at);
            let inside = |i: &usize| (20..w - 20).contains(&(i % w));
            let all = (0..w * h).filter(inside);
            let all = all.map(|i| (got[i][1] - wanted[i][1] as f32 / 65535.0).abs());
            all.sum::<f32>() / ((w - 40) * h) as f32
        };
        (count, off)
    };
    let (count, _) = export(None);
    assert_eq!(count, 3);
    let (count, mut off) = export(Some(Between::Nearest));
    assert_eq!(count, 6);
    assert!(off(0, 0.0) < 1e-4 && off(1, 0.0) < 1e-4 && off(2, 1.0) < 1e-4);
    let repeated = off(3, 1.5);
    let (_, mut off) = export(Some(Between::Blend));
    assert!(off(2, 1.0) < 1e-4 && off(5, 2.0) < 1e-4);
    let blended = off(3, 1.5);
    let (_, mut off) = export(Some(Between::Motion));
    assert!(off(2, 1.0) < 1e-4);
    let moved = off(3, 1.5);
    assert!(blended < repeated, "{blended} {repeated}");
    // The film is what was exported, after its gap.
    let film = s.film(&[clip]).unwrap();
    assert_eq!((film.length(), film.size()), (3 + 6, [w as u32, h as u32]));
    assert_eq!(film.at(2), None);
    let mut file = Media::open(&dir.0.join("Some(Motion).####.png")).unwrap();
    for n in [0, 1, 3] {
        let f = s.render_film(&film, 3 + n, &Default::default()).unwrap();
        let shown = s.read(&f).unwrap();
        let written = file.read(n).unwrap().to_image();
        let pairs = shown.pixels.iter().zip(&written.pixels);
        let most = pairs.flat_map(|(a, b)| [0, 1, 2].map(|c| (a[c] - b[c]).abs()));
        let most = most.fold(0.0, f32::max);
        assert!(most < 2e-3, "{n}: {most}");
    }
    // Without a graphics card they are blended.
    if s.device_name() != "CPU" {
        assert!(moved < blended * 0.25, "{moved} {blended} {repeated}");
    }
}

#[test]
fn exports_show_text_and_a_logo() {
    let dir = Dir::new("burn");
    let (w, h) = (640, 360);
    let grey = PixelBuffer::U16(vec![[20_000, 20_000, 20_000, 65_535]; w * h]);
    for n in 0..3 {
        let file = dir.0.join(format!("shot.{n:04}.png"));
        save(
            &file,
            StillFormat::Png16,
            w as u32,
            h as u32,
            &grey,
            ColorSpace::SRGB,
        )
        .unwrap();
    }
    // Half of the logo is clear.
    let logo = dir.0.join("logo.png");
    let px = (0..40 * 40).map(|i| [0, 255, 0, if i % 40 < 20 { 255 } else { 0 }]);
    save(
        &logo,
        StillFormat::Png8,
        40,
        40,
        &PixelBuffer::U8(px.collect()),
        ColorSpace::SRGB,
    )
    .unwrap();

    let mut s = Session::new();
    let clip = s.import(&dir.0.join("shot.####.png"), None).unwrap();
    let burn_in = BurnIn {
        texts: vec![BurnText {
            text: "{frame}".into(),
            place: Place::BottomLeft,
            size: 0.1,
            ..BurnText::default()
        }],
        picture: Some(BurnPicture {
            path: logo,
            ..BurnPicture::default()
        }),
    };
    let request = |name: &str, format, burn_in, output| ExportRequest {
        clip,
        followed_by: Vec::new(),
        path: dir.0.join(name),
        format,
        range: None,
        output,
        fit: None,
        eyes: Eyes::default(),
        light: LightInfo::Unknown,
        burn_in,
        at_speed: false,
        overwrite: false,
    };
    let finish = |job: std::sync::Arc<ExportJob>| {
        while job.status().state == JobState::Running {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(job.status().state, JobState::Done);
    };
    let png = ExportFormat::Still(StillFormat::Png16);
    let look = |name: &str| {
        Media::open(&dir.0.join(name))
            .unwrap()
            .read(0)
            .unwrap()
            .to_image()
    };
    finish(
        s.start_export(request("p.####.png", png, BurnIn::default(), None))
            .unwrap(),
    );
    finish(
        s.start_export(request("b.####.png", png, burn_in.clone(), None))
            .unwrap(),
    );
    let (plain, drawn) = (look("p.0000.png"), look("b.0000.png"));
    let level = plain.pixels[0][1];

    // White letters in a darker box, at the lower left and clear of the edges.
    let low = (w * h / 2)..(w * h);
    let part = |p: &Image, r: std::ops::Range<usize>| Image {
        width: w as u32,
        height: (r.len() / w) as u32,
        pixels: p.pixels[r].to_vec(),
    };
    let text = part(&drawn, low.clone());
    let box_at = extent(&text, |v| v < level * 0.6).unwrap();
    let white = extent(&text, |v| v > 0.99).unwrap();
    assert!(
        box_at[0] >= 8 && box_at[1] < 80 && box_at[3] < 180 - 8,
        "{box_at:?}"
    );
    assert!(
        white[0] > box_at[0]
            && white[1] < box_at[1]
            && white[2] > box_at[2]
            && white[3] < box_at[3]
    );
    let tall = white[3] - white[2];
    assert!((18..36).contains(&tall), "{tall} of 36");

    // The logo is green on its left half and lets the picture through on its right.
    let at = |x: usize, y: usize| drawn.pixels[y * w + x];
    let [x, y] = [640 - 11 - 36, 11];
    assert!(
        at(x + 6, y + 18)[1] > 0.95 && at(x + 6, y + 18)[0] < 0.05,
        "{:?}",
        at(x + 6, y + 18)
    );
    assert_eq!(at(x + 30, y + 18), plain.pixels[0]);
    // Nothing else has changed, and another frame has another number.
    let changed = drawn
        .pixels
        .iter()
        .zip(&plain.pixels)
        .filter(|(a, b)| a != b)
        .count();
    assert!(changed < 5000, "{changed}");
    assert_ne!(look("b.0000.png").pixels, look("b.0002.png").pixels);

    // In HDR the letters are as bright as paper, 203 cd/m², not as the display can be.
    let pq = OutputTransform {
        space: "rec2100-pq".parse().unwrap(),
        ..OutputTransform::default()
    };
    finish(
        s.start_export(request("h.####.png", png, burn_in.clone(), Some(pq)))
            .unwrap(),
    );
    let most = look("h.0000.png").pixels[low]
        .iter()
        .map(|p| p[1])
        .fold(0.0, f32::max);
    assert!((most - 0.5807).abs() < 0.002, "{most}");

    // The box is as dark over what is brighter than white as over white.
    let sun = PixelBuffer::F32(vec![[40.0, 40.0, 40.0, 1.0]; w * h]);
    let file = dir.0.join("sun.exr");
    let exr = StillFormat::Exr16;
    save(
        &file,
        exr,
        w as u32,
        h as u32,
        &sun,
        ColorSpace::LINEAR_SRGB,
    )
    .unwrap();
    let sun = s.import(&file, None).unwrap();
    for (name, burn_in) in [("s.png", BurnIn::default()), ("t.png", burn_in.clone())] {
        let r = request(name, png, burn_in, None);
        finish(s.start_export(ExportRequest { clip: sun, ..r }).unwrap());
    }
    let at = (h / 2 + box_at[2] + 1) * w + box_at[0] + 1;
    let (plain, drawn) = (look("s.png").pixels[at][1], look("t.png").pixels[at][1]);
    assert!((drawn - plain * 0.5).abs() < 0.001, "{drawn} {plain}");

    let mut wrong = burn_in;
    wrong.texts[0].text = "{tiemcode}".into();
    assert!(
        s.start_export(request("w.####.png", png, wrong, None))
            .is_err()
    );
}

#[test]
fn edits_undo_and_projects_reopen_identically() {
    let d = Dir::new("project");
    let mut s = Session::new();
    let clip = s.import(&d.sequence(2, gradient), None).unwrap();
    let t = Target::clip(clip);
    let plain = render(&mut s, clip, 0);

    s.set_params(
        t,
        1,
        &json!({"primaries": {"contrast": 1.3, "gain": {"r": 1.1}}}),
        None,
    )
    .unwrap();
    let node = s.add_node(t, Some(1), NodePlacement::Parallel).unwrap();
    s.set_params(t, node, &json!({"windows": [{"shape": {"kind": "circle", "softness": 0.1}}], "primaries": {"saturation": 0.0}}), None).unwrap();
    s.add_lut("look", Lut::from_fn_3d("look", 9, |c| c.map(|v| v * v)))
        .unwrap();
    s.set_params(
        t,
        node,
        &json!({"lut": {"name": "look", "intensity": 0.5}}),
        None,
    )
    .unwrap();
    s.set_group(clip, Some("scene 1")).unwrap();
    let post = Target {
        clip,
        scope: Scope::GroupPost,
    };
    let n = s.add_node(post, None, NodePlacement::After).unwrap();
    s.set_params(post, n, &json!({"primaries": {"temperature": 500}}), None)
        .unwrap();
    let graded = render(&mut s, clip, 0);
    assert!(difference(&plain, &graded) > 0.05);

    // Mistakes leave no trace.
    let before = s.revision();
    assert!(
        s.set_params(t, 1, &json!({"primaries": {"contarst": 2}}), None)
            .is_err()
    );
    assert!(s.set_params(t, 99, &json!({}), None).is_err());
    assert!(s.remove_lut("look").is_err());
    assert_eq!(s.revision(), before);

    let file = d.0.join("p.crispen");
    s.save(&file).unwrap();
    assert!(!s.is_modified());
    let mut other = Session::new();
    other.open(&file).unwrap();
    assert_eq!(other.project(), s.project());
    assert!(difference(&graded, &render(&mut other, clip, 0)) < 1e-4);

    // A drag is one step.
    let steps = |s: &mut Session| {
        let mut n = 0;
        while s.undo() {
            n += 1;
        }
        n
    };
    for i in 0..5 {
        other
            .set_params(
                t,
                1,
                &json!({"primaries": {"hue": i as f32 + 1.0}}),
                Some("drag"),
            )
            .unwrap();
    }
    assert_eq!(steps(&mut other), 1);
    assert!(difference(&graded, &render(&mut other, clip, 0)) < 1e-4);
    while s.undo() {}
    assert!(s.project().clips.is_empty());
    assert!(s.redo());

    std::fs::write(&file, "{\"project\": {\"version\": 99}}").unwrap();
    assert!(other.open(&file).unwrap_err().to_string().contains("99"));
}

#[test]
fn keyframes_change_the_picture_over_time() {
    let d = Dir::new("keys");
    let mut s = Session::new();
    let clip = s.import(&d.sequence(5, gradient), None).unwrap();
    let t = Target::clip(clip);
    let p = "primaries.offset.master";
    s.set_keyframe(t, 1, p, 0, Some(0.0), Interpolation::Linear)
        .unwrap();
    s.set_keyframe(t, 1, p, 4, Some(0.2), Interpolation::Linear)
        .unwrap();
    let level: Vec<f32> = (0..5)
        .map(|f| render(&mut s, clip, f).at(100, 90)[1])
        .collect();
    assert!(level.windows(2).all(|w| w[1] > w[0] + 0.01), "{level:?}");
    assert!(
        s.set_keyframe(t, 1, "primaries.nothing", 0, None, Interpolation::Hold)
            .is_err()
    );
    s.remove_keyframe(t, 1, p, None).unwrap();
    assert!((render(&mut s, clip, 4).at(100, 90)[1] - level[0]).abs() < 1e-3);
}

#[test]
fn stills_reproduce_a_look_after_the_grade_moves_on() {
    let d = Dir::new("stills");
    let mut s = Session::new();
    let clip = s.import(&d.sequence(1, gradient), None).unwrap();
    let t = Target::clip(clip);
    s.set_params(
        t,
        1,
        &json!({"primaries": {"gamma": {"master": 1.4}}}),
        None,
    )
    .unwrap();
    let look = render(&mut s, clip, 0);
    let still = s.grab_still(clip, 0, None).unwrap();
    s.add_version(clip, None, true).unwrap();
    assert!(difference(&look, &render(&mut s, clip, 0)) > 0.05);
    let f = s.render_still(still, &FrameOptions::default()).unwrap();
    assert!(difference(&look, &s.read(&f).unwrap()) < 1e-4);
    s.apply_still(still, clip).unwrap();
    assert!(difference(&look, &render(&mut s, clip, 0)) < 1e-4);
    s.select_version(clip, 0).unwrap();
    assert!(s.select_version(clip, 7).is_err());
}

#[test]
fn a_compound_is_turned_off_as_a_whole() {
    let d = Dir::new("compound");
    let mut s = Session::new();
    let clip = s.import(&d.sequence(1, gradient), None).unwrap();
    let t = Target::clip(clip);
    let set = |s: &mut Session, node, patch| s.set_params(t, node, &patch, None).unwrap();
    set(&mut s, 1, json!({"primaries": {"contrast": 1.2}}));
    let first = render(&mut s, clip, 0);
    let warm = s.add_node(t, None, NodePlacement::After).unwrap();
    set(&mut s, warm, json!({"primaries": {"gain": {"r": 1.3}}}));
    let soft = s.add_node(t, Some(warm), NodePlacement::Parallel).unwrap();
    // One that needs neighbouring pixels.
    set(&mut s, soft, json!({"blur": {"blur": [0.02, 0.02, 0.02]}}));
    let mixer = s.project().grade(t).unwrap().graph.output;
    let look = render(&mut s, clip, 0);
    assert!(difference(&first, &look) > 0.05);

    let nodes = [warm, soft, mixer];
    let c = s
        .edit_graph(t, |g| g.make_compound(&nodes, "Glow"))
        .unwrap();
    assert_eq!(difference(&look, &render(&mut s, clip, 0)), 0.0);
    let on = |s: &mut Session, on| {
        let set = |g: &mut NodeGraph| {
            g.compound_mut(c)?.enabled = on;
            Ok(())
        };
        s.edit_graph(t, set).unwrap();
    };
    on(&mut s, false);
    assert!(difference(&first, &render(&mut s, clip, 0)) < 1e-5);
    on(&mut s, true);
    assert_eq!(difference(&look, &render(&mut s, clip, 0)), 0.0);

    // At the end of the graph means behind it.
    let last = s.add_node(t, None, NodePlacement::After).unwrap();
    let g = &s.project().grade(t).unwrap().graph;
    assert_eq!(g.node(last).unwrap().compound, None);
    let file = d.0.join("p.crispen");
    s.save(&file).unwrap();
    let mut again = Session::new();
    again.open(&file).unwrap();
    assert_eq!(again.project().grade(t).unwrap().graph, *g_of(&s, t));
    // One without nodes is forgotten.
    let left = |s: &Session| g_of(s, t).members(c).next().map(|n| n.id);
    while let Some(n) = left(&s) {
        s.edit_graph(t, |g| g.remove(n)).unwrap();
    }
    assert!(g_of(&s, t).compounds.is_empty());
}

fn g_of(s: &Session, t: Target) -> &NodeGraph {
    &s.project().grade(t).unwrap().graph
}

#[test]
fn a_saved_grade_looks_the_same_in_another_project() {
    let d = Dir::new("grades");
    let film = d.sequence(3, gradient);
    let mut s = Session::new();
    let clip = s.import(&film, None).unwrap();
    let t = Target::clip(clip);
    let gain = json!({"primaries": {"gain": {"master": 1.3, "r": 1.1}, "saturation": 1.4}});
    s.set_params(t, 1, &gain, None).unwrap();
    // Only the value at the frame that is kept matters.
    for (frame, v) in [(0, 0.8), (2, 1.6)] {
        let linear = Interpolation::Linear;
        s.set_keyframe(t, 1, "primaries.contrast", frame, Some(v), linear)
            .unwrap();
    }
    let node = s.add_node(t, None, NodePlacement::After).unwrap();
    s.add_lut("look", Lut::from_fn_3d("look", 9, |c| c.map(|v| v * v)))
        .unwrap();
    let lut = json!({"lut": {"name": "look", "intensity": 0.5}});
    s.set_params(t, node, &lut, None).unwrap();
    // Limited to a thing that is only in this shot.
    let limited = s.add_node(t, None, NodePlacement::After).unwrap();
    let look = render(&mut s, clip, 1);
    s.edit_node(t, limited, None, |c| {
        c.object.mask = "someone".into();
        c.matte.path = "/secret/place/hero.exr".into();
        c.matte.enabled = false;
        c.primaries.offset.master = 0.3;
    })
    .unwrap();

    let folder = d.0.join("saved");
    assert!(saved_grades(&folder).is_empty());
    let path = grade_path(&folder, "Warm print").unwrap();
    s.save_grade(GradeSource::Clip(t, 1), &path).unwrap();
    assert_eq!(saved_grades(&folder), ["Warm print"]);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("hero.exr") && !text.contains("secret"));
    let (w, h, px) = crispen::io::decode_rgba8(&grade_picture(&path).unwrap()).unwrap();
    assert_eq!((w, h, px.len()), (320, 180, 320 * 180));
    for bad in ["", "../up", ".hidden", "a/b"] {
        assert!(grade_path(&folder, bad).is_err(), "{bad}");
    }

    // Another working space, and another table of the same name.
    let mut other = Session::new();
    let clip = other.import(&film, None).unwrap();
    let t = Target::clip(clip);
    other
        .edit(None, |p| {
            p.color.timeline = "arri-logc3".parse().unwrap();
            Ok(())
        })
        .unwrap();
    let dark = Lut::from_fn_3d("look", 9, |c| c.map(|v| v * 0.1));
    other.add_lut("look", dark).unwrap();
    let before = render(&mut other, clip, 0);
    assert_eq!(other.load_grade(&path, t, false).unwrap(), [limited]);
    let e = difference(&look, &render(&mut other, clip, 1));
    assert!(e < 2e-3, "{e}");
    assert!(other.project().grade(t).unwrap().animation.is_empty());
    let nodes = other.project().grade(t).unwrap().graph.nodes.len();
    let off = other.load_grade(&path, t, true).unwrap();
    let graph = &other.project().grade(t).unwrap().graph;
    assert_eq!(graph.nodes.len(), 2 * nodes);
    assert!(off[0] != limited && !graph.node(off[0]).unwrap().enabled);
    assert!(other.undo() && other.undo());
    assert!(difference(&before, &render(&mut other, clip, 0)) < 1e-6);

    std::fs::write(&path, "{}").unwrap();
    let e = other.load_grade(&path, t, false).unwrap_err().to_string();
    assert!(e.contains("not a Crispen grade"), "{e}");
}

#[test]
fn analysis_tools_reach_their_goal() {
    let d = Dir::new("analysis");
    let mut s = Session::new();
    // A warm cast over a mostly grey scene with one saturated patch.
    let cast = |_, x: u32, y: u32| {
        let v = 0.15 + 0.6 * x as f32 / 320.0 + 0.1 * ((x / 8 + y / 8) % 2) as f32;
        if (200..240).contains(&x) && y < 40 {
            [0.1, 0.2, 0.8]
        } else {
            [v, v * 0.9, v * 0.72]
        }
    };
    let clip = s.import(&d.sequence(1, cast), None).unwrap();
    let t = Target::clip(clip);
    let spread = |s: &mut Session| {
        let p = render(s, clip, 0).at(100, 120);
        p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])
    };
    let before = spread(&mut s);
    s.pick_white(t, 1, 0, [0.31, 0.66]).unwrap();
    assert!(spread(&mut s) < 0.02, "{} from {before}", spread(&mut s));
    s.undo();
    s.auto_balance(t, 1, 0).unwrap();
    assert!(spread(&mut s) < 0.03, "{} from {before}", spread(&mut s));
    s.auto_color(t, 1, 0).unwrap();

    s.pick_qualifier(
        t,
        1,
        0,
        &[[0.69, 0.1]],
        QualifierMode::Hsl,
        StrokeUse::Replace,
    )
    .unwrap();
    let matte = FrameOptions::default().view(FrameView::Matte {
        scope: Scope::Clip,
        node: 1,
    });
    let m = s.render(clip, 0, &matte).unwrap();
    let m = s.read(&m).unwrap();
    assert!(m.at(220, 20)[0] > 0.95 && m.at(100, 120)[0] < 0.05);
    let sample = s.sample(t, 1, 0, [0.69, 0.1]).unwrap();
    assert!(
        (0.6..0.85).contains(&sample.hue) && sample.saturation > 0.4,
        "{sample:?}"
    );
    assert!(s.sample(t, 1, 0, [1.5, 0.0]).is_err());

    // Strokes of a 3D key: the sky, then the ground as well, then without it again.
    let mut key = |at: &[[f32; 2]], how| {
        s.pick_qualifier(t, 1, 0, at, QualifierMode::ThreeD, how)
            .unwrap();
        let m = s.render(clip, 0, &matte).unwrap();
        let m = s.read(&m).unwrap();
        [m.at(220, 20)[0], m.at(100, 120)[0]]
    };
    let [sky, ground] = key(&[[0.69, 0.1]], StrokeUse::Replace);
    assert!(sky > 0.95 && ground < 0.05, "{sky} {ground}");
    let floor = [[0.25, 0.6], [0.37, 0.6], [0.37, 0.73], [0.25, 0.73]];
    let both = key(&floor, StrokeUse::Add);
    assert!(both.iter().all(|k| *k > 0.95), "{both:?}");
    let [sky, ground] = key(&floor, StrokeUse::Subtract);
    assert!(sky > 0.95 && ground < 0.05, "{sky} {ground}");
    let q = &s.project().grade(t).unwrap().graph.corrector(1).unwrap();
    assert!(q.qualifier.adaptive && q.qualifier.grid && q.qualifier.strokes.len() == 2);
    let hsl = QualifierMode::Hsl;
    let wrong = s.pick_qualifier(t, 1, 0, &[[0.5; 2]], hsl, StrokeUse::Add);
    assert!(wrong.is_err());
}

#[test]
fn a_window_follows_a_moving_object() {
    let d = Dir::new("track");
    let mut s = Session::new();
    let moving = |n: u32, x: u32, y: u32| {
        let (u, v) = (
            x as f32 - 100.0 - 4.0 * n as f32,
            y as f32 - 80.0 - 2.0 * n as f32,
        );
        let object = u.hypot(v) < 45.0;
        let v = if object {
            0.5 + 0.2 * (u * 0.4).sin() * (v * 0.35).cos()
        } else {
            0.2
        };
        [v; 3]
    };
    let clip = s.import(&d.sequence(8, moving), None).unwrap();
    let t = Target::clip(clip);
    s.edit_node(t, 1, None, |c| {
        c.windows.push(Window {
            center: [100.0 / 320.0, 80.0 / 180.0],
            size: [0.2, 0.2],
            ..Default::default()
        })
    })
    .unwrap();
    assert_eq!(
        s.track_window(t, 1, 0, [0, 7], TrackMotions::default())
            .unwrap(),
        7
    );
    let w = &s
        .project()
        .grade(t)
        .unwrap()
        .graph
        .corrector(1)
        .unwrap()
        .windows[0];
    let c = w.placed(7).center;
    assert!(
        (c[0] * 320.0 - 128.0).abs() < 1.0 && (c[1] * 180.0 - 94.0).abs() < 1.0,
        "{c:?}"
    );
    s.undo();
    assert!(
        s.project()
            .grade(t)
            .unwrap()
            .graph
            .corrector(1)
            .unwrap()
            .windows[0]
            .track
            .is_empty()
    );
}

/// A sign that turns away from the camera: the window's corners stay on the sign's,
/// and the grade ends where the sign does.
#[test]
fn a_window_follows_a_sign_in_perspective() {
    let d = Dir::new("sign");
    let mut s = Session::new();
    const LAST: u32 = 20;
    // Where a point of the sign is, in pixels, and the other way.
    let turn = |n: u32| (n as f32 / LAST as f32 * 50.0).to_radians().sin_cos();
    let seen = move |n: u32, x: f32, y: f32| {
        let (sin, cos) = turn(n);
        let far = 1.0 + x * sin / 300.0;
        [160.0 + n as f32 + x * cos / far, 90.0 + y / far]
    };
    let sign = move |n: u32, x: u32, y: u32| {
        let (sin, cos) = turn(n);
        let (u, v) = (x as f32 - 160.0 - n as f32, y as f32 - 90.0);
        let a = u / (cos - u * sin / 300.0);
        (a, v * (1.0 + a * sin / 300.0))
    };
    let frame = move |n: u32, x: u32, y: u32| {
        let (u, v) = sign(n, x, y);
        let on = u.abs() < 80.0 && v.abs() < 50.0;
        let v = if on {
            0.5 + 0.2 * (u * 0.4).sin() * (v * 0.35).cos() + 0.1 * (u * 0.13 + v * 0.2).sin()
        } else {
            0.2
        };
        [v; 3]
    };
    let clip = s.import(&d.sequence(LAST + 1, frame), None).unwrap();
    let t = Target::clip(clip);
    let window = Window {
        shape: WindowShape::Linear { softness: [0.0; 4] },
        size: [80.0 / 180.0, 50.0 / 180.0],
        ..Default::default()
    };
    s.edit_node(t, 1, None, |c| c.windows.push(window.clone()))
        .unwrap();
    let off = |s: &Session, n: u32| {
        let at = s
            .project()
            .grade(t)
            .unwrap()
            .graph
            .corrector(1)
            .unwrap()
            .windows[0]
            .placed(n);
        let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0f32]];
        let errors = corners.map(|p| {
            let o = at.outward(p);
            let q = seen(n, p[0] * 80.0, p[1] * 50.0);
            let x = at.center[0] * 320.0 + o[0] * 180.0;
            (x - q[0]).hypot(at.center[1] * 180.0 + o[1] * 180.0 - q[1])
        });
        errors.into_iter().fold(0.0, f32::max)
    };
    let all = TrackMotions::default();
    assert_eq!(s.track_window(t, 1, 0, [0, LAST], all).unwrap(), LAST);
    let worst = (0..=LAST).map(|n| off(&s, n)).fold(0.0, f32::max);
    assert!(worst < 1.0, "off by {worst} pixels");
    // Without perspective the corners cannot fit.
    s.undo();
    let flat = TrackMotions {
        perspective: false,
        ..all
    };
    s.track_window(t, 1, 0, [0, LAST], flat).unwrap();
    assert!(off(&s, LAST) > 8.0);
    s.undo();
    // Only across: neither size nor shape change.
    let across = TrackMotions {
        tilt: false,
        zoom: false,
        rotate: false,
        ..flat
    };
    s.track_window(t, 1, 0, [0, 5], across).unwrap();
    let at = s
        .project()
        .grade(t)
        .unwrap()
        .graph
        .corrector(1)
        .unwrap()
        .windows[0]
        .placed(5);
    assert!(
        at.size == window.size && at.center[1] == 0.5 && at.center[0] > 0.5,
        "{at:?}"
    );
    // A window that is on the sign only through its keyframe finds the same way.
    s.undo();
    let track = |s: &Session| {
        let c = s.project().grade(t).unwrap().graph.corrector(1).unwrap();
        c.windows[0].track.clone()
    };
    s.track_window(t, 1, 0, [0, 5], all).unwrap();
    let before = track(&s);
    s.undo();
    s.edit_node(t, 1, None, |c| c.windows[0].center[0] = 0.05)
        .unwrap();
    s.set_keyframe(
        t,
        1,
        "windows.0.center.0",
        0,
        Some(0.5),
        Interpolation::Hold,
    )
    .unwrap();
    s.track_window(t, 1, 0, [0, 5], all).unwrap();
    assert_eq!(track(&s), before);
}

fn wait(job: &ExportJob) -> JobState {
    for _ in 0..1200 {
        let s = job.status().state;
        if !s.is_open() {
            return s;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the export did not finish");
}

#[test]
fn every_clip_gets_a_file_of_its_own_in_turn() {
    let d = Dir::new("each");
    let mut s = Session::new();
    let source = d.sequence(40, gradient);
    let clips: Vec<_> = (0..3).map(|_| s.import(&source, None).unwrap()).collect();
    s.edit(None, |p| {
        p.clip_mut(clips[2])?.name = "a/b: c".into();
        Ok::<_, Error>(())
    })
    .unwrap();
    let out = d.0.join("out");
    std::fs::create_dir(&out).unwrap();
    let request = ExportRequest {
        clip: clips[0],
        followed_by: Vec::new(),
        path: out.clone(),
        format: ExportFormat::Still(StillFormat::Exr16),
        range: None,
        output: None,
        fit: None,
        eyes: Eyes::default(),
        light: LightInfo::Unknown,
        burn_in: BurnIn::default(),
        at_speed: false,
        overwrite: false,
    };
    let jobs = s.export_each(&clips, &request).unwrap();
    // The files do not exist yet, but somebody is about to write them.
    assert!(s.export_each(&clips[..1], &request).is_err());
    jobs[1].cancel();
    assert_eq!(jobs[1].status().state, JobState::Cancelled);
    assert_eq!(jobs[2].status().state, JobState::Waiting);
    assert_eq!(wait(&jobs[2]), JobState::Done);
    assert_eq!(jobs[0].status().state, JobState::Done);
    let mut names: Vec<_> = std::fs::read_dir(&out)
        .unwrap()
        .map(|f| f.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names.len(), 80, "{names:?}");
    assert_eq!(
        (&*names[0], &*names[79]),
        ("a_b_ c.0000.exr", "src.0039.exr")
    );

    // One that exists already stops all of them.
    let refused = s.export_each(&[clips[1], clips[0], clips[2]], &request);
    assert!(matches!(refused, Err(Error::Exists(_))));
    assert_eq!(s.exports().len(), 3);
}

#[test]
fn exports_match_the_viewer_and_protect_files() {
    let d = Dir::new("export");
    let mut s = Session::new();
    let source = d.sequence(6, gradient);
    let clip = s.import(&source, None).unwrap();
    s.set_params(
        Target::clip(clip),
        1,
        &json!({"primaries": {"contrast": 1.2}}),
        None,
    )
    .unwrap();
    let want = render(&mut s, clip, 3);

    let one = d.0.join("frame.exr");
    s.export_frame(clip, 3, &one, None, false).unwrap();
    let got = Media::open(&one).unwrap().read(0).unwrap().to_image();
    assert!(difference(&want, &got) < 1e-3);
    assert!(matches!(
        s.export_frame(clip, 3, &one, None, false),
        Err(Error::Exists(_))
    ));
    s.export_frame(clip, 3, &one, None, true).unwrap();

    let request = |name: &str, format, overwrite| ExportRequest {
        clip,
        followed_by: Vec::new(),
        path: d.0.join(name),
        format,
        range: Some([2, 4]),
        output: None,
        fit: None,
        eyes: Eyes::default(),
        light: LightInfo::Unknown,
        burn_in: BurnIn::default(),
        at_speed: false,
        overwrite,
    };
    let png = ExportFormat::Still(StillFormat::Png16);
    let job = s.start_export(request("out.####.png", png, false)).unwrap();
    assert_eq!(wait(&job), JobState::Done);
    let got = Media::open(&d.0.join("out.0003.png"))
        .unwrap()
        .read(0)
        .unwrap()
        .to_image();
    assert!(difference(&want, &got) < 1e-4);
    assert!(s.start_export(request("out.####.png", png, false)).is_err());
    assert!(s.start_export(request("out.png", png, false)).is_err());

    // Unfinished work ends with its session.
    let mut other = Session::new();
    let source = d.0.join("src.####.png");
    let long = ExportRequest {
        clip: other.import(&source, None).unwrap(),
        followed_by: Vec::new(),
        range: None,
        ..request(
            "cut.####.exr",
            ExportFormat::Still(StillFormat::Exr32),
            false,
        )
    };
    let job = other.start_export(long).unwrap();
    drop(other);
    assert_ne!(job.status().state, JobState::Running);

    // A key can leave as transparency.
    let t = Target::clip(clip);
    s.edit_node(t, 1, None, |c| c.windows.push(Window::default()))
        .unwrap();
    s.edit_graph(t, |g| g.connect_alpha(Some(1))).unwrap();
    let mut clear = vec![("clear.png", ExportFormat::Still(StillFormat::Png16))];
    clear.push(("clear.exr", ExportFormat::Still(StillFormat::Exr16)));
    clear.push(("clear.tif", ExportFormat::Still(StillFormat::Tiff16)));
    if crispen::io::ffmpeg_available() {
        clear.push(("clear.mov", ExportFormat::Video(VideoFormat::ProRes4444)));
    }
    for (name, format) in clear {
        let mut r = request(name, format, false);
        r.range = Some([2, 2]);
        assert_eq!(wait(&s.start_export(r).unwrap()), JobState::Done, "{name}");
        let mut m = Media::open(&d.0.join(name)).unwrap();
        let got = m.read(0).unwrap().to_image();
        let (w, h) = (got.width, got.height);
        assert!(got.at(w / 2, h / 2)[3] > 0.98, "{name}");
        assert!(got.at(0, 0)[3] < 0.02, "{name}");
    }
    s.undo();
    s.undo();

    if crispen::io::ffmpeg_available() {
        let job = s
            .start_export(request(
                "out.mov",
                ExportFormat::Video(VideoFormat::ProRes422Hq),
                false,
            ))
            .unwrap();
        assert_eq!(wait(&job), JobState::Done);
        let mut m = Media::open(&d.0.join("out.mov")).unwrap();
        assert_eq!(m.info().frames, 3);
        assert!((m.info().fps - 24.0).abs() < 1e-6, "{}", m.info().fps);
        let got = m.read(1).unwrap().to_image();
        assert!((got.at(150, 90)[0] - want.at(150, 90)[0]).abs() < 0.02);
    }
}

#[test]
fn baked_tables_and_cdls_carry_the_grade() {
    let d = Dir::new("bake");
    let mut s = Session::new();
    let clip = s.import(&d.sequence(1, gradient), None).unwrap();
    let t = Target::clip(clip);
    let mut cdl = Cdl {
        slope: [1.1, 1.0, 0.95],
        offset: [0.01, 0.0, -0.01],
        power: [1.0, 1.1, 1.0],
        ..Cdl::default()
    };
    cdl.saturation = 0.9;
    s.apply_cdl(t, 1, &cdl).unwrap();
    let back = s.cdl(t, 1).unwrap();
    assert!((back.offset[0] - 0.01).abs() < 1e-6 && (back.power[1] - 1.1).abs() < 1e-5);

    let want = render(&mut s, clip, 0);
    s.edit_node(t, 1, None, |c| c.glow.amount = 0.5).unwrap();
    let (lut, dropped) = s.bake_lut(clip, 0, 33, None).unwrap();
    assert_eq!(dropped, ["glow"]);
    let source = Image::from_fn(320, 180, |x, y| {
        let [r, g, b] = gradient(0, x, y);
        [r, g, b, 1.0]
    });
    for (x, y) in [(40, 30), (160, 90), (300, 150)] {
        let p = source.at(x, y);
        let (a, b) = (lut.sample([p[0], p[1], p[2]]), want.at(x, y));
        assert!((0..3).all(|c| (a[c] - b[c]).abs() < 0.004), "{a:?} {b:?}");
    }
}

#[test]
fn prores_is_decoded_alike_on_the_gpu_and_by_ffmpeg() {
    let d = Dir::new("prores");
    let encode = |name: &str, picture: &str, codec: &[&str]| {
        let path = d.0.join(name);
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", picture])
            .args(["-frames:v", "5", "-colorspace", "bt709"])
            .args(codec)
            .arg(&path)
            .status();
        assert!(made.unwrap().success());
        path
    };
    let noisy = "testsrc2=s=1000x562,noise=alls=9:allf=t";
    let (yuv422, yuv444) = (["-pix_fmt", "yuv422p10le"], ["-pix_fmt", "yuv444p10le"]);
    let ks = |profile| ["-c:v", "prores_ks", "-profile:v", profile];
    let files = [
        encode("proxy.mov", noisy, &[&ks("0")[..], &yuv422].concat()),
        encode("hq.mov", noisy, &[&ks("3")[..], &yuv422].concat()),
        encode("4444.mov", noisy, &[&ks("4")[..], &yuv444].concat()),
        encode(
            "narrow.mov",
            "testsrc2=s=62x34",
            &[&["-c:v", "prores_aw"][..], &yuv422].concat(),
        ),
        encode(
            "fields.mov",
            "testsrc2=s=320x180",
            &[&ks("2")[..], &yuv422, &["-flags", "+ildct"]].concat(),
        ),
        encode("clean.mov", "smptehdbars=s=1920x1080", &ks("3")),
    ];
    for path in files {
        let pictures = [Engine::new(), Engine::on_cpu()].map(|engine| {
            let mut s = Session::with_engine(engine);
            let space: ColorSpace = "rec709".parse().unwrap();
            s.edit(None, |p| {
                p.color.output.space = space;
                Ok(())
            })
            .unwrap();
            let clip = s.import(&path, None).unwrap();
            [3, 0].map(|frame| {
                let o = FrameOptions::default().view(FrameView::Ungraded);
                let f = s.render(clip, frame, &o).unwrap();
                s.read(&f).unwrap()
            })
        });
        for (a, b) in pictures[0].iter().zip(&pictures[1]) {
            // FFmpeg rounds the planes to ten bits, and the transform to integers.
            let pairs = a.pixels.iter().flatten().zip(b.pixels.iter().flatten());
            let sum: f32 = pairs.map(|(a, b)| (a - b).abs()).sum();
            let mean = sum / (a.pixels.len() * 3) as f32;
            let most = difference(a, b);
            assert!(
                mean < 1.0 / 1023.0 && most < 0.012,
                "{}: {mean} {most}",
                path.display()
            );
        }
    }
}

#[test]
fn both_eyes_share_a_grade_and_are_joined() {
    // The right eye sees the same pattern four pixels further left.
    let eye = |shift: u32| {
        move |_: u32, x: u32, y: u32| {
            let c = 0.5 + 0.3 * ((x + shift) as f32 * 0.09).sin() * (y as f32 * 0.07).cos();
            [c, c * 0.8, c * 0.6]
        }
    };
    let (a, b) = (Dir::new("left-eye"), Dir::new("right-eye"));
    let left = a.sequence(1, eye(0));
    b.sequence(1, eye(4));
    let right = b.0.join("src.0000.png");
    let mut joined = Vec::new();
    for engine in [Engine::new(), Engine::on_cpu()] {
        let mut s = Session::with_engine(engine);
        let clip = s.import(&left, None).unwrap();
        s.set_params(
            Target::clip(clip),
            1,
            &json!({"primaries": {"gain": {"master": 1.2}}}),
            None,
        )
        .unwrap();
        let mono = render(&mut s, clip, 0);
        let stereo = |convergence| Stereo {
            right: right.clone(),
            convergence,
            ..Stereo::default()
        };
        assert!(s.set_stereo(clip, Some(stereo(0.7)), None).is_err());
        s.set_stereo(clip, Some(stereo(0.0)), None).unwrap();
        let see = |s: &mut Session, eyes| {
            let o = FrameOptions {
                eyes,
                ..FrameOptions::default()
            };
            let f = s.render(clip, 0, &o).unwrap();
            s.read(&f).unwrap()
        };
        assert_eq!(difference(&mono, &see(&mut s, Eyes::Left)), 0.0);
        let r = see(&mut s, Eyes::Right);
        assert!((r.at(100, 50)[0] - mono.at(104, 50)[0]).abs() < 1e-3);
        let both = see(&mut s, Eyes::SideBySide);
        let half = |i: &Image, x: u32| (i.at(x, 50)[1] + i.at(x + 1, 50)[1]) / 2.0;
        assert!((both.at(40, 50)[1] - half(&mono, 80)).abs() < 1e-4);
        assert!((both.at(200, 50)[1] - half(&r, 80)).abs() < 1e-4);
        joined.push(both);
        let both = see(&mut s, Eyes::Anaglyph);
        assert_eq!(both.at(90, 30)[0], mono.at(90, 30)[0]);
        assert_eq!(both.at(90, 30)[2], r.at(90, 30)[2]);
        joined.push(both);
        joined.push(see(&mut s, Eyes::TopBottom));
        // Converging by the shift between the eyes makes them agree.
        s.set_stereo(clip, Some(stereo(-4.0 / 320.0)), None)
            .unwrap();
        let apart = see(&mut s, Eyes::Difference);
        for x in 10..310 {
            assert!((apart.at(x, 90)[0] - 0.5).abs() < 2e-3, "{x}");
        }
        joined.push(apart);
        // The right eye's file is protected and survives saving.
        assert!(s.export_frame(clip, 0, &right, None, true).is_err());
        let file = a.0.join("stereo.crispen");
        s.save(&file).unwrap();
        let mut again = Session::new();
        again.open(&file).unwrap();
        assert_eq!(again.project(), s.project());
        s.undo();
        s.undo();
        assert!(s.project().clip(clip).unwrap().stereo.is_none());
    }
    for i in 0..4 {
        let apart = difference(&joined[i], &joined[i + 4]);
        assert!(apart < 3e-4, "{i}: {apart}");
    }
}

#[test]
fn the_cpu_engine_gives_the_same_picture() {
    let d = Dir::new("cpu");
    let path = d.sequence(1, gradient);
    let mut pictures = Vec::new();
    for engine in [Engine::new(), Engine::on_cpu()] {
        let mut s = Session::with_engine(engine);
        let clip = s.import(&path, None).unwrap();
        s.set_params(
            Target::clip(clip),
            1,
            &json!({"hdr": {"light": {"exposure": 0.5}}, "blur": {"sharpen": 0.5}}),
            None,
        )
        .unwrap();
        pictures.push(render(&mut s, clip, 0));
    }
    assert!(difference(&pictures[0], &pictures[1]) < 3e-4);
}

#[test]
fn temporal_noise_reduction_uses_the_neighbouring_frames() {
    let dir = Dir::new("temporal");
    // Grain that differs from frame to frame over a still picture.
    let path = dir.sequence(5, |n, x, y| {
        let mut h = (x.wrapping_mul(73_856_093)) ^ (y.wrapping_mul(19_349_663)) ^ (n * 83_492_791);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        let grain = ((h >> 16) & 0xff) as f32 / 255.0 - 0.5;
        [0.4 + grain * 0.06; 3]
    });
    let mut s = Session::new();
    let clip = s.import(&path, None).unwrap();
    let spread = |i: &Image| {
        let n = i.pixels.len() as f32;
        let mean = i.pixels.iter().map(|p| p[1]).sum::<f32>() / n;
        (i.pixels.iter().map(|p| (p[1] - mean).powi(2)).sum::<f32>() / n).sqrt()
    };
    let before = spread(&render(&mut s, clip, 2));
    let patch = json!({"noise_reduction": {"temporal_frames": 2, "temporal_luma": 1.0, "temporal_chroma": 1.0}});
    s.set_params(Target::clip(clip), 1, &patch, None).unwrap();
    // Every frame, so both ends of the clip are covered too.
    for frame in 0..5 {
        let after = spread(&render(&mut s, clip, frame));
        assert!(after < before * 0.7, "frame {frame}: {before} to {after}");
    }
}

#[test]
fn hdr10_videos_name_their_display_and_light() {
    if !crispen::io::ffmpeg_available() {
        eprintln!("skipped: FFmpeg is not installed");
        return;
    }
    let dir = Dir::new("hdr10");
    // One frame has a bright half; the output is what the file holds.
    let path = dir.sequence(3, |n, x, _| [if n == 1 && x < 160 { 0.75 } else { 0.4 }; 3]);
    let mut s = Session::new();
    let pq: ColorSpace = "rec2100-pq".parse().unwrap();
    let clip = s.import(&path, Some(pq)).unwrap();
    s.edit(None, |p| {
        p.color.timeline = pq;
        p.color.output.space = pq;
        p.color.output.peak_nits = 2000.0;
        Ok::<_, Error>(())
    })
    .unwrap();
    let request = |name: &str, format, light| ExportRequest {
        clip,
        followed_by: Vec::new(),
        path: dir.0.join(name),
        format: ExportFormat::Video(format),
        range: None,
        output: None,
        fit: None,
        eyes: Eyes::default(),
        light,
        burn_in: BurnIn::default(),
        at_speed: false,
        overwrite: false,
    };
    let nits = |v: f32| (crispen::core::Transfer::Pq.decode(v) * 100.0).round();
    let (bright, dark) = (nits(0.75), nits(0.4));
    for (name, format) in [
        ("a.mp4", VideoFormat::H265),
        ("a.mov", VideoFormat::ProRes422Hq),
    ] {
        let r = request(name, format, LightInfo::Measure);
        let job = s.start_export(r).unwrap();
        assert_eq!(wait(&job), JobState::Done);
        let status = job.status();
        assert_eq!((status.done, status.total), (6, 6));
        let light = status.light.unwrap();
        assert!(
            (light.max_cll as f32 - bright).abs() <= 2.0,
            "{light:?}, {bright}"
        );
        let half = (bright + dark) / 2.0;
        assert!(
            (light.max_fall as f32 - half).abs() <= 2.0,
            "{light:?}, {half}"
        );

        let out = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v",
                "-read_intervals",
                "%+#1",
            ])
            .args(["-show_frames", "-show_streams"])
            .arg(dir.0.join(name))
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        for want in [
            "green_x=8500/50000".to_owned(),
            "max_luminance=20000000/10000".to_owned(),
            format!("max_content={}", light.max_cll),
            format!("max_average={}", light.max_fall),
        ] {
            assert!(text.contains(&want), "{name}: no {want} in {text}");
        }
    }
    let refused = s.start_export(request("b.mov", VideoFormat::DnxhrHqx, LightInfo::Measure));
    assert!(refused.is_err());
}

#[test]
fn a_finished_film_is_split_into_its_shots() {
    let dir = Dir::new("cuts");
    let shot = |n: u32| [0, 12, 30].iter().filter(|s| n >= **s).count() as f32;
    let path = dir.sequence(40, |n, x, y| {
        let s = shot(n);
        [
            (x as f32 * 0.03 * s).sin(),
            (y as f32 * 0.05 * s).cos(),
            0.2 * s,
        ]
        .map(|v| 0.4 + 0.3 * v)
    });
    let mut s = Session::new();
    let clip = s.import(&path, None).unwrap();
    let other = s.import(&path, None).unwrap();
    s.edit_node(Target::clip(clip), 1, None, |c| {
        c.primaries.saturation = 0.5
    })
    .unwrap();
    s.edit(None, |p| {
        let c = p.clip_mut(clip)?;
        c.range = Some([5, 35]);
        c.placement.gap = 7;
        c.placement.fade_out = 3;
        // Also given in the wrong order, and beyond the part that is used.
        let mark = |frame| Marker {
            frame,
            ..Marker::default()
        };
        c.markers = [30, 2, 12, 11].map(mark).to_vec();
        Ok::<_, Error>(())
    })
    .unwrap();

    // In steps, as a window does it.
    let first = s.find_cuts(clip, CUT_THRESHOLD, Duration::ZERO).unwrap();
    assert_eq!((first.frames, first.of), (1, 31));
    let found = s.find_cuts(clip, CUT_THRESHOLD, Duration::MAX).unwrap();
    assert!(found.is_complete());
    assert_eq!(found.cuts, [12, 30]);
    assert!(s.find_cuts(clip, 2.0, Duration::MAX).is_err());

    for wrong in [vec![], vec![5], vec![12, 36]] {
        assert!(s.split_clip(clip, &wrong).is_err(), "{wrong:?}");
    }
    let before = s.snapshot();
    let shots = s.split_clip(clip, &found.cuts).unwrap();
    let order: Vec<_> = s.project().clips.iter().map(|c| c.id).collect();
    assert_eq!(order, [shots[0], shots[1], shots[2], other]);
    assert_eq!(shots[0], clip);
    let clips = |s: &Session, ids: &[ClipId]| -> Vec<Clip> {
        ids.iter()
            .map(|i| s.project().clip(*i).unwrap().clone())
            .collect()
    };
    let parts = clips(&s, &shots);
    assert_eq!(
        parts.iter().map(|c| c.range.unwrap()).collect::<Vec<_>>(),
        [[5, 11], [12, 29], [30, 35]]
    );
    let marks = |c: &Clip| c.markers.iter().map(|m| m.frame).collect::<Vec<_>>();
    let marks: Vec<_> = parts.iter().map(marks).collect();
    assert_eq!(marks, [vec![11], vec![12], vec![30]]);
    let edges = |c: &Clip| (c.placement.gap, c.placement.fade_out);
    assert_eq!(
        parts.iter().map(edges).collect::<Vec<_>>(),
        [(7, 0), (0, 0), (0, 3)]
    );
    for c in &parts {
        assert_eq!(
            c.grade().graph.corrector(1).unwrap().primaries.saturation,
            0.5
        );
    }
    s.undo();
    assert_eq!(*s.snapshot(), *before);

    // Backwards, the last shot comes first.
    s.edit(None, |p| {
        p.clip_mut(clip)?.placement.speed = -1.0;
        Ok::<_, Error>(())
    })
    .unwrap();
    let shots = s.split_clip(clip, &[12]).unwrap();
    let ranges: Vec<_> = clips(&s, &shots).iter().map(|c| c.range.unwrap()).collect();
    assert_eq!(ranges, [[12, 35], [5, 11]]);
}

#[test]
fn ai_noise_reduction_needs_a_gpu_and_keeps_its_result() {
    let dir = Dir::new("ai");
    let path = dir.sequence(1, |_, x, y| {
        let h = (x * 73 + y * 179).wrapping_mul(2654435761) >> 16;
        [0.4 + ((h & 255) as f32 / 255.0 - 0.5) * 0.1; 3]
    });
    let patch = json!({"noise_reduction": {"ai": 0.2}});
    let prepare = |engine| {
        let mut s = Session::with_engine(engine);
        let clip = s.import(&path, None).unwrap();
        s.set_params(Target::clip(clip), 1, &patch, None).unwrap();
        (s, clip)
    };
    let (mut s, clip) = prepare(Engine::on_cpu());
    let Err(refused) = s.render(clip, 0, &FrameOptions::default()) else {
        panic!("rendered without a GPU");
    };
    assert!(refused.to_string().contains("needs a GPU"), "{refused}");

    if std::env::var_os("CRISPEN_MODELS").is_none() {
        eprintln!("skipped: CRISPEN_MODELS is not set");
        return;
    }
    let (mut s, clip) = prepare(Engine::new());
    let clean = render(&mut s, clip, 0);
    let spread = |i: &Image| {
        let n = i.pixels.len() as f32;
        let mean = i.pixels.iter().map(|p| p[1]).sum::<f32>() / n;
        (i.pixels.iter().map(|p| (p[1] - mean).powi(2)).sum::<f32>() / n).sqrt()
    };
    assert!(spread(&clean) < 0.005, "{}", spread(&clean));
    // A later node changes; the denoised picture is used again.
    let more = json!({"primaries": {"offset": {"y": 0.0}, "saturation": 1.2}});
    s.set_params(Target::clip(clip), 1, &more, None).unwrap();
    let start = std::time::Instant::now();
    render(&mut s, clip, 0);
    eprintln!("again: {:?}", start.elapsed());
    s.set_params(
        Target::clip(clip),
        1,
        &json!({"noise_reduction": {"blend": 0.0}}),
        None,
    )
    .unwrap();
    assert!(spread(&render(&mut s, clip, 0)) > 0.02);
}

#[test]
fn noise_is_measured_from_the_frames_around() {
    let d = Dir::new("measure-noise");
    // Evenly spread noise has a deviation of 1/√12 of its range.
    let noisy = |range: f32| {
        move |n: u32, x: u32, y: u32| {
            let seed = (x + 320 * y + 57_600 * n).wrapping_mul(2_654_435_761);
            let seed = (seed ^ (seed >> 15)).wrapping_mul(2_246_822_519);
            let h = ((seed ^ (seed >> 13)) >> 8) as f32 / (1 << 24) as f32;
            [0.4 + (h - 0.5) * range; 3]
        }
    };
    let mut s = Session::with_engine(Engine::on_cpu());
    let clip = s.import(&d.sequence(3, noisy(0.05)), None).unwrap();
    let t = Target::clip(clip);
    let measured = |s: &mut Session, node, frame| {
        s.measure_noise(t, node, frame).unwrap();
        let c = s.project().grade(t).unwrap().graph.corrector(node).unwrap();
        c.noise_reduction.ai
    };
    // The timeline's space stores these values with about half the contrast.
    let strengths = [0, 1, 2].map(|f| measured(&mut s, 1, f));
    assert!(
        strengths.iter().all(|v| (0.12..0.14).contains(v)),
        "{strengths:?}"
    );
    // What the node before does to the noise counts.
    let less = json!({"noise_reduction": {"ai": 0.0}, "primaries": {"contrast": 0.5}});
    s.set_params(t, 1, &less, None).unwrap();
    let node = s.add_node(t, Some(1), NodePlacement::After).unwrap();
    let half = measured(&mut s, node, 1) / strengths[1];
    assert!((half - 0.5).abs() < 0.05, "{half}");
}

/// An export uses again what it found out about the frame before. It must not when that
/// has changed.
#[test]
fn ai_noise_reduction_over_time_is_the_same_in_exports() {
    if std::env::var_os("CRISPEN_MODELS").is_none() {
        eprintln!("skipped: CRISPEN_MODELS is not set");
        return;
    }
    let d = Dir::new("ai-time");
    let path = d.sequence(6, |n, x, y| {
        let h = (x * 73 + y * 179 + n * 311).wrapping_mul(2654435761) >> 16;
        // Something moves.
        let light = if (x + 4 * n) % 64 < 32 { 0.3 } else { 0.6 };
        [light + ((h & 255) as f32 / 255.0 - 0.5) * 0.15; 3]
    });
    // The node before stays as it is, is animated, or looks at other frames itself.
    for before in ["nothing", "animated", "temporal"] {
        let mut s = Session::new();
        let clip = s.import(&path, None).unwrap();
        let t = Target::clip(clip);
        let noisy = render(&mut s, clip, 3);
        let mut node = 1;
        if before != "nothing" {
            node = s.add_node(t, Some(1), NodePlacement::After).unwrap();
        }
        if before == "animated" {
            for (frame, v) in [(0, 0.9), (5, 1.3)] {
                let linear = Interpolation::Linear;
                s.set_keyframe(t, 1, "primaries.contrast", frame, Some(v), linear)
                    .unwrap();
            }
        }
        if before == "temporal" {
            let patch = json!({"noise_reduction": {"temporal_frames": 1}});
            s.set_params(t, 1, &patch, None).unwrap();
        }
        let patch = json!({"noise_reduction": {"ai": 0.3}});
        s.set_params(t, node, &patch, None).unwrap();
        let request = ExportRequest {
            clip,
            followed_by: Vec::new(),
            path: d.0.join(format!("{before}.####.exr")),
            format: ExportFormat::Still(StillFormat::Exr32),
            range: None,
            output: None,
            fit: None,
            eyes: Eyes::default(),
            light: LightInfo::Unknown,
            burn_in: BurnIn::default(),
            at_speed: false,
            overwrite: false,
        };
        assert_eq!(wait(&s.start_export(request).unwrap()), JobState::Done);
        for frame in 0..6 {
            let want = render(&mut s, clip, frame);
            let got = d.0.join(format!("{before}.{frame:04}.exr"));
            let got = Media::open(&got).unwrap().read(0).unwrap().to_image();
            let off = difference(&want, &got);
            assert!(off < 1e-3, "{before}, frame {frame}: {off}");
        }
        assert!(difference(&render(&mut s, clip, 3), &noisy) > 0.03);
    }
}

#[test]
fn a_color_chart_corrects_the_camera() {
    use crispen::core::chart::reference;
    use crispen::core::color::{Gamut, Transfer};
    let d = Dir::new("chart");
    // A chart filling the middle half of the picture, under a dim warm light.
    let patches = reference(Gamut::Rec709);
    let picture = |light: [f64; 3]| {
        move |_: u32, x: u32, y: u32| {
            let inside = (80..240).contains(&x) && (45..135).contains(&y);
            let i = (y.max(45) - 45) as usize * 4 / 90 * 6 + (x.max(80) - 80) as usize * 6 / 160;
            let c = if inside {
                patches[i.min(23)]
            } else {
                [0.05; 3]
            };
            [0, 1, 2].map(|k| Transfer::Srgb.encode((c[k] * light[k]).max(0.0) as f32))
        }
    };
    let mut s = Session::new();
    let clip = s
        .import(&d.sequence(1, picture([0.8, 0.5, 0.3])), None)
        .unwrap();
    let t = Target::clip(clip);
    let corners = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
    let m = s.match_chart(t, 1, 0, corners).unwrap();
    assert!(m.node == 1 && m.before > 10.0 && m.after < 1.5, "{m:?}");
    let out = render(&mut s, clip, 0);
    let want = picture([1.0; 3]);
    for i in 0..24 {
        let (x, y) = (80 + i % 6 * 27 + 13, 45 + i / 6 * 22 + 11);
        let (a, b) = (out.at(x, y), want(0, x, y));
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < 0.03, "patch {i}: {a:?} {b:?}");
        }
    }
    // A used node keeps its grade; the correction goes before it.
    s.set_params(t, 1, &json!({"primaries": {"contrast": 1.2}}), None)
        .unwrap();
    assert_ne!(s.match_chart(t, 1, 0, corners).unwrap().node, 1);
    // Turned the wrong way round, or not a chart at all.
    let revision = s.revision();
    let [a, b, c, e] = corners;
    assert!(s.match_chart(t, 1, 0, [c, e, a, b]).is_err());
    assert!(s.match_chart(t, 1, 0, [a, c, b, e]).is_err());
    assert_eq!(s.revision(), revision);
}

/// Needs a clip, which cannot be made here.
#[test]
fn blackmagic_raw_is_developed_with_the_project() {
    let Some(path) = std::env::var_os("CRISPEN_BRAW_CLIP") else {
        eprintln!("skipped: CRISPEN_BRAW_CLIP is not set");
        return;
    };
    let mut s = Session::new();
    let clip = s.import(path.as_ref(), None).unwrap();
    let info = s.media_info(clip).unwrap();
    // An edit list finds the clip again by reel and the camera's timecode.
    let dir = Dir::new("raw-edl");
    let start = info.timecode.clone().expect("cameras write timecode");
    let first = core::edl::frames_at(&start, info.fps).unwrap();
    let code = |n| core::edl::timecode(first + n, info.fps, start.contains(';')).unwrap();
    let reel = std::path::Path::new(&path).file_stem().unwrap();
    let line = format!(
        "001  {}  V  C  {} {} 01:00:00:00 01:00:00:10\n",
        reel.to_string_lossy(),
        code(5),
        code(15)
    );
    std::fs::write(dir.0.join("a.edl"), line).unwrap();
    let found = s.import_edit(&dir.0.join("a.edl"), &[]).unwrap();
    let range = s.project().clip(found.clips[0]).unwrap().range;
    assert_eq!(range, Some([5, 14]));
    let shot = info.raw.unwrap();
    let small = FrameOptions::fit(320, 180);
    let mean = |s: &mut Session| {
        let f = s.render(clip, 0, &small).unwrap();
        let px = s.read_rgba8(&f).unwrap();
        px.iter().map(|v| *v as f64).sum::<f64>() / px.len() as f64
    };
    let before = mean(&mut s);
    let darker = RawSettings {
        exposure: Some(shot.exposure - 2.0),
        ..Default::default()
    };
    s.set_raw(clip, darker, None).unwrap();
    assert!(mean(&mut s) < before - 5.0);
    let wrong = RawSettings {
        iso: Some(7),
        ..Default::default()
    };
    assert!(s.set_raw(clip, wrong, None).is_err());
    assert_eq!(s.project().clip(clip).unwrap().raw, darker);
    assert!(s.undo());
    assert_eq!(mean(&mut s), before);
}

/// Where the camera points in frame `n` of a shaky shot, in pixels.
fn shake(n: u32) -> [f32; 2] {
    let n = n as f32;
    [6.0 * (n * 2.1).sin(), 5.0 * (n * 1.7).cos() - 5.0]
}

fn wall(x: f32, y: f32) -> [f32; 3] {
    let v = 0.5 + 0.2 * (x * 0.21).sin() * (y * 0.17).cos() + 0.2 * (x * 0.07 + y * 0.11).sin();
    [v, 0.8 * v, 0.5]
}

#[test]
fn drifting_exposure_and_white_balance_are_taken_back() {
    let d = Dir::new("drift");
    let srgb = ColorSpace::SRGB.transfer;
    let files = d.sequence(12, |n, x, y| {
        // The camera pans to the right, opens up and turns blue.
        let t = n as f32 / 11.0;
        let light = [0.7 * t, 0.8 * t, 1.1 * t];
        let c = wall(x as f32 + n as f32 * 4.0, y as f32);
        std::array::from_fn(|i| {
            srgb.encode(srgb.decode(c[i] * 0.8) * light[i].exp2())
                .min(1.0)
        })
    });
    let mut s = Session::new();
    let clip = s.import(&files, None).unwrap();
    let t = Target::clip(clip);
    // A part of the wall, where it is on each frame.
    let part = |s: &mut Session, frame: u32| -> [f32; 3] {
        let i = render(s, clip, frame);
        let from = 200 - frame * 4;
        let mut sum = [0.0; 3];
        for (x, y) in (60..120).flat_map(|y| (from..from + 60).map(move |x| (x, y))) {
            sum = std::array::from_fn(|c| sum[c] + i.at(x, y)[c] / 3600.0);
        }
        sum
    };
    let apart = |a: [f32; 3], b: [f32; 3]| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);
    let right = part(&mut s, 5);
    assert!(apart(right, part(&mut s, 11)) > 0.06);

    // From the middle to both ends, with a stop on the way.
    let some = s
        .measure_light(t, 1, 5, &mut None, Duration::ZERO, Some("a"))
        .unwrap();
    assert_eq!((some.frames, some.of), (2, 12));
    let all = s
        .measure_light(t, 1, 0, &mut None, Duration::from_secs(60), Some("a"))
        .unwrap();
    assert!(all.is_complete());
    for frame in 0..12 {
        let off = apart(right, part(&mut s, frame));
        assert!(off < 0.008, "frame {frame} is off by {off}");
    }
    // Only the color, so that the brightness still changes.
    s.edit_node(t, 1, None, |c| c.steady.exposure = 0.0)
        .unwrap();
    let [r, g, b] = part(&mut s, 11);
    assert!(g > right[1] + 0.05);
    let ratio = |a: f32, b: f32| srgb.decode(a) / srgb.decode(b);
    assert!((ratio(b, r) / ratio(right[2], right[0]) - 1.0).abs() < 0.1);
    s.undo();
    s.undo();
    let graph = &s.project().grade(t).unwrap().graph;
    assert_eq!(*graph.corrector(1).unwrap(), Corrector::default());
}

#[test]
fn a_neutral_is_picked_under_a_known_light() {
    use crispen::core::color::LightSource;
    let d = Dir::new("known-light");
    let files = d.sequence(1, |_, _, _| [0.55, 0.42, 0.25]);
    let mut s = Session::new();
    let clip = s.import(&files, None).unwrap();
    let t = Target::clip(clip);
    s.edit_node(t, 1, None, |c| c.adaptation.from.light = LightSource::D50)
        .unwrap();
    let [r, _, b, _] = render(&mut s, clip, 0).at(100, 100);
    assert!((r, b) != (0.55, 0.25) && b > 0.26, "{r} {b}");
    s.pick_white(t, 1, 0, [0.5, 0.5]).unwrap();
    let [r, g, b, _] = render(&mut s, clip, 0).at(100, 100);
    assert!((r - g).abs() < 5e-3 && (g - b).abs() < 5e-3, "{r} {g} {b}");
}

#[test]
fn a_shaky_clip_is_analyzed_and_steadied() {
    let d = Dir::new("shaky");
    let files = d.sequence(12, |n, x, y| {
        let [dx, dy] = shake(n);
        wall(x as f32 + dx, y as f32 + dy)
    });
    let mut s = Session::new();
    let clip = s.import(&files, None).unwrap();
    // What moves between the first frame and another, away from the edges.
    let moving = |s: &mut Session, frame: u32| {
        let (a, b) = (render(s, clip, 0), render(s, clip, frame));
        let middle = |i: &Image| -> Vec<f32> {
            (30..150)
                .flat_map(|y| (30..290).map(move |x| (x, y)))
                .map(|(x, y)| i.at(x, y)[0])
                .collect()
        };
        let pairs = middle(&a).into_iter().zip(middle(&b));
        pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
    };
    assert!(moving(&mut s, 3) > 0.1);

    // It can stop on the way and go on later, as one undo step.
    let some = s.analyze_movement(clip, Duration::ZERO, Some("a")).unwrap();
    assert_eq!((some.frames, some.of), (2, 12));
    let all = s
        .analyze_movement(clip, Duration::from_secs(60), Some("a"))
        .unwrap();
    assert!(all.is_complete());
    s.edit(None, |p| {
        p.clip_mut(clip)?.stabilizer.mode = Steadiness::Lock;
        Ok(())
    })
    .unwrap();
    for frame in 1..12 {
        let left = moving(&mut s, frame);
        assert!(left < 0.03, "frame {frame} still moves by {left}");
    }
    // Filling the frame leaves no black edge anywhere.
    for frame in 0..12 {
        let i = render(&mut s, clip, frame);
        let dark = |x, y| i.at(x, y)[2] < 0.4;
        assert!(
            ![(0, 0), (319, 0), (0, 179), (319, 179)]
                .map(|(x, y)| dark(x, y))
                .contains(&true)
        );
    }
    s.undo();
    s.undo();
    assert_eq!(s.analyzed(clip).unwrap().frames, 0);
}

#[test]
fn only_the_frames_in_use_are_measured() {
    let d = Dir::new("part-of-a-file");
    // Before the shot, the camera goes far away; within it, the light changes too.
    let files = d.sequence(20, |n, x, y| {
        let [dx, dy] = shake(n);
        let far = if n < 8 { 300.0 } else { 0.0 };
        let c = wall(x as f32 + dx + far, y as f32 + dy);
        c.map(|v| v * (1.0 - 0.01 * n as f32))
    });
    let mut s = Session::new();
    let clip = s.import(&files, None).unwrap();
    let t = Target::clip(clip);
    let use_frames = |s: &mut Session, range| {
        s.edit(None, |p| {
            p.clip_mut(clip)?.range = Some(range);
            Ok(())
        })
        .unwrap()
    };
    use_frames(&mut s, [10, 15]);
    let long = Duration::from_secs(60);
    let all = s.analyze_movement(clip, long, None).unwrap();
    assert_eq!((all.frames, all.of), (6, 6));
    let light = s.measure_light(t, 1, 0, &mut None, long, None).unwrap();
    assert_eq!((light.frames, light.of), (6, 6));
    let measured = |s: &Session| {
        let c = s.project().clip(clip).unwrap();
        let steady = &c.grade().graph.corrector(1).unwrap().steady;
        let path = &c.stabilizer;
        let spans = [
            (path.from, path.path.len()),
            (steady.from, steady.stops.len()),
        ];
        (spans, c.framing(10, [320, 180]), path.path.clone())
    };
    let (spans, short, path) = measured(&s);
    assert_eq!(spans, [(10, 6), (10, 6)]);

    // A longer shot goes on from there at both ends, and agrees with one that was
    // measured at once.
    use_frames(&mut s, [8, 17]);
    let some = s.analyzed(clip).unwrap();
    assert_eq!((some.frames, some.of), (6, 10));
    s.analyze_movement(clip, long, None).unwrap();
    s.measure_light(t, 1, 0, &mut None, long, None).unwrap();
    let (spans, _, longer) = measured(&s);
    assert_eq!(spans, [(8, 10), (8, 10)]);
    assert_eq!(longer[2..8], path[..]);
    let mut other = Session::new();
    let again = other.import(&files, None).unwrap();
    other
        .edit(None, |p| {
            p.clip_mut(again)?.range = Some([8, 17]);
            Ok(())
        })
        .unwrap();
    other.analyze_movement(again, long, None).unwrap();
    let at_once = &other.project().clip(again).unwrap().stabilizer.path;
    for (a, b) in longer.iter().zip(at_once) {
        let a = longer[0].inverse().then(a);
        assert!((a.dx - b.dx).hypot(a.dy - b.dy) < 1e-3, "{a:?} {b:?}");
    }

    // Used shorter again, it is steadied as before.
    use_frames(&mut s, [10, 15]);
    assert_eq!(measured(&s).1, short);
    assert!(s.analyzed(clip).unwrap().is_complete());
    // Another part of the file begins anew.
    use_frames(&mut s, [0, 3]);
    assert_eq!(s.analyzed(clip).unwrap().frames, 0);
    s.analyze_movement(clip, long, None).unwrap();
    s.measure_light(t, 1, 9, &mut None, long, None).unwrap();
    assert_eq!(measured(&s).0, [(0, 4), (0, 4)]);
}

#[test]
fn a_matte_file_is_checked_and_used() {
    let d = Dir::new("matte");
    let mut s = Session::new();
    let clip = s.import(&d.sequence(1, |_, _, _| [0.4; 3]), None).unwrap();
    let t = Target::clip(clip);
    let half = d.0.join("half.png");
    let px = (0..160 * 90)
        .map(|i| [if i % 160 < 80 { 65535 } else { 0 }; 4])
        .collect();
    let space = ColorSpace::SRGB;
    save(
        &half,
        StillFormat::Png16,
        160,
        90,
        &PixelBuffer::U16(px),
        space,
    )
    .unwrap();

    let plain = render(&mut s, clip, 0);
    let before = s.revision();
    let gone = json!({"matte": {"path": d.0.join("gone.png")}});
    assert!(s.set_params(t, 1, &gone, None).is_err());
    assert_eq!(s.revision(), before);
    let patch = json!({"matte": {"path": half}, "primaries": {"offset": {"master": 0.1}}});
    s.set_params(t, 1, &patch, None).unwrap();
    let out = render(&mut s, clip, 0);
    assert!(out.at(40, 90)[0] > plain.at(40, 90)[0] + 0.05);
    assert!((out.at(280, 90)[0] - plain.at(280, 90)[0]).abs() < 0.005);
    assert!(s.use_matte(t, 1, &d.0.join("gone.png")).is_err());
    s.use_matte(t, 1, &half).unwrap();
    let (_, dropped) = s.bake_lut(clip, 0, 9, None).unwrap();
    assert!(dropped.contains(&"external matte"), "{dropped:?}");
}

#[test]
fn another_sky_comes_from_a_file_and_stays_with_its_shot() {
    let d = Dir::new("sky");
    let mut s = Session::new();
    let files = d.sequence(2, |_, _, _| [0.2, 0.3, 0.4]);
    let clip = s.import(&files, None).unwrap();
    let t = Target::clip(clip);
    // Another size and encoding than the clip.
    let path = d.0.join("sky.exr");
    let red = vec![[0.4f32, 0.05, 0.05, 1.0]; 64 * 32];
    let linear: ColorSpace = "acescg".parse().unwrap();
    save(
        &path,
        StillFormat::Exr16,
        64,
        32,
        &PixelBuffer::F32(red),
        linear,
    )
    .unwrap();

    let revision = s.revision();
    let gone = json!({"sky": {"kind": "picture", "path": d.0.join("gone.png")}});
    assert!(s.set_params(t, 1, &gone, None).is_err());
    assert!(s.use_sky(t, 1, &d.0.join("gone.png")).is_err());
    assert_eq!(s.revision(), revision);
    s.use_sky(t, 1, &path).unwrap();
    let here = json!({"windows": [{"shape": {"kind": "linear", "softness": [0, 0, 0, 0]}, "center": [0.0, 0.5],
        "size": [0.5, 2.0]}]});
    s.set_params(t, 1, &here, None).unwrap();
    let o = render(&mut s, clip, 1);
    let (left, right) = (o.at(40, 90), o.at(280, 90));
    assert!(left[0] > 2.0 * left[1], "{left:?}");
    assert!(right[2] > right[0], "{right:?}");

    // A saved grade knows the file's name alone, and the node is off in another shot.
    let grade = d.0.join("look.crispengrade");
    s.save_grade(GradeSource::Clip(t, 1), &grade).unwrap();
    let text = std::fs::read_to_string(&grade).unwrap();
    assert!(text.contains("sky.exr"));
    assert!(!text.contains(&*d.0.to_string_lossy()));
    let off = s.load_grade(&grade, t, false).unwrap();
    assert_eq!(off, [1]);
    let c = s.project().grade(t).unwrap().graph.corrector(1).unwrap();
    assert!(!c.sky.is_active() && c.sky.path.is_empty());
}

#[test]
fn black_and_white_are_picked_from_the_picture() {
    let d = Dir::new("levels");
    let mut s = Session::new();
    // Tinted dark and bright patches in a flat picture.
    let files = d.sequence(1, |_, x, _| match x {
        0..100 => [0.22, 0.20, 0.26],
        220.. => [0.80, 0.72, 0.66],
        _ => [0.5, 0.45, 0.45],
    });
    let clip = s.import(&files, None).unwrap();
    let t = Target::clip(clip);
    s.pick_level(t, 1, 0, [0.1, 0.5], Level::Black).unwrap();
    s.pick_level(t, 1, 0, [0.9, 0.5], Level::White).unwrap();
    let o = render(&mut s, clip, 0);
    let (dark, bright) = (o.at(40, 90), o.at(280, 90));
    let cast = |p: [f32; 4]| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
    assert!(dark[1] < 0.08 && cast(dark) < 0.02, "{dark:?}");
    assert!(bright[1] > 0.85 && cast(bright) < 0.02, "{bright:?}");
    // Black cannot be made white.
    assert!(s.pick_level(t, 1, 0, [2.0, 0.5], Level::White).is_err());
}

#[test]
fn an_edit_list_becomes_trimmed_clips() {
    let dir = Dir::new("edl");
    // Two takes of one name, told apart by their frame numbers.
    for (take, from) in [("a", 1000), ("b", 5000)] {
        let folder = dir.0.join(take);
        std::fs::create_dir_all(&folder).unwrap();
        for n in 0..48 {
            let px = PixelBuffer::U8(vec![[n as u8 * 5, 60, 90, 255]; 64 * 36]);
            let file = folder.join(format!("shot.{:04}.png", from + n));
            save(&file, StillFormat::Png8, 64, 36, &px, ColorSpace::SRGB).unwrap();
        }
    }
    let list = dir.0.join("edit.edl");
    // Frame 5012 at 24 fps is 00:03:28:20.
    let text = "TITLE: Test\n\
        001  AX  V  C  00:03:28:20 00:03:29:08 01:00:00:00 01:00:00:12\n\
        * FROM CLIP NAME: shot.[5000-5047].png\n\
        * ASC_SOP (1.2 1 1)(0 0 0)(1 1 1)\n* ASC_SAT 0.5\n\
        * LOC: 01:00:00:05 RED     sky too bright\n* LOC: 01:00:09:00 RED     not here\n\
        002  AX  V  C  00:00:41:16 00:00:41:20 01:00:00:12 01:00:00:16\n\
        * FROM CLIP NAME: shot.[1000-1047].png\n\
        003  AX  V  C  00:00:10:00 00:00:11:00 01:00:00:16 01:00:01:16\n\
        * FROM CLIP NAME: shot.[1000-1047].png\n\
        004  AX  V  C  00:00:10:00 00:00:11:00 01:00:01:16 01:00:02:16\n\
        * FROM CLIP NAME: elsewhere.mov\n";
    std::fs::write(&list, text).unwrap();
    let mut s = Session::new();
    let done = s.import_edit(&list, std::slice::from_ref(&dir.0)).unwrap();
    assert_eq!(done.clips.len(), 2, "{done:?}");
    assert_eq!(done.missing.len(), 2);
    assert!(done.missing[0].contains("outside the file"), "{done:?}");
    assert!(done.missing[1].contains("elsewhere.mov"), "{done:?}");
    let clip = s.project().clip(done.clips[0]).unwrap().clone();
    assert!(clip.path.starts_with(dir.0.join("b")));
    assert_eq!(clip.range, Some([12, 23]));
    let c = clip.grade().graph.corrector(clip.grade().graph.output);
    assert_eq!(c.unwrap().primaries.saturation, 0.5);
    let note = Marker {
        frame: 17,
        color: MarkColor::Red,
        note: "sky too bright".into(),
    };
    assert_eq!(clip.markers, [note]);
    let second = s.project().clip(done.clips[1]).unwrap();
    assert_eq!(second.range, Some([0, 3]));

    // An export covers what the edit uses.
    let request = ExportRequest {
        clip: done.clips[0],
        followed_by: Vec::new(),
        path: dir.0.join("out.####.png"),
        format: ExportFormat::Still(StillFormat::Png8),
        range: None,
        output: None,
        fit: None,
        eyes: Eyes::default(),
        light: LightInfo::Unknown,
        burn_in: BurnIn::default(),
        at_speed: false,
        overwrite: false,
    };
    let job = s.start_export(request).unwrap();
    while job.status().state == JobState::Running {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        (job.status().state, job.status().total),
        (JobState::Done, 12)
    );
    assert!(dir.0.join("out.0012.png").exists() && dir.0.join("out.0023.png").exists());

    // The whole edit in one file, with a shot of another shape in black bars.
    let tall = dir.0.join("tall.png");
    let px = PixelBuffer::U8(vec![[200, 200, 200, 255]; 36 * 72]);
    save(&tall, StillFormat::Png8, 36, 72, &px, ColorSpace::SRGB).unwrap();
    let last = s.import(&tall, None).unwrap();
    s.edit_node(Target::clip(last), 1, None, |c| {
        c.primaries.offset.master = 0.1
    })
    .unwrap();
    let whole = ExportRequest {
        clip: done.clips[0],
        followed_by: vec![done.clips[1], last],
        path: dir.0.join("whole.####.png"),
        format: ExportFormat::Still(StillFormat::Png8),
        range: None,
        output: None,
        fit: None,
        eyes: Eyes::default(),
        light: LightInfo::Unknown,
        burn_in: BurnIn::default(),
        at_speed: false,
        overwrite: false,
    };
    let trimmed = ExportRequest {
        range: Some([0, 1]),
        ..whole.clone()
    };
    assert!(s.start_export(trimmed).is_err());
    let job = s.start_export(whole).unwrap();
    while job.status().state == JobState::Running {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        (job.status().state, job.status().total),
        (JobState::Done, 17)
    );
    let picture = |n: u32| {
        let file = dir.0.join(format!("whole.{n:04}.png"));
        Media::open(&file).unwrap().read(0).unwrap().to_image()
    };
    let red = |n: u32| (picture(n).at(30, 15)[0] * 255.0 / 5.0).round();
    assert_eq!([red(12), red(15)], [0.0, 3.0], "the second shot, untouched");
    let end = picture(16);
    assert_eq!([end.width, end.height], [64, 36]);
    assert!(end.at(32, 18)[1] > 0.7);
    assert_eq!(end.at(4, 18)[1], 0.0);

    s.undo();
    s.undo();
    s.undo();
    assert!(s.project().clips.is_empty(), "one step");
    let e = s.import_edit(&list, &[]).unwrap_err().to_string();
    assert!(e.contains("none of the 4 shots"), "{e}");
}

#[test]
fn grades_follow_shots_into_another_project() {
    let dir = Dir::new("trace");
    let a = dir.sequence(6, gradient);
    let other = dir.0.join("other.png");
    let grey = PixelBuffer::U8(vec![[99; 4]; 64 * 36]);
    save(&other, StillFormat::Png8, 64, 36, &grey, ColorSpace::SRGB).unwrap();
    let table = |k: f32| Lut::from_fn_3d("look", 5, move |c| c.map(|v| v * k));

    let mut old = Session::new();
    old.import(&other, None).unwrap();
    let from = old.import(&a, None).unwrap();
    old.add_lut("look", table(0.5)).unwrap();
    old.set_group(from, Some("day")).unwrap();
    old.edit_node(Target::clip(from), 1, None, |c| {
        c.primaries.gain.master = 1.2;
        c.lut = Some(LutRef {
            name: "look".into(),
            ..Default::default()
        });
    })
    .unwrap();
    let want = render(&mut old, from, 2);
    let file = dir.0.join("old.crispen");
    old.save(&file).unwrap();

    // The new project has another table of that name and another order.
    let mut new = Session::new();
    new.add_lut("look", table(0.9)).unwrap();
    let to = new.import(&a, None).unwrap();
    let loner = dir.0.join("loner.png");
    std::fs::copy(&other, &loner).unwrap();
    let loner = new.import(&loner, None).unwrap();
    let traced = new.color_trace(&file, &[]).unwrap();
    assert_eq!(traced.matched, [(to, "src.####.png".to_owned())]);
    assert_eq!(traced.unmatched, [loner]);
    assert_eq!(difference(&want, &render(&mut new, to, 2)), 0.0);
    assert!(new.project().groups.contains_key("day"));
    let names: Vec<_> = new.luts().names().map(str::to_owned).collect();
    assert_eq!(names, ["look", "look 2"]);
    assert_eq!(new.luts().get("look"), Some(&table(0.9)));
    // Tracing again finds the table it already brought.
    new.color_trace(&file, &[to]).unwrap();
    assert_eq!(new.luts().names().count(), 2);
}

#[test]
fn shared_nodes_change_together() {
    let dir = Dir::new("shared");
    let a = dir.sequence(2, gradient);
    let mut s = Session::new();
    let [x, y, z] = [(); 3].map(|()| s.import(&a, None).unwrap());
    let gain = |s: &Session, c, n| {
        let g = &s.project().clip(c).unwrap().grade().graph;
        g.corrector(n).unwrap().primaries.gain.master
    };
    let set = |s: &mut Session, c, n, v| {
        s.edit_node(Target::clip(c), n, None, |c| c.primaries.gain.master = v)
            .unwrap();
    };
    set(&mut s, x, 1, 1.5);
    s.share_node(Target::clip(x), 1, Some("camera A")).unwrap();
    // Joining takes over the settings, whatever the node had before.
    set(&mut s, y, 1, 0.7);
    s.share_node(Target::clip(y), 1, Some("camera A")).unwrap();
    assert_eq!(
        [gain(&s, x, 1), gain(&s, y, 1), gain(&s, z, 1)],
        [1.5, 1.5, 1.0]
    );
    // The object chosen in one shot is no business of the other.
    s.edit_node(Target::clip(y), 1, None, |c| {
        c.primaries.gain.master = 2.0;
        c.object.mask = "object-1".into();
    })
    .unwrap();
    assert_eq!(gain(&s, x, 1), 2.0);
    let own = s.project().clip(x).unwrap().grade().graph.clone();
    assert!(own.corrector(1).unwrap().object.mask.is_empty());
    assert_eq!(s.shared_nodes(), ["camera A"]);
    s.undo();
    assert_eq!([gain(&s, x, 1), gain(&s, y, 1)], [1.5, 1.5], "one step");
    s.share_node(Target::clip(y), 1, None).unwrap();
    set(&mut s, x, 1, 3.0);
    assert_eq!([gain(&s, x, 1), gain(&s, y, 1)], [3.0, 1.5]);

    // A tree behind another one renders like both in turn.
    let look = s.project().clip(x).unwrap().grade().clone();
    s.set_keyframe(
        Target::clip(x),
        1,
        "primaries.gain.r",
        0,
        Some(0.5),
        Interpolation::Hold,
    )
    .unwrap();
    let keyed = s.project().clip(x).unwrap().grade().clone();
    s.append_grade(Target::clip(z), &keyed).unwrap();
    let g = s.project().clip(z).unwrap().grade();
    assert_eq!((g.graph.nodes.len(), g.graph.output), (2, 2));
    assert_eq!((g.animation[0].node, gain(&s, z, 2)), (2, 3.0));
    let (alone, behind) = (render(&mut s, x, 1), render(&mut s, z, 1));
    assert_eq!(difference(&alone, &behind), 0.0);
    // It is still shared there, so that editing it reaches the first clip.
    set(&mut s, z, 2, 1.1);
    assert_eq!(gain(&s, x, 1), 1.1);
    assert_eq!(look.graph.nodes[0].shared.as_deref(), Some("camera A"));
}

/// A film whose frame number is its brightness, with a steady tone.
fn film(path: &std::path::Path, frames: u32, tone: u32) {
    let picture = format!(
        "color=black:s=64x36:r=24:d={},geq=lum='16+N*4':cb=128:cr=128",
        frames as f64 / 24.0
    );
    let sound = format!("sine=frequency={tone}:sample_rate=48000");
    let done = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "lavfi", "-i", &picture])
        .args(["-f", "lavfi", "-i", &sound, "-shortest"])
        .args(["-c:v", "prores_ks", "-c:a", "pcm_s16le"])
        .arg(path)
        .status();
    assert!(done.unwrap().success());
}

#[test]
fn an_aaf_edit_finds_its_media_by_name() {
    let dir = Dir::new("aaf");
    for name in ["one", "two"] {
        for n in 0..300 {
            let px = PixelBuffer::U8(vec![[90, 60, 90, 255]; 4]);
            let file = dir.0.join(format!("{name}.{n:04}.png"));
            save(&file, StillFormat::Png8, 2, 2, &px, ColorSpace::SRGB).unwrap();
        }
    }
    let packed = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../crispen-core/tests/data/cut.aaf.gz"
    );
    let bytes = std::process::Command::new("gzip")
        .args(["-dc", packed])
        .output()
        .unwrap()
        .stdout;
    let list = dir.0.join("cut.aaf");
    std::fs::write(&list, bytes).unwrap();
    let mut s = Session::new();
    let done = s.import_edit(&list, std::slice::from_ref(&dir.0)).unwrap();
    assert_eq!((done.clips.len(), done.missing.len()), (6, 0), "{done:?}");
    let clips = &s.project().clips;
    assert_eq!(clips[3].range, Some([100, 159]));
    assert_eq!(clips[3].placement.dissolve, 20);
    assert_eq!(
        (clips[4].placement.speed, clips[4].placement.gap),
        (2.0, 10)
    );
    assert_eq!(clips[5].range, Some([200, 219]));
    assert_eq!(clips[5].placement.speed, -1.0);
}

/// How loud a file is at a pitch, from `from` for `length` seconds.
fn loudness(path: &std::path::Path, tone: u32, from: f64, length: f64) -> f32 {
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-ss", &from.to_string()])
        .arg("-i")
        .arg(path)
        .args(["-t", &length.to_string(), "-map", "0:a:0", "-ac", "1"])
        .args(["-ar", "48000", "-f", "f32le", "pipe:1"])
        .output()
        .unwrap();
    let samples = out.stdout.as_chunks().0;
    let n = samples.len() as f32;
    let (mut re, mut im) = (0.0, 0.0);
    for (i, b) in samples.iter().enumerate() {
        let v = f32::from_le_bytes(*b);
        let a = i as f32 * tone as f32 / 48_000.0 * std::f32::consts::TAU;
        re += v * a.cos();
        im += v * a.sin();
    }
    re.hypot(im) * 2.0 / n
}

#[test]
fn an_xml_edit_plays_with_speeds_dissolves_and_sound() {
    if !crispen::io::ffmpeg_available() {
        eprintln!("skipped: no ffmpeg");
        return;
    }
    let dir = Dir::new("xml");
    let [a, b] = ["a one.mov", "b.mov"].map(|n| dir.0.join(n));
    film(&a, 48, 440);
    film(&b, 48, 1000);
    let address = |p: &std::path::Path| p.display().to_string().replace(' ', "%20");
    // a for a second; b dissolves in over 6 frames around the cut; a gap of 4;
    // a again, twice as fast and backwards.
    let list = dir.0.join("cut.fcpxml");
    let text = format!(
        r#"<fcpxml version="1.10"><resources><format id="f" frameDuration="1/24s"/>
        <asset id="a" name="a" start="0s" hasVideo="1" src="file://{}"/>
        <asset id="b" name="b" start="0s" hasVideo="1" src="file://{}"/></resources>
        <project><sequence format="f"><spine>
        <asset-clip ref="a" offset="0s" start="0s" duration="1s"/>
        <transition name="Cross Dissolve" offset="21/24s" duration="6/24s"/>
        <asset-clip ref="b" offset="1s" start="12/24s" duration="1s"/>
        <gap offset="2s" duration="4/24s"/>
        <asset-clip ref="a" offset="52/24s" start="0s" duration="12/24s"><timeMap>
        <timept time="0s" value="2s"/><timept time="1s" value="0s"/></timeMap></asset-clip>
        </spine></sequence></project></fcpxml>"#,
        address(&a),
        address(&b)
    );
    std::fs::write(&list, text).unwrap();
    let mut s = Session::new();
    // The files are found where the edit says they are.
    let done = s.import_edit(&list, &[]).unwrap();
    assert_eq!((done.clips.len(), done.notes.len()), (3, 0), "{done:?}");
    let place = |s: &Session, i: usize| {
        let c = s.project().clip(done.clips[i]).unwrap();
        let p = c.placement;
        (c.range.unwrap(), p.speed, p.gap, p.dissolve)
    };
    assert_eq!(place(&s, 0), ([0, 20], 1.0, 0, 0));
    assert_eq!(place(&s, 1), ([9, 35], 1.0, 0, 6));
    assert_eq!(place(&s, 2), ([24, 47], -2.0, 4, 0));
    assert_eq!(s.project().frame_rate, Some(24.0));

    // Written the way it was read, so that values come back as they were.
    s.edit(None, |p| {
        p.color.output.space = p.clips[0].source_space;
        Ok(())
    })
    .unwrap();
    let out = dir.0.join("all.mov");
    let job = s
        .start_export(ExportRequest {
            clip: done.clips[0],
            followed_by: done.clips[1..].to_vec(),
            path: out.clone(),
            format: ExportFormat::Video(VideoFormat::ProRes422Hq),
            range: None,
            output: None,
            fit: None,
            eyes: Eyes::default(),
            light: LightInfo::Unknown,
            burn_in: BurnIn::default(),
            at_speed: false,
            overwrite: false,
        })
        .unwrap();
    while job.status().state == JobState::Running {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        (job.status().state, job.status().total),
        (JobState::Done, 64)
    );
    let mut film = Media::open(&out).unwrap();
    assert_eq!(film.info().timecode.as_deref(), Some("01:00:00:00"));
    let mut value = |n: u32| {
        let v = film.read(n).unwrap().to_image().at(32, 18)[1];
        // Back to the number of the frame it came from.
        v * 219.0 / 4.0
    };
    let near = |v: f32, want: f32| assert!((v - want).abs() < 0.6, "{v} is not {want}");
    near(value(10), 10.0);
    // Three of the six frames in: 4/7 of b's frame 12, 3/7 of a's frame 24.
    near(value(24), 12.0 * 4.0 / 7.0 + 24.0 * 3.0 / 7.0);
    near(value(30), 18.0);
    near(value(49), 0.0);
    near(value(52), 47.0);
    near(value(57), 37.0);
    let loud = |tone, from: f64, length: f64| loudness(&out, tone, from / 24.0, length / 24.0);
    let full = loud(440, 4.0, 12.0);
    assert!(full > 0.05, "{full}");
    assert!((loud(1000, 30.0, 12.0) / full - 1.0).abs() < 0.05);
    assert!(loud(1000, 4.0, 12.0) < full * 0.02 && loud(440, 30.0, 12.0) < full * 0.02);
    // Both are heard halfway through the dissolve, and nothing later on.
    assert!(loud(440, 23.0, 2.0) > full * 0.3 && loud(1000, 23.0, 2.0) > full * 0.3);
    assert!(loud(440, 52.0, 10.0) < full * 0.02);
    let left = std::fs::read_dir(&dir.0).unwrap().flatten();
    assert!(
        !left
            .into_iter()
            .any(|e| e.path().to_string_lossy().contains(".sound"))
    );
}

#[test]
fn objects_of_a_finished_render_are_graded_alone() {
    use exr::prelude::{
        AnyChannel, AnyChannels, AttributeValue, Encoding, FlatSamples, Layer, LayerAttributes,
        Text, WritableImage,
    };
    let d = Dir::new("render");
    let (w, h) = (32, 16);
    let half = |a: f32, b: f32| {
        let v = (0..w * h).map(|i| if i % w < w / 2 { a } else { b });
        FlatSamples::F32(v.collect())
    };
    let mut attributes = LayerAttributes::default();
    for (key, value) in [
        ("name", "Objects"),
        ("manifest", r#"{"Car":"40000001","Road":"40000002"}"#),
    ] {
        let key = Text::from(format!("cryptomatte/0000001/{key}").as_str());
        attributes
            .other
            .insert(key, AttributeValue::Text(value.into()));
    }
    let list = vec![
        AnyChannel::new("R", half(0.2, 0.2)),
        AnyChannel::new("G", half(0.2, 0.2)),
        AnyChannel::new("B", half(0.2, 0.2)),
        AnyChannel::new(
            "Objects00.R",
            half(f32::from_bits(0x4000_0001), f32::from_bits(0x4000_0002)),
        ),
        AnyChannel::new("Objects00.G", half(1.0, 1.0)),
    ];
    let part = Layer::new(
        (w, h),
        attributes,
        Encoding::UNCOMPRESSED,
        AnyChannels::sort(list.into()),
    );
    let path = d.0.join("render.exr");
    exr::prelude::Image::from_layer(part)
        .write()
        .to_file(&path)
        .unwrap();

    let mut s = Session::new();
    let clip = s.import(&path, None).unwrap();
    let before = render(&mut s, clip, 0);
    let seen = s.rendered_objects(clip, 0, [0.25, 0.5]).unwrap();
    assert_eq!(seen, ["Objects/Car"]);
    let node = s.grade_layer(clip, &seen[0]).unwrap();
    s.edit_node(Target::clip(clip), node, None, |c| {
        c.hdr.global.exposure = 1.0
    })
    .unwrap();
    let after = render(&mut s, clip, 0);
    assert!(after.at(8, 8)[0] > before.at(8, 8)[0] + 0.1);
    assert_eq!(after.at(24, 8), before.at(24, 8));
    assert!(s.grade_layer(clip, "Objects/Train").is_err());
}

#[test]
fn a_window_is_posed_at_frames_and_let_go_again() {
    let d = Dir::new("poses");
    let mut s = Session::new();
    let clip = s.import(&d.sequence(8, gradient), None).unwrap();
    let t = Target::clip(clip);
    let round = json!({"windows": [{"rotation": 10.0}]});
    s.set_params(t, 1, &round, None).unwrap();
    s.pose_window(t, 1, 0, 2).unwrap();
    let turn = |r: f32| json!({"windows": {"0": {"rotation": r}}});
    s.set_params_at(t, 1, &turn(30.0), 6, None).unwrap();
    s.set_params_at(t, 1, &turn(50.0), 6, None).unwrap();
    let window = |s: &Session| {
        s.project()
            .grade(t)
            .unwrap()
            .graph
            .corrector(1)
            .unwrap()
            .windows[0]
            .clone()
    };
    let turns = |w: &Window| {
        let of = |p: &WindowPose| (p.frame, p.rotation);
        w.poses.iter().map(of).collect::<Vec<_>>()
    };
    assert_eq!(turns(&window(&s)), [(2, 10.0), (6, 50.0)]);
    assert_eq!(window(&s).pose_at(3).unwrap().rotation, 20.0);

    assert!(s.remove_window_pose(t, 1, 0, Some(3)).is_err());
    assert!(s.pose_window(t, 1, 1, 0).is_err());
    s.remove_window_pose(t, 1, 0, Some(2)).unwrap();
    assert_eq!(turns(&window(&s)), [(6, 50.0)]);
    s.remove_window_pose(t, 1, 0, None).unwrap();
    assert_eq!((window(&s).poses.len(), window(&s).rotation), (0, 50.0));
    s.undo();
    assert_eq!(turns(&window(&s)), [(6, 50.0)]);
}

#[test]
fn dead_pixels_are_covered_in_the_whole_clip() {
    let d = Dir::new("dead-pixels");
    // A camera that pans over soft shapes, with two broken pixels.
    let path = d.sequence(12, |n, x, y| {
        let (a, b) = ((x + 9 * n) as f32, (y + 4 * n) as f32);
        let v = 0.4 + 0.2 * (a * 0.13).sin() * (b * 0.09).cos();
        match (x, y) {
            (100, 60) => [1.0; 3],
            (250, 120) => [0.9, v, v],
            _ => [v; 3],
        }
    });
    let mut s = Session::new();
    let clip = s.import(&path, None).unwrap();
    let places = |s: &Session| {
        let all = s.project().clip(clip).unwrap().dead_pixels.iter();
        let mut all: Vec<_> = all.map(|p| p.at).collect();
        all.sort_unstable();
        all
    };
    assert_eq!(s.find_dead_pixels(clip).unwrap(), 2);
    assert_eq!(places(&s), [[100, 60], [250, 120]]);
    // Nothing new, and no step to undo.
    assert_eq!(s.find_dead_pixels(clip).unwrap(), 0);

    let o = FrameOptions::default();
    let f = s.render(clip, 7, &o).unwrap();
    let i = s.read(&f).unwrap();
    for [x, y] in [[100, 60], [250, 120]] {
        let (v, beside) = (i.at(x, y), i.at(x + 4, y));
        assert!(
            (0..3).all(|c| (v[c] - beside[c]).abs() < 0.12),
            "{v:?} {beside:?}"
        );
    }

    // A click shows one again, and the next one covers it. Framing is counted in.
    s.edit(None, |p| {
        p.clip_mut(clip)?.sizing.flip_x = true;
        Ok(())
    })
    .unwrap();
    let at = [1.0 - 101.0 / 320.0, 61.0 / 180.0];
    assert!(!s.mark_dead_pixel(clip, 3, at).unwrap());
    assert_eq!(places(&s), [[250, 120]]);
    assert!(s.mark_dead_pixel(clip, 3, at).unwrap());
    assert_eq!(places(&s), [[100, 60], [250, 120]]);
    let calm = s.mark_dead_pixel(clip, 3, [0.5, 0.9]).unwrap_err();
    assert!(calm.to_string().contains("no pixel stands out"), "{calm}");
    for _ in 0..3 {
        assert!(s.undo());
    }
    assert_eq!(places(&s), [[100, 60], [250, 120]]);
    assert!(s.undo());
    assert!(places(&s).is_empty());
}

#[test]
fn fringes_are_found_in_the_colors_of_the_file() {
    let d = Dir::new("fringes");
    // Blocks of many colors, with red a little too large and blue too small.
    let part = |x: f32, y: f32, c: usize| {
        let (x, y) = (x + 0.3 * y + 900.0, y - 0.3 * x + 900.0);
        let tile = |x: f32, y: f32| {
            let h = ((x / 31.0).floor() * 12.99 + (y / 31.0).floor() * 78.23).sin() * 437.5;
            0.3 + 0.4 * h.rem_euclid(1.0) + 0.1 * (h * (c + 2) as f32).rem_euclid(1.0)
        };
        (0..16)
            .map(|k| tile(x + (k % 4) as f32 * 0.5, y + (k / 4) as f32 * 0.5))
            .sum::<f32>()
            / 16.0
    };
    let (w, h) = (960u32, 540u32);
    let picture = |spread: [f32; 3]| -> Vec<[u8; 4]> {
        let pixel = |i: u32| {
            let (x, y) = ((i % w) as f32 - 479.5, (i / w) as f32 - 269.5);
            let v = [0, 1, 2].map(|c| part(x / spread[c], y / spread[c], c));
            [v[0], v[1], v[2], 1.0].map(|v| (v * 255.0).round() as u8)
        };
        (0..w * h).map(pixel).collect()
    };
    let write = |name: &str, spread| {
        let path = d.0.join(name);
        let px = PixelBuffer::U8(picture(spread));
        save(&path, StillFormat::Png8, w, h, &px, ColorSpace::SRGB).unwrap();
        path
    };
    let (good, bad) = (
        write("good.png", [1.0; 3]),
        write("bad.png", [0.997, 1.0, 1.002]),
    );
    let mut s = Session::new();
    let (good, bad) = (
        s.import(&good, None).unwrap(),
        s.import(&bad, None).unwrap(),
    );
    assert_eq!(s.find_fringes(good).unwrap().pixels, 0.0);
    assert_eq!(s.project().clip(good).unwrap().lens, Default::default());

    let show = |s: &mut Session, clip| {
        let f = s.render(clip, 0, &FrameOptions::default()).unwrap();
        s.read(&f).unwrap()
    };
    let differ = |a: &Image, b: &Image| {
        let all = a.pixels.iter().zip(&b.pixels).enumerate();
        let inside = all.filter(|(i, _)| (20..w - 20).contains(&(*i as u32 % w)));
        let (mut sum, mut n) = (0.0, 0.0);
        for (_, (a, b)) in inside {
            sum += (a[0] - b[0]).abs() + (a[2] - b[2]).abs();
            n += 2.0;
        }
        sum / n
    };
    let truth = show(&mut s, good);
    let before = differ(&show(&mut s, bad), &truth);
    let found = s.find_fringes(bad).unwrap();
    assert!(
        (found.red[0] - 0.6).abs() < 0.04 && (found.blue[0] + 0.4).abs() < 0.04,
        "{found:?}"
    );
    let after = differ(&show(&mut s, bad), &truth);
    // As good as with the true numbers. What remains comes from moving a color at all.
    s.edit(None, |p| {
        let lens = &mut p.clip_mut(bad)?.lens;
        (lens.red_fringe, lens.blue_fringe) = (0.6, -0.4);
        (lens.red_edge, lens.blue_edge) = (0.0, 0.0);
        Ok(())
    })
    .unwrap();
    let best = differ(&show(&mut s, bad), &truth);
    assert!(
        after < 0.75 * before && after < 1.03 * best,
        "{before} → {after}, {best}"
    );
    assert!(s.undo());
    assert!(s.undo());
    assert_eq!(s.project().clip(bad).unwrap().lens, Default::default());
}

#[test]
fn dead_pixels_need_a_camera_that_moves() {
    let d = Dir::new("still-camera");
    let path = d.sequence(6, |_, x, y| {
        let v = 0.4 + 0.2 * (x as f32 * 0.13).sin() * (y as f32 * 0.09).cos();
        [if (x, y) == (100, 60) { 1.0 } else { v }; 3]
    });
    let mut s = Session::new();
    let clip = s.import(&path, None).unwrap();
    let e = s.find_dead_pixels(clip).unwrap_err();
    assert!(e.to_string().contains("hardly moves"), "{e}");
    assert!(s.project().clip(clip).unwrap().dead_pixels.is_empty());
}
