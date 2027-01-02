//! 3D scenes: exact colors, and grades of single objects both in the picture and
//! in their textures. Drawing needs a GPU; `CRISPEN_REQUIRE_GPU=1` makes its
//! absence a failure.
#![cfg(feature = "gpu")]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crispen::core::color::{Gamut, ToneMap, Transfer};
use crispen::core::{ColorSpace, Image};
use crispen::io::{PixelBuffer, StillFormat, save};
use crispen::scene3d::{Orbit, SceneCamera};
use crispen::*;
use serde_json::{Value, json};

const SIZE: [u32; 2] = [320, 160];
const RED: [f32; 3] = [0.5, 0.1, 0.05];
const BLUE: [f32; 3] = [0.05, 0.1, 0.5];

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("crispen-scene-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Unit squares seen straight on by a camera that is four units wide: `left` and
/// `right` share one texture, `moving` crosses the picture above them.
fn write_scene(d: &Path, materials: Value) -> PathBuf {
    let texel = |i: u32| {
        if i % 8 < 4 {
            [51, 102, 204, 255]
        } else {
            [204, 102, 51, 255]
        }
    };
    let pixels = (0..64).map(texel).collect();
    let png = d.join("paint.png");
    save(
        &png,
        StillFormat::Png8,
        8,
        8,
        &PixelBuffer::U8(pixels),
        ColorSpace::SRGB,
    )
    .unwrap();
    let mut floats: Vec<f32> = Vec::new();
    for [x, y] in [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]] {
        floats.extend([x, y, 0.0]);
    }
    floats.extend([0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    floats.extend([0.0, 1.0]);
    floats.extend([-1.5, 0.5, 0.0, 1.5, 0.5, 0.0]);
    let mut bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    bytes.extend([0u32, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()));
    std::fs::write(d.join("mesh.bin"), &bytes).unwrap();
    let mesh = |material: u32| {
        json!({"primitives": [{
            "attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 4, "material": material,
        }]})
    };
    let file = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3]}],
        "nodes": [
            {"name": "left", "mesh": 0, "translation": [-1.0, -0.5, 0.0]},
            {"name": "right", "mesh": 0, "translation": [1.0, -0.5, 0.0]},
            {"name": "moving", "mesh": 1, "translation": [-1.5, 0.5, 0.0]},
            {"name": "view", "camera": 0, "translation": [0.0, 0.0, 5.0]},
        ],
        "cameras": [{"type": "orthographic", "orthographic": {
            "xmag": 2.0, "ymag": 1.0, "znear": 0.1, "zfar": 10.0,
        }}],
        "meshes": [mesh(0), mesh(1)],
        "materials": materials,
        "textures": [{"source": 0, "sampler": 0}],
        "images": [{"uri": "paint.png"}],
        "samplers": [{"magFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
        "animations": [{
            "name": "cross",
            "samplers": [{"input": 2, "output": 3}],
            "channels": [{"sampler": 0, "target": {"node": 2, "path": "translation"}}],
        }],
        "buffers": [{"uri": "mesh.bin", "byteLength": bytes.len()}],
        "bufferViews": [{"buffer": 0, "byteLength": bytes.len()}],
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [-0.5, -0.5, 0.0], "max": [0.5, 0.5, 0.0]},
            {"bufferView": 0, "byteOffset": 48, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 0, "byteOffset": 80, "componentType": 5126, "count": 2, "type": "SCALAR",
             "min": [0.0], "max": [1.0]},
            {"bufferView": 0, "byteOffset": 88, "componentType": 5126, "count": 2, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 112, "componentType": 5125, "count": 6, "type": "SCALAR"},
        ],
    });
    let path = d.join("squares.gltf");
    std::fs::write(&path, file.to_string()).unwrap();
    path
}

fn unlit() -> Value {
    json!([
        {"name": "paint", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
         "extensions": {"KHR_materials_unlit": {}}},
        {"name": "plain", "pbrMetallicRoughness": {"baseColorFactor": [RED[0], RED[1], RED[2], 1.0]},
         "extensions": {"KHR_materials_unlit": {}}},
    ])
}

/// A session that shows a scene in linear light, or none without a GPU.
fn open(path: &Path) -> Option<(Session, ClipId)> {
    let mut s = Session::new();
    if let Err(e) = s.import(path, None) {
        if std::env::var_os("CRISPEN_REQUIRE_GPU").is_some() || !e.to_string().contains("GPU") {
            panic!("{e}");
        }
        eprintln!("skipped: {e}");
        return None;
    }
    let clip = s.project().clips[0].id;
    let mut settings = s.project().clip(clip).unwrap().scene.clone().unwrap();
    settings.size = SIZE;
    settings.background = [0.0; 3];
    s.set_scene(clip, settings, None).unwrap();
    s.edit(None, |p| {
        p.color.output.space = ColorSpace {
            gamut: Gamut::Rec709,
            transfer: Transfer::Linear,
        };
        p.color.output.tone_map = ToneMap::None;
        p.color.output.gamut_compress = false;
        Ok(())
    })
    .unwrap();
    Some((s, clip))
}

fn render(s: &mut Session, clip: ClipId, frame: u32) -> Arc<Image> {
    let f = s.render(clip, frame, &FrameOptions::default()).unwrap();
    s.read(&f).unwrap()
}

/// A pixel by its place in the scene.
fn at(i: &Image, x: f32, y: f32) -> [f32; 3] {
    let px = ((x + 2.0) * 0.25 * SIZE[0] as f32) as usize;
    let py = ((1.0 - y) * 0.5 * SIZE[1] as f32) as usize;
    let [r, g, b, _] = i.pixels[py * SIZE[0] as usize + px];
    [r, g, b]
}

fn close(a: [f32; 3], b: [f32; 3], within: f32) {
    let off = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(off <= within, "{a:?} is not {b:?}");
}

/// The two colors of the texture in linear light.
fn paint() -> [[f32; 3]; 2] {
    let linear = |v: u8| ColorSpace::SRGB.transfer.decode(v as f32 / 255.0);
    [[51, 102, 204], [204, 102, 51]].map(|c| c.map(linear))
}

/// Places where the scene at its start shows the left square's two colors, the
/// right one's, the moving one and nothing.
const PLACES: [[f32; 2]; 6] = [
    [-1.3, -0.5],
    [-0.7, -0.5],
    [0.7, -0.5],
    [1.3, -0.5],
    [-1.5, 0.5],
    [0.5, 0.5],
];

fn colors(i: &Image) -> [[f32; 3]; 6] {
    PLACES.map(|[x, y]| at(i, x, y))
}

#[test]
fn colors_come_out_as_the_file_has_them() {
    let d = Dir::new("exact");
    let Some((mut s, clip)) = open(&write_scene(&d.0, unlit())) else {
        return;
    };
    let info = s.media_info(clip).unwrap();
    assert_eq!(
        (info.width, info.height, info.frames),
        (SIZE[0], SIZE[1], 24)
    );
    let [a, b] = paint();
    let seen = colors(&render(&mut s, clip, 0));
    for (seen, expected) in seen.into_iter().zip([a, b, a, b, RED, [0.0; 3]]) {
        close(seen, expected, 0.001);
    }
    // Halfway through, the moving square is in the middle.
    let later = render(&mut s, clip, 12);
    close(at(&later, 0.0, 0.5), RED, 0.001);
    close(at(&later, -1.5, 0.5), [0.0; 3], 0.001);
}

#[test]
fn an_object_is_graded_in_the_picture_alone() {
    let d = Dir::new("picture");
    let Some((mut s, clip)) = open(&write_scene(&d.0, unlit())) else {
        return;
    };
    let before = render(&mut s, clip, 0);
    let moving = s.scene(clip).unwrap().named("moving").unwrap().id;
    let node = s.grade_object(clip, moving).unwrap();
    let t = Target::clip(clip);
    s.set_params(
        t,
        node,
        &json!({"hdr": {"global": {"exposure": 1.0}}}),
        None,
    )
    .unwrap();
    let after = render(&mut s, clip, 0);
    let covered = |x: usize, y: usize| x < 80 && y < 80;
    for (i, (a, b)) in before.pixels.iter().zip(&after.pixels).enumerate() {
        let (x, y) = (i % SIZE[0] as usize, i / SIZE[0] as usize);
        if !covered(x, y) {
            assert_eq!(a, b, "{x} {y}");
        }
    }
    close(at(&after, -1.5, 0.5), RED.map(|v| v * 2.0), 0.004);
    // The matte follows the object.
    let later = render(&mut s, clip, 12);
    close(at(&later, 0.0, 0.5), RED.map(|v| v * 2.0), 0.004);

    // A grade without a matte is one of the whole scene.
    s.set_params(t, 1, &json!({"hdr": {"global": {"exposure": -1.0}}}), None)
        .unwrap();
    let whole = render(&mut s, clip, 0);
    close(at(&whole, -1.5, 0.5), RED, 0.003);
    close(at(&whole, -1.3, -0.5), paint()[0].map(|v| v * 0.5), 0.003);
}

#[test]
fn an_object_is_graded_in_its_textures_alone() {
    let d = Dir::new("textures");
    let path = write_scene(&d.0, unlit());
    let Some((mut s, clip)) = open(&path) else {
        return;
    };
    let plain = render(&mut s, clip, 0);
    let scene = s.scene(clip).unwrap();
    let t = s
        .object_textures(clip, scene.named("left").unwrap().id)
        .unwrap();
    let brighter = json!({"hdr": {"global": {"exposure": 1.0}}});
    s.set_params(t, 1, &brighter, None).unwrap();
    let graded = render(&mut s, clip, 0);
    let [a, b] = paint();
    let twice = |c: [f32; 3]| c.map(|v| v * 2.0);
    // Both squares have the same material; only one changes.
    let expected = [twice(a), twice(b), a, b, RED, [0.0; 3]];
    for (seen, expected) in colors(&graded).into_iter().zip(expected) {
        close(seen, expected, 0.004);
    }

    // The ungraded view leaves it out, and undo takes it back.
    let view = FrameOptions::default().view(FrameView::Ungraded);
    let shown = s.render(clip, 0, &view).unwrap();
    close(at(&s.read(&shown).unwrap(), -1.3, -0.5), a, 0.002);
    assert!(s.undo());
    assert_eq!(render(&mut s, clip, 0).pixels, plain.pixels);
    assert!(s.redo());

    // Saved and opened again, and written by an export, it is the same.
    let project = d.0.join("scene.crispen");
    s.save(&project).unwrap();
    let mut again = Session::new();
    again.open(&project).unwrap();
    assert_eq!(render(&mut again, clip, 0).pixels, graded.pixels);

    // The files on disk are only read.
    let original = std::fs::read(d.0.join("paint.png")).unwrap();
    let out = d.0.join("out");
    std::fs::create_dir(&out).unwrap();
    let left = scene.named("left").unwrap().id;
    let files = s.export_textures(clip, left, &out, false).unwrap();
    assert_eq!(files.len(), 1);
    let written = crispen::io::load(&files[0]).unwrap().to_image();
    let encoded = twice(a).map(|v| ColorSpace::SRGB.transfer.encode(v.min(1.0)));
    let [r, g, b, _] = written.pixels[0];
    close([r, g, b], encoded, 0.003);
    assert_eq!(std::fs::read(d.0.join("paint.png")).unwrap(), original);
    assert!(matches!(
        s.export_textures(clip, left, &out, false),
        Err(Error::Exists(_))
    ));
}

#[test]
fn objects_are_picked_where_they_are_seen() {
    let d = Dir::new("pick");
    let Some((mut s, clip)) = open(&write_scene(&d.0, unlit())) else {
        return;
    };
    let mut name = |frame, x: f32, y: f32| {
        let at = [(x + 2.0) / 4.0, (1.0 - y) / 2.0];
        let found = s.pick_object(clip, frame, at).unwrap();
        found.map(|o| o.name)
    };
    assert_eq!(name(0, -1.0, -0.5).as_deref(), Some("left"));
    assert_eq!(name(0, 1.0, -0.5).as_deref(), Some("right"));
    assert_eq!(name(0, -1.5, 0.5).as_deref(), Some("moving"));
    assert_eq!(name(12, 0.0, 0.5).as_deref(), Some("moving"));
    assert_eq!(name(12, -1.5, 0.5), None);
    assert_eq!(name(0, 7.0, 0.0), None);
}

#[test]
fn an_exported_sequence_matches_what_is_shown() {
    let d = Dir::new("export");
    let Some((mut s, clip)) = open(&write_scene(&d.0, unlit())) else {
        return;
    };
    let scene = s.scene(clip).unwrap();
    let t = s
        .object_textures(clip, scene.named("moving").unwrap().id)
        .unwrap();
    s.set_params(t, 1, &json!({"primaries": {"saturation": 0.0}}), None)
        .unwrap();
    let request = ExportRequest {
        clip,
        followed_by: Vec::new(),
        path: d.0.join("frame.####.exr"),
        format: ExportFormat::Still(StillFormat::Exr32),
        range: Some([6, 8]),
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
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(job.status().state, JobState::Done);
    let shown = render(&mut s, clip, 7);
    let written = crispen::io::load(&d.0.join("frame.0007.exr"))
        .unwrap()
        .to_image();
    for (a, b) in shown.pixels.iter().zip(&written.pixels) {
        close([a[0], a[1], a[2]], [b[0], b[1], b[2]], 0.001);
    }
}

#[test]
fn light_reaches_what_faces_it() {
    let d = Dir::new("light");
    let lit = json!([
        {"name": "blue", "doubleSided": true, "pbrMetallicRoughness": {
            "baseColorFactor": [BLUE[0], BLUE[1], BLUE[2], 1.0], "metallicFactor": 0.0,
            "roughnessFactor": 1.0}},
        {"name": "glow", "emissiveFactor": RED,
         "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 0.0, 1.0], "metallicFactor": 0.0,
            "roughnessFactor": 1.0}},
    ]);
    let path = write_scene(&d.0, lit);
    // Mirroring an object does not turn its front away from the light.
    let mut file: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    file["nodes"][1]["scale"] = json!([-1.0, 1.0, 1.0]);
    std::fs::write(&path, file.to_string()).unwrap();
    let Some((mut s, clip)) = open(&path) else {
        return;
    };
    let mut settings = s.project().clip(clip).unwrap().scene.clone().unwrap();
    settings.environment.intensity = 0.0;
    settings.key_light = 0.0;
    s.set_scene(clip, settings.clone(), None).unwrap();
    // Only what shines by itself is seen in the dark.
    let dark = colors(&render(&mut s, clip, 0));
    close(dark[0], [0.0; 3], 0.0005);
    close(dark[4], RED, 0.001);
    settings.key_light = 2.0;
    s.set_scene(clip, settings.clone(), None).unwrap();
    let day = colors(&render(&mut s, clip, 0));
    assert!(day[0][2] > 0.1 && day[0][2] > day[0][0] * 3.0, "{day:?}");
    close(day[2], day[0], 0.0005);
    // Twice the light in one stop.
    settings.exposure = 1.0;
    s.set_scene(clip, settings, None).unwrap();
    let brighter = colors(&render(&mut s, clip, 0));
    close(brighter[0], day[0].map(|v| v * 2.0), 0.002);
}

#[test]
fn what_cannot_work_is_refused() {
    let d = Dir::new("refused");
    let path = write_scene(&d.0, unlit());
    let mut cpu = Session::with_engine(Engine::on_cpu());
    let e = cpu.import(&path, None).unwrap_err();
    assert!(e.to_string().contains("GPU"), "{e}");
    let Some((mut s, clip)) = open(&path) else {
        return;
    };
    let good = s.project().clip(clip).unwrap().scene.clone().unwrap();
    for change in [
        |s: &mut scene3d::SceneSettings| s.camera = SceneCamera::File(1),
        |s: &mut scene3d::SceneSettings| s.animation = Some(3),
        |s: &mut scene3d::SceneSettings| s.size = [0, 100],
        |s: &mut scene3d::SceneSettings| s.exposure = f32::NAN,
        |s: &mut scene3d::SceneSettings| s.environment.path = Some("/none.exr".into()),
        |s: &mut scene3d::SceneSettings| {
            s.camera = SceneCamera::Orbit(Orbit {
                distance: 0.0,
                ..Orbit::default()
            })
        },
    ] {
        let mut settings = good.clone();
        change(&mut settings);
        assert!(
            s.set_scene(clip, settings.clone(), None).is_err(),
            "{settings:?}"
        );
    }
    assert!(s.grade_object(clip, 99).is_err());
    assert!(s.object_textures(clip, 99).is_err());
    let png = s.import(&d.0.join("paint.png"), None).unwrap();
    assert!(s.scene(png).is_err());
    assert!(s.pick_object(png, 0, [0.5, 0.5]).is_err());
}

#[test]
fn surfaces_neither_make_nor_lose_light() {
    let d = Dir::new("furnace");
    let even = d.0.join("even.exr");
    let ones = PixelBuffer::F32(vec![[1.0; 4]; 64 * 32]);
    save(
        &even,
        StillFormat::Exr32,
        64,
        32,
        &ones,
        ColorSpace::LINEAR_SRGB,
    )
    .unwrap();
    for (metal, rough) in [(0.0, 1.0), (0.0, 0.4), (1.0, 0.1), (1.0, 1.0)] {
        let white =
            json!({"pbrMetallicRoughness": {"metallicFactor": metal, "roughnessFactor": rough}});
        let path = write_scene(&d.0, json!([white, white]));
        let Some((mut s, clip)) = open(&path) else {
            return;
        };
        let mut settings = s.project().clip(clip).unwrap().scene.clone().unwrap();
        settings.environment.path = Some(even.clone());
        settings.key_light = 0.0;
        s.set_scene(clip, settings, None).unwrap();
        // Surrounded by even light, something white cannot be told from it.
        let seen = at(&render(&mut s, clip, 0), -1.0, -0.5);
        println!("metal {metal} rough {rough}: {seen:?}");
        close(seen, [1.0; 3], 0.001);
    }
}

#[test]
fn other_formats_open_through_blender() {
    if !scene3d::blender_available() {
        eprintln!("skipped: Blender is not installed");
        return;
    }
    let d = Dir::new("blender");
    let path = d.0.join("wall.obj");
    let wall = "o Wall\nv -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nf 1 2 3 4\n";
    std::fs::write(&path, wall).unwrap();
    let scene = scene3d::Scene::open(&path).unwrap();
    let names: Vec<_> = scene.objects.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, ["Wall"]);
    std::fs::write(d.0.join("bad.fbx"), "not a scene").unwrap();
    assert!(scene3d::Scene::open(&d.0.join("bad.fbx")).is_err());
}
