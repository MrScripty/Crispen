//! Color scripts as nodes of a session.

use std::path::{Path, PathBuf};

use crispen::core::ColorSpace;
use crispen::core::grade::Interpolation;
use crispen::io::{PixelBuffer, StillFormat, save};
use crispen::*;
use serde_json::json;

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const HEAD: &str = "__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, \
                    float p_R, float p_G, float p_B)";

fn gain(more: &str) -> String {
    format!(
        "#include \"parts/scale.h\"
DEFINE_UI_PARAMS(gain, Gain, DCTLUI_SLIDER_FLOAT, 2.0, 0.0, 4.0, 0.1)
{more}
{HEAD} {{ return make_float3(scale(p_R, gain), p_G, p_B); }}"
    )
}

fn session(name: &str) -> (Dir, Session, ClipId) {
    let dir = std::env::temp_dir().join(format!("crispen-dctl-{name}-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("parts")).unwrap();
    let header = "__DEVICE__ float scale(float x, float by) { return x * by; }";
    std::fs::write(dir.join("parts/scale.h"), header).unwrap();
    std::fs::write(dir.join("gain.dctl"), gain("")).unwrap();
    let (w, h) = (20u32, 10u32);
    let image = dir.join("a.exr");
    let pixels = PixelBuffer::F32(vec![[0.2, 0.25, 0.125, 1.0]; (w * h) as usize]);
    let space = ColorSpace::LINEAR_SRGB;
    save(&image, StillFormat::Exr32, w, h, &pixels, space).unwrap();
    let mut s = Session::with_engine(Engine::on_cpu());
    let clip = s.import(&image, None).unwrap();
    (Dir(dir), s, clip)
}

/// The red signal behind a node.
fn red(s: &mut Session, clip: ClipId, node: u32) -> f32 {
    let scope = Scope::Clip;
    let mut o = FrameOptions::fit(20, 10).view(FrameView::Node { scope, node });
    o.timeline_signal = true;
    let f = s.render(clip, 0, &o).unwrap();
    s.read(&f).unwrap().at(5, 5)[0]
}

fn near(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-5, "{a} {b}");
}

fn put(dir: &Path, text: &str) {
    std::fs::write(dir.join("gain.dctl"), text).unwrap();
}

#[test]
fn a_script_is_a_node_that_the_project_keeps_whole() {
    let (dir, mut s, clip) = session("node");
    let t = Target::clip(clip);
    let before = red(&mut s, clip, 1);
    assert_eq!(s.import_script(&dir.0.join("gain.dctl")).unwrap(), "gain");
    let fx = s.add_effect(t, None, "dctl:gain").unwrap();
    near(red(&mut s, clip, fx), before * 2.0);
    s.set_params(t, fx, &json!({"gain": 0.5}), None).unwrap();
    near(red(&mut s, clip, fx), before * 0.5);
    for bad in [json!({"gian": 1.0}), json!({"gain": "x"})] {
        assert!(s.set_params(t, fx, &bad, None).is_err());
    }

    // It moves between keyframes like any other setting.
    let smooth = Interpolation::Smooth;
    s.set_keyframe(t, fx, "gain", 0, Some(3.0), smooth).unwrap();
    near(red(&mut s, clip, fx), before * 3.0);
    s.undo();

    // The file of the project needs none of the script's own files.
    let project = dir.0.join("p.crispen");
    s.save(&project).unwrap();
    std::fs::remove_dir_all(dir.0.join("parts")).unwrap();
    std::fs::remove_file(dir.0.join("gain.dctl")).unwrap();
    let mut again = Session::with_engine(Engine::on_cpu());
    again.open(&project).unwrap();
    near(red(&mut again, clip, fx), before * 0.5);
    let e = again.remove_script("gain").unwrap_err().to_string();
    assert_eq!(e, "script `gain` is still used by a grade");
    again.undo();
    again.edit_graph(t, |g| g.remove(fx)).unwrap();
    again.remove_script("gain").unwrap();
    assert!(again.add_effect(t, None, "dctl:gain").is_err());
}

#[test]
fn a_changed_script_keeps_the_settings_that_still_fit() {
    let (dir, mut s, clip) = session("reload");
    let t = Target::clip(clip);
    let before = red(&mut s, clip, 1);
    let more = "DEFINE_UI_PARAMS(way, Way, DCTLUI_COMBO_BOX, 0, {A, B}, {One, Two})";
    put(&dir.0, &gain(more));
    s.import_script(&dir.0.join("gain.dctl")).unwrap();
    let fx = s.add_effect(t, None, "dctl:gain").unwrap();
    s.set_params(t, fx, &json!({"gain": 0.5, "way": "Two"}), None)
        .unwrap();
    // One that cannot be built changes nothing.
    put(&dir.0, "nonsense");
    assert!(s.reload_script("gain").is_err());
    near(red(&mut s, clip, fx), before * 0.5);
    let slider = "DEFINE_UI_PARAMS(way, Way, DCTLUI_SLIDER_FLOAT, 0.75, 0.0, 1.0, 0.1)";
    let text = gain(slider).replace("p_G, p_B", "way, p_B");
    put(&dir.0, &text.replace("p_R, gain", "p_R, gain * way"));
    let revision = s.revision();
    s.reload_script("gain").unwrap();
    assert!(s.revision() > revision);
    near(red(&mut s, clip, fx), before * 0.5 * 0.75);
    s.set_params(t, fx, &json!({"gain": 1.0}), None).unwrap();
    let graph = &s.project().grade(t).unwrap().graph;
    let params = &graph.node(fx).unwrap().effect().unwrap().params;
    assert_eq!(params.keys().collect::<Vec<_>>(), ["gain"]);
    near(red(&mut s, clip, fx), before * 0.75);
}

#[test]
fn only_scripts_of_colors_go_into_a_table() {
    let (_dir, mut s, clip) = session("bake");
    let t = Target::clip(clip);
    let dark = format!("{HEAD} {{ return make_float3(p_R * 0.5f, p_G * 0.5f, p_B * 0.5f); }}");
    s.write_script("dark", &dark).unwrap();
    let fx = s.add_effect(t, None, "dctl:dark").unwrap();
    let (lut, dropped) = s.bake_lut(clip, 0, 9, None).unwrap();
    assert!(dropped.is_empty(), "{dropped:?}");
    let place = format!("{HEAD} {{ return make_float3(p_R, p_G, p_X * 0.01f); }}");
    s.write_script("place", &place).unwrap();
    s.add_effect(t, Some(fx), "dctl:place").unwrap();
    let (same, dropped) = s.bake_lut(clip, 0, 9, None).unwrap();
    assert_eq!(dropped, ["effects"]);
    assert_eq!(same.data, lut.data);
    s.edit_graph(t, |g| g.remove(fx)).unwrap();
    assert_ne!(s.bake_lut(clip, 0, 9, None).unwrap().0.data, lut.data);
}

#[test]
fn grades_take_their_scripts_along() {
    let (dir, mut s, clip) = session("grade");
    let t = Target::clip(clip);
    let before = red(&mut s, clip, 1);
    let file = dir.0.join("look.grade");
    s.import_script(&dir.0.join("gain.dctl")).unwrap();
    s.add_effect(t, None, "dctl:gain").unwrap();
    s.save_grade(GradeSource::Clip(t, 0), &file).unwrap();
    // Nobody learns where the script was.
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(!text.contains("crispen-dctl"), "{text}");
    let project = dir.0.join("p.crispen");
    s.save(&project).unwrap();

    // Another script of this name keeps its own nodes.
    for trace in [false, true] {
        let mut other = Session::with_engine(Engine::on_cpu());
        let clip = other.import(&dir.0.join("a.exr"), None).unwrap();
        let t = Target::clip(clip);
        let half = format!("{HEAD} {{ return make_float3(p_R * 0.5f, p_G, p_B); }}");
        other.write_script("gain", &half).unwrap();
        if trace {
            other.color_trace(&project, &[]).unwrap();
        } else {
            other.load_grade(&file, t, false).unwrap();
        }
        let last = other.project().grade(t).unwrap().graph.output;
        near(red(&mut other, clip, last), before * 2.0);
        let names: Vec<_> = other.luts().scripts().map(|(n, _)| n.to_owned()).collect();
        assert_eq!(names, ["gain", "gain 2"]);
        let own = other.add_effect(t, Some(last), "dctl:gain").unwrap();
        near(red(&mut other, clip, own), before);
    }
}
