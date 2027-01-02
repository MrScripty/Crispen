//! Grades in files of their own, for use in every project.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use crispen_core::color::ColorSpace;
use crispen_core::grade::animate::at_frame;
use crispen_core::grade::{NodeId, SkyKind};
use crispen_core::script::{Script, Sources};
use crispen_core::{Lut, LutLibrary};
use crispen_io::{StillFormat, encode_rgba8};
use serde::{Deserialize, Serialize};

use crate::conform::{correctors, tables, used_scripts};
use crate::engine::FrameOptions;
use crate::project::{Grade, StillId, Target};
use crate::session::Session;
use crate::{Error, Result, not_found};

const VERSION: u32 = 1;
pub const GRADE_EXTENSION: &str = "crispengrade";
/// Size of the picture in a grade file.
const PICTURE: [u32; 2] = [320, 180];

#[derive(Serialize, Deserialize)]
struct GradeFile {
    crispen_grade: u32,
    /// The space that the tools worked in.
    timeline: ColorSpace,
    /// What it looked like, as a PNG file in Base64.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    picture: String,
    grade: Grade,
    /// Tables that it uses, as `.cube` text.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    luts: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    scripts: BTreeMap<String, Sources>,
}

/// What to keep in a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradeSource {
    /// A grade as it is at a frame of the clip.
    Clip(Target, u32),
    Still(StillId),
}

/// The per-user folder for grades: `CRISPEN_GRADES`, or a default.
pub fn grades_folder() -> PathBuf {
    crate::data_folder("CRISPEN_GRADES", "grades")
}

/// Names of the grades in a folder, in alphabetical order.
pub fn saved_grades(folder: &Path) -> Vec<String> {
    let files = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let files = files.map(|f| f.path());
    let ours = files.filter(|p| p.extension().is_some_and(|e| e == GRADE_EXTENSION));
    let mut names: Vec<String> = ours
        .filter_map(|p| Some(p.file_stem()?.to_str()?.to_owned()))
        .collect();
    names.sort_by_key(|n| n.to_lowercase());
    names
}

/// Where a grade of this name lies in a folder.
pub fn grade_path(folder: &Path, name: &str) -> Result<PathBuf> {
    let bad = |c: char| c.is_control() || "/\\:*?\"<>|".contains(c);
    if name.trim().is_empty() || name.starts_with('.') || name.contains(bad) {
        let why = format!("`{name}` cannot be the name of a grade");
        return Err(Error::Invalid(why));
    }
    Ok(folder.join(format!("{name}.{GRADE_EXTENSION}")))
}

/// What a saved grade looked like where it was made, as a PNG file.
pub fn grade_picture(path: &Path) -> Result<Vec<u8>> {
    let picture = read(path)?.picture;
    let bytes = STANDARD.decode(picture);
    bytes.map_err(|e| fail(path, e.to_string()))
}

fn fail(path: &Path, message: String) -> Error {
    Error::Project {
        path: path.display().to_string(),
        message,
    }
}

fn read(path: &Path) -> Result<GradeFile> {
    let text = std::fs::read_to_string(path).map_err(|e| fail(path, e.to_string()))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| fail(path, e.to_string()))?;
    match value["crispen_grade"].as_u64() {
        Some(v) if v == VERSION as u64 => {}
        Some(v) => return Err(fail(path, format!("grade version {v} is not supported"))),
        None => return Err(fail(path, "this is not a Crispen grade".into())),
    }
    serde_json::from_value(value).map_err(|e| fail(path, e.to_string()))
}

/// Take out what belongs to one shot. Returns the nodes that were limited to something
/// in it; they are turned off, as they would now change the whole picture.
fn without_shot(g: &mut Grade) -> Vec<NodeId> {
    let mut limited = Vec::new();
    for n in &mut g.graph.nodes {
        n.shared = None;
        let Some(c) = n.corrector_mut() else { continue };
        let other_sky = c.sky.kind == SkyKind::Picture;
        if c.object.is_active() || c.matte.is_active() || other_sky {
            limited.push(n.id);
        }
        let Some(c) = n.corrector_mut() else { continue };
        (c.object.mask, c.object.frame) = Default::default();
        c.matte = Default::default();
        if c.sky.kind == SkyKind::Picture {
            (c.sky.kind, c.sky.path) = Default::default();
        }
        n.enabled &= !limited.contains(&n.id);
    }
    limited
}

impl Session {
    /// Keep a grade in a file, with its tables and a small picture. Keyframes and tracks
    /// belong to the shot, so the grade is kept as it is at one frame.
    pub fn save_grade(&mut self, from: GradeSource, path: &Path) -> Result<()> {
        let mut small = FrameOptions::fit(PICTURE[0], PICTURE[1]);
        let space;
        (small.output, space) = self.preview_display();
        let (grade, picture) = match from {
            GradeSource::Clip(t, frame) => {
                let g = self.project().grade(t)?;
                let graph = at_frame(&g.graph, &g.animation, frame);
                (graph, self.render(t.clip, frame, &small)?)
            }
            GradeSource::Still(id) => {
                let still = self.project().still(id)?;
                let g = still.clip.grade();
                let graph = at_frame(&g.graph, &g.animation, still.frame);
                (graph, self.render_still(id, &small)?)
            }
        };
        let mut grade = Grade {
            graph: grade,
            animation: Vec::new(),
        };
        for c in correctors(&mut grade) {
            // Files get passed on, so they do not tell where things lie on this machine.
            let matte = Path::new(&c.matte.path).file_name();
            c.matte.path = matte.map_or_else(String::new, |n| n.to_string_lossy().into());
            let sky = Path::new(&c.sky.path).file_name();
            c.sky.path = sky.map_or_else(String::new, |n| n.to_string_lossy().into());
            c.object.points.clear();
            c.windows.iter_mut().for_each(|w| w.track.clear());
            c.steady.stops.clear();
        }
        let [w, h] = picture.size();
        let pixels = self.read_rgba8(&picture)?.as_chunks::<4>().0.to_vec();
        let picture = encode_rgba8(StillFormat::Png8, w, h, pixels, space)?;
        let mut luts = BTreeMap::new();
        for name in tables(&grade) {
            let lut = self.luts().get(&name);
            let lut = lut.ok_or_else(|| not_found("LUT", &name))?.to_cube();
            luts.insert(name, lut);
        }
        let mut scripts = BTreeMap::new();
        for name in used_scripts(&grade) {
            let script = self.luts().script(&name);
            let script = script.ok_or_else(|| not_found("script", &name))?;
            let mut sources = script.sources.clone();
            sources.path = None;
            scripts.insert(name, sources);
        }
        let file = GradeFile {
            crispen_grade: VERSION,
            timeline: self.project().color.timeline,
            picture: STANDARD.encode(picture),
            grade,
            luts,
            scripts,
        };
        let text = serde_json::to_string_pretty(&file).map_err(|e| fail(path, e.to_string()))?;
        let write = || {
            if let Some(folder) = path.parent() {
                std::fs::create_dir_all(folder)?;
            }
            crate::session::write_whole(path, &text)
        };
        write().map_err(|e| fail(path, e.to_string()))
    }

    /// Give a clip a grade from a file, in place of its own or behind it. Returns the
    /// nodes that were limited to an object or a matte of the shot they were made for.
    /// They are off until they get a new one.
    pub fn load_grade(&mut self, path: &Path, t: Target, append: bool) -> Result<Vec<NodeId>> {
        self.project().grade(t)?;
        let mut file = read(path)?;
        let mut luts = LutLibrary::default();
        for (name, text) in &file.luts {
            let lut = Lut::parse_cube(text);
            let lut = lut.map_err(|e| fail(path, format!("LUT `{name}`: {e}")))?;
            luts.insert(name, lut);
        }
        for (name, sources) in &file.scripts {
            let script = Script::build(sources.clone());
            let script = script.map_err(|e| fail(path, format!("script `{name}`: {e}")))?;
            luts.insert_script(name, script);
        }
        let mut limited = without_shot(&mut file.grade);
        let missing = tables(&file.grade).find(|n| luts.get(n).is_none());
        if let Some(name) = missing {
            return Err(fail(path, format!("the LUT `{name}` is not in it")));
        }
        let missing = used_scripts(&file.grade).find(|n| luts.script(n).is_none());
        if let Some(name) = missing {
            return Err(fail(path, format!("the script `{name}` is not in it")));
        }
        let names = self.adopt(&luts, [&file.grade])?;
        names.apply(&mut file.grade);
        let timeline = self.project().color.timeline;
        for c in correctors(&mut file.grade) {
            // The tools go on working in the space they were set in.
            if file.timeline != timeline {
                c.color_space.get_or_insert(file.timeline);
            }
        }
        if append {
            let ids = self.edit(None, |p| {
                Ok(p.grade_mut(t)?.graph.append_graph(&file.grade.graph))
            })?;
            limited = limited.iter().filter_map(|n| ids.get(n).copied()).collect();
        } else {
            self.set_grade(t, file.grade)?;
        }
        Ok(limited)
    }
}
