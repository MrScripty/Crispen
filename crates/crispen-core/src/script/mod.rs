//! Color scripts in the C dialect of DaVinci Resolve's DCTL files.
//!
//! A script is read ([`source`]), parsed ([`parse`]), checked and simplified ([`lower`]),
//! and then written as a shader ([`wgsl`]) and as steps for the processor ([`machine`]).
//! Scripts come from other people: they can neither reach anything besides their picture
//! and settings, nor run forever.

mod lower;
mod machine;
mod parse;
mod source;
mod wgsl;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::grade::settings::{self, SettingError};
use crate::grade::{ParamInfo, ParamKind};
use crate::image::Image;
use crate::lut::{Lut, LutKind};

use lower::MOST_TURNS;
use machine::{Around, Grid, Machine, Memory, Table};
use parse::{Base, INT, Ty};
use source::{At, TableText};

/// Bytes that one file of a script may have.
const LARGEST_FILE: u64 = 64 << 20;
/// Levels of values within values need room on the stack.
const STACK: usize = 256 << 20;
const MOST_DATA_WORDS: usize = 1 << 25;

/// What is wrong with a script, and where.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{file}, line {line}: {message}")]
pub struct ScriptError {
    pub file: String,
    pub line: u32,
    pub message: String,
}

impl ScriptError {
    fn new(names: &[String], at: At, message: impl Into<String>) -> Self {
        let file = names.get(at.file as usize).cloned().unwrap_or_default();
        Self {
            file,
            line: at.line,
            message: message.into(),
        }
    }

    fn whole(file: &str, message: impl Into<String>) -> Self {
        Self {
            file: file.into(),
            line: 0,
            message: message.into(),
        }
    }
}

/// The texts of a script and of everything that it includes, by their paths from its
/// folder.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sources {
    pub main: String,
    pub files: BTreeMap<String, String>,
    /// Where the script came from, to read it again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
}

impl Sources {
    /// A script that is a single text.
    pub fn text(name: &str, text: &str) -> Self {
        let main = format!("{name}.dctl");
        Self {
            files: [(main.clone(), text.to_owned())].into(),
            main,
            path: None,
        }
    }
}

/// A script that is ready to run.
pub struct Script {
    /// Differs for every script that was ever built in this process.
    pub key: u64,
    pub params: Vec<ParamInfo>,
    pub sources: Sources,
    /// A compute shader; see [`Script::uniform`] for what it needs.
    pub shader: String,
    /// Whether every pixel depends on nothing but its own color.
    pub color_only: bool,
    /// Whether it uses the key that is connected to its node.
    pub uses_key: bool,
    premultiplied: bool,
    words: usize,
    machine: Machine,
}

impl std::fmt::Debug for Script {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Script({}, {})", self.key, self.sources.main)
    }
}

/// Scripts are the same if they were built once.
impl PartialEq for Script {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

static NEXT_KEY: AtomicU64 = AtomicU64::new(1);

impl Script {
    pub fn build(sources: Sources) -> Result<Self, ScriptError> {
        let main = sources.main.clone();
        let build = || {
            let mut load = |path: &str| {
                let text = sources.files.get(path).cloned();
                text.ok_or_else(|| format!("`{path}` is missing"))
            };
            Self::make(&sources.main, &mut load)
        };
        let mut done = on_large_stack(&main, build)?;
        done.sources = sources;
        Ok(done)
    }

    /// Read a script with everything that it includes from disk.
    pub fn open(path: &Path) -> Result<Self, ScriptError> {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        let name = name.unwrap_or_default();
        let folder = path.parent().unwrap_or(Path::new(""));
        let mut files = BTreeMap::new();
        let build = || {
            let mut load = |file: &str| {
                let whole = folder.join(file);
                let why = |e: &dyn std::fmt::Display| format!("cannot read `{file}`: {e}");
                let size = std::fs::metadata(&whole).map_err(|e| why(&e))?.len();
                if size > LARGEST_FILE {
                    return Err(why(&"it is too large"));
                }
                let bytes = std::fs::read(&whole).map_err(|e| why(&e))?;
                let text = String::from_utf8_lossy(&bytes).into_owned();
                files.insert(file.to_owned(), text.clone());
                Ok(text)
            };
            Self::make(&name, &mut load)
        };
        let mut done = on_large_stack(&name, build)?;
        done.sources = Sources {
            main: name,
            files,
            path: Some(path.to_owned()),
        };
        Ok(done)
    }

    fn make(
        name: &str,
        load: &mut dyn FnMut(&str) -> Result<String, String>,
    ) -> Result<Self, ScriptError> {
        if name.to_ascii_lowercase().ends_with(".dctle") {
            return Err(ScriptError::whole(name, "encrypted scripts cannot be read"));
        }
        let text = load(name).map_err(|e| ScriptError::whole(name, e))?;
        let read = source::read(name, &text, load)?;
        let names = read.names;
        let program = parse::parse(read.tokens, &read.options, &names)?;

        let mut slots = HashMap::new();
        let mut words = 0;
        for p in &read.params {
            let (ty, size) = match p.kind {
                ParamKind::Number => (parse::FLOAT, 1),
                ParamKind::Color => (Ty::Vec(Base::Float, 3), 3),
                _ => (INT, 1),
            };
            slots.insert(p.name.as_str().into(), (ty, words));
            words += size;
        }
        let mut tables = HashMap::new();
        for (i, (name, ..)) in read.tables.iter().enumerate() {
            tables.insert(name.clone(), i as u32);
        }
        let checked = lower::lower(&program, &slots, &tables, &names)?;

        let mut data = checked.data.clone();
        let mut made = Vec::new();
        for (_, text, at) in &read.tables {
            let text = match text {
                TableText::Inline(t) => t.clone(),
                TableText::File(path) => {
                    load(path).map_err(|e| ScriptError::new(&names, *at, e))?
                }
            };
            let all = Lut::parse_all(&text);
            let all = all.map_err(|e| ScriptError::new(&names, *at, format!("table: {e}")))?;
            let mut table = Table {
                shaper: None,
                cube: None,
            };
            for lut in all {
                let grid = Grid {
                    start: data.len(),
                    size: lut.size,
                    low: lut.domain_min,
                    high: lut.domain_max,
                };
                data.extend(lut.data.iter().flatten().map(|v| v.to_bits()));
                match lut.kind {
                    LutKind::OneD => table.shaper = Some(grid),
                    LutKind::ThreeD => table.cube = Some(grid),
                }
            }
            if data.len() > MOST_DATA_WORDS {
                return Err(ScriptError::new(&names, *at, "the tables are too large"));
            }
            made.push(table);
        }
        if data.is_empty() {
            data.push(0);
        }
        let uses_key = checked.takes == 4;
        let premultiplied = uses_key && !read.straight;
        let shader = wgsl::write(&checked, &made, words as usize, data.len(), premultiplied);
        let script = Self {
            key: NEXT_KEY.fetch_add(1, Ordering::Relaxed),
            params: read.params,
            sources: Sources::default(),
            shader,
            color_only: checked.color_only && !uses_key && checked.gives == 3,
            uses_key,
            premultiplied,
            words: words as usize,
            machine: Machine::new(&checked, data, made),
        };
        let at = program.functions["transform"].at;
        script.try_out().map_err(|_| {
            let why = "a loop does not end, or takes too many turns";
            ScriptError::new(&names, at, why)
        })?;
        Ok(script)
    }

    /// Run a few pixels, so that loops without an end are found before they stop a
    /// graphics card.
    fn try_out(&self) -> Result<(), machine::Endless> {
        let params = self.values(&BTreeMap::new());
        let pixel = |c: u8, x: u32, y: u32| match c {
            0 => x as f32 / 1919.0,
            1 => y as f32 / 1079.0,
            2 => 0.18,
            _ => 1.0,
        };
        let around = Around {
            size: [1920, 1080],
            frame: 1,
            params: &params,
            pixel: &pixel,
            turns: MOST_TURNS,
        };
        let mut memory = self.machine.memory();
        for [x, y] in [[0, 0], [960, 540], [1919, 1079], [300, 900], [1500, 200]] {
            let color = [0, 1, 2, 3].map(|c| pixel(c, x, y));
            self.machine.run(&mut memory, &around, [x, y], color)?;
        }
        Ok(())
    }

    pub fn check(&self, params: &BTreeMap<String, Value>) -> Result<(), SettingError> {
        settings::check(&self.params, params)
    }

    /// The settings as words, in the order in which the script defines them.
    fn values(&self, params: &BTreeMap<String, Value>) -> Vec<u32> {
        let mut words = Vec::with_capacity(self.words);
        for p in &self.params {
            // A changed script may not take what was set before.
            let v = params.get(&p.name).filter(|v| p.check(v).is_ok());
            let v = v.unwrap_or(&p.default);
            let float = |v: Option<&Value>| {
                let v = v.and_then(Value::as_f64).unwrap_or(0.0);
                (v as f32).to_bits()
            };
            match p.kind {
                ParamKind::Number => words.push(float(Some(v))),
                ParamKind::Color => words.extend([0, 1, 2].map(|i| float(v.get(i)))),
                ParamKind::Boolean => words.push(v.as_bool().unwrap_or(false) as u32),
                ParamKind::Choice => words.push(p.choice(v).unwrap_or(0) as u32),
                _ => {
                    // Animated values may lie between whole numbers.
                    let v = v.as_f64().unwrap_or(0.0).round();
                    words.push(v as i32 as u32);
                }
            }
        }
        words
    }

    /// What the shader's first binding holds.
    pub fn uniform(
        &self,
        size: [u32; 2],
        frame: u32,
        keyed: bool,
        params: &BTreeMap<String, Value>,
    ) -> Vec<u32> {
        let mut words = vec![size[0], size[1], frame, 0, keyed as u32, 0, 0, 0];
        words.extend(self.values(params));
        words.resize(words.len().next_multiple_of(4).max(12), 0);
        words
    }

    /// What the shader's second binding holds.
    pub fn data(&self) -> &[u32] {
        &self.machine.data
    }

    /// Run the script on a picture. The alpha of the result is the node's key.
    pub fn render(
        &self,
        picture: &Image,
        key: Option<&Image>,
        frame: u32,
        params: &BTreeMap<String, Value>,
    ) -> Image {
        let params = self.values(params);
        let (w, h) = (picture.width, picture.height);
        let cover = |x: u32, y: u32| key.map_or(1.0, |k| k.pixels[(y * w + x) as usize][3]);
        let pixel = |c: u8, x: u32, y: u32| {
            if c == 3 {
                return cover(x, y);
            }
            let v = picture.pixels[(y * w + x) as usize][c as usize];
            if self.premultiplied {
                v * cover(x, y)
            } else {
                v
            }
        };
        let around = Around {
            size: [w, h],
            frame: frame as i32,
            params: &params,
            pixel: &pixel,
            turns: MOST_TURNS,
        };
        let mut out = Image::new(w, h);
        use rayon::prelude::*;
        let rows = out.pixels.par_chunks_mut(w as usize).enumerate();
        rows.for_each_init(
            || self.machine.memory(),
            |memory, (y, row)| {
                for (x, o) in row.iter_mut().enumerate() {
                    *o = self.pixel(memory, &around, [x as u32, y as u32]);
                }
            },
        );
        out
    }

    /// The color that a script which only looks at colors makes of this one.
    pub fn color(&self, rgb: [f32; 3], params: &BTreeMap<String, Value>) -> [f32; 3] {
        let params = self.values(params);
        let around = Around {
            size: [1, 1],
            frame: 0,
            params: &params,
            pixel: &|c, _, _| rgb.get(c as usize).copied().unwrap_or(1.0),
            turns: MOST_TURNS,
        };
        let [r, g, b, _] = self.pixel(&mut self.machine.memory(), &around, [0, 0]);
        [r, g, b]
    }

    fn pixel(&self, memory: &mut Memory, around: &Around, at: [u32; 2]) -> [f32; 4] {
        let color = [0, 1, 2, 3].map(|c| (around.pixel)(c, at[0], at[1]));
        let Ok(out) = self.machine.run(memory, around, at, color) else {
            return [0.0; 4];
        };
        let mut out = out.map(|v| if v.is_finite() { v } else { 0.0 });
        if self.premultiplied && self.machine.gives == 4 && out[3] > 0.0 {
            for c in 0..3 {
                out[c] /= out[3];
            }
        }
        out
    }
}

/// Scripts may nest deeply, and the threads that ask for them may have little room.
fn on_large_stack<T: Send>(
    name: &str,
    f: impl FnOnce() -> Result<T, ScriptError> + Send,
) -> Result<T, ScriptError> {
    std::thread::scope(|s| {
        let thread = std::thread::Builder::new().stack_size(STACK);
        let failed = |e: &str| ScriptError::whole(name, format!("cannot build: {e}"));
        let thread = thread.spawn_scoped(s, f);
        let thread = thread.map_err(|e| failed(&e.to_string()))?;
        let done = thread.join();
        done.map_err(|_| failed("the script confused the compiler"))?
    })
}
