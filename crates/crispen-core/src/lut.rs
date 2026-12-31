//! Lookup tables: `.cube` files and the library shared by a project.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::math::Rgb;
use crate::script::Script;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LutKind {
    OneD,
    ThreeD,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Lut {
    pub title: String,
    pub kind: LutKind,
    pub size: usize,
    pub domain_min: Rgb,
    pub domain_max: Rgb,
    /// Red varies fastest in 3D tables.
    pub data: Vec<Rgb>,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LutError {
    #[error("line {line}: {message}")]
    Syntax { line: usize, message: String },
    #[error("expected {expected} entries, found {found}")]
    Count { expected: usize, found: usize },
    #[error("table size {0} is outside the supported range")]
    Size(usize),
}

impl Lut {
    pub fn from_fn_3d(title: &str, size: usize, f: impl Fn(Rgb) -> Rgb + Sync) -> Self {
        use rayon::prelude::*;
        let d = (size - 1) as f32;
        let data = (0..size * size * size)
            .into_par_iter()
            .map(|i| {
                let (r, g, b) = (i % size, i / size % size, i / (size * size));
                f([r as f32 / d, g as f32 / d, b as f32 / d])
            })
            .collect();
        Self {
            title: title.into(),
            kind: LutKind::ThreeD,
            size,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            data,
        }
    }

    /// Parse an Adobe/Resolve `.cube` file.
    pub fn parse_cube(text: &str) -> Result<Self, LutError> {
        let mut all = Self::parse_all(text)?;
        match all.len() {
            1 => Ok(all.remove(0)),
            _ => Err(LutError::Syntax {
                line: 0,
                message: "files with a 1D and a 3D table only work in scripts".into(),
            }),
        }
    }

    /// Parse a `.cube` file with a 1D table, a 3D table, or a 1D table that comes before a
    /// 3D table.
    pub fn parse_all(text: &str) -> Result<Vec<Self>, LutError> {
        let mut title = String::new();
        let mut sizes = [None; 2];
        let mut domain = [([0.0f32; 3], [1.0f32; 3]); 2];
        let mut data = Vec::new();
        for (i, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let err = |message: &str| LutError::Syntax {
                line: i + 1,
                message: message.into(),
            };
            let mut words = line.split_whitespace();
            let first = words.next().unwrap_or_default();
            let floats = |words: std::str::SplitWhitespace<'_>| {
                words
                    .map(|w| w.parse::<f32>().ok().filter(|v| v.is_finite()))
                    .collect::<Option<Vec<_>>>()
            };
            let triple = |words| {
                floats(words)
                    .and_then(|v| <[f32; 3]>::try_from(v).ok())
                    .ok_or_else(|| err("expected three numbers"))
            };
            let which = first.starts_with("LUT_3D") as usize;
            match first {
                "TITLE" => title = line[5..].trim().trim_matches('"').to_owned(),
                "LUT_1D_SIZE" | "LUT_3D_SIZE" => {
                    let n: usize = words
                        .next()
                        .and_then(|w| w.parse().ok())
                        .ok_or_else(|| err("expected a table size"))?;
                    let max = [65536, 129][which];
                    if !(2..=max).contains(&n) {
                        return Err(LutError::Size(n));
                    }
                    sizes[which] = Some(n);
                }
                "DOMAIN_MIN" => {
                    let v = triple(words)?;
                    domain = domain.map(|d| (v, d.1));
                }
                "DOMAIN_MAX" => {
                    let v = triple(words)?;
                    domain = domain.map(|d| (d.0, v));
                }
                "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => match floats(words).as_deref() {
                    Some([a, b]) => domain[which] = ([*a; 3], [*b; 3]),
                    _ => return Err(err("expected two numbers")),
                },
                _ if first.starts_with(|c: char| c.is_ascii_digit() || "+-.".contains(c)) => {
                    data.push(triple(line.split_whitespace())?);
                }
                _ => return Err(err("unrecognized keyword")),
            }
        }
        let count = |which: usize, n: usize| if which == 0 { n } else { n.pow(3) };
        let expected = (0..2).map(|w| sizes[w].map_or(0, |n| count(w, n))).sum();
        if expected == 0 {
            return Err(LutError::Syntax {
                line: 0,
                message: "no LUT_1D_SIZE or LUT_3D_SIZE".into(),
            });
        }
        if data.len() != expected {
            return Err(LutError::Count {
                expected,
                found: data.len(),
            });
        }
        let mut all = Vec::new();
        for (which, kind) in [LutKind::OneD, LutKind::ThreeD].into_iter().enumerate() {
            let Some(size) = sizes[which] else {
                continue;
            };
            let (lo, hi) = domain[which];
            if (0..3).any(|c| hi[c] <= lo[c]) {
                return Err(LutError::Syntax {
                    line: 0,
                    message: "domain is empty".into(),
                });
            }
            let rest = data.split_off(count(which, size));
            all.push(Self {
                title: title.clone(),
                kind,
                size,
                domain_min: lo,
                domain_max: hi,
                data: std::mem::replace(&mut data, rest),
            });
        }
        Ok(all)
    }

    pub fn to_cube(&self) -> String {
        let mut s = String::with_capacity(self.data.len() * 30 + 128);
        let _ = writeln!(s, "TITLE \"{}\"", self.title.replace(['"', '\n', '\r'], ""));
        let key = if self.kind == LutKind::OneD {
            "LUT_1D_SIZE"
        } else {
            "LUT_3D_SIZE"
        };
        let _ = writeln!(s, "{key} {}", self.size);
        let ([a, b, c], [d, e, f]) = (self.domain_min, self.domain_max);
        let _ = writeln!(s, "DOMAIN_MIN {a} {b} {c}\nDOMAIN_MAX {d} {e} {f}");
        for [r, g, b] in &self.data {
            let _ = writeln!(s, "{r:.7} {g:.7} {b:.7}");
        }
        s
    }

    pub fn sample(&self, rgb: Rgb) -> Rgb {
        let scaled = std::array::from_fn(|c| {
            (rgb[c] - self.domain_min[c]) / (self.domain_max[c] - self.domain_min[c])
        });
        match self.kind {
            LutKind::OneD => sample_1d(|i| self.data[i], self.size, scaled),
            LutKind::ThreeD => sample_3d(|i| self.data[i], self.size, scaled),
        }
    }
}

pub(crate) fn sample_1d(at: impl Fn(usize) -> Rgb, size: usize, x: Rgb) -> Rgb {
    std::array::from_fn(|c| {
        let p = x[c].clamp(0.0, 1.0) * (size - 1) as f32;
        let i = (p as usize).min(size - 2);
        let (a, b) = (at(i)[c], at(i + 1)[c]);
        a + (b - a) * (p - i as f32)
    })
}

/// Tetrahedral interpolation: exact along the grey axis, unlike trilinear.
pub(crate) fn sample_3d(at: impl Fn(usize) -> Rgb, n: usize, x: Rgb) -> Rgb {
    let p = x.map(|v| v.clamp(0.0, 1.0) * (n - 1) as f32);
    let i = p.map(|v| (v as usize).min(n - 2));
    let f: Rgb = std::array::from_fn(|c| p[c] - i[c] as f32);
    let base = i[0] + n * (i[1] + n * i[2]);
    let step = [1, n, n * n];
    // Walk from the low corner to the high corner, largest fraction first.
    let mut axis = [0, 1, 2];
    if f[axis[0]] < f[axis[1]] {
        axis.swap(0, 1);
    }
    if f[axis[1]] < f[axis[2]] {
        axis.swap(1, 2);
    }
    if f[axis[0]] < f[axis[1]] {
        axis.swap(0, 1);
    }
    let i1 = base + step[axis[0]];
    let i2 = i1 + step[axis[1]];
    let i3 = i2 + step[axis[2]];
    let w = [
        1.0 - f[axis[0]],
        f[axis[0]] - f[axis[1]],
        f[axis[1]] - f[axis[2]],
        f[axis[2]],
    ];
    let (a, b, c, d) = (at(base), at(i1), at(i2), at(i3));
    std::array::from_fn(|k| a[k] * w[0] + b[k] * w[1] + c[k] * w[2] + d[k] * w[3])
}

/// Named tables and scripts shared by the grades of a project.
#[derive(Debug, Default)]
pub struct LutLibrary {
    luts: BTreeMap<String, Arc<Lut>>,
    scripts: BTreeMap<String, Arc<Script>>,
    /// The last set of tables handed to a renderer. Parameter changes rarely
    /// change which tables are used, so one entry is enough.
    packed: Mutex<Option<PackedLuts>>,
}

/// Concatenated table data for one render.
#[derive(Debug, Clone)]
pub(crate) struct PackedLuts {
    names: Vec<String>,
    pub key: u64,
    pub data: Arc<Vec<f32>>,
}

impl Clone for LutLibrary {
    fn clone(&self) -> Self {
        Self {
            luts: self.luts.clone(),
            scripts: self.scripts.clone(),
            packed: Mutex::default(),
        }
    }
}

/// Distinguishes packed sets across every library in the process.
static NEXT_KEY: AtomicU64 = AtomicU64::new(1);

impl LutLibrary {
    pub fn insert(&mut self, name: impl Into<String>, lut: Lut) {
        self.luts.insert(name.into(), Arc::new(lut));
        self.changed();
    }

    pub fn remove(&mut self, name: &str) -> bool {
        let found = self.luts.remove(name).is_some();
        self.changed();
        found
    }

    fn changed(&mut self) {
        *self.packed.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn get(&self, name: &str) -> Option<&Lut> {
        self.luts.get(name).map(Arc::as_ref)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.luts.keys().map(String::as_str)
    }

    pub fn insert_script(&mut self, name: impl Into<String>, script: impl Into<Arc<Script>>) {
        self.scripts.insert(name.into(), script.into());
    }

    pub fn remove_script(&mut self, name: &str) -> bool {
        self.scripts.remove(name).is_some()
    }

    pub fn script(&self, name: &str) -> Option<&Arc<Script>> {
        self.scripts.get(name)
    }

    pub fn scripts(&self) -> impl Iterator<Item = (&str, &Arc<Script>)> {
        self.scripts.iter().map(|(n, s)| (n.as_str(), s))
    }

    /// Concatenate the named tables in order. Names must exist.
    pub(crate) fn pack(&self, names: &[String]) -> PackedLuts {
        let mut cache = self.packed.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = cache.as_ref().filter(|p| p.names == names) {
            return p.clone();
        }
        let data = names
            .iter()
            .filter_map(|n| self.luts.get(n))
            .flat_map(|l| l.data.iter().flatten().copied())
            .collect();
        let packed = PackedLuts {
            names: names.to_vec(),
            key: if names.is_empty() {
                0
            } else {
                NEXT_KEY.fetch_add(1, Ordering::Relaxed)
            },
            data: Arc::new(data),
        };
        *cache = Some(packed.clone());
        packed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_table_is_exact_and_survives_cube_text() {
        let lut = Lut::from_fn_3d("id", 17, |c| c);
        let back = Lut::parse_cube(&lut.to_cube()).unwrap();
        for x in [
            [0.1, 0.7, 0.33],
            [0.9, 0.2, 0.55],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
        ] {
            let y = back.sample(x);
            for c in 0..3 {
                assert!((x[c] - y[c]).abs() < 1e-5, "{x:?} {y:?}");
            }
        }
    }

    #[test]
    fn malformed_files_are_refused() {
        assert!(matches!(
            Lut::parse_cube("LUT_3D_SIZE 2\n0 0 0\n"),
            Err(LutError::Count { .. })
        ));
        assert!(matches!(
            Lut::parse_cube("LUT_3D_SIZE 9999999\n"),
            Err(LutError::Size(_))
        ));
        assert!(matches!(
            Lut::parse_cube("LUT_1D_SIZE 2\n0 0\n1 1 1"),
            Err(LutError::Syntax { .. })
        ));
        assert!(Lut::parse_cube("LUT_1D_SIZE 2\n0 0 nan\n1 1 1").is_err());
    }
}
