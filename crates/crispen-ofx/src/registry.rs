//! Finds plug-ins on disk, loads them and reads their descriptions.

use std::collections::{BTreeSet, HashMap};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;
use serde::Serialize;
use serde_json::{Value as Json, json};

use crate::OfxError;
use crate::props::{OK, Props, REPLY_DEFAULT, Status};
use crate::suites::{Effect, HostTable, Param, ParamValue, Storage, host, take_message};

/// `OfxPlugin`.
#[repr(C)]
struct RawPlugin {
    api: *const c_char,
    api_version: c_int,
    id: *const c_char,
    major: c_uint,
    minor: c_uint,
    set_host: Option<unsafe extern "C" fn(*const HostTable)>,
    main: Option<
        unsafe extern "C" fn(*const c_char, *const c_void, *mut c_void, *mut c_void) -> Status,
    >,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ParamKind {
    Integer,
    Number,
    Boolean,
    /// One of `options`, by position or name.
    Choice,
    Color,
    /// Two or three numbers, such as a position in pixels from the bottom left.
    Vector,
    Text,
    /// Runs something in the plug-in. Cannot be used from here.
    Button,
    /// Heading for the parameters that name it as their `group`.
    Group,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ParamInfo {
    pub name: String,
    pub label: String,
    pub kind: ParamKind,
    pub default: Json,
    /// Range that is useful on a slider, if the plug-in gives one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub group: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub hint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PluginInfo {
    pub id: String,
    pub label: String,
    pub group: String,
    pub description: String,
    pub version: [u32; 2],
    pub path: PathBuf,
    /// Whether it uses a key that is connected to its node.
    pub key: KeyUse,
    /// Whether it may look at other frames.
    pub other_frames: bool,
    pub params: Vec<ParamInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum KeyUse {
    Ignored,
    Optional,
    Required,
}

pub struct Plugin {
    raw: *mut RawPlugin,
    pub info: PluginInfo,
    pub descriptor: Box<Effect>,
    pub context: &'static str,
    /// Plug-ins may keep global state, so one action runs at a time.
    pub busy: Mutex<()>,
}
// The library stays loaded for the life of the process, and `busy` guards calls.
unsafe impl Send for Plugin {}
unsafe impl Sync for Plugin {}

impl Plugin {
    /// Call the plug-in. `Ok(false)` means it left the action to the host.
    pub fn action(
        &self,
        name: &'static str,
        effect: Option<&Effect>,
        input: Option<&Props>,
        output: Option<&Props>,
    ) -> Result<bool, OfxError> {
        unsafe { call(self.raw, name, effect, input, output) }
    }
}

unsafe fn call(
    raw: *mut RawPlugin,
    name: &'static str,
    effect: Option<&Effect>,
    input: Option<&Props>,
    output: Option<&Props>,
) -> Result<bool, OfxError> {
    let action = CString::new(name).expect("action names have no zeros");
    let main = unsafe { (*raw).main }
        .ok_or_else(|| OfxError::Unusable("the plug-in has no entry point".into()))?;
    let null = std::ptr::null_mut();
    take_message(effect);
    let status = unsafe {
        main(
            action.as_ptr(),
            effect.map_or(null, Effect::handle).cast_const(),
            input.map_or(null, Props::handle),
            output.map_or(null, Props::handle),
        )
    };
    match status {
        OK => Ok(true),
        REPLY_DEFAULT => Ok(false),
        s => Err(OfxError::Failed {
            action: name
                .trim_start_matches("OfxImageEffectAction")
                .trim_start_matches("OfxAction"),
            message: match take_message(effect) {
                Some(m) => format!(": {m}"),
                None => format!(" with status {s}"),
            },
        }),
    }
}

/// Installed plug-ins, loaded when first asked for.
pub struct Registry {
    paths: Vec<PathBuf>,
    found: OnceLock<Found>,
}

#[derive(Default)]
struct Found {
    plugins: HashMap<String, Arc<Plugin>>,
    /// Plug-ins that cannot be used, and why.
    refused: Vec<(String, String)>,
}

impl Registry {
    /// Look only in these folders.
    pub fn with_paths(paths: Vec<PathBuf>) -> Self {
        Self {
            paths,
            found: OnceLock::new(),
        }
    }

    /// The machine's plug-ins: `OFX_PLUGIN_PATH`, then the standard folder.
    pub fn system() -> &'static Arc<Self> {
        static SYSTEM: OnceLock<Arc<Registry>> = OnceLock::new();
        SYSTEM.get_or_init(|| {
            let given = std::env::var_os("OFX_PLUGIN_PATH").unwrap_or_default();
            let standard = if cfg!(target_os = "macos") {
                "/Library/OFX/Plugins"
            } else if cfg!(windows) {
                r"C:\Program Files\Common Files\OFX\Plugins"
            } else {
                "/usr/OFX/Plugins"
            };
            let paths = std::env::split_paths(&given).chain([standard.into()]);
            Arc::new(Self::with_paths(paths.collect()))
        })
    }

    pub fn list(&self) -> Vec<PluginInfo> {
        let mut all: Vec<_> = self
            .found()
            .plugins
            .values()
            .map(|p| p.info.clone())
            .collect();
        all.sort_by_key(|p| (p.group.to_lowercase(), p.label.to_lowercase()));
        all
    }

    /// Plug-ins that were found but cannot run here, with the reason.
    pub fn refused(&self) -> &[(String, String)] {
        &self.found().refused
    }

    pub fn info(&self, id: &str) -> Result<PluginInfo, OfxError> {
        Ok(self.plugin(id)?.info.clone())
    }

    pub(crate) fn plugin(&self, id: &str) -> Result<Arc<Plugin>, OfxError> {
        let found = self.found();
        if let Some(p) = found.plugins.get(id) {
            return Ok(p.clone());
        }
        match found.refused.iter().find(|(name, _)| name == id) {
            Some((_, why)) => Err(OfxError::Unusable(why.clone())),
            // It may be in a file that did not load, which has only a file name.
            None => {
                let files = found.refused.iter().filter(|(n, _)| n.ends_with(".ofx"));
                let files: Vec<_> = files.map(|(n, why)| format!("{n} ({why})")).collect();
                let files = match files.is_empty() {
                    true => String::new(),
                    false => format!(", but these files did not load: {}", files.join(", ")),
                };
                Err(OfxError::NotFound(id.to_owned(), files))
            }
        }
    }

    fn found(&self) -> &Found {
        self.found.get_or_init(|| {
            let mut found = Found::default();
            for file in binaries(&self.paths) {
                if let Err(e) = unsafe { load(&file, &mut found) } {
                    let name = file.file_name().unwrap_or_default();
                    found.refused.push((name.to_string_lossy().into_owned(), e));
                }
            }
            found
        })
    }
}

/// Files inside bundles for this platform, and bare `.ofx` files.
fn binaries(roots: &[PathBuf]) -> BTreeSet<PathBuf> {
    let arch = if cfg!(target_os = "macos") {
        "MacOS"
    } else if cfg!(windows) {
        "Win64"
    } else {
        "Linux-x86-64"
    };
    let mut out = BTreeSet::new();
    let mut stack: Vec<(PathBuf, u32)> = roots.iter().map(|r| (r.clone(), 0)).collect();
    while let Some((dir, depth)) = stack.pop() {
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            // Names starting with @ are disabled by convention.
            if name.starts_with('@') {
                continue;
            }
            if name.ends_with(".ofx.bundle") {
                let file = name.trim_end_matches(".bundle");
                let file = path.join("Contents").join(arch).join(file);
                if file.is_file() {
                    out.insert(file.canonicalize().unwrap_or(file));
                }
            } else if path.is_dir() {
                if depth < 4 {
                    stack.push((path, depth + 1));
                }
            } else if name.ends_with(".ofx") {
                out.insert(path.canonicalize().unwrap_or(path));
            }
        }
    }
    out
}

unsafe fn text(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

unsafe fn load(file: &Path, found: &mut Found) -> Result<(), String> {
    // Resolve every symbol now: a missing one found later ends the process.
    #[cfg(unix)]
    let library = {
        use libloading::os::unix::{Library as Unix, RTLD_GLOBAL, RTLD_LAZY, RTLD_LOCAL, RTLD_NOW};
        // Many plug-ins draw overlays and expect the host to have OpenGL
        // loaded. They are never asked to draw here, but must find it.
        static OPENGL: OnceLock<Option<Unix>> = OnceLock::new();
        let name = if cfg!(target_os = "macos") {
            "/System/Library/Frameworks/OpenGL.framework/OpenGL"
        } else {
            "libGL.so.1"
        };
        OPENGL.get_or_init(|| unsafe { Unix::open(Some(name), RTLD_LAZY | RTLD_GLOBAL) }.ok());
        unsafe { Unix::open(Some(file), RTLD_NOW | RTLD_LOCAL) }.map(Library::from)
    };
    #[cfg(not(unix))]
    let library = unsafe { Library::new(file) };
    let library = library.map_err(|e| e.to_string())?;
    // Plug-ins start threads and register handlers; unloading is not safe.
    let library: &'static Library = Box::leak(Box::new(library));
    unsafe {
        if let Ok(set) =
            library.get::<unsafe extern "C" fn(*const HostTable) -> Status>(b"OfxSetHost\0")
            && set(host()) == 1
        {
            return Err("the plug-in does not accept this host".into());
        }
        let count = library
            .get::<unsafe extern "C" fn() -> c_int>(b"OfxGetNumberOfPlugins\0")
            .map_err(|e| e.to_string())?;
        let get = library
            .get::<unsafe extern "C" fn(c_int) -> *mut RawPlugin>(b"OfxGetPlugin\0")
            .map_err(|e| e.to_string())?;
        for i in 0..count().min(1000) {
            let raw = get(i);
            if raw.is_null() || text((*raw).api) != "OfxImageEffectPluginAPI" {
                continue;
            }
            let id = text((*raw).id);
            let version = [(*raw).major, (*raw).minor];
            if found
                .plugins
                .get(&id)
                .is_some_and(|p| p.info.version >= version)
            {
                continue;
            }
            match describe(raw, &id, version, file) {
                Ok(p) => drop(found.plugins.insert(id, Arc::new(p))),
                Err(e) => found.refused.push((id, e.to_string())),
            }
        }
    }
    Ok(())
}

unsafe fn describe(
    raw: *mut RawPlugin,
    id: &str,
    version: [u32; 2],
    file: &Path,
) -> Result<Plugin, OfxError> {
    let refuse = |why: &str| Err(OfxError::Unusable(why.into()));
    // The folder that holds `Contents`, where plug-ins look for resources.
    let bundle = file
        .ancestors()
        .find(|a| a.extension().is_some_and(|e| e == "bundle"))
        .unwrap_or(file);
    let bundle = bundle.to_string_lossy();
    unsafe {
        if let Some(set) = (*raw).set_host {
            set(host());
        }
        call(raw, "OfxActionLoad", None, None, None)?;
        let base = Effect::descriptor(&bundle);
        call(raw, "OfxActionDescribe", Some(&base), None, None)?;
        let contexts = base.props.texts("OfxImageEffectPropSupportedContexts");
        let known = [
            "OfxImageEffectContextFilter",
            "OfxImageEffectContextGeneral",
        ];
        let Some(context) = known.into_iter().find(|k| contexts.iter().any(|c| c == k)) else {
            return refuse("it does not process a single picture");
        };
        let depths = base.props.texts("OfxImageEffectPropSupportedPixelDepths");
        if !depths.is_empty() && !depths.iter().any(|d| d == "OfxBitDepthFloat") {
            return refuse("it does not support float pictures");
        }
        if base
            .props
            .text("OfxImageEffectPropCPURenderSupported")
            .as_deref()
            == Some("false")
        {
            return refuse("it renders only on a GPU interface that is not provided");
        }
        let descriptor = Effect::descriptor(&bundle);
        // Properties set while describing hold for every context.
        let descriptor = Box::new(Effect {
            props: base.props.clone(),
            params: descriptor.params,
            clips: descriptor.clips,
            message: Mutex::default(),
        });
        let args = Props::default().with("OfxImageEffectPropContext", [context]);
        call(
            raw,
            "OfxImageEffectActionDescribeInContext",
            Some(&descriptor),
            Some(&args),
            None,
        )?;
        let key_clip = descriptor.key_clip();
        let mut key = KeyUse::Ignored;
        let mut other_frames = false;
        for c in descriptor
            .clips
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
        {
            let kinds = c.props.texts("OfxImageEffectPropSupportedComponents");
            let main = matches!(c.name.as_str(), "Source" | "Output");
            if main && !kinds.iter().any(|k| k == "OfxImageComponentRGBA") {
                return refuse("it does not support RGBA pictures");
            }
            if c.name == "Source" {
                let needs = |p: &Props| p.int("OfxImageEffectPropTemporalClipAccess") == Some(1);
                other_frames = needs(&descriptor.props) && needs(&c.props);
            }
            let optional = c.props.int("OfxImageClipPropOptional") == Some(1);
            if key_clip.as_ref() == Some(&c.name) {
                key = match optional {
                    true => KeyUse::Optional,
                    false => KeyUse::Required,
                };
            } else if !main && !optional {
                return refuse("it needs more than one picture");
            }
        }
        let label = |p: &Props, fallback: &str| {
            p.text("OfxPropLabel")
                .filter(|l| !l.is_empty())
                .unwrap_or_else(|| fallback.to_owned())
        };
        let params = descriptor.params.each(|p| describe_param(p, &label));
        Ok(Plugin {
            raw,
            info: PluginInfo {
                id: id.to_owned(),
                label: label(&descriptor.props, id),
                group: descriptor
                    .props
                    .text("OfxImageEffectPluginPropGrouping")
                    .unwrap_or_default(),
                description: descriptor
                    .props
                    .text("OfxPropPluginDescription")
                    .unwrap_or_default(),
                version,
                path: file.to_owned(),
                key,
                other_frames,
                params: params.into_iter().flatten().collect(),
            },
            descriptor,
            context,
            busy: Mutex::new(()),
        })
    }
}

fn describe_param(p: &Param, label: &dyn Fn(&Props, &str) -> String) -> Option<ParamInfo> {
    let kind = match p.kind.trim_start_matches("OfxParamType") {
        "Integer" => ParamKind::Integer,
        "Double" => ParamKind::Number,
        "Boolean" => ParamKind::Boolean,
        "Choice" | "StrChoice" => ParamKind::Choice,
        "RGB" | "RGBA" => ParamKind::Color,
        "Double2D" | "Double3D" | "Integer2D" | "Integer3D" => ParamKind::Vector,
        "String" => ParamKind::Text,
        "PushButton" => ParamKind::Button,
        "Group" => ParamKind::Group,
        // Pages only arrange parameters; custom ones are the plug-in's own.
        _ => return None,
    };
    if p.props.int("OfxParamPropSecret") == Some(1) {
        return None;
    }
    let limit = |a: &str, b: &str| {
        let first = |n: &str| p.props.doubles(n).first().copied();
        first(a)
            .filter(|v| v.abs() < 1e9)
            .or(first(b).filter(|v| v.abs() < 1e9))
    };
    let range = matches!(kind, ParamKind::Integer | ParamKind::Number)
        .then(|| {
            Some([
                limit("OfxParamPropDisplayMin", "OfxParamPropMin")?,
                limit("OfxParamPropDisplayMax", "OfxParamPropMax")?,
            ])
        })
        .flatten();
    Some(ParamInfo {
        name: p.name.clone(),
        label: label(&p.props, &p.name),
        kind,
        default: to_json(p, &p.default_value([1.0, 1.0])),
        range,
        options: p.props.texts("OfxParamPropChoiceOption"),
        group: p.props.text("OfxParamPropParent").unwrap_or_default(),
        hint: p.props.text("OfxParamPropHint").unwrap_or_default(),
    })
}

fn to_json(p: &Param, v: &ParamValue) -> Json {
    match (p.storage, p.count) {
        (Storage::Nothing, _) => Json::Null,
        (Storage::Text, _) => json!(v.s.to_string_lossy()),
        (Storage::Ints, 1) if p.kind.ends_with("Boolean") => json!(v.i[0] != 0),
        (Storage::Ints, 1) => json!(v.i[0]),
        (Storage::Doubles, 1) => json!(v.d[0]),
        (Storage::Ints, n) => json!(v.i[..n]),
        (Storage::Doubles, n) => json!(v.d[..n]),
    }
}

/// Convert a setting, checking its type and keeping it within hard limits.
pub(crate) fn from_json(p: &Param, v: &Json) -> Result<ParamValue, OfxError> {
    let bad = |wanted| OfxError::BadValue {
        name: p.name.clone(),
        wanted,
    };
    let mut out = ParamValue::default();
    let options = || p.props.texts("OfxParamPropChoiceOption");
    match p.storage {
        Storage::Nothing => return Err(bad("no value; it is a button or heading")),
        Storage::Text => {
            let s = v.as_str().ok_or(bad("text"))?;
            out.s = CString::new(s).map_err(|_| bad("text without zero characters"))?;
        }
        Storage::Ints if p.kind.ends_with("Boolean") => {
            out.i[0] = v.as_bool().ok_or(bad("true or false"))? as c_int;
        }
        Storage::Ints if p.kind.ends_with("Choice") => {
            let options = options();
            let i = match v {
                Json::String(s) => options.iter().position(|o| o == s),
                v => v
                    .as_u64()
                    .map(|i| i as usize)
                    .filter(|i| *i < options.len()),
            };
            out.i[0] = i.ok_or(bad("one of its options"))? as c_int;
        }
        Storage::Ints | Storage::Doubles => {
            let list = match v {
                Json::Array(a) => a.clone(),
                v => vec![v.clone()],
            };
            let numbers: Option<Vec<f64>> = list.iter().map(Json::as_f64).collect();
            let numbers = numbers
                .filter(|n| n.len() == p.count)
                .ok_or(bad(match p.count {
                    1 => "a number",
                    2 => "a list of 2 numbers",
                    3 => "a list of 3 numbers",
                    _ => "a list of 4 numbers",
                }))?;
            let (low, high) = (
                p.props.doubles("OfxParamPropMin"),
                p.props.doubles("OfxParamPropMax"),
            );
            // Colors in a grade may lie outside the usual range.
            let limited = !p.kind.contains("RGB");
            for (k, n) in numbers.into_iter().enumerate() {
                let n = match (low.get(k), high.get(k)) {
                    (Some(a), Some(b)) if limited && a <= b => n.clamp(*a, *b),
                    _ => n,
                };
                (out.i[k], out.d[k]) = (n.round() as c_int, n);
            }
        }
    }
    Ok(out)
}
