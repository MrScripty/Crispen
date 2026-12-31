//! The objects behind OpenFX handles and the function tables plug-ins call.

use std::alloc::{Layout, alloc, dealloc};
use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_double, c_int, c_uint, c_void};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::ThreadId;

use rayon::prelude::*;

use crate::props::*;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

unsafe fn name_of<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p) }.to_str().ok()
}

unsafe fn give<T>(out: *mut T, value: T) {
    if !out.is_null() {
        unsafe { out.write(value) }
    }
}

// ── Objects ─────────────────────────────────────────────────────────────────

/// Matches the enum in `variadic.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum Storage {
    Nothing,
    Ints,
    Doubles,
    Text,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParamValue {
    pub i: [c_int; 4],
    pub d: [f64; 4],
    pub s: CString,
}

pub struct Param {
    pub name: String,
    pub kind: String,
    pub storage: Storage,
    pub count: usize,
    pub props: Props,
    pub value: Mutex<ParamValue>,
}

impl Param {
    fn new(kind: &str, name: &str) -> Option<Self> {
        use Storage::*;
        let (storage, count) = match kind.strip_prefix("OfxParamType")? {
            "Integer" | "Boolean" | "Choice" => (Ints, 1),
            "Integer2D" => (Ints, 2),
            "Integer3D" => (Ints, 3),
            "Double" => (Doubles, 1),
            "Double2D" => (Doubles, 2),
            "Double3D" | "RGB" => (Doubles, 3),
            "RGBA" => (Doubles, 4),
            "String" | "Custom" | "StrChoice" => (Text, 1),
            "Group" | "Page" | "PushButton" => (Nothing, 0),
            _ => return None,
        };
        let p = Props::default()
            .with("OfxPropType", ["OfxTypeParameter"])
            .with("OfxPropName", [name])
            .with("OfxPropLabel", [name])
            .with("OfxPropShortLabel", [name])
            .with("OfxPropLongLabel", [name])
            .with("OfxParamPropType", [kind])
            .with("OfxParamPropSecret", [0])
            .with("OfxParamPropHint", [""])
            .with("OfxParamPropScriptName", [name])
            .with("OfxParamPropParent", [""])
            .with("OfxParamPropEnabled", [1])
            .with("OfxParamPropDataPtr", [Value::Pointer(0)])
            .with("OfxParamPropAnimates", [1])
            .with("OfxParamPropIsAnimating", [0])
            .with("OfxParamPropPersistant", [1])
            .with("OfxParamPropEvaluateOnChange", [1])
            .with("OfxParamPropPluginMayWrite", [0])
            .with("OfxParamPropCanUndo", [1])
            .with("OfxParamPropGroupOpen", [1])
            .with("OfxParamPropPageChild", [] as [&str; 0])
            .with("OfxParamPropChoiceOption", [] as [&str; 0])
            .with("OfxParamPropChoiceEnum", [] as [&str; 0])
            .with("OfxParamPropChoiceOrder", [] as [c_int; 0])
            .with("OfxParamPropStringMode", ["OfxParamStringIsSingleLine"])
            .with("OfxParamPropDoubleType", ["OfxParamDoubleTypePlain"])
            .with(
                "OfxParamPropDefaultCoordinateSystem",
                ["OfxParamCoordinatesCanonical"],
            )
            .with("OfxParamPropIncrement", [1.0])
            .with("OfxParamPropDigits", [2]);
        match storage {
            Ints => {
                p.put("OfxParamPropDefault", vec![0; count]);
                for (n, v) in [("Min", c_int::MIN), ("Max", c_int::MAX)] {
                    p.put(&format!("OfxParamProp{n}"), vec![v; count]);
                    p.put(&format!("OfxParamPropDisplay{n}"), vec![v; count]);
                }
            }
            Doubles => {
                let color = kind.contains("RGB");
                p.put("OfxParamPropDefault", vec![0.0; count]);
                for (n, v) in [("Min", f64::MIN), ("Max", f64::MAX)] {
                    let v = match (color, n) {
                        (true, "Min") => 0.0,
                        (true, _) => 1.0,
                        _ => v,
                    };
                    p.put(&format!("OfxParamProp{n}"), vec![v; count]);
                    p.put(&format!("OfxParamPropDisplay{n}"), vec![v; count]);
                }
            }
            Text => p.put("OfxParamPropDefault", [""]),
            Nothing => {}
        }
        Some(Self {
            name: name.to_owned(),
            kind: kind.to_owned(),
            storage,
            count,
            props: p,
            value: Mutex::default(),
        })
    }

    /// The default in canonical coordinates for a picture of `size`.
    pub fn default_value(&self, size: [f64; 2]) -> ParamValue {
        let mut v = ParamValue::default();
        let numbers = self.props.doubles("OfxParamPropDefault");
        let system = self.props.text("OfxParamPropDefaultCoordinateSystem");
        let relative = system.as_deref() == Some("OfxParamCoordinatesNormalised");
        for (k, n) in numbers.iter().take(self.count.min(4)).enumerate() {
            v.i[k] = *n as c_int;
            v.d[k] = if relative { n * size[k.min(1)] } else { *n };
        }
        if let Some(t) = self.props.text("OfxParamPropDefault") {
            v.s = CString::new(t).unwrap_or_default();
        }
        v
    }

    fn instance(&self) -> Self {
        let props = self.props.clone();
        props.put("OfxPropType", ["OfxTypeParameterInstance"]);
        Self {
            name: self.name.clone(),
            kind: self.kind.clone(),
            storage: self.storage,
            count: self.count,
            props,
            value: Mutex::default(),
        }
    }
}

#[derive(Default)]
pub struct ParamSet {
    props: Props,
    /// Boxed because their addresses are handles.
    #[allow(clippy::vec_box)]
    list: Mutex<Vec<Box<Param>>>,
}

impl ParamSet {
    pub fn each<R>(&self, mut f: impl FnMut(&Param) -> R) -> Vec<R> {
        lock(&self.list).iter().map(|p| f(p)).collect()
    }
}

/// Pixels a clip hands out: RGBA `f32`, bottom row first.
#[derive(Clone, Copy)]
pub struct Picture {
    pub data: usize,
    pub size: [u32; 2],
    /// Size relative to the full resolution.
    pub scale: f64,
    pub time: f64,
    /// Whether there is only alpha, or red, green, blue and alpha.
    pub alpha: bool,
}

impl Picture {
    /// A name for what it shows. Plug-ins that keep results tell pictures apart by it, so
    /// it changes with the grade before them.
    ///
    /// # Safety
    /// Its pixels must be at hand.
    unsafe fn contents(&self) -> String {
        let [w, h] = self.size.map(|v| v as usize);
        let count = w * h * if self.alpha { 1 } else { 4 };
        let values: &[u32] = unsafe { std::slice::from_raw_parts(self.data as *const u32, count) };
        let parts = values.par_chunks(1 << 16).map(|part| {
            let mut hash = DefaultHasher::new();
            part.hash(&mut hash);
            hash.finish()
        });
        let parts: Vec<u64> = parts.collect();
        let mut all = DefaultHasher::new();
        (self.size, self.scale.to_bits(), self.alpha, parts).hash(&mut all);
        format!("{:016x}", all.finish())
    }
}

pub struct Clip {
    pub name: String,
    pub props: Props,
    /// Those that are at hand while something is rendered. The first is of the frame
    /// itself.
    pub pictures: Mutex<Vec<Picture>>,
}

impl Clip {
    fn supports(&self, kind: &str) -> bool {
        let kinds = self.props.texts("OfxImageEffectPropSupportedComponents");
        kinds.iter().any(|k| k == kind)
    }

    /// Whether this can be the key that is connected to a node.
    pub fn takes_key(&self) -> bool {
        !matches!(self.name.as_str(), "Source" | "Output")
            && (self.supports(ALPHA) || self.supports(RGBA))
            && (self.props.int("OfxImageClipPropIsMask") == Some(1) || !self.supports(RGBA))
    }

    /// The components that pictures of this clip have.
    pub fn components(&self) -> &'static str {
        let main = matches!(self.name.as_str(), "Source" | "Output");
        if !main && self.supports(ALPHA) {
            ALPHA
        } else {
            RGBA
        }
    }
}

const ALPHA: &str = "OfxImageComponentAlpha";
const RGBA: &str = "OfxImageComponentRGBA";

/// A descriptor or an instance; to a plug-in both are image effect handles.
#[derive(Default)]
pub struct Effect {
    pub props: Props,
    pub params: ParamSet,
    #[allow(clippy::vec_box)]
    pub clips: Mutex<Vec<Box<Clip>>>,
    /// The last error the plug-in reported about this one.
    pub message: Mutex<Option<String>>,
}

impl Effect {
    pub fn handle(&self) -> *mut c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }

    pub fn descriptor(path: &str) -> Box<Self> {
        let props = Props::default()
            .with("OfxPropType", ["OfxTypeImageEffect"])
            .with("OfxPropLabel", [""])
            .with("OfxPropShortLabel", [""])
            .with("OfxPropLongLabel", [""])
            .with("OfxPropVersion", [] as [c_int; 0])
            .with("OfxPropVersionLabel", [""])
            .with("OfxPropPluginDescription", [""])
            .with("OfxImageEffectPropSupportedContexts", [] as [&str; 0])
            .with("OfxImageEffectPluginPropGrouping", [""])
            .with("OfxImageEffectPluginPropSingleInstance", [0])
            .with(
                "OfxImageEffectPluginRenderThreadSafety",
                ["OfxImageEffectRenderInstanceSafe"],
            )
            .with("OfxImageEffectPluginPropHostFrameThreading", [0])
            .with(
                "OfxImageEffectPluginPropOverlayInteractV1",
                [Value::Pointer(0)],
            )
            .with("OfxImageEffectPropSupportsMultiResolution", [1])
            .with("OfxImageEffectPropSupportsTiles", [1])
            .with("OfxImageEffectPropTemporalClipAccess", [0])
            .with("OfxImageEffectPropSupportedPixelDepths", [] as [&str; 0])
            .with("OfxImageEffectPluginPropFieldRenderTwiceAlways", [1])
            .with("OfxImageEffectPropMultipleClipDepths", [0])
            .with("OfxImageEffectPropSupportsMultipleClipPARs", [0])
            .with(
                "OfxImageEffectPropClipPreferencesSlaveParam",
                [] as [&str; 0],
            )
            .with("OfxImageEffectPropOpenGLRenderSupported", ["false"])
            .with("OfxImageEffectPropCPURenderSupported", ["true"])
            .with("OfxPluginPropFilePath", [path]);
        Box::new(Self {
            props,
            ..Self::default()
        })
    }

    /// The clip that takes the key that is connected to a node.
    pub fn key_clip(&self) -> Option<String> {
        let clips = lock(&self.clips);
        clips.iter().find(|c| c.takes_key()).map(|c| c.name.clone())
    }

    /// An instance with its own copy of every clip and parameter. `key` is the clip that a
    /// key is connected to.
    pub fn instance(&self, context: &str, key: Option<&str>) -> Box<Self> {
        let props = self.props.clone();
        props.put("OfxPropType", ["OfxTypeImageEffectInstance"]);
        props.put("OfxImageEffectPropContext", [context]);
        props.put("OfxPropInstanceData", [Value::Pointer(0)]);
        props.put("OfxImageEffectInstancePropSequentialRender", [0]);
        props.put("OfxPropIsInteractive", [0]);
        props.put("OfxImageEffectPropFrameRate", [24.0]);
        props.put("OfxImageEffectPropPixelAspectRatio", [1.0]);
        let clip = |c: &Clip| {
            let props = c.props.clone();
            let main = matches!(c.name.as_str(), "Source" | "Output");
            let connected = main || key == Some(c.name.as_str());
            let components = if connected {
                c.components()
            } else {
                "OfxImageComponentNone"
            };
            for n in [
                "OfxImageEffectPropComponents",
                "OfxImageClipPropUnmappedComponents",
            ] {
                props.put(n, [components]);
            }
            for n in [
                "OfxImageEffectPropPixelDepth",
                "OfxImageClipPropUnmappedPixelDepth",
            ] {
                props.put(n, ["OfxBitDepthFloat"]);
            }
            props.put("OfxImageEffectPropPreMultiplication", ["OfxImageOpaque"]);
            props.put("OfxImagePropPixelAspectRatio", [1.0]);
            props.put("OfxImageEffectPropFrameRate", [24.0]);
            props.put("OfxImageEffectPropUnmappedFrameRate", [24.0]);
            props.put("OfxImageClipPropFieldOrder", ["OfxFieldNone"]);
            props.put("OfxImageClipPropConnected", [connected as c_int]);
            props.put("OfxImageClipPropContinuousSamples", [0]);
            Box::new(Clip {
                name: c.name.clone(),
                props,
                pictures: Mutex::default(),
            })
        };
        Box::new(Self {
            props,
            params: ParamSet {
                props: self.params.props.clone(),
                list: Mutex::new(self.params.each(|p| Box::new(p.instance()))),
            },
            clips: Mutex::new(lock(&self.clips).iter().map(|c| clip(c)).collect()),
            message: Mutex::default(),
        })
    }
}

// ── Image effect suite ──────────────────────────────────────────────────────

type H = *mut c_void;
type N = *const c_char;

unsafe fn effect<'a>(h: H) -> Option<&'a Effect> {
    unsafe { h.cast::<Effect>().as_ref() }
}

unsafe extern "C" fn effect_props(e: H, out: *mut H) -> Status {
    let Some(e) = (unsafe { effect(e) }) else {
        return BAD_HANDLE;
    };
    unsafe { give(out, e.props.handle()) };
    OK
}

unsafe extern "C" fn effect_params(e: H, out: *mut H) -> Status {
    let Some(e) = (unsafe { effect(e) }) else {
        return BAD_HANDLE;
    };
    unsafe { give(out, std::ptr::from_ref(&e.params).cast_mut().cast()) };
    OK
}

unsafe extern "C" fn clip_define(e: H, name: N, out: *mut H) -> Status {
    let (Some(e), Some(name)) = (unsafe { effect(e) }, unsafe { name_of(name) }) else {
        return BAD_HANDLE;
    };
    let mut clips = lock(&e.clips);
    if clips.iter().any(|c| c.name == name) {
        return EXISTS;
    }
    let props = Props::default()
        .with("OfxPropType", ["OfxTypeClip"])
        .with("OfxPropName", [name])
        .with("OfxPropLabel", [name])
        .with("OfxPropShortLabel", [name])
        .with("OfxPropLongLabel", [name])
        .with("OfxImageEffectPropSupportedComponents", [] as [&str; 0])
        .with("OfxImageEffectPropTemporalClipAccess", [0])
        .with("OfxImageClipPropOptional", [0])
        .with("OfxImageClipPropIsMask", [0])
        .with("OfxImageClipPropFieldExtraction", ["OfxFieldDoubled"])
        .with("OfxImageEffectPropSupportsTiles", [1]);
    let clip = Box::new(Clip {
        name: name.to_owned(),
        props,
        pictures: Mutex::default(),
    });
    unsafe { give(out, clip.props.handle()) };
    clips.push(clip);
    OK
}

unsafe extern "C" fn clip_handle(e: H, name: N, out: *mut H, props: *mut H) -> Status {
    let (Some(e), Some(name)) = (unsafe { effect(e) }, unsafe { name_of(name) }) else {
        return BAD_HANDLE;
    };
    let clips = lock(&e.clips);
    let Some(c) = clips.iter().find(|c| c.name == name) else {
        return UNKNOWN;
    };
    unsafe {
        give(out, std::ptr::from_ref::<Clip>(c).cast_mut().cast());
        give(props, c.props.handle());
    }
    OK
}

unsafe fn clip<'a>(h: H) -> Option<&'a Clip> {
    unsafe { h.cast::<Clip>().as_ref() }
}

unsafe extern "C" fn clip_props(c: H, out: *mut H) -> Status {
    let Some(c) = (unsafe { clip(c) }) else {
        return BAD_HANDLE;
    };
    unsafe { give(out, c.props.handle()) };
    OK
}

#[repr(C)]
pub struct RectD {
    x1: c_double,
    y1: c_double,
    x2: c_double,
    y2: c_double,
}

unsafe extern "C" fn clip_image(c: H, time: f64, _: *const RectD, out: *mut H) -> Status {
    let Some(c) = (unsafe { clip(c) }) else {
        return BAD_HANDLE;
    };
    // Only frames that the plug-in said it needs are at hand.
    let pictures = lock(&c.pictures);
    let picture = pictures.iter().find(|p| (p.time - time).abs() < 1e-3);
    let Some(p) = picture else { return FAILED };
    let (components, channels) = if p.alpha { (ALPHA, 1) } else { (RGBA, 4) };
    let [w, h] = p.size.map(|v| v as c_int);
    let image = Props::default()
        .with("OfxPropType", ["OfxTypeImage"])
        .with("OfxImageEffectPropPixelDepth", ["OfxBitDepthFloat"])
        .with("OfxImageEffectPropComponents", [components])
        .with("OfxImageEffectPropPreMultiplication", ["OfxImageOpaque"])
        .with("OfxImageEffectPropRenderScale", [p.scale; 2])
        .with("OfxImagePropPixelAspectRatio", [1.0])
        .with("OfxImagePropData", [Value::Pointer(p.data)])
        .with("OfxImagePropBounds", [0, 0, w, h])
        .with("OfxImagePropRegionOfDefinition", [0, 0, w, h])
        .with("OfxImagePropRowBytes", [w * 4 * channels])
        .with("OfxImagePropField", ["OfxFieldNone"])
        .with(
            "OfxImagePropUniqueIdentifier",
            [unsafe { p.contents() }.as_str()],
        );
    unsafe { give(out, Box::into_raw(Box::new(image)).cast()) };
    OK
}

unsafe extern "C" fn release_image(image: H) -> Status {
    if image.is_null() {
        return BAD_HANDLE;
    }
    drop(unsafe { Box::from_raw(image.cast::<Props>()) });
    OK
}

unsafe extern "C" fn clip_region(c: H, _: f64, out: *mut RectD) -> Status {
    let Some(c) = (unsafe { clip(c) }) else {
        return BAD_HANDLE;
    };
    let Some(p) = lock(&c.pictures).first().copied() else {
        return FAILED;
    };
    let [x2, y2] = p.size.map(|v| v as f64 / p.scale);
    unsafe {
        give(
            out,
            RectD {
                x1: 0.0,
                y1: 0.0,
                x2,
                y2,
            },
        )
    };
    OK
}

unsafe extern "C" fn abort(_: H) -> c_int {
    0
}

/// Every allocation is preceded by its size, 16-byte aligned.
const HEADER: usize = 16;

unsafe fn allocate(size: usize) -> *mut c_void {
    let Ok(layout) = Layout::from_size_align(size.max(1).saturating_add(HEADER), HEADER) else {
        return std::ptr::null_mut();
    };
    unsafe {
        let p = alloc(layout);
        if p.is_null() {
            return p.cast();
        }
        p.cast::<usize>().write(layout.size());
        p.add(HEADER).cast()
    }
}

unsafe fn release(p: *mut c_void) {
    if !p.is_null() {
        unsafe {
            let p = p.cast::<u8>().sub(HEADER);
            let size = p.cast::<usize>().read();
            dealloc(p, Layout::from_size_align_unchecked(size, HEADER));
        }
    }
}

unsafe extern "C" fn memory_alloc(_: H, size: usize, out: *mut H) -> Status {
    let p = unsafe { allocate(size) };
    unsafe { give(out, p) };
    if p.is_null() { MEMORY } else { OK }
}

unsafe extern "C" fn memory_free(p: H) -> Status {
    unsafe { release(p) };
    OK
}

/// Image memory never moves, so its handle is its address.
unsafe extern "C" fn image_memory_lock(p: H, out: *mut H) -> Status {
    unsafe { give(out, p) };
    OK
}

unsafe extern "C" fn image_memory_unlock(_: H) -> Status {
    OK
}

/// `OfxImageEffectSuiteV1`.
#[repr(C)]
struct ImageEffectSuite {
    props: unsafe extern "C" fn(H, *mut H) -> Status,
    params: unsafe extern "C" fn(H, *mut H) -> Status,
    clip_define: unsafe extern "C" fn(H, N, *mut H) -> Status,
    clip_handle: unsafe extern "C" fn(H, N, *mut H, *mut H) -> Status,
    clip_props: unsafe extern "C" fn(H, *mut H) -> Status,
    clip_image: unsafe extern "C" fn(H, f64, *const RectD, *mut H) -> Status,
    release_image: unsafe extern "C" fn(H) -> Status,
    clip_region: unsafe extern "C" fn(H, f64, *mut RectD) -> Status,
    abort: unsafe extern "C" fn(H) -> c_int,
    memory_alloc: unsafe extern "C" fn(H, usize, *mut H) -> Status,
    memory_free: unsafe extern "C" fn(H) -> Status,
    memory_lock: unsafe extern "C" fn(H, *mut H) -> Status,
    memory_unlock: unsafe extern "C" fn(H) -> Status,
}

static IMAGE_EFFECT_SUITE: ImageEffectSuite = ImageEffectSuite {
    props: effect_props,
    params: effect_params,
    clip_define,
    clip_handle,
    clip_props,
    clip_image,
    release_image,
    clip_region,
    abort,
    memory_alloc,
    memory_free,
    memory_lock: image_memory_lock,
    memory_unlock: image_memory_unlock,
};

#[repr(C)]
struct MemorySuite {
    alloc: unsafe extern "C" fn(H, usize, *mut H) -> Status,
    free: unsafe extern "C" fn(H) -> Status,
}

static MEMORY_SUITE: MemorySuite = MemorySuite {
    alloc: memory_alloc,
    free: memory_free,
};

// ── Parameter suite ─────────────────────────────────────────────────────────

unsafe fn param_set<'a>(h: H) -> Option<&'a ParamSet> {
    unsafe { h.cast::<ParamSet>().as_ref() }
}
unsafe fn param<'a>(h: H) -> Option<&'a Param> {
    unsafe { h.cast::<Param>().as_ref() }
}

unsafe extern "C" fn param_define(s: H, kind: N, name: N, out: *mut H) -> Status {
    let (Some(s), Some(kind), Some(name)) =
        (unsafe { param_set(s) }, unsafe { name_of(kind) }, unsafe {
            name_of(name)
        })
    else {
        return BAD_HANDLE;
    };
    let mut list = lock(&s.list);
    if list.iter().any(|p| p.name == name) {
        return EXISTS;
    }
    let Some(p) = Param::new(kind, name) else {
        return UNKNOWN;
    };
    let p = Box::new(p);
    unsafe { give(out, p.props.handle()) };
    list.push(p);
    OK
}

unsafe extern "C" fn param_handle(s: H, name: N, out: *mut H, props: *mut H) -> Status {
    let (Some(s), Some(name)) = (unsafe { param_set(s) }, unsafe { name_of(name) }) else {
        return BAD_HANDLE;
    };
    let list = lock(&s.list);
    let Some(p) = list.iter().find(|p| p.name == name) else {
        return UNKNOWN;
    };
    unsafe {
        give(out, std::ptr::from_ref::<Param>(p).cast_mut().cast());
        give(props, p.props.handle());
    }
    OK
}

unsafe extern "C" fn param_set_props(s: H, out: *mut H) -> Status {
    let Some(s) = (unsafe { param_set(s) }) else {
        return BAD_HANDLE;
    };
    unsafe { give(out, s.props.handle()) };
    OK
}

unsafe extern "C" fn param_props(p: H, out: *mut H) -> Status {
    let Some(p) = (unsafe { param(p) }) else {
        return BAD_HANDLE;
    };
    unsafe { give(out, p.props.handle()) };
    OK
}

/// Matches `Values` in `variadic.c`.
#[repr(C)]
struct Values {
    kind: Storage,
    count: c_int,
    i: [c_int; 4],
    d: [f64; 4],
    s: *const c_char,
}

#[unsafe(no_mangle)]
unsafe extern "C" fn crispen_ofx_read(p: H, out: *mut Values) -> Status {
    let Some(p) = (unsafe { param(p) }) else {
        return BAD_HANDLE;
    };
    let v = lock(&p.value);
    let values = Values {
        kind: p.storage,
        count: p.count as c_int,
        i: v.i,
        d: v.d,
        s: v.s.as_ptr(),
    };
    unsafe { give(out, values) };
    OK
}

#[unsafe(no_mangle)]
unsafe extern "C" fn crispen_ofx_shape(p: H, out: *mut Values) -> Status {
    unsafe { crispen_ofx_read(p, out) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn crispen_ofx_write(p: H, new: *const Values) -> Status {
    let (Some(p), Some(new)) = (unsafe { param(p) }, unsafe { new.as_ref() }) else {
        return BAD_HANDLE;
    };
    let mut v = lock(&p.value);
    match p.storage {
        Storage::Ints => v.i = new.i,
        Storage::Doubles => v.d = new.d,
        Storage::Text if new.s.is_null() => return BAD_HANDLE,
        Storage::Text => v.s = unsafe { CStr::from_ptr(new.s) }.to_owned(),
        Storage::Nothing => return UNSUPPORTED,
    }
    OK
}

unsafe extern "C" fn param_keys(_: H, out: *mut c_uint) -> Status {
    unsafe { give(out, 0) };
    OK
}
unsafe extern "C" fn param_key_time(_: H, _: c_uint, _: *mut f64) -> Status {
    BAD_INDEX
}
unsafe extern "C" fn param_key_index(_: H, _: f64, _: c_int, _: *mut c_int) -> Status {
    FAILED
}
unsafe extern "C" fn param_delete_key(_: H, _: f64) -> Status {
    BAD_INDEX
}
unsafe extern "C" fn param_delete_keys(_: H) -> Status {
    OK
}

unsafe extern "C" fn param_copy(to: H, from: H, _: f64, _: *const c_void) -> Status {
    let (Some(to), Some(from)) = (unsafe { param(to) }, unsafe { param(from) }) else {
        return BAD_HANDLE;
    };
    if to.storage != from.storage || to.count != from.count {
        return UNSUPPORTED;
    }
    let v = lock(&from.value).clone();
    *lock(&to.value) = v;
    OK
}

unsafe extern "C" fn param_edit_begin(_: H, _: N) -> Status {
    OK
}
unsafe extern "C" fn param_edit_end(_: H) -> Status {
    OK
}

unsafe extern "C" {
    fn crispen_ofx_param_get(p: H, ...) -> Status;
    fn crispen_ofx_param_get_at(p: H, time: f64, ...) -> Status;
    fn crispen_ofx_param_derivative(p: H, time: f64, ...) -> Status;
    fn crispen_ofx_param_integral(p: H, from: f64, to: f64, ...) -> Status;
    fn crispen_ofx_param_set(p: H, ...) -> Status;
    fn crispen_ofx_param_set_at(p: H, time: f64, ...) -> Status;
    fn crispen_ofx_message(h: H, kind: N, id: N, format: N, ...) -> Status;
}

/// `OfxParameterSuiteV1`.
#[repr(C)]
struct ParameterSuite {
    define: unsafe extern "C" fn(H, N, N, *mut H) -> Status,
    handle: unsafe extern "C" fn(H, N, *mut H, *mut H) -> Status,
    set_props: unsafe extern "C" fn(H, *mut H) -> Status,
    props: unsafe extern "C" fn(H, *mut H) -> Status,
    get: unsafe extern "C" fn(H, ...) -> Status,
    get_at: unsafe extern "C" fn(H, f64, ...) -> Status,
    derivative: unsafe extern "C" fn(H, f64, ...) -> Status,
    integral: unsafe extern "C" fn(H, f64, f64, ...) -> Status,
    set: unsafe extern "C" fn(H, ...) -> Status,
    set_at: unsafe extern "C" fn(H, f64, ...) -> Status,
    keys: unsafe extern "C" fn(H, *mut c_uint) -> Status,
    key_time: unsafe extern "C" fn(H, c_uint, *mut f64) -> Status,
    key_index: unsafe extern "C" fn(H, f64, c_int, *mut c_int) -> Status,
    delete_key: unsafe extern "C" fn(H, f64) -> Status,
    delete_keys: unsafe extern "C" fn(H) -> Status,
    copy: unsafe extern "C" fn(H, H, f64, *const c_void) -> Status,
    edit_begin: unsafe extern "C" fn(H, N) -> Status,
    edit_end: unsafe extern "C" fn(H) -> Status,
}

static PARAMETER_SUITE: ParameterSuite = ParameterSuite {
    define: param_define,
    handle: param_handle,
    set_props: param_set_props,
    props: param_props,
    get: crispen_ofx_param_get,
    get_at: crispen_ofx_param_get_at,
    derivative: crispen_ofx_param_derivative,
    integral: crispen_ofx_param_integral,
    set: crispen_ofx_param_set,
    set_at: crispen_ofx_param_set_at,
    keys: param_keys,
    key_time: param_key_time,
    key_index: param_key_index,
    delete_key: param_delete_key,
    delete_keys: param_delete_keys,
    copy: param_copy,
    edit_begin: param_edit_begin,
    edit_end: param_edit_end,
};

// ── Threads ─────────────────────────────────────────────────────────────────

type ThreadFunction = unsafe extern "C" fn(c_uint, c_uint, *mut c_void);

thread_local! {
    static WORKER: Cell<Option<c_uint>> = const { Cell::new(None) };
}

fn cpus() -> c_uint {
    std::thread::available_parallelism().map_or(1, |n| n.get() as c_uint)
}

unsafe extern "C" fn multi_thread(f: Option<ThreadFunction>, n: c_uint, arg: H) -> Status {
    let Some(f) = f else { return BAD_HANDLE };
    if WORKER.get().is_some() {
        return EXISTS;
    }
    let n = if n == 0 { cpus() } else { n.min(cpus()) };
    let arg = arg as usize;
    std::thread::scope(|s| {
        for i in 0..n {
            s.spawn(move || {
                WORKER.set(Some(i));
                unsafe { f(i, n, arg as H) };
            });
        }
    });
    OK
}

unsafe extern "C" fn thread_count(out: *mut c_uint) -> Status {
    unsafe { give(out, if WORKER.get().is_some() { 1 } else { cpus() }) };
    OK
}
unsafe extern "C" fn thread_index(out: *mut c_uint) -> Status {
    unsafe { give(out, WORKER.get().unwrap_or(0)) };
    OK
}
unsafe extern "C" fn is_worker() -> c_int {
    WORKER.get().is_some() as c_int
}

/// A mutex its owner may lock again.
#[derive(Default)]
struct Recursive {
    state: Mutex<(Option<ThreadId>, u32)>,
    freed: Condvar,
}

impl Recursive {
    fn acquire(&self, wait: bool) -> bool {
        let me = std::thread::current().id();
        let mut s = lock(&self.state);
        while s.1 > 0 && s.0 != Some(me) {
            if !wait {
                return false;
            }
            s = self.freed.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        *s = (Some(me), s.1 + 1);
        true
    }
    fn release(&self) {
        let mut s = lock(&self.state);
        s.1 = s.1.saturating_sub(1);
        if s.1 == 0 {
            s.0 = None;
            self.freed.notify_one();
        }
    }
}

unsafe extern "C" fn mutex_create(out: *mut H, locks: c_int) -> Status {
    let m = Box::new(Recursive::default());
    for _ in 0..locks {
        m.acquire(true);
    }
    unsafe { give(out, Box::into_raw(m).cast()) };
    OK
}
unsafe extern "C" fn mutex_destroy(m: H) -> Status {
    if m.is_null() {
        return BAD_HANDLE;
    }
    drop(unsafe { Box::from_raw(m.cast::<Recursive>()) });
    OK
}
unsafe extern "C" fn mutex_lock(m: H) -> Status {
    let Some(m) = (unsafe { m.cast::<Recursive>().as_ref() }) else {
        return BAD_HANDLE;
    };
    m.acquire(true);
    OK
}
unsafe extern "C" fn mutex_unlock(m: H) -> Status {
    let Some(m) = (unsafe { m.cast::<Recursive>().as_ref() }) else {
        return BAD_HANDLE;
    };
    m.release();
    OK
}
unsafe extern "C" fn mutex_try_lock(m: H) -> Status {
    let Some(m) = (unsafe { m.cast::<Recursive>().as_ref() }) else {
        return BAD_HANDLE;
    };
    if m.acquire(false) { OK } else { FAILED }
}

/// `OfxMultiThreadSuiteV1`.
#[repr(C)]
struct ThreadSuite {
    run: unsafe extern "C" fn(Option<ThreadFunction>, c_uint, H) -> Status,
    count: unsafe extern "C" fn(*mut c_uint) -> Status,
    index: unsafe extern "C" fn(*mut c_uint) -> Status,
    is_worker: unsafe extern "C" fn() -> c_int,
    create: unsafe extern "C" fn(*mut H, c_int) -> Status,
    destroy: unsafe extern "C" fn(H) -> Status,
    lock: unsafe extern "C" fn(H) -> Status,
    unlock: unsafe extern "C" fn(H) -> Status,
    try_lock: unsafe extern "C" fn(H) -> Status,
}

static THREAD_SUITE: ThreadSuite = ThreadSuite {
    run: multi_thread,
    count: thread_count,
    index: thread_index,
    is_worker,
    create: mutex_create,
    destroy: mutex_destroy,
    lock: mutex_lock,
    unlock: mutex_unlock,
    try_lock: mutex_try_lock,
};

// ── Messages and time ───────────────────────────────────────────────────────

thread_local! {
    /// The last error reported without an effect, such as while loading.
    static MESSAGE: Cell<Option<String>> = const { Cell::new(None) };
}

/// The last error a plug-in reported, to explain a failed action. Others can run
/// at the same time, so it is kept with the effect.
pub fn take_message(e: Option<&Effect>) -> Option<String> {
    let general = MESSAGE.take();
    e.and_then(|e| lock(&e.message).take()).or(general)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn crispen_ofx_say(e: H, kind: N, text: N) -> Status {
    let kind = unsafe { name_of(kind) }.unwrap_or_default();
    let text = unsafe { name_of(text) }.unwrap_or_default();
    match kind {
        "OfxMessageError" | "OfxMessageFatal" => {
            tracing::warn!("OpenFX plug-in: {text}");
            let text = Some(text.to_owned());
            match unsafe { effect(e) } {
                Some(e) => *lock(&e.message) = text,
                None => MESSAGE.set(text),
            }
        }
        "OfxMessageWarning" => tracing::warn!("OpenFX plug-in: {text}"),
        _ => tracing::info!("OpenFX plug-in: {text}"),
    }
    // Nobody is there to answer a question.
    if kind == "OfxMessageQuestion" {
        REPLY_DEFAULT
    } else {
        OK
    }
}

unsafe extern "C" fn clear_message(_: H) -> Status {
    OK
}

type Message = unsafe extern "C" fn(H, N, N, N, ...) -> Status;

/// `OfxMessageSuiteV2`, which begins like version 1.
#[repr(C)]
struct MessageSuite {
    message: Message,
    persistent: Message,
    clear: unsafe extern "C" fn(H) -> Status,
}

static MESSAGE_SUITE: MessageSuite = MessageSuite {
    message: crispen_ofx_message,
    persistent: crispen_ofx_message,
    clear: clear_message,
};

unsafe fn time_of(e: H) -> Option<f64> {
    let e = unsafe { effect(e) }?;
    let clips = lock(&e.clips);
    clips
        .iter()
        .find_map(|c| lock(&c.pictures).first().map(|p| p.time))
        .or(Some(0.0))
}

unsafe extern "C" fn current_time(e: H, out: *mut f64) -> Status {
    let Some(t) = (unsafe { time_of(e) }) else {
        return BAD_HANDLE;
    };
    unsafe { give(out, t) };
    OK
}
unsafe extern "C" fn go_to_time(_: H, _: f64) -> Status {
    FAILED
}
unsafe extern "C" fn time_bounds(e: H, first: *mut f64, last: *mut f64) -> Status {
    let Some(e) = (unsafe { effect(e) }) else {
        return BAD_HANDLE;
    };
    let length = e.props.doubles("OfxImageEffectInstancePropEffectDuration");
    unsafe {
        give(first, 0.0);
        give(last, length.first().map_or(0.0, |l| (l - 1.0).max(0.0)));
    }
    OK
}

/// `OfxTimeLineSuiteV1`.
#[repr(C)]
struct TimeSuite {
    current: unsafe extern "C" fn(H, *mut f64) -> Status,
    go_to: unsafe extern "C" fn(H, f64) -> Status,
    bounds: unsafe extern "C" fn(H, *mut f64, *mut f64) -> Status,
}

static TIME_SUITE: TimeSuite = TimeSuite {
    current: current_time,
    go_to: go_to_time,
    bounds: time_bounds,
};

unsafe extern "C" fn progress_start(_: H, _: N) -> Status {
    OK
}
unsafe extern "C" fn progress_update(_: H, _: f64) -> Status {
    OK
}
unsafe extern "C" fn progress_end(_: H) -> Status {
    OK
}

/// `OfxProgressSuiteV1`.
#[repr(C)]
struct ProgressSuite {
    start: unsafe extern "C" fn(H, N) -> Status,
    update: unsafe extern "C" fn(H, f64) -> Status,
    end: unsafe extern "C" fn(H) -> Status,
}

static PROGRESS_SUITE: ProgressSuite = ProgressSuite {
    start: progress_start,
    update: progress_update,
    end: progress_end,
};

// ── Host ────────────────────────────────────────────────────────────────────

/// `OfxHost`.
#[repr(C)]
pub struct HostTable {
    props: H,
    fetch: unsafe extern "C" fn(H, N, c_int) -> *const c_void,
}
// The set behind the pointer lives forever and locks itself.
unsafe impl Send for HostTable {}
unsafe impl Sync for HostTable {}

unsafe extern "C" fn fetch_suite(_: H, name: N, version: c_int) -> *const c_void {
    fn at<T>(suite: &'static T) -> *const c_void {
        std::ptr::from_ref(suite).cast()
    }
    let name = unsafe { name_of(name) }.unwrap_or_default();
    match (name, version) {
        ("OfxPropertySuite", 1) => at(&PROPERTY_SUITE),
        ("OfxImageEffectSuite", 1) => at(&IMAGE_EFFECT_SUITE),
        ("OfxParameterSuite", 1) => at(&PARAMETER_SUITE),
        ("OfxMemorySuite", 1) => at(&MEMORY_SUITE),
        ("OfxMultiThreadSuite", 1) => at(&THREAD_SUITE),
        ("OfxMessageSuite", 1 | 2) => at(&MESSAGE_SUITE),
        ("OfxProgressSuite", 1) => at(&PROGRESS_SUITE),
        ("OfxTimeLineSuite", 1) => at(&TIME_SUITE),
        _ => {
            tracing::debug!("an OpenFX plug-in asked for {name} {version}");
            std::ptr::null()
        }
    }
}

pub fn host() -> &'static HostTable {
    static HOST: OnceLock<HostTable> = OnceLock::new();
    HOST.get_or_init(|| {
        let mut version = env!("CARGO_PKG_VERSION")
            .split('.')
            .map(|v| v.parse::<c_int>().unwrap_or(0));
        let version: [c_int; 3] = std::array::from_fn(|_| version.next().unwrap_or(0));
        let p = Props::default()
            .with("OfxPropType", ["OfxTypeImageEffectHost"])
            .with("OfxPropName", ["org.crispen.Crispen"])
            .with("OfxPropLabel", ["Crispen"])
            .with("OfxPropAPIVersion", [1, 4])
            .with("OfxPropVersion", version)
            .with("OfxPropVersionLabel", [env!("CARGO_PKG_VERSION")])
            .with(
                "OfxImageEffectPropSupportedContexts",
                [
                    "OfxImageEffectContextFilter",
                    "OfxImageEffectContextGeneral",
                ],
            )
            .with(
                "OfxImageEffectPropSupportedPixelDepths",
                ["OfxBitDepthFloat"],
            )
            .with("OfxImageEffectPropSupportedComponents", [RGBA, ALPHA])
            .with("OfxImageEffectPropOpenGLRenderSupported", ["false"])
            .with("OfxImageEffectPropOpenCLRenderSupported", ["false"])
            .with("OfxImageEffectPropCudaRenderSupported", ["false"])
            .with("OfxImageEffectPropCudaStreamSupported", ["false"])
            .with("OfxImageEffectPropMetalRenderSupported", ["false"])
            .with(
                "OfxImageEffectHostPropNativeOrigin",
                ["kOfxImageEffectHostPropNativeOriginBottomLeft"],
            )
            .with("OfxPropHostOSHandle", [Value::Pointer(0)])
            .with("OfxParamHostPropMaxParameters", [-1])
            .with("OfxParamHostPropMaxPages", [0])
            .with("OfxParamHostPropPageRowColumnCount", [0, 0]);
        for n in [
            "OfxImageEffectHostPropIsBackground",
            "OfxImageEffectPropSupportsOverlays",
            "OfxImageEffectPropSupportsMultiResolution",
            "OfxImageEffectPropSupportsTiles",
            "OfxImageEffectPropMultipleClipDepths",
            "OfxImageEffectPropSupportsMultipleClipPARs",
            "OfxImageEffectPropSetableFrameRate",
            "OfxImageEffectPropSetableFielding",
            "OfxImageEffectPropRenderQualityDraft",
            "OfxImageEffectInstancePropSequentialRender",
            "OfxParamHostPropSupportsStringAnimation",
            "OfxParamHostPropSupportsCustomInteract",
            "OfxParamHostPropSupportsChoiceAnimation",
            "OfxParamHostPropSupportsBooleanAnimation",
            "OfxParamHostPropSupportsCustomAnimation",
            "OfxParamHostPropSupportsParametricAnimation",
            "OfxParamHostPropSupportsStrChoiceAnimation",
        ] {
            p.put(n, [0]);
        }
        p.put("OfxParamHostPropSupportsStrChoice", [1]);
        p.put("OfxImageEffectPropTemporalClipAccess", [1]);
        HostTable {
            props: Box::leak(Box::new(p)).handle(),
            fetch: fetch_suite,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_named_after_what_it_shows() {
        let name = |pixels: &[[f32; 4]], time| {
            let picture = Picture {
                data: pixels.as_ptr() as usize,
                size: [2, 1],
                scale: 1.0,
                time,
                alpha: false,
            };
            unsafe { picture.contents() }
        };
        let (a, b) = ([[0.1; 4], [0.2; 4]], [[0.1; 4], [0.3; 4]]);
        assert_eq!(name(&a, 1.0), name(&a, 2.0));
        assert_ne!(name(&a, 1.0), name(&b, 1.0));
    }
}
