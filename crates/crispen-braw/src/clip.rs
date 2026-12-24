#![allow(unsafe_code)]
// Methods are named in the comments beside their slots.

use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_void};
use std::os::unix::ffi::OsStrExt as _;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::abi::{CONFIGURATION, Cuda, Iid, Layout, Object, Raw, Variant};
use crate::abi::{call, check, factory, four};
use crate::pixels::{Pixels, take};
use crate::{BrawError, ClipInfo, Device, RawInfo, RawSettings};

type Result<T> = std::result::Result<T, BrawError>;

/// Frames developed ahead of the one asked for during playback.
const AHEAD: u32 = 4;
/// Longer than any decode; the library must have lost the request.
const PATIENCE: Duration = Duration::from_secs(60);

/// What a request is for, carried through the library's callbacks by number.
enum Request {
    /// The settings the camera recorded with the first frame.
    Describe,
    Develop(RawSettings),
}

enum Answer {
    Described(AsShot),
    Developed(Pixels),
}

struct AsShot {
    kelvin: u32,
    tint: i16,
    exposure: f32,
    iso: u32,
    isos: Vec<u32>,
}

#[derive(Default)]
struct State {
    /// Requests removed from here are abandoned.
    waiting: HashMap<usize, Request>,
    done: HashMap<usize, Result<Answer>>,
}

/// The object the library calls. Its address must not change.
#[repr(C)]
struct Callback {
    table: *const [*const (); 14],
    state: Mutex<State>,
    changed: Condvar,
    /// How to develop, shared by all frames; highlight recovery off and on.
    attributes: OnceLock<[Object; 2]>,
}

// SAFETY: the library calls it from its own threads. The table is a static,
// the state is locked, and the attributes are only read once they are set.
unsafe impl Send for Callback {}
unsafe impl Sync for Callback {}

struct Table([*const (); 14]);
// SAFETY: addresses of functions.
unsafe impl Sync for Table {}

static TABLE_2025: Table = Table({
    let mut t = [nothing as *const (); 14];
    t[0] = no_interface as *const ();
    t[1] = one as *const ();
    t[2] = one as *const ();
    t[3] = read_complete as *const ();
    t[5] = process_complete as *const ();
    t
});
static TABLE_2026: Table = Table({
    let mut t = TABLE_2025.0;
    t[5] = nothing as *const ();
    t[6] = process_complete as *const ();
    t
});

extern "C" fn nothing() {}
/// The callback outlives the codec, so references need no counting.
extern "C" fn one() -> u32 {
    1
}
extern "C" fn no_interface(_: Raw, _: Iid, out: *mut Raw) -> i32 {
    if !out.is_null() {
        // SAFETY: the library passes a place for the result.
        unsafe { *out = std::ptr::null_mut() };
    }
    0x8000_0004_u32 as i32
}

/// A finished job and the number of its request.
///
/// # Safety
/// `job` must be the live job a callback was given.
unsafe fn finish(job: Raw) -> usize {
    let mut id: Raw = std::ptr::null_mut();
    // SAFETY: slot 6 is `GetUserData`, slot 2 `Release`; whoever submits a
    // job gives up its reference here.
    unsafe {
        call!(job, 6, &mut id => *mut Raw);
        call!(job, 2);
    }
    id as usize
}

extern "C" fn read_complete(this: *const Callback, job: Raw, status: i32, frame: Raw) {
    // SAFETY: the library passes back our object with its own.
    let (this, id) = unsafe { (&*this, finish(job)) };
    let state = this.lock();
    let request = match state.waiting.get(&id) {
        None => return,
        Some(Request::Describe) => None,
        Some(Request::Develop(s)) => Some(*s),
    };
    drop(state);
    let result = check("reading a frame", status).and_then(|()| {
        // SAFETY: the frame is alive during the callback.
        unsafe {
            match request {
                None => as_shot(frame).map(|a| Some(Answer::Described(a))),
                Some(s) => this.develop(id, frame, &s).map(|()| None),
            }
        }
    });
    if let Some(answer) = result.transpose() {
        this.answer(id, answer);
    }
}

extern "C" fn process_complete(this: *const Callback, job: Raw, status: i32, image: Raw) {
    // SAFETY: as in `read_complete`.
    let (this, id) = unsafe { (&*this, finish(job)) };
    if !this.lock().waiting.contains_key(&id) {
        return;
    }
    // SAFETY: the image is alive during the callback.
    let result = check("developing a frame", status).and_then(|()| unsafe { this.pixels(image) });
    this.answer(id, result.map(Answer::Developed));
}

/// # Safety
/// `frame` must be a live frame.
unsafe fn frame_attributes(frame: Raw) -> Result<Object> {
    // SAFETY: slot 8 is `CloneFrameProcessingAttributes`.
    unsafe {
        Object::from_call(
            "reading the camera's settings",
            |out| call!(frame, 8, out => *mut Raw),
        )
    }
}

/// # Safety
/// `frame` must be a live frame.
unsafe fn as_shot(frame: Raw) -> Result<AsShot> {
    // SAFETY: slot 3 is `GetFrameAttribute`, slot 7 `GetISOList`, which
    // reports the count when it is given no array.
    unsafe {
        let a = frame_attributes(frame)?;
        let get = |name: &[u8; 4]| {
            let mut v = Variant::empty();
            check(
                "reading the camera's settings",
                call!(a.raw(), 3, four(name) => u32, &mut v => *mut Variant),
            )?;
            Ok(v.number().unwrap_or(0.0))
        };
        let (mut count, mut fixed) = (0u32, false);
        let mut list = |to: *mut u32, count: &mut u32| call!(a.raw(), 7, to => *mut u32, count => *mut u32, &mut fixed => *mut bool);
        let mut isos = Vec::new();
        if list(std::ptr::null_mut(), &mut count) >= 0 {
            isos = vec![0; count.min(256) as usize];
            count = isos.len() as u32;
            if list(isos.as_mut_ptr(), &mut count) < 0 {
                count = 0;
            }
            isos.truncate(count as usize);
        }
        Ok(AsShot {
            kelvin: get(b"wbkv")? as u32,
            tint: get(b"wbtn")? as i16,
            exposure: get(b"expo")? as f32,
            iso: get(b"fiso")? as u32,
            isos,
        })
    }
}

impl Callback {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn answer(&self, id: usize, answer: Result<Answer>) {
        let mut state = self.lock();
        if state.waiting.remove(&id).is_some() {
            state.done.insert(id, answer);
            self.changed.notify_all();
        }
    }

    /// Start turning sensor data into a picture.
    ///
    /// # Safety
    /// `frame` must be a live frame.
    unsafe fn develop(&self, id: usize, frame: Raw, s: &RawSettings) -> Result<()> {
        // SAFETY: slots 4 `SetFrameAttribute`, 11 `SetResourceFormat` and 14
        // `CreateJobDecodeAndProcessFrame`; then 5 `SetUserData`, 3 `Submit`.
        unsafe {
            let a = frame_attributes(frame)?;
            let changes = [
                (b"wbkv", s.kelvin.map(Variant::u32)),
                (b"wbtn", s.tint.map(Variant::i16)),
                (b"expo", s.exposure.map(Variant::f32)),
                (b"fiso", s.iso.map(Variant::u32)),
            ];
            for (name, value) in changes {
                if let Some(mut v) = value {
                    let status = call!(a.raw(), 4, four(name) => u32, &mut v => *mut Variant);
                    check("changing the raw settings", status)?;
                }
            }
            check(
                "choosing 16-bit RGBA",
                call!(frame, 11, four(b"16al") => u32),
            )?;
            let how = self.attributes.get().ok_or(BrawError::Failed {
                action: "developing a frame",
                code: 0,
            })?;
            let how = &how[s.highlight_recovery.unwrap_or(false) as usize];
            let mut job = std::ptr::null_mut();
            check(
                "developing a frame",
                call!(frame, 14, how.raw() => Raw, a.raw() => Raw, &mut job => *mut Raw),
            )?;
            submit(job, id)
        }
    }

    /// # Safety
    /// `image` must be a live processed image.
    unsafe fn pixels(&self, image: Raw) -> Result<Pixels> {
        let (mut w, mut h, mut bytes, mut kind) = (0u32, 0u32, 0u32, 0u32);
        let (mut data, mut context, mut queue): (Raw, Raw, Raw) = [std::ptr::null_mut(); 3].into();
        // SAFETY: slots 3 to 9 are getters of these types, and the resource
        // holds as many bytes as it says.
        unsafe {
            call!(image, 3, &mut w => *mut u32);
            call!(image, 4, &mut h => *mut u32);
            call!(image, 5, &mut data => *mut Raw);
            call!(image, 6, &mut kind => *mut u32);
            call!(image, 8, &mut bytes => *mut u32);
            call!(image, 9, &mut context => *mut Raw, &mut queue => *mut Raw);
            let count = w as usize * h as usize;
            if data.is_null() || count == 0 || bytes as usize != count * 8 {
                return Err(BrawError::Unusable("it returned no picture".into()));
            }
            if kind == four(b"cpub") {
                let from: &[[u16; 4]] = std::slice::from_raw_parts(data.cast(), count);
                let copy = from.par_iter().with_min_len(1 << 16).copied();
                return Ok(copy.collect::<Vec<_>>().into());
            }
            let cuda = Cuda::get().filter(|_| kind == four(b"cudb"));
            let cuda = cuda.ok_or(BrawError::Unusable("unknown kind of memory".into()))?;
            let bytes = count * 8;
            Ok(cuda.fetch(context, data, bytes, take(bytes))?.into())
        }
    }
}

/// # Safety
/// `job` must be a new job, which is given up.
unsafe fn submit(job: Raw, id: usize) -> Result<()> {
    // SAFETY: slots 5 `SetUserData` and 3 `Submit`; a job that was not
    // submitted gets no callback, so it is released here.
    unsafe {
        call!(job, 5, id as *mut c_void => Raw);
        let status = call!(job, 3);
        if status < 0 {
            call!(job, 2);
        }
        check("starting a job", status)
    }
}

/// The GPU, prepared once for all clips. It has to outlive every codec.
fn gpu() -> Option<&'static Object> {
    static GPU: OnceLock<Option<Object>> = OnceLock::new();
    let find = || {
        Cuda::get()?;
        // SAFETY: slot 5 of the factory is `CreatePipelineDeviceIterator`,
        // slot 6 of the iterator `CreateDevice`.
        unsafe {
            let factory = factory().ok()?.raw();
            let devices = Object::from_call("finding a GPU", |out| {
                call!(factory, 5, four(b"cuda") => u32, four(b"none") => u32, out => *mut Raw)
            })
            .ok()?;
            Object::from_call(
                "finding a GPU",
                |out| call!(devices.raw(), 6, out => *mut Raw),
            )
            .ok()
        }
    };
    GPU.get_or_init(find).as_ref()
}

/// An open clip.
pub struct Clip {
    info: ClipInfo,
    // Dropped in this order.
    clip: Object,
    codec: Object,
    shift: usize,
    callback: Arc<Callback>,
    /// Frames on their way, oldest first, all with the same settings.
    ahead: VecDeque<(u32, usize)>,
    settings: RawSettings,
    last: Option<u32>,
    next_id: usize,
}

// SAFETY: the callback's table is a static, and the rest is `Send`.
unsafe impl Send for Clip {}

impl Drop for Clip {
    fn drop(&mut self) {
        self.callback.lock().waiting.clear();
        // SAFETY: `FlushJobs` returns once no callback can come anymore.
        unsafe {
            call!(self.codec.raw(), 8 + self.shift);
        }
    }
}

impl Clip {
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        let factory = factory()?;
        // SAFETY: slots are given beside each call; objects are alive.
        unsafe {
            // CreateCodec
            let codec = Object::from_call(
                "starting a decoder",
                |out| call!(factory.raw(), 3, out => *mut Raw),
            )?;
            let layout = Layout::of(&codec).ok_or(BrawError::Unusable(
                "this version is not known to Crispen".into(),
            ))?;
            let shift = layout.codec_shift();
            if device == Device::Fastest
                && let Some(gpu) = gpu()
                && let Some(c) = codec.query(CONFIGURATION)
            {
                // SetFromDevice
                let status = call!(c.raw(), 11, gpu.raw() => Raw);
                if status < 0 {
                    tracing::warn!("Blackmagic RAW will be decoded on the CPU");
                }
            }
            let table = match layout {
                Layout::V2025 => &TABLE_2025.0,
                Layout::V2026 => &TABLE_2026.0,
            };
            let callback = Arc::new(Callback {
                table,
                state: Mutex::default(),
                changed: Condvar::new(),
                attributes: OnceLock::new(),
            });
            // SetCallback
            let target = Arc::as_ptr(&callback);
            check(
                "starting a decoder",
                call!(codec.raw(), 5 + shift, target => *const Callback),
            )?;
            let name = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| BrawError::Setting("the path contains a zero byte".into()))?;
            // OpenClip
            let clip = Object::from_call(
                "opening the clip",
                |out| call!(codec.raw(), 3, name.as_ptr() => *const c_char, out => *mut Raw),
            )?;
            let (mut width, mut height, mut fps, mut frames) = (0u32, 0u32, 0f32, 0u64);
            let c = clip.raw();
            check("reading the clip", call!(c, 3, &mut width => *mut u32))?;
            check("reading the clip", call!(c, 4, &mut height => *mut u32))?;
            check("reading the clip", call!(c, 5, &mut fps => *mut f32))?;
            check("reading the clip", call!(c, 6, &mut frames => *mut u64))?;
            if width == 0 || height == 0 || frames == 0 {
                return Err(BrawError::Unusable("the clip is empty".into()));
            }
            let owned = |text: *const c_char| {
                (!text.is_null()).then(|| CStr::from_ptr(text).to_string_lossy().into_owned())
            };
            // GetTimecodeForFrame
            let mut timecode: *const c_char = std::ptr::null();
            call!(c, 7, 0 => u64, &mut timecode => *mut *const c_char);
            let timecode = owned(timecode);
            // GetCameraType
            let mut camera: *const c_char = std::ptr::null();
            call!(c, 11, &mut camera => *mut *const c_char);
            let camera = owned(camera).unwrap_or_default();
            let highlight_recovery = highlights(&clip)?;
            let attributes = [developing(&clip, false)?, developing(&clip, true)?];
            let _ = callback.attributes.set(attributes);
            let mut clip = Self {
                info: ClipInfo {
                    width,
                    height,
                    frames: frames.min(u32::MAX as u64) as u32,
                    fps: exact_rate(fps),
                    timecode,
                    raw: RawInfo {
                        camera,
                        kelvin: 0,
                        tint: 0,
                        exposure: 0.0,
                        iso: 0,
                        isos: Vec::new(),
                        highlight_recovery,
                    },
                },
                clip,
                codec,
                shift,
                callback,
                ahead: VecDeque::new(),
                settings: RawSettings::default(),
                last: None,
                next_id: 1,
            };
            let id = clip.ask(0, Request::Describe)?;
            if let Answer::Described(a) = clip.wait(id)? {
                let raw = &mut clip.info.raw;
                raw.kelvin = a.kelvin;
                raw.tint = a.tint;
                raw.exposure = a.exposure;
                raw.iso = a.iso;
                raw.isos = a.isos;
            }
            Ok(clip)
        }
    }

    pub fn info(&self) -> &ClipInfo {
        &self.info
    }

    /// Develop a frame. Reading frames in order is several times faster than
    /// jumping around.
    pub fn read(&mut self, frame: u32, settings: &RawSettings) -> Result<Pixels> {
        settings.check()?;
        let raw = &self.info.raw;
        if let Some(iso) = settings.iso
            && iso != raw.iso
            && !raw.isos.contains(&iso)
        {
            let message = format!("this clip offers ISO {:?}", raw.isos);
            return Err(BrawError::Setting(message));
        }
        let settings = RawSettings {
            highlight_recovery: settings.highlight_recovery.or(Some(raw.highlight_recovery)),
            ..*settings
        };
        let keep = self.settings == settings && self.ahead.iter().any(|(f, _)| *f == frame);
        while let Some((f, id)) = self.ahead.front().copied()
            && !(keep && f == frame)
        {
            self.ahead.pop_front();
            self.abandon(id);
        }
        self.settings = settings;
        let playing = self.last.is_some_and(|l| l + 1 == frame);
        self.last = Some(frame);
        let end = if playing { frame + AHEAD } else { frame };
        let first = self.ahead.back().map_or(frame, |(f, _)| f + 1);
        for f in first..=end.min(self.info.frames - 1) {
            let id = self.ask(f, Request::Develop(settings))?;
            self.ahead.push_back((f, id));
        }
        let Some((_, id)) = self.ahead.pop_front() else {
            return Err(BrawError::Setting(format!("there is no frame {frame}")));
        };
        match self.wait(id)? {
            Answer::Developed(p)
                if p.len() == self.info.width as usize * self.info.height as usize =>
            {
                Ok(p)
            }
            _ => Err(BrawError::Unusable("the picture has another size".into())),
        }
    }

    fn abandon(&self, id: usize) {
        let mut state = self.callback.lock();
        state.waiting.remove(&id);
        state.done.remove(&id);
    }

    fn ask(&mut self, frame: u32, request: Request) -> Result<usize> {
        let id = self.next_id;
        self.next_id += 1;
        self.callback.lock().waiting.insert(id, request);
        // SAFETY: slot 18 is `CreateJobReadFrame`.
        let started = unsafe {
            let mut job = std::ptr::null_mut();
            let status = call!(self.clip.raw(), 18, frame as u64 => u64, &mut job => *mut Raw);
            check("reading a frame", status).and_then(|()| submit(job, id))
        };
        if let Err(e) = started {
            self.abandon(id);
            return Err(e);
        }
        Ok(id)
    }

    fn wait(&self, id: usize) -> Result<Answer> {
        let end = Instant::now() + PATIENCE;
        let mut state = self.callback.lock();
        loop {
            if let Some(answer) = state.done.remove(&id) {
                return answer;
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                state.waiting.remove(&id);
                return Err(BrawError::Unusable("it stopped answering".into()));
            }
            let woken = self.callback.changed.wait_timeout(state, left);
            state = woken.unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

/// # Safety
/// `clip` must be a clip.
unsafe fn clip_attributes(clip: &Object) -> Result<Object> {
    // SAFETY: slot 12 is `CloneClipProcessingAttributes`.
    unsafe {
        Object::from_call(
            "reading the clip",
            |out| call!(clip.raw(), 12, out => *mut Raw),
        )
    }
}

/// Whether the clip was set to recover highlights.
///
/// # Safety
/// `clip` must be a clip.
unsafe fn highlights(clip: &Object) -> Result<bool> {
    // SAFETY: slot 3 is `GetClipAttribute`.
    unsafe {
        let a = clip_attributes(clip)?;
        let mut v = Variant::empty();
        call!(a.raw(), 3, four(b"hlry") => u32, &mut v => *mut Variant);
        Ok(v.number().is_some_and(|v| v != 0.0))
    }
}

/// Log pictures without the look the camera may have been set to.
///
/// # Safety
/// `clip` must be a clip.
unsafe fn developing(clip: &Object, recover: bool) -> Result<Object> {
    // SAFETY: slot 4 is `SetClipAttribute`.
    unsafe {
        let a = clip_attributes(clip)?;
        let set = |name: &[u8; 4], mut v: Variant| call!(a.raw(), 4, four(name) => u32, &mut v => *mut Variant);
        check("choosing generation 5", set(b"csgn", Variant::u16(5)))?;
        check(
            "choosing Blackmagic Film",
            set(b"gama", Variant::text(c"Blackmagic Design Film")),
        )?;
        check(
            "choosing Blackmagic Wide Gamut",
            set(b"gamt", Variant::text(c"Blackmagic Design")),
        )?;
        // Not every camera offers these.
        set(b"lutm", Variant::text(c"Disabled"));
        set(b"hlry", Variant::u16(recover as u16));
        Ok(a)
    }
}

/// The library rounds 24000/1001 and its relatives to a 32-bit float.
fn exact_rate(fps: f32) -> f64 {
    let fps = fps as f64;
    let whole = (fps * 1.001).round();
    if (whole / 1.001 - fps).abs() < 1e-3 && (fps - fps.round()).abs() > 1e-3 {
        return whole * 1000.0 / 1001.0;
    }
    if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        24.0
    }
}
