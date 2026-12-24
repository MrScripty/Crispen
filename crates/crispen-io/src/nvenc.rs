//! H.264 and H.265 encoding with the encoder library of NVIDIA's driver, loaded
//! when first needed. Calling it here instead of through FFmpeg sets the card up
//! once per export rather than once per encoder, and frames skip the pipes.
//!
//! The library's structures are filled in by byte offset. Sizes, offsets and
//! versions are those of `nvEncodeAPI.h` 12.0 on 64-bit systems, printed with
//! `offsetof`; newer drivers accept them.

#![allow(unsafe_code)]

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::null_mut;
use std::sync::{Arc, OnceLock};

const API: u32 = 12;

/// Frames an encoder works on at once.
const DEPTH: usize = 4;

type Raw = *mut c_void;
type Call = unsafe extern "C" fn(Raw, Raw) -> c_int;
type Call1 = unsafe extern "C" fn(Raw) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
struct Guid(u32, u16, u16, [u8; 8]);

type PresetCall = unsafe extern "C" fn(Raw, Guid, Guid, u32, Raw) -> c_int;
type LockCall = Call;

const PRESET_P5: Guid = Guid(
    0x21c6_e6b4,
    0x297a,
    0x4cba,
    [0x99, 0x8f, 0xb6, 0xcb, 0xde, 0x72, 0xad, 0xe3],
);
const HIGH_QUALITY: u32 = 1;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Codec {
    /// 8 bits, from planar 4:2:0.
    H264,
    /// 10 bits, from P010.
    H265,
}

impl Codec {
    fn id(self) -> Guid {
        match self {
            Self::H264 => Guid(
                0x6bc8_2762,
                0x4e63,
                0x4ca4,
                [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf],
            ),
            Self::H265 => Guid(
                0x790c_dc88,
                0x4522,
                0x4d7b,
                [0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x03],
            ),
        }
    }

    fn profile(self) -> Guid {
        match self {
            Self::H264 => Guid(
                0xe7cb_c309,
                0x4f7a,
                0x4b89,
                [0xaf, 0x2a, 0xd5, 0x37, 0xc9, 0x2b, 0xe3, 0x10],
            ),
            Self::H265 => Guid(
                0xfa4d_2b6c,
                0x3a5b,
                0x411a,
                [0x80, 0x18, 0x0a, 0x3f, 0x5e, 0x3c, 0x9b, 0xe5],
            ),
        }
    }

    /// Quantizers of key frames and of the ones between.
    fn quantizers(self) -> [u32; 2] {
        match self {
            Self::H264 => [11, 14],
            Self::H265 => [13, 16],
        }
    }

    fn buffer_format(self) -> u32 {
        match self {
            Self::H264 => 0x100,
            Self::H265 => 0x1_0000,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Settings {
    pub codec: Codec,
    pub width: u32,
    pub height: u32,
    /// Frames and the seconds they take.
    pub rate: [u32; 2],
    /// Every so many frames, a key frame starts a part that stands on its own.
    pub group: usize,
    /// ITU-T H.273 numbers of the primaries, transfer function and matrix.
    pub points: [u8; 3],
}

/// One of the library's structures.
struct Block(Vec<u64>);

impl Block {
    fn new(bytes: usize, version: u32) -> Self {
        let mut b = Self(vec![0; bytes.div_ceil(8)]);
        b.put(0, version);
        b
    }

    fn put(&mut self, at: usize, v: u32) {
        let shift = at % 8 * 8;
        let word = &mut self.0[at / 8];
        *word = *word & !(0xffff_ffff << shift) | u64::from(v) << shift;
    }

    fn get(&self, at: usize) -> u32 {
        (self.0[at / 8] >> (at % 8 * 8)) as u32
    }

    fn put_id(&mut self, at: usize, Guid(a, b, c, d): Guid) {
        self.put(at, a);
        self.put(at + 4, u32::from(b) | u32::from(c) << 16);
        self.put(at + 8, u32::from_le_bytes([d[0], d[1], d[2], d[3]]));
        self.put(at + 12, u32::from_le_bytes([d[4], d[5], d[6], d[7]]));
    }

    fn put_pointer(&mut self, at: usize, p: Raw) {
        self.0[at / 8] = p as u64;
    }

    fn pointer(&self, at: usize) -> Raw {
        self.0[at / 8] as Raw
    }

    fn raw(&mut self) -> Raw {
        self.0.as_mut_ptr().cast()
    }
}

/// The driver's entry points.
struct Driver {
    create_context: unsafe extern "C" fn(*mut Raw, u32, c_int) -> c_int,
    destroy_context: Call1,
    pop_context: Call1,
    open: Call,
    preset: PresetCall,
    initialize: Call,
    create_input: Call,
    destroy_input: Call,
    create_output: Call,
    destroy_output: Call,
    encode: Call,
    lock_output: LockCall,
    unlock_output: Call,
    lock_input: LockCall,
    unlock_input: Call,
    close: Call1,
    last_error: unsafe extern "C" fn(Raw) -> *const c_char,
}

impl Driver {
    fn get() -> Option<&'static Self> {
        static DRIVER: OnceLock<Option<Driver>> = OnceLock::new();
        DRIVER.get_or_init(Self::load).as_ref()
    }

    fn load() -> Option<Self> {
        if size_of::<usize>() != 8 || cfg!(target_endian = "big") {
            return None;
        }
        let names = if cfg!(windows) {
            ["nvcuda.dll", "nvEncodeAPI64.dll"]
        } else {
            ["libcuda.so.1", "libnvidia-encode.so.1"]
        };
        // SAFETY: these are the driver's own libraries, which stay loaded, and
        // the functions have the types NVIDIA documents.
        unsafe {
            let [cuda, encoder] = names.map(|n| {
                let l = libloading::Library::new(n).ok()?;
                Some(&*Box::leak(Box::new(l)))
            });
            let (cuda, encoder) = (cuda?, encoder?);
            let start = cuda
                .get::<unsafe extern "C" fn(u32) -> c_int>(b"cuInit\0")
                .ok()?;
            let list = encoder.get::<Call1>(b"NvEncodeAPICreateInstance\0").ok()?;
            let mut f = Block::new(2552, version(2));
            if start(0) != 0 || list(f.raw()) != 0 {
                return None;
            }
            let entry = |at: usize| Some(f.pointer(at)).filter(|p| !p.is_null());
            let call = |at| entry(at).map(|p| std::mem::transmute::<Raw, Call>(p));
            Some(Self {
                create_context: *cuda.get(b"cuCtxCreate_v2\0").ok()?,
                destroy_context: *cuda.get(b"cuCtxDestroy_v2\0").ok()?,
                pop_context: *cuda.get(b"cuCtxPopCurrent_v2\0").ok()?,
                open: call(240)?,
                preset: std::mem::transmute::<Raw, PresetCall>(entry(320)?),
                initialize: call(96)?,
                create_input: call(104)?,
                destroy_input: call(112)?,
                create_output: call(120)?,
                destroy_output: call(128)?,
                encode: call(136)?,
                lock_output: call(144)?,
                unlock_output: call(152)?,
                lock_input: call(160)?,
                unlock_input: call(168)?,
                close: std::mem::transmute::<Raw, Call1>(entry(224)?),
                last_error: std::mem::transmute::<Raw, unsafe extern "C" fn(Raw) -> *const c_char>(
                    entry(304)?,
                ),
            })
        }
    }
}

const fn version(of: u32) -> u32 {
    API | of << 16 | 7 << 28
}

/// The same for structures the library may extend.
const fn version_ext(of: u32) -> u32 {
    version(of) | 1 << 31
}

/// The card, set up for this program.
struct Context {
    driver: &'static Driver,
    raw: Raw,
}

// SAFETY: a CUDA context may be used from any thread.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Context {
    fn new() -> Option<Arc<Self>> {
        const WAIT_WITHOUT_SPINNING: u32 = 4;
        let driver = Driver::get()?;
        let mut raw = null_mut();
        // SAFETY: the pointers are valid for the calls. The new context is taken
        // off this thread again, since only the encoders use it.
        unsafe {
            if (driver.create_context)(&mut raw, WAIT_WITHOUT_SPINNING, 0) != 0 {
                return None;
            }
            let mut popped = null_mut::<c_void>();
            (driver.pop_context)((&raw mut popped).cast());
        }
        Some(Arc::new(Self { driver, raw }))
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: every session held a reference, so none is left.
        unsafe { (self.driver.destroy_context)(self.raw) };
    }
}

/// Up to `count` encoders with the same settings. None if there is no card that
/// can do this; fewer if the driver allows no more.
pub(crate) fn open(settings: &Settings, count: usize) -> Vec<Session> {
    let Some(context) = Context::new() else {
        return Vec::new();
    };
    (0..count)
        .map_while(|_| Session::open(context.clone(), *settings))
        .collect()
}

/// An encoder. It is used by one thread at a time.
pub(crate) struct Session {
    context: Arc<Context>,
    raw: Raw,
    settings: Settings,
    /// Memory for a frame and for its result.
    free: Vec<[Raw; 2]>,
    /// Handed to the card, oldest first.
    busy: VecDeque<[Raw; 2]>,
    taken: usize,
}

// SAFETY: the library allows calls from any thread, and `&mut self` keeps them
// from overlapping.
unsafe impl Send for Session {}

impl Session {
    fn open(context: Arc<Context>, settings: Settings) -> Option<Self> {
        let d = context.driver;
        let mut p = Block::new(1552, version(1));
        p.put(4, 1); // A CUDA device.
        p.put_pointer(8, context.raw);
        p.put(24, API);
        let mut raw = null_mut::<c_void>();
        // SAFETY: the structure and the pointer live through the call.
        let status = unsafe { (d.open)(p.raw(), (&raw mut raw).cast()) };
        // Even a failed call can leave something to close.
        let mut session = Self {
            context,
            raw,
            settings,
            free: Vec::new(),
            busy: VecDeque::new(),
            taken: 0,
        };
        (status == 0 && !raw.is_null()).then_some(())?;
        session.initialize()?;
        Some(session)
    }

    fn initialize(&mut self) -> Option<()> {
        let (d, s) = (self.context.driver, self.settings);
        let id = s.codec.id();
        // The preset, whose configuration starts at byte 8.
        let mut preset = Block::new(5128, version_ext(4));
        preset.put(8, version_ext(8));
        // SAFETY: the structure has the size its version calls for.
        let status = unsafe { (d.preset)(self.raw, id, PRESET_P5, HIGH_QUALITY, preset.raw()) };
        if status != 0 {
            return None;
        }
        let mut config = Block(preset.0[1..=3584 / 8].to_vec());
        config.put_id(4, s.codec.profile());
        config.put(20, s.group as u32);
        config.put(24, 1); // No frames that refer to later ones.
        config.put(40 + 4, 0); // Constant quantizers.
        let [key, between] = s.codec.quantizers();
        for (i, q) in [between, between, key].into_iter().enumerate() {
            config.put(40 + 8 + 4 * i, q);
        }
        // Without looking ahead, every frame gives its result at once.
        config.put(40 + 36, config.get(40 + 36) & !(1 << 5));
        let codec = 168;
        let color = match s.codec {
            Codec::H264 => {
                config.put(codec + 8, s.group as u32);
                config.put(codec + 192, 1);
                codec + 72
            }
            Codec::H265 => {
                config.put(codec + 20, s.group as u32);
                // Bits 9 and 10 hold the chroma format, 11 to 13 the bit depth
                // above 8.
                let bits = config.get(codec + 16) & !(0x1f << 9);
                config.put(codec + 16, bits | 1 << 9 | 2 << 11);
                codec + 64
            }
        };
        // Range and color of the video.
        config.put(color + 8, 1);
        config.put(color + 12, 5);
        config.put(color + 16, 0);
        config.put(color + 20, 1);
        for (i, p) in s.points.into_iter().enumerate() {
            config.put(color + 24 + 4 * i, p.into());
        }

        let mut p = Block::new(1808, version_ext(5));
        p.put_id(4, id);
        p.put_id(20, PRESET_P5);
        for at in [36, 44, 96] {
            p.put(at, s.width);
            p.put(at + 4, s.height);
        }
        p.put(52, s.rate[0]);
        p.put(56, s.rate[1]);
        p.put(64, 1); // The library chooses the kind of each frame.
        p.put_pointer(88, config.raw());
        p.put(136, HIGH_QUALITY);
        // SAFETY: both structures live through the call.
        if unsafe { (d.initialize)(self.raw, p.raw()) } != 0 {
            return None;
        }
        for _ in 0..DEPTH {
            let mut input = Block::new(776, version(1));
            input.put(4, s.width);
            input.put(8, s.height);
            input.put(16, s.codec.buffer_format());
            let mut output = Block::new(776, version(1));
            // SAFETY: as above. Buffers go into `free` as soon as they exist, so
            // `drop` returns them.
            unsafe {
                if (d.create_input)(self.raw, input.raw()) != 0 {
                    return None;
                }
                self.free.push([input.pointer(24), null_mut()]);
                if (d.create_output)(self.raw, output.raw()) != 0 {
                    return None;
                }
            }
            self.free.last_mut()?[1] = output.pointer(16);
        }
        Some(())
    }

    fn check(&self, status: c_int, what: &str) -> Result<(), String> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: the library returns text that lasts until the next call.
        let text = unsafe {
            let text = (self.context.driver.last_error)(self.raw);
            (!text.is_null()).then(|| CStr::from_ptr(text).to_string_lossy().into_owned())
        };
        let text = text.filter(|t| !t.is_empty()).unwrap_or_default();
        Err(format!(
            "the graphics card failed at {what} (error {status}) {text}"
        ))
    }

    /// Bytes in a row of the first plane, and how many rows of that length the
    /// frame has.
    fn rows(&self) -> [usize; 2] {
        let [w, h] = [self.settings.width, self.settings.height].map(|v| v as usize);
        match self.settings.codec {
            Codec::H264 => [w, h],
            Codec::H265 => [w * 2, h + h / 2],
        }
    }

    /// Bytes of a frame.
    pub fn frame_bytes(&self) -> usize {
        self.settings.width as usize
            * self.settings.height as usize
            * match self.settings.codec {
                Codec::H264 => 3,
                Codec::H265 => 6,
            }
            / 2
    }

    /// Take a frame. Gives an earlier one's result once enough are under way.
    pub fn encode(&mut self, frame: &[u8]) -> Result<Option<Vec<u8>>, String> {
        if frame.len() != self.frame_bytes() {
            return Err("the frame has the wrong size".into());
        }
        let done = if self.free.is_empty() {
            self.next()?
        } else {
            None
        };
        let Some(&[input, output]) = self.free.last() else {
            return Err("no memory for a frame is free".into());
        };
        self.fill(input, frame)?;
        const KEY_WITH_HEADERS: u32 = 2 | 4;
        let s = self.settings;
        let mut p = Block::new(3360, version_ext(6));
        p.put(4, s.width);
        p.put(8, s.height);
        p.put(12, self.rows()[0] as u32);
        if self.taken.is_multiple_of(s.group) {
            p.put(16, KEY_WITH_HEADERS);
        }
        p.put(20, self.taken as u32);
        p.put(24, self.taken as u32);
        p.put_pointer(40, input);
        p.put_pointer(48, output);
        p.put(64, s.codec.buffer_format());
        p.put(68, 1); // A whole frame, not a field.
        // SAFETY: the structure lives through the call, and the buffers belong
        // to this encoder.
        let status = unsafe { (self.context.driver.encode)(self.raw, p.raw()) };
        self.check(status, "encoding")?;
        self.taken += 1;
        self.busy.extend(self.free.pop());
        Ok(done)
    }

    fn fill(&self, input: Raw, frame: &[u8]) -> Result<(), String> {
        let d = self.context.driver;
        let mut p = Block::new(1544, version(1));
        p.put_pointer(8, input);
        // SAFETY: the structure lives through the call.
        self.check(
            unsafe { (d.lock_input)(self.raw, p.raw()) },
            "taking a frame",
        )?;
        let (to, pitch) = (p.pointer(16).cast::<u8>(), p.get(24) as usize);
        let [bytes, rows] = self.rows();
        let whole = bytes * rows;
        let copy = |from: &[u8], start: usize, bytes: usize, pitch: usize| {
            for (y, row) in from.chunks_exact(bytes).enumerate() {
                // SAFETY: the locked buffer holds the rows of all planes, `pitch`
                // bytes apart, and `pitch` is at least `bytes`.
                unsafe {
                    let to = to.add(start + y * pitch);
                    std::ptr::copy_nonoverlapping(row.as_ptr(), to, bytes);
                }
            }
        };
        let fits = !to.is_null() && pitch >= bytes;
        if fits {
            copy(&frame[..whole], 0, bytes, pitch);
            // The chroma planes of planar frames, at half the width.
            copy(&frame[whole..], pitch * rows, bytes / 2, pitch / 2);
        }
        // SAFETY: it was locked above, and nothing keeps a pointer into it.
        self.check(
            unsafe { (d.unlock_input)(self.raw, input) },
            "taking a frame",
        )?;
        if fits {
            Ok(())
        } else {
            Err("the graphics card gave no memory for a frame".into())
        }
    }

    /// Wait for the oldest frame under way. None if there is none.
    pub fn next(&mut self) -> Result<Option<Vec<u8>>, String> {
        let d = self.context.driver;
        let Some(&[_, output]) = self.busy.front() else {
            return Ok(None);
        };
        let mut p = Block::new(1544, version(2));
        p.put_pointer(8, output);
        // SAFETY: the structure lives through the call, which waits for the card.
        self.check(unsafe { (d.lock_output)(self.raw, p.raw()) }, "encoding")?;
        let (from, bytes) = (p.pointer(56).cast::<u8>(), p.get(36) as usize);
        let coded = if from.is_null() || bytes == 0 {
            Vec::new()
        } else {
            // SAFETY: the library reports `bytes` bytes there until the unlock.
            unsafe { std::slice::from_raw_parts(from, bytes) }.to_vec()
        };
        // SAFETY: it was locked above.
        let status = unsafe { (d.unlock_output)(self.raw, output) };
        self.free.extend(self.busy.pop_front());
        self.check(status, "encoding")?;
        Ok(Some(coded))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // The card must be done with the buffers before they go.
        while matches!(self.next(), Ok(Some(_))) {}
        let d = self.context.driver;
        // SAFETY: the buffers and the encoder are this session's, and none is
        // used after.
        unsafe {
            for [input, output] in self.free.drain(..).chain(self.busy.drain(..)) {
                (d.destroy_input)(self.raw, input);
                if !output.is_null() {
                    (d.destroy_output)(self.raw, output);
                }
            }
            if !self.raw.is_null() {
                (d.close)(self.raw);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_frame_gives_a_result_and_groups_start_with_key_frames() {
        for (codec, bytes, key) in [
            (Codec::H264, 320 * 192 * 3 / 2, 5),
            (Codec::H265, 320 * 192 * 3, 19 << 1),
        ] {
            let settings = Settings {
                codec,
                width: 320,
                height: 192,
                rate: [24, 1],
                group: 8,
                points: [1, 1, 1],
            };
            let sessions = open(&settings, 2);
            if sessions.is_empty() {
                eprintln!("skipped: no NVIDIA card that encodes {codec:?}");
                continue;
            }
            for mut s in sessions {
                assert!(s.encode(&[0; 10]).is_err(), "a frame of another size");
                let mut results = Vec::new();
                for n in 0..20_u8 {
                    results.extend(s.encode(&vec![n * 10; bytes]).unwrap());
                }
                while let Some(r) = s.next().unwrap() {
                    results.push(r);
                }
                let is_key = |r: &Vec<u8>| {
                    let mut units = r.windows(4).filter(|w| w[..3] == [0, 0, 1]);
                    let mask = if codec == Codec::H264 { 0x1f } else { 0x7e };
                    units.any(|w| w[3] & mask == key)
                };
                let keys: Vec<_> = (0..results.len())
                    .filter(|n| is_key(&results[*n]))
                    .collect();
                assert_eq!((results.len(), keys), (20, vec![0, 8, 16]), "{codec:?}");
            }
        }
    }
}
