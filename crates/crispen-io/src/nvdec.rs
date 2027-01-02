//! H.264 and H.265 decoding with the decoder library of NVIDIA's driver. Calling it here
//! instead of through FFmpeg makes a jump to another place in a file cost no more than
//! the frames since the last one that stands on its own, and frames skip the pipes.
//!
//! The structures are those of `cuviddec.h` and `nvcuvid.h` 12.2.

#![allow(unsafe_code)]

use std::collections::VecDeque;
use std::ffi::{c_int, c_short, c_uint, c_ulong};
use std::ptr::null_mut;
use std::sync::OnceLock;

use crispen_core::spare;
use rayon::prelude::*;

use crate::cuda::{Cuda, Memory, Raw, library};

type Call = unsafe extern "C" fn(Raw, Raw) -> c_int;
type Call1 = unsafe extern "C" fn(Raw) -> c_int;
type Callback = unsafe extern "C" fn(Raw, Raw) -> c_int;

/// `CUVIDDECODECAPS`.
#[repr(C)]
#[derive(Default)]
struct Abilities {
    codec: c_uint,
    chroma: c_uint,
    bits_above_8: c_uint,
    reserved: [c_uint; 3],
    supported: u8,
    decoders: u8,
    /// A bit for each surface format.
    formats: u16,
    most_width: c_uint,
    most_height: c_uint,
    most_blocks: c_uint,
    least_width: u16,
    least_height: u16,
    histogram: [u8; 4],
    reserved_too: [c_uint; 10],
}

/// `CUVIDDECODECREATEINFO`.
#[repr(C)]
#[derive(Default)]
struct Creation {
    width: c_ulong,
    height: c_ulong,
    surfaces: c_ulong,
    codec: c_uint,
    chroma: c_uint,
    flags: c_ulong,
    bits_above_8: c_ulong,
    only_keys: c_ulong,
    most_width: c_ulong,
    most_height: c_ulong,
    reserved: c_ulong,
    shown: [c_short; 4],
    format: c_uint,
    deinterlacing: c_uint,
    to_width: c_ulong,
    to_height: c_ulong,
    mapped: c_ulong,
    lock: usize,
    target: [c_short; 4],
    histogram: c_ulong,
    reserved_too: [c_ulong; 4],
}

/// `CUVIDPROCPARAMS`.
#[repr(C)]
struct Processing {
    progressive: c_int,
    second_field: c_int,
    top_field_first: c_int,
    unpaired_field: c_int,
    /// For other uses, all zero.
    rest: [u64; 31],
}

/// `CUVIDPARSERPARAMS`.
#[repr(C)]
struct Parsing {
    codec: c_uint,
    surfaces: c_uint,
    clock: c_uint,
    error_threshold: c_uint,
    delay: c_uint,
    flags: c_uint,
    reserved: [c_uint; 4],
    user: Raw,
    on_sequence: Callback,
    on_picture: Callback,
    on_display: Callback,
    unused: [usize; 7],
    extended: usize,
}

/// The beginning of `CUVIDEOFORMAT`.
#[repr(C)]
struct Sequence {
    codec: c_uint,
    rate: [c_uint; 2],
    progressive: u8,
    luma_above_8: u8,
    chroma_above_8: u8,
    least_surfaces: u8,
    width: c_uint,
    height: c_uint,
    /// Left, top, right and bottom.
    shown: [c_int; 4],
    chroma: c_uint,
}

/// The beginning of `CUVIDPICPARAMS`.
#[repr(C)]
struct Picture {
    size: [c_int; 2],
    index: c_int,
}

/// `CUVIDPARSERDISPINFO`.
#[repr(C)]
struct Display {
    index: c_int,
    progressive: c_int,
    top_field_first: c_int,
    repeat: c_int,
    time: i64,
}

/// `CUVIDSOURCEDATAPACKET`.
#[repr(C)]
struct Packet {
    flags: c_ulong,
    bytes: c_ulong,
    data: *const u8,
    time: i64,
}

/// `CUVIDGETDECODESTATUS`.
#[repr(C)]
struct Status {
    status: c_uint,
    reserved: [c_uint; 31],
    reserved_too: [usize; 8],
}

#[cfg(all(unix, target_pointer_width = "64"))]
const _: () = {
    assert!(size_of::<Abilities>() == 88);
    assert!(size_of::<Creation>() == 176);
    assert!(size_of::<Processing>() == 264);
    assert!(size_of::<Parsing>() == 136);
    assert!(size_of::<Display>() == 24);
    assert!(size_of::<Packet>() == 32);
    assert!(size_of::<Status>() == 192);
};

struct Driver {
    abilities: Call1,
    create: Call,
    destroy: Call1,
    decode: Call,
    status: unsafe extern "C" fn(Raw, c_int, *mut Status) -> c_int,
    map: unsafe extern "C" fn(Raw, c_int, *mut u64, *mut c_uint, *mut Processing) -> c_int,
    unmap: unsafe extern "C" fn(Raw, u64) -> c_int,
    create_parser: Call,
    parse: Call,
    destroy_parser: Call1,
}

impl Driver {
    fn get() -> Option<&'static Self> {
        static DRIVER: OnceLock<Option<Driver>> = OnceLock::new();
        DRIVER.get_or_init(Self::load).as_ref()
    }

    fn load() -> Option<Self> {
        let l = library(["libnvcuvid.so.1", "nvcuvid.dll"])?;
        // SAFETY: the functions have the types NVIDIA documents.
        unsafe {
            Some(Self {
                abilities: *l.get(b"cuvidGetDecoderCaps\0").ok()?,
                create: *l.get(b"cuvidCreateDecoder\0").ok()?,
                destroy: *l.get(b"cuvidDestroyDecoder\0").ok()?,
                decode: *l.get(b"cuvidDecodePicture\0").ok()?,
                status: *l.get(b"cuvidGetDecodeStatus\0").ok()?,
                map: *l.get(b"cuvidMapVideoFrame64\0").ok()?,
                unmap: *l.get(b"cuvidUnmapVideoFrame64\0").ok()?,
                create_parser: *l.get(b"cuvidCreateVideoParser\0").ok()?,
                parse: *l.get(b"cuvidParseVideoData\0").ok()?,
                destroy_parser: *l.get(b"cuvidDestroyVideoParser\0").ok()?,
            })
        }
    }
}

/// What a file must be like for a decoder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Kind {
    /// H.265 rather than H.264.
    pub hevc: bool,
    /// Even numbers.
    pub width: u32,
    pub height: u32,
    /// Chroma has every row, not every second one. It always has every second column.
    pub tall: bool,
    pub depth: u32,
}

impl Kind {
    fn codec(self) -> c_uint {
        if self.hevc { 8 } else { 4 }
    }

    fn chroma(self) -> c_uint {
        if self.tall { 2 } else { 1 }
    }

    /// NV12, P016, NV16 or P216.
    fn format(self) -> c_uint {
        u32::from(self.depth > 8) + if self.tall { 4 } else { 0 }
    }

    /// Bytes in a row, and how many of those the planes have together.
    fn rows(self) -> [usize; 2] {
        let [w, h] = [self.width, self.height].map(|v| v as usize);
        let wide = if self.depth > 8 { 2 } else { 1 };
        [w * wide, h + if self.tall { h } else { h / 2 }]
    }

    /// About what a decoder takes of the card's memory.
    pub fn memory(self) -> usize {
        let [bytes, rows] = self.rows();
        (100 << 20) + 20 * bytes * rows
    }
}

/// Frames decoded ahead of the one that is fetched, so that the card always has work.
const DELAY: c_uint = 2;

/// What the callbacks of the library use.
struct State {
    driver: &'static Driver,
    kind: Kind,
    decoder: Raw,
    surfaces: c_uint,
    coded: [c_uint; 2],
    memory: Memory,
    /// The frame that is fed, and those in the surfaces. The parser deals out the numbers
    /// of its pictures in rising order, which goes wrong when it leaves one out.
    fed: u32,
    holds: Vec<u32>,
    /// The first frame that was not handed out yet. Those before it are not wanted.
    next: u32,
    ready: VecDeque<Vec<u8>>,
    problem: Option<&'static str>,
}

/// A decoder of one file at a time, used by one thread at a time.
pub(crate) struct Decoder {
    cuda: &'static Cuda,
    driver: &'static Driver,
    parser: Raw,
    /// From a `Box`. Only reached through this pointer, also by the callbacks.
    state: *mut State,
}

// SAFETY: the library allows calls from any thread, and `&mut self` keeps them from
// overlapping.
unsafe impl Send for Decoder {}

impl Decoder {
    /// None if there is no card that can do this.
    pub fn open(kind: Kind) -> Option<Self> {
        let (driver, cuda) = (Driver::get()?, Cuda::get()?);
        let _here = cuda.enter();
        let mut can = Abilities {
            codec: kind.codec(),
            chroma: kind.chroma(),
            bits_above_8: kind.depth.checked_sub(8)?,
            ..Abilities::default()
        };
        // SAFETY: the structure lives through the call.
        let status = unsafe { (driver.abilities)((&raw mut can).cast()) };
        let fits = can.supported != 0
            && can.formats >> kind.format() & 1 == 1
            && (can.least_width.into()..=can.most_width).contains(&kind.width)
            && (can.least_height.into()..=can.most_height).contains(&kind.height)
            && kind.width as u64 * kind.height as u64 / 256 <= can.most_blocks as u64;
        if status != 0 || !fits {
            return None;
        }
        let [bytes, rows] = kind.rows();
        let state = Box::into_raw(Box::new(State {
            driver,
            kind,
            decoder: null_mut(),
            surfaces: 0,
            coded: [0; 2],
            memory: cuda.memory(bytes * rows)?,
            fed: 0,
            holds: Vec::new(),
            next: 0,
            ready: VecDeque::new(),
            problem: None,
        }));
        let mut d = Self {
            cuda,
            driver,
            parser: null_mut(),
            state,
        };
        let mut p = Parsing {
            codec: kind.codec(),
            // The first sequence tells how many are needed.
            surfaces: 1,
            clock: 0,
            error_threshold: 0,
            delay: DELAY,
            flags: 0,
            reserved: [0; 4],
            user: state.cast(),
            on_sequence,
            on_picture,
            on_display,
            unused: [0; 7],
            extended: 0,
        };
        // SAFETY: the structure and the pointer live through the call, and the state for
        // as long as the parser.
        let status =
            unsafe { (driver.create_parser)((&raw mut d.parser).cast(), (&raw mut p).cast()) };
        (status == 0 && !d.parser.is_null()).then_some(d)
    }

    fn state(&mut self) -> &mut State {
        // SAFETY: the pointer came from a `Box` that `drop` frees, and the callbacks only
        // run during calls of the parser, when this borrow has ended.
        unsafe { &mut *self.state }
    }

    /// Forget what came before. The next data begins with a frame that needs no others,
    /// and `first` is the first one that is wanted.
    pub fn restart(&mut self, first: u32) {
        self.state().next = u32::MAX;
        self.finish();
        let s = self.state();
        s.next = first;
        s.problem = None;
        s.ready.drain(..).for_each(spare::give);
    }

    /// Take the units of one coded frame, as a byte stream, and the number of the frame.
    pub fn feed(&mut self, data: &[u8], frame: u32) {
        self.state().fed = frame;
        const TIME: c_ulong = 2;
        const WHOLE_PICTURE: c_ulong = 8;
        self.parse(data, TIME | WHOLE_PICTURE, frame);
    }

    /// No more follows, so the last ones can be handed out.
    pub fn finish(&mut self) {
        const END: c_ulong = 1;
        self.parse(&[], END, 0);
    }

    fn parse(&mut self, data: &[u8], flags: c_ulong, frame: u32) {
        let Ok(bytes) = c_ulong::try_from(data.len()) else {
            return;
        };
        let mut p = Packet {
            flags,
            bytes,
            data: data.as_ptr(),
            time: frame.into(),
        };
        let _here = self.cuda.enter();
        // SAFETY: the packet and its data live through the call, which also makes those of
        // the callbacks. No reference to the state is held.
        let status = unsafe { (self.driver.parse)(self.parser, (&raw mut p).cast()) };
        if status != 0 {
            let s = self.state();
            s.problem.get_or_insert("the data cannot be read");
        }
    }

    /// The next wanted frame, if it is finished: a plane of luma, then one where Cb and Cr
    /// take turns. Fails once a frame is missing or damaged.
    pub fn next(&mut self) -> Result<Option<Vec<u8>>, &'static str> {
        let s = self.state();
        match s.ready.pop_front() {
            None => s.problem.map_or(Ok(None), Err),
            frame => Ok(frame),
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _here = self.cuda.enter();
        // SAFETY: the parser goes first, as it uses the state. Nothing is used after.
        unsafe {
            if !self.parser.is_null() {
                (self.driver.destroy_parser)(self.parser);
            }
            let state = Box::from_raw(self.state);
            if !state.decoder.is_null() {
                (self.driver.destroy)(state.decoder);
            }
        }
    }
}

/// How many surfaces the parser may use, or 0 to stop.
unsafe extern "C" fn on_sequence(user: Raw, format: Raw) -> c_int {
    // SAFETY: the library passes on the pointer to the state, which nobody borrows
    // meanwhile, and a format that lives through the call.
    let (s, f) = unsafe { (&mut *user.cast::<State>(), &*format.cast::<Sequence>()) };
    s.sequence(f).map_or_else(
        |problem| {
            s.problem.get_or_insert(problem);
            0
        },
        |surfaces| surfaces as c_int,
    )
}

unsafe extern "C" fn on_picture(user: Raw, picture: Raw) -> c_int {
    // SAFETY: as in `on_sequence`.
    let s = unsafe { &mut *user.cast::<State>() };
    if s.decoder.is_null() || s.problem.is_some() {
        return 0;
    }
    // SAFETY: the library made the picture's description.
    let index = unsafe { (*picture.cast::<Picture>()).index };
    let Some(holds) = s.holds.get_mut(index as usize) else {
        s.problem = Some("there is no such surface");
        return 1;
    };
    *holds = s.fed;
    // SAFETY: the decoder is there, and the description is for it.
    let status = unsafe { (s.driver.decode)(s.decoder, picture) };
    if status != 0 {
        s.problem = Some("the graphics card cannot decode a frame");
    }
    1
}

unsafe extern "C" fn on_display(user: Raw, display: Raw) -> c_int {
    if display.is_null() {
        return 1;
    }
    // SAFETY: as in `on_sequence`.
    let (s, d) = unsafe { (&mut *user.cast::<State>(), &*display.cast::<Display>()) };
    if s.decoder.is_null() || s.problem.is_some() || d.time < s.next.into() {
        return 1;
    }
    let held = s.holds.get(d.index as usize) == Some(&s.next);
    let frame = match held && d.time == i64::from(s.next) {
        true => s.fetch(d),
        false => Err("a frame is missing"),
    };
    match frame {
        Ok(frame) => {
            s.ready.push_back(frame);
            s.next += 1;
        }
        Err(problem) => s.problem = Some(problem),
    }
    1
}

impl State {
    fn sequence(&mut self, f: &Sequence) -> Result<c_uint, &'static str> {
        let k = self.kind;
        let [left, top, right, bottom] = f.shown;
        let size = [right.checked_sub(left), bottom.checked_sub(top)];
        let above = k.depth - 8;
        let known = f.codec == k.codec()
            && f.chroma == k.chroma()
            && [f.luma_above_8, f.chroma_above_8].map(u32::from) == [above; 2]
            && size == [Some(k.width as i32), Some(k.height as i32)];
        if !known || f.progressive == 0 {
            return Err("the video is of another kind than its file says");
        }
        let surfaces = c_uint::from(f.least_surfaces) + DELAY + 2;
        if !self.decoder.is_null() {
            let same = self.coded == [f.width, f.height] && surfaces <= self.surfaces;
            return match same {
                true => Ok(self.surfaces),
                false => Err("the video changes its format"),
            };
        }
        let mut shown = [0; 4];
        for (to, v) in shown.iter_mut().zip(f.shown) {
            *to = c_short::try_from(v).map_err(|_| "the picture is too large")?;
        }
        const VIDEO_UNIT: c_ulong = 4;
        let mut c = Creation {
            width: f.width.into(),
            height: f.height.into(),
            surfaces: surfaces.into(),
            codec: k.codec(),
            chroma: k.chroma(),
            flags: VIDEO_UNIT,
            bits_above_8: above.into(),
            most_width: f.width.into(),
            most_height: f.height.into(),
            shown,
            format: k.format(),
            to_width: k.width.into(),
            to_height: k.height.into(),
            mapped: 1,
            ..Creation::default()
        };
        // SAFETY: the structure and the pointer live through the call.
        let status =
            unsafe { (self.driver.create)((&raw mut self.decoder).cast(), (&raw mut c).cast()) };
        if status != 0 || self.decoder.is_null() {
            self.decoder = null_mut();
            return Err("the graphics card has no room for another decoder");
        }
        (self.surfaces, self.coded) = (surfaces, [f.width, f.height]);
        self.holds = vec![u32::MAX; surfaces as usize];
        Ok(surfaces)
    }

    /// Copy a finished frame out of the card.
    fn fetch(&mut self, d: &Display) -> Result<Vec<u8>, &'static str> {
        let [bytes, rows] = self.kind.rows();
        let mut how = Processing {
            progressive: d.progressive,
            second_field: 0,
            top_field_first: d.top_field_first,
            unpaired_field: (d.repeat < 0).into(),
            rest: [0; 31],
        };
        let (mut at, mut pitch) = (0u64, 0 as c_uint);
        // SAFETY: the pointers live through the call, which waits for the frame.
        let status =
            unsafe { (self.driver.map)(self.decoder, d.index, &mut at, &mut pitch, &mut how) };
        if status != 0 {
            return Err("the graphics card gave no memory for a frame");
        }
        // Only some codecs and cards tell.
        const DAMAGED: [c_uint; 2] = [8, 9];
        let mut told = Status {
            status: 0,
            reserved: [0; 31],
            reserved_too: [0; 8],
        };
        // SAFETY: the structure lives through the call.
        let asked = unsafe { (self.driver.status)(self.decoder, d.index, &mut told) };
        let damaged = asked == 0 && DAMAGED.contains(&told.status);
        // SAFETY: the mapped frame has its planes one behind the other, with rows `pitch`
        // bytes apart, and stays there until it is unmapped.
        let found = unsafe { self.memory.fetch(at, pitch as usize, bytes, rows) };
        let frame = found.map(|from| {
            const PART: usize = 1 << 20;
            let mut frame = spare::take(from.len());
            let parts = frame.par_chunks_mut(PART).zip(from.par_chunks(PART));
            parts.for_each(|(to, from)| to.copy_from_slice(from));
            frame
        });
        // SAFETY: it was mapped above.
        unsafe { (self.driver.unmap)(self.decoder, at) };
        match frame {
            Some(_) if damaged => Err("a frame is damaged"),
            frame => frame.ok_or("a frame could not be copied"),
        }
    }
}
