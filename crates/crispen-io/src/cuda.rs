//! An NVIDIA card, set up once for everything in this program that decodes or encodes
//! video on it. That takes longer than most of what is then done with it, so it stays.

#![allow(unsafe_code)]

use std::ffi::{c_int, c_uint, c_void};
use std::ptr::null_mut;
use std::sync::{Mutex, PoisonError};

pub(crate) type Raw = *mut c_void;
type Call1 = unsafe extern "C" fn(Raw) -> c_int;
type Allocate = unsafe extern "C" fn(*mut Raw, usize, c_uint) -> c_int;
type Copy2d = unsafe extern "C" fn(*const Rows) -> c_int;

/// `CUDA_MEMCPY2D`.
#[repr(C)]
struct Rows {
    from_x: usize,
    from_y: usize,
    from_kind: c_uint,
    from_host: *const c_void,
    from_card: u64,
    from_array: Raw,
    from_pitch: usize,
    to_x: usize,
    to_y: usize,
    to_kind: c_uint,
    to_host: Raw,
    to_card: u64,
    to_array: Raw,
    to_pitch: usize,
    bytes: usize,
    rows: usize,
}

const HOST: c_uint = 1;
const CARD: c_uint = 2;

pub(crate) struct Cuda {
    pub context: Raw,
    push: Call1,
    pop: Call1,
    allocate: Allocate,
    free: Call1,
    copy: Copy2d,
}

// SAFETY: a CUDA context may be used from any thread, and the rest are functions.
unsafe impl Send for Cuda {}
// SAFETY: as above.
unsafe impl Sync for Cuda {}

/// A library of the driver, which stays loaded. Gives nothing where there is none.
pub(crate) fn library(names: [&str; 2]) -> Option<&'static libloading::Library> {
    if size_of::<usize>() != 8 || cfg!(target_endian = "big") {
        return None;
    }
    // SAFETY: only names of NVIDIA's own libraries are passed in, whose starting code
    // asks nothing of its callers.
    let found = unsafe { libloading::Library::new(names[cfg!(windows) as usize]) };
    Some(Box::leak(Box::new(found.ok()?)))
}

impl Cuda {
    /// None without such a card. It is asked again next time, since its memory may only
    /// have been full.
    pub fn get() -> Option<&'static Self> {
        static CUDA: Mutex<Option<&'static Cuda>> = Mutex::new(None);
        let mut known = CUDA.lock().unwrap_or_else(PoisonError::into_inner);
        if known.is_none() {
            *known = Self::load().map(|c| &*Box::leak(Box::new(c)));
        }
        *known
    }

    fn load() -> Option<Self> {
        const WAIT_WITHOUT_SPINNING: c_uint = 4;
        let l = library(["libcuda.so.1", "nvcuda.dll"])?;
        // SAFETY: the functions have the types NVIDIA documents, and the pointers are
        // valid for the calls. The new context is taken off this thread again, since each
        // use puts it there.
        unsafe {
            let init = l
                .get::<unsafe extern "C" fn(c_uint) -> c_int>(b"cuInit\0")
                .ok()?;
            let create = l
                .get::<unsafe extern "C" fn(*mut Raw, c_uint, c_int) -> c_int>(b"cuCtxCreate_v2\0")
                .ok()?;
            let mut c = Self {
                context: null_mut(),
                push: *l.get(b"cuCtxPushCurrent_v2\0").ok()?,
                pop: *l.get(b"cuCtxPopCurrent_v2\0").ok()?,
                allocate: *l.get(b"cuMemHostAlloc\0").ok()?,
                free: *l.get(b"cuMemFreeHost\0").ok()?,
                copy: *l.get(b"cuMemcpy2D_v2\0").ok()?,
            };
            if init(0) != 0 || create(&mut c.context, WAIT_WITHOUT_SPINNING, 0) != 0 {
                return None;
            }
            let mut popped = null_mut::<c_void>();
            (c.pop)((&raw mut popped).cast());
            Some(c)
        }
    }

    /// Lets this thread use the card until the result is dropped.
    pub fn enter(&self) -> Entered<'_> {
        // SAFETY: the context is never destroyed.
        unsafe { (self.push)(self.context) };
        Entered(self)
    }

    /// Memory that the card can write to by itself.
    pub fn memory(&'static self, bytes: usize) -> Option<Memory> {
        let _here = self.enter();
        let mut at = null_mut();
        // SAFETY: the pointer is valid for the call.
        let status = unsafe { (self.allocate)(&mut at, bytes, 0) };
        (status == 0 && !at.is_null()).then_some(Memory {
            cuda: self,
            at: at.cast(),
            bytes,
        })
    }
}

pub(crate) struct Entered<'a>(&'a Cuda);

impl Drop for Entered<'_> {
    fn drop(&mut self) {
        let mut popped = null_mut::<c_void>();
        // SAFETY: the pointer is valid for the call, and the context was put there by
        // `enter`.
        unsafe { (self.0.pop)((&raw mut popped).cast()) };
    }
}

pub(crate) struct Memory {
    cuda: &'static Cuda,
    at: *mut u8,
    bytes: usize,
}

// SAFETY: nothing else has the pointer, and any thread may use the memory.
unsafe impl Send for Memory {}

impl Memory {
    /// Fetch `rows` rows of so many bytes, which lie `pitch` bytes apart on the card, and
    /// put them one behind the other.
    ///
    /// # Safety
    /// The rows must be memory of the card that stays there during the call.
    pub unsafe fn fetch(
        &mut self,
        card: u64,
        pitch: usize,
        bytes: usize,
        rows: usize,
    ) -> Option<&[u8]> {
        let whole = bytes.checked_mul(rows).filter(|n| *n <= self.bytes)?;
        let job = Rows {
            from_x: 0,
            from_y: 0,
            from_kind: CARD,
            from_host: null_mut(),
            from_card: card,
            from_array: null_mut(),
            from_pitch: pitch,
            to_x: 0,
            to_y: 0,
            to_kind: HOST,
            to_host: self.at.cast(),
            to_card: 0,
            to_array: null_mut(),
            to_pitch: bytes,
            bytes,
            rows,
        };
        let _here = self.cuda.enter();
        // SAFETY: the caller answers for where it comes from, and this memory is large
        // enough. The call returns when everything is there.
        let status = unsafe { (self.cuda.copy)(&job) };
        // SAFETY: the card just wrote these bytes, and `self` is borrowed while they are
        // read.
        (status == 0).then(|| unsafe { std::slice::from_raw_parts(self.at, whole) })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        let _here = self.cuda.enter();
        // SAFETY: it came from `cuMemHostAlloc` and nobody uses it any more.
        unsafe { (self.cuda.free)(self.at.cast()) };
    }
}
