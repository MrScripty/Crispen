//! The parts of Blackmagic's binary interface that are used here, from the
//! Blackmagic RAW SDK manual and header.
//!
//! Objects are C++ classes: a pointer to a table of methods. A layout that
//! changed has a new interface ID, so asking for the ID tells the layout.
#![allow(unsafe_code)]

use std::ffi::{c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::BrawError;

pub type Raw = *mut c_void;

/// Method `slot` of an object.
///
/// # Safety
/// `o` must be a live object whose method there has the type `F`.
pub unsafe fn method<F: Copy>(o: Raw, slot: usize) -> F {
    const { assert!(size_of::<F>() == size_of::<*const ()>()) };
    // SAFETY: the caller vouches for the object and the type.
    unsafe {
        let table = *o.cast::<*const *const ()>();
        std::mem::transmute_copy(&*table.add(slot))
    }
}

/// Call a method that returns a status. Arguments are `value => type`.
macro_rules! call {
    ($o:expr, $slot:expr $(, $v:expr => $t:ty)* $(,)?) => {{
        let o: $crate::abi::Raw = $o;
        let f: unsafe extern "C" fn($crate::abi::Raw $(, $t)*) -> i32 =
            $crate::abi::method(o, $slot);
        f(o $(, $v)*)
    }};
}
pub(crate) use call;

pub fn check(action: &'static str, status: i32) -> Result<(), BrawError> {
    if status >= 0 {
        return Ok(());
    }
    Err(BrawError::Failed {
        action,
        code: status as u32,
    })
}

/// A counted reference to an object of the library.
pub struct Object(Raw);

// SAFETY: the library is made to be used from several threads, and counts
// references atomically.
unsafe impl Send for Object {}
// SAFETY: as above.
unsafe impl Sync for Object {}

impl Object {
    /// Take over the reference a method has written to `out`.
    ///
    /// # Safety
    /// `make` must write null or a new reference.
    pub unsafe fn from_call(
        action: &'static str,
        make: impl FnOnce(*mut Raw) -> i32,
    ) -> Result<Self, BrawError> {
        let mut out = std::ptr::null_mut();
        check(action, make(&mut out))?;
        if out.is_null() {
            let code = 0;
            return Err(BrawError::Failed { action, code });
        }
        Ok(Self(out))
    }

    pub fn raw(&self) -> Raw {
        self.0
    }

    /// The same object through another interface.
    pub fn query(&self, id: Iid) -> Option<Self> {
        // SAFETY: every object starts with this method.
        unsafe {
            Self::from_call(
                "QueryInterface",
                |out| call!(self.0, 0, id => Iid, out => *mut Raw),
            )
            .ok()
        }
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: the reference is owned, and slot 2 is `Release`.
        unsafe {
            call!(self.0, 2);
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Iid([u8; 16]);

const fn iid(v: u128) -> Iid {
    Iid(v.to_be_bytes())
}

const CODEC_2025: Iid = iid(0x558ABA39_B344_4E9B_A484_116CF2A4B5C6);
const CODEC_2026: Iid = iid(0xC25C15E2_D1D0_4743_9EA8_F21F69751AF3);
pub const CONFIGURATION: Iid = iid(0x267E9866_FB40_4BFB_8BF8_96EA3F7DA36E);

/// Versions of the interface whose layout is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    V2025,
    V2026,
}

impl Layout {
    pub fn of(codec: &Object) -> Option<Self> {
        [(CODEC_2025, Self::V2025), (CODEC_2026, Self::V2026)]
            .into_iter()
            .find_map(|(id, l)| codec.query(id).map(|_| l))
    }

    /// How far codec methods after `OpenClipWithGeometry` have moved.
    pub fn codec_shift(self) -> usize {
        match self {
            Self::V2025 => 0,
            Self::V2026 => 2,
        }
    }
}

pub const fn four(code: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*code)
}

/// A value of one of several types.
#[repr(C)]
pub struct Variant {
    kind: u32,
    value: Value,
}

#[repr(C)]
union Value {
    i16: i16,
    u16: u16,
    u32: u32,
    f32: f32,
    text: *const c_char,
    all: u64,
}

impl Variant {
    const fn of(kind: u32, value: Value) -> Self {
        Self { kind, value }
    }
    pub const fn empty() -> Self {
        Self::of(0, Value { all: 0 })
    }
    pub const fn i16(v: i16) -> Self {
        Self::of(2, Value { i16: v })
    }
    pub const fn u16(v: u16) -> Self {
        Self::of(3, Value { u16: v })
    }
    pub const fn u32(v: u32) -> Self {
        Self::of(5, Value { u32: v })
    }
    pub const fn f32(v: f32) -> Self {
        Self::of(6, Value { f32: v })
    }
    pub const fn text(v: &'static std::ffi::CStr) -> Self {
        Self::of(7, Value { text: v.as_ptr() })
    }

    /// Any of the number types.
    pub fn number(&self) -> Option<f64> {
        // SAFETY: the kind tells which field was written.
        unsafe {
            match self.kind {
                2 => Some(self.value.i16 as f64),
                3 => Some(self.value.u16 as f64),
                5 => Some(self.value.u32 as f64),
                6 => Some(self.value.f32 as f64),
                _ => None,
            }
        }
    }
}

const NAME: &str = "libBlackmagicRawAPI.so";
const FOLDERS: [&str; 5] = [
    "/opt/resolve/BlackmagicRAWPlayer/BlackmagicRawAPI",
    "/opt/resolve/libs",
    "/usr/lib/blackmagic/BlackmagicRAWPlayer/BlackmagicRawAPI",
    "/usr/lib64/blackmagic/BlackmagicRAWSDK/Linux/Libraries",
    "/usr/lib/blackmagic/BlackmagicRAWSDK/Linux/Libraries",
];

fn find() -> Option<PathBuf> {
    if let Some(folder) = std::env::var_os("CRISPEN_BRAW") {
        return Some(Path::new(&folder).join(NAME)).filter(|p| p.is_file());
    }
    FOLDERS
        .iter()
        .map(|f| Path::new(f).join(NAME))
        .find(|p| p.is_file())
}

/// The library's factory. It stays loaded for the life of the process.
pub fn factory() -> Result<&'static Object, BrawError> {
    static FACTORY: OnceLock<Result<Object, BrawError>> = OnceLock::new();
    let made = FACTORY.get_or_init(|| {
        let path = find().ok_or(BrawError::NotInstalled)?;
        let unusable = |e: libloading::Error| BrawError::Unusable(e.to_string());
        // SAFETY: loading runs the initializers of a library the user has
        // installed, and the entry point has this type in every version.
        unsafe {
            let library = libloading::Library::new(&path).map_err(unusable)?;
            let library = Box::leak(Box::new(library));
            let make: libloading::Symbol<unsafe extern "C" fn() -> Raw> = library
                .get(b"CreateBlackmagicRawFactoryInstance\0")
                .map_err(unusable)?;
            Object::from_call("starting the library", |out| {
                *out = make();
                0
            })
        }
    });
    made.as_ref().map_err(Clone::clone)
}

/// Copies pictures out of the memory of an NVIDIA GPU.
pub struct Cuda {
    push: unsafe extern "C" fn(Raw) -> i32,
    pop: unsafe extern "C" fn(*mut Raw) -> i32,
    copy: unsafe extern "C" fn(Raw, u64, usize) -> i32,
    allocate: unsafe extern "C" fn(*mut Raw, usize, u32) -> i32,
    free: unsafe extern "C" fn(Raw) -> i32,
}

/// Memory the GPU can write to directly, which is several times faster.
pub struct Pinned {
    cuda: &'static Cuda,
    data: Raw,
    bytes: usize,
}

// SAFETY: plain memory with one owner, which only `fetch` writes to.
unsafe impl Send for Pinned {}
// SAFETY: as above.
unsafe impl Sync for Pinned {}

impl Pinned {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn as_pixels(&self) -> &[[u16; 4]] {
        // SAFETY: the memory is page aligned, zeroed or written by the GPU,
        // and any bits are a valid pixel.
        unsafe { std::slice::from_raw_parts(self.data.cast(), self.bytes / 8) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: allocated by `allocate` and not used after this.
        unsafe {
            (self.cuda.free)(self.data);
        }
    }
}

impl Cuda {
    pub fn get() -> Option<&'static Self> {
        static CUDA: OnceLock<Option<Cuda>> = OnceLock::new();
        let load = || {
            // SAFETY: the driver's library, with the types it documents.
            unsafe {
                let l = libloading::Library::new("libcuda.so.1").ok()?;
                let l = Box::leak(Box::new(l));
                Some(Cuda {
                    push: *l.get(b"cuCtxPushCurrent_v2\0").ok()?,
                    pop: *l.get(b"cuCtxPopCurrent_v2\0").ok()?,
                    copy: *l.get(b"cuMemcpyDtoH_v2\0").ok()?,
                    allocate: *l.get(b"cuMemHostAlloc\0").ok()?,
                    free: *l.get(b"cuMemFreeHost\0").ok()?,
                })
            }
        };
        CUDA.get_or_init(load).as_ref()
    }

    /// Copy `bytes` at the GPU address `from`, reusing `into` if it fits.
    ///
    /// # Safety
    /// `context` must own at least `bytes` bytes at `from`.
    pub unsafe fn fetch(
        &'static self,
        context: Raw,
        from: Raw,
        bytes: usize,
        into: Option<Pinned>,
    ) -> Result<Pinned, BrawError> {
        let status = |action, code: i32| match code {
            0 => Ok(()),
            _ => Err(BrawError::Failed {
                action,
                code: code as u32,
            }),
        };
        // SAFETY: the caller vouches for the source; the target is as large.
        unsafe {
            status("selecting the GPU", (self.push)(context))?;
            let copied = (|| {
                let to = match into.filter(|p| p.bytes == bytes) {
                    Some(p) => p,
                    None => {
                        let mut data = std::ptr::null_mut();
                        status("reserving memory", (self.allocate)(&mut data, bytes, 0))?;
                        std::ptr::write_bytes(data.cast::<u8>(), 0, bytes);
                        let cuda = self;
                        Pinned { cuda, data, bytes }
                    }
                };
                status(
                    "copying from the GPU",
                    (self.copy)(to.data, from as u64, bytes),
                )?;
                Ok(to)
            })();
            let mut old = std::ptr::null_mut();
            (self.pop)(&mut old);
            copied
        }
    }
}
