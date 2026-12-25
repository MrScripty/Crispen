//! Property sets, the untyped dictionaries through which hosts and plug-ins
//! exchange nearly everything.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_double, c_int, c_void};
use std::sync::{Mutex, MutexGuard};

pub type Status = c_int;
pub const OK: Status = 0;
pub const FAILED: Status = 1;
pub const UNKNOWN: Status = 3;
pub const UNSUPPORTED: Status = 5;
pub const EXISTS: Status = 6;
pub const MEMORY: Status = 8;
pub const BAD_HANDLE: Status = 9;
pub const BAD_INDEX: Status = 10;
pub const REPLY_DEFAULT: Status = 14;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Unset,
    Pointer(usize),
    Text(CString),
    Double(f64),
    Int(c_int),
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Self::Double(v)
    }
}
impl From<c_int> for Value {
    fn from(v: c_int) -> Self {
        Self::Int(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Self::Text(CString::new(v.replace('\0', "")).expect("zeros were removed"))
    }
}

type Map = HashMap<CString, Vec<Value>>;

/// A handle to one of these is its address, so sets are boxed or stay in place
/// for as long as a plug-in can know them.
#[derive(Default)]
pub struct Props {
    values: Mutex<Map>,
    initial: Mutex<Map>,
}

impl Clone for Props {
    fn clone(&self) -> Self {
        let values = self.lock().clone();
        Self {
            initial: Mutex::new(values.clone()),
            values: Mutex::new(values),
        }
    }
}

fn key(name: &str) -> CString {
    CString::new(name).expect("property names have no zeros")
}

impl Props {
    fn lock(&self) -> MutexGuard<'_, Map> {
        self.values.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn handle(&self) -> *mut c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }

    /// Set a property that also is its value after a reset.
    pub fn put<V: Into<Value>>(&self, name: &str, values: impl IntoIterator<Item = V>) {
        let v: Vec<Value> = values.into_iter().map(Into::into).collect();
        let mut initial = self.initial.lock().unwrap_or_else(|e| e.into_inner());
        initial.insert(key(name), v.clone());
        self.lock().insert(key(name), v);
    }

    pub fn with<V: Into<Value>>(self, name: &str, values: impl IntoIterator<Item = V>) -> Self {
        self.put(name, values);
        self
    }

    pub fn get(&self, name: &str) -> Vec<Value> {
        self.lock().get(&key(name)).cloned().unwrap_or_default()
    }

    pub fn text(&self, name: &str) -> Option<String> {
        self.texts(name).into_iter().next()
    }

    pub fn texts(&self, name: &str) -> Vec<String> {
        let text = |v| match v {
            Value::Text(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        };
        self.get(name).into_iter().filter_map(text).collect()
    }

    pub fn doubles(&self, name: &str) -> Vec<f64> {
        let number = |v| match v {
            Value::Double(d) => Some(d),
            Value::Int(i) => Some(i as f64),
            _ => None,
        };
        self.get(name).into_iter().filter_map(number).collect()
    }

    pub fn int(&self, name: &str) -> Option<c_int> {
        self.doubles(name).first().map(|v| *v as c_int)
    }
}

/// The set behind a handle.
///
/// # Safety
/// `h` is null or came from [`Props::handle`] of a set that still exists.
unsafe fn set<'a>(h: *mut c_void) -> Option<&'a Props> {
    unsafe { h.cast::<Props>().as_ref() }
}

unsafe fn write(h: *mut c_void, name: *const c_char, at: usize, new: &[Value]) -> Status {
    let (Some(p), false) = (unsafe { set(h) }, name.is_null()) else {
        return BAD_HANDLE;
    };
    if at > 1 << 16 || new.len() > 1 << 16 {
        return BAD_INDEX;
    }
    let mut map = p.lock();
    let list = map
        .entry(unsafe { CStr::from_ptr(name) }.to_owned())
        .or_default();
    if list.len() < at + new.len() {
        list.resize(at + new.len(), Value::Unset);
    }
    list[at..at + new.len()].clone_from_slice(new);
    OK
}

unsafe fn read<T>(
    h: *mut c_void,
    name: *const c_char,
    at: c_int,
    count: c_int,
    out: *mut T,
    convert: impl Fn(&Value) -> Option<T>,
) -> Status {
    let (Some(p), false) = (unsafe { set(h) }, name.is_null() || out.is_null()) else {
        return BAD_HANDLE;
    };
    let map = p.lock();
    let Some(list) = map.get(unsafe { CStr::from_ptr(name) }) else {
        tracing::debug!("a plug-in asked for {:?}", unsafe { CStr::from_ptr(name) });
        return UNKNOWN;
    };
    for k in 0..count.max(0) as usize {
        let Some(v) = usize::try_from(at).ok().and_then(|at| list.get(at + k)) else {
            return BAD_INDEX;
        };
        let Some(v) = convert(v) else { return UNKNOWN };
        unsafe { out.add(k).write(v) };
    }
    OK
}

fn as_pointer(v: &Value) -> Option<*mut c_void> {
    match v {
        Value::Pointer(p) => Some(*p as *mut c_void),
        Value::Unset => Some(std::ptr::null_mut()),
        _ => None,
    }
}
fn as_text(v: &Value) -> Option<*mut c_char> {
    match v {
        Value::Text(s) => Some(s.as_ptr().cast_mut()),
        Value::Unset => Some(c"".as_ptr().cast_mut()),
        _ => None,
    }
}
fn as_double(v: &Value) -> Option<f64> {
    match v {
        Value::Double(d) => Some(*d),
        Value::Int(i) => Some(*i as f64),
        Value::Unset => Some(0.0),
        _ => None,
    }
}
fn as_int(v: &Value) -> Option<c_int> {
    as_double(v).map(|v| v as c_int)
}

type H = *mut c_void;
type N = *const c_char;

unsafe fn text(v: *const c_char) -> Value {
    if v.is_null() {
        Value::Text(c"".to_owned())
    } else {
        Value::Text(unsafe { CStr::from_ptr(v) }.to_owned())
    }
}

macro_rules! property_type {
    ($set:ident $set_n:ident $get:ident $get_n:ident: $c:ty, $stored:ty, $wrap:expr, $convert:expr) => {
        unsafe extern "C" fn $set(h: H, n: N, i: c_int, v: $c) -> Status {
            let Ok(at) = usize::try_from(i) else {
                return BAD_INDEX;
            };
            #[allow(unused_unsafe)]
            unsafe {
                write(h, n, at, &[$wrap(v)])
            }
        }
        unsafe extern "C" fn $set_n(h: H, n: N, count: c_int, v: *const $c) -> Status {
            if v.is_null() && count > 0 {
                return BAD_HANDLE;
            }
            let all: Vec<Value> = (0..count.max(0) as usize)
                .map(|k| {
                    #[allow(unused_unsafe)]
                    unsafe {
                        $wrap(v.add(k).read())
                    }
                })
                .collect();
            unsafe { write(h, n, 0, &all) }
        }
        unsafe extern "C" fn $get(h: H, n: N, i: c_int, out: *mut $stored) -> Status {
            unsafe { read(h, n, i, 1, out, $convert) }
        }
        unsafe extern "C" fn $get_n(h: H, n: N, count: c_int, out: *mut $stored) -> Status {
            unsafe { read(h, n, 0, count, out, $convert) }
        }
    };
}

property_type!(set_pointer set_pointers get_pointer get_pointers:
    *mut c_void, *mut c_void, |v: *mut c_void| Value::Pointer(v as usize), as_pointer);
property_type!(set_text set_texts get_text get_texts:
    *const c_char, *mut c_char, |v| text(v), as_text);
property_type!(set_double set_doubles get_double get_doubles:
    c_double, c_double, Value::Double, as_double);
property_type!(set_int set_ints get_int get_ints: c_int, c_int, Value::Int, as_int);

unsafe extern "C" fn reset(h: H, n: N) -> Status {
    let (Some(p), false) = (unsafe { set(h) }, n.is_null()) else {
        return BAD_HANDLE;
    };
    let name = unsafe { CStr::from_ptr(n) };
    let initial = p.initial.lock().unwrap_or_else(|e| e.into_inner());
    match initial.get(name) {
        Some(v) => drop(p.lock().insert(name.to_owned(), v.clone())),
        None => drop(p.lock().remove(name)),
    }
    OK
}

unsafe extern "C" fn dimension(h: H, n: N, out: *mut c_int) -> Status {
    let (Some(p), false) = (unsafe { set(h) }, n.is_null() || out.is_null()) else {
        return BAD_HANDLE;
    };
    match p.lock().get(unsafe { CStr::from_ptr(n) }) {
        Some(v) => {
            unsafe { out.write(v.len() as c_int) };
            OK
        }
        None => UNKNOWN,
    }
}

type SetOne<T> = unsafe extern "C" fn(H, N, c_int, T) -> Status;
type SetMany<T> = unsafe extern "C" fn(H, N, c_int, *const T) -> Status;
type Get<T> = unsafe extern "C" fn(H, N, c_int, *mut T) -> Status;

/// `OfxPropertySuiteV1`.
#[repr(C)]
pub struct PropertySuite {
    set_pointer: SetOne<*mut c_void>,
    set_text: SetOne<*const c_char>,
    set_double: SetOne<c_double>,
    set_int: SetOne<c_int>,
    set_pointers: SetMany<*mut c_void>,
    set_texts: SetMany<*const c_char>,
    set_doubles: SetMany<c_double>,
    set_ints: SetMany<c_int>,
    get_pointer: Get<*mut c_void>,
    get_text: Get<*mut c_char>,
    get_double: Get<c_double>,
    get_int: Get<c_int>,
    get_pointers: Get<*mut c_void>,
    get_texts: Get<*mut c_char>,
    get_doubles: Get<c_double>,
    get_ints: Get<c_int>,
    reset: unsafe extern "C" fn(H, N) -> Status,
    dimension: unsafe extern "C" fn(H, N, *mut c_int) -> Status,
}

pub static PROPERTY_SUITE: PropertySuite = PropertySuite {
    set_pointer,
    set_text,
    set_double,
    set_int,
    set_pointers,
    set_texts,
    set_doubles,
    set_ints,
    get_pointer,
    get_text,
    get_double,
    get_int,
    get_pointers,
    get_texts,
    get_doubles,
    get_ints,
    reset,
    dimension,
};
