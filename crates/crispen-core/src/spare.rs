//! Memory of video frames, passed on from one to the next. Getting so much of it
//! from the system for every frame takes longer than filling it.

use std::sync::{Mutex, PoisonError};

/// Kept for later up to this many bytes.
const LIMIT: usize = 1 << 28;

static SPARE: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// Bytes with anything in them.
pub fn take(len: usize) -> Vec<u8> {
    let mut spare = SPARE.lock().unwrap_or_else(PoisonError::into_inner);
    let found = spare.iter().position(|v| v.len() == len);
    let found = found.map(|i| spare.swap_remove(i));
    drop(spare);
    found.unwrap_or_else(|| vec![0; len])
}

/// Hand back what [`take`] gave.
pub fn give(bytes: Vec<u8>) {
    let mut spare = SPARE.lock().unwrap_or_else(PoisonError::into_inner);
    spare.push(bytes);
    while spare.iter().map(Vec::len).sum::<usize>() > LIMIT {
        spare.remove(0);
    }
}

/// Return all of it to the system.
pub fn clear() {
    SPARE.lock().unwrap_or_else(PoisonError::into_inner).clear();
}
