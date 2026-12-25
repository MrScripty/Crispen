use std::ops::Deref;

#[cfg(target_os = "linux")]
use crate::abi::Pinned;

/// RGBA pixels of one frame.
///
/// They stay in the memory the GPU wrote them to, which is used again after
/// they are dropped: at 6K, reserving fresh memory takes longer than decoding.
pub struct Pixels(Held);

enum Held {
    Own(Vec<[u16; 4]>),
    /// Only empty while being dropped.
    #[cfg(target_os = "linux")]
    Pinned(Option<Pinned>),
}

impl From<Vec<[u16; 4]>> for Pixels {
    fn from(v: Vec<[u16; 4]>) -> Self {
        Self(Held::Own(v))
    }
}

impl Deref for Pixels {
    type Target = [[u16; 4]];
    fn deref(&self) -> &Self::Target {
        match &self.0 {
            Held::Own(v) => v,
            #[cfg(target_os = "linux")]
            Held::Pinned(p) => p.as_ref().map_or(&[], Pinned::as_pixels),
        }
    }
}

impl Clone for Pixels {
    fn clone(&self) -> Self {
        self.to_vec().into()
    }
}

impl PartialEq for Pixels {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl std::fmt::Debug for Pixels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} pixels", self.len())
    }
}

#[cfg(target_os = "linux")]
mod pool {
    use std::sync::Mutex;

    use super::{Held, Pixels};
    use crate::abi::Pinned;

    /// Unused memory kept for the next frames of any clip.
    static SPARE: Mutex<Vec<Pinned>> = Mutex::new(Vec::new());
    /// Six frames of 6K. Such memory cannot be swapped out.
    const LIMIT: usize = 1 << 30;

    /// Memory of exactly this size, if there is any.
    pub(crate) fn take(bytes: usize) -> Option<Pinned> {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let i = spare.iter().position(|p| p.bytes() == bytes)?;
        Some(spare.swap_remove(i))
    }

    impl From<Pinned> for Pixels {
        fn from(p: Pinned) -> Self {
            Self(Held::Pinned(Some(p)))
        }
    }

    impl Drop for Pixels {
        fn drop(&mut self) {
            let Held::Pinned(p) = &mut self.0 else { return };
            let Some(p) = p.take() else { return };
            let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            spare.push(p);
            // The oldest are the ones left from another clip.
            while spare.iter().map(Pinned::bytes).sum::<usize>() > LIMIT {
                spare.remove(0);
            }
        }
    }
}
#[cfg(target_os = "linux")]
pub(crate) use pool::take;
