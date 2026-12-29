//! Decoder processes of the whole program. Each keeps up to some gigabytes, so only
//! as many run as a part of the memory allows, and none that nobody needs.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

/// A decoder that ends by itself when it is not used.
pub(crate) struct Slot<T> {
    decoder: Mutex<Option<T>>,
    /// Expected memory while it runs.
    bytes: AtomicUsize,
    /// When it was last used, in milliseconds after [`START`].
    used: AtomicU64,
}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn now() -> u64 {
    START.elapsed().as_millis() as u64
}

trait Stop: Send + Sync {
    fn bytes(&self) -> usize;
    fn used(&self) -> u64;
    /// End the decoder unless it is busy.
    fn stop(&self) -> bool;
}

impl<T: Send> Stop for Slot<T> {
    fn bytes(&self) -> usize {
        self.bytes.load(Relaxed)
    }
    fn used(&self) -> u64 {
        self.used.load(Relaxed)
    }
    fn stop(&self) -> bool {
        let Ok(mut decoder) = self.decoder.try_lock() else {
            return false;
        };
        *decoder = None;
        self.bytes.store(0, Relaxed);
        true
    }
}

/// Decoders in use at the same time must not end each other in turn.
const RECENT: u64 = 3_000;
const IDLE: u64 = 30_000;

pub(crate) struct Pool {
    slots: Mutex<Vec<Weak<dyn Stop>>>,
    /// Decoders that were not used recently have to fit into this, all into twice as
    /// much. One always runs.
    budget: usize,
    watched: AtomicBool,
}

pub(crate) static POOL: LazyLock<Pool> = LazyLock::new(|| Pool::new(memory() / 16));

/// Bytes of memory in this machine, or a usual number where it is not known.
fn memory() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| t.split_whitespace().nth(1)?.parse::<usize>().ok())
        .map_or(32 << 30, |kb| kb << 10)
}

impl Pool {
    fn new(budget: usize) -> Self {
        Self {
            slots: Mutex::default(),
            budget,
            watched: AtomicBool::new(false),
        }
    }

    pub fn slot<T: Send + 'static>(&self) -> Arc<Slot<T>> {
        let slot = Arc::new(Slot {
            decoder: Mutex::new(None),
            bytes: AtomicUsize::new(0),
            used: AtomicU64::new(0),
        });
        let mut all = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        all.retain(|s| s.strong_count() > 0);
        let any: Arc<dyn Stop> = slot.clone();
        all.push(Arc::downgrade(&any));
        slot
    }

    /// Running decoders, longest unused first.
    fn running(&self) -> Vec<Arc<dyn Stop>> {
        let all = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        let mut all: Vec<_> = all.iter().filter_map(Weak::upgrade).collect();
        all.retain(|s| s.bytes() > 0);
        all.sort_by_key(|s| s.used());
        all
    }

    fn make_room(&self, bytes: usize, now: u64) {
        let running = self.running();
        let mut sum = bytes + running.iter().map(|s| s.bytes()).sum::<usize>();
        for s in running {
            let recent = now.saturating_sub(s.used()) < RECENT;
            let most = self.budget * if recent { 2 } else { 1 };
            let own = s.bytes();
            if sum > most && s.stop() {
                sum -= own;
            }
        }
    }

    /// End decoders that nobody used for a while. False once none is left.
    fn tidy(&self, now: u64) -> bool {
        let old = |s: &Arc<dyn Stop>| now.saturating_sub(s.used()) >= IDLE;
        !self
            .running()
            .iter()
            .fold(true, |none, s| (old(s) && s.stop()) && none)
    }
}

impl<T: Send> Slot<T> {
    /// The decoder, if it still runs. Nobody ends it while this is held.
    pub fn lock(&self) -> MutexGuard<'_, Option<T>> {
        self.used.store(now(), Relaxed);
        self.decoder.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Replace the decoder by one that takes about so many bytes.
    pub fn start<E>(
        &self,
        decoder: &mut Option<T>,
        bytes: usize,
        start: impl FnOnce() -> Result<T, E>,
    ) -> Result<(), E> {
        *decoder = None;
        self.bytes.store(0, Relaxed);
        POOL.make_room(bytes, now());
        *decoder = Some(start()?);
        self.bytes.store(bytes.max(1), Relaxed);
        if !POOL.watched.swap(true, Relaxed) {
            std::thread::spawn(|| {
                loop {
                    std::thread::sleep(Duration::from_secs(5));
                    if !POOL.tidy(now()) {
                        POOL.watched.store(false, Relaxed);
                        // One may have started since.
                        if POOL.running().is_empty() || POOL.watched.swap(true, Relaxed) {
                            return;
                        }
                    }
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unused_decoders_make_room() {
        let pool = Pool::new(100);
        let slots: Vec<_> = (0..6).map(|_| pool.slot::<()>()).collect();
        let run = |i: usize, used: u64| {
            *slots[i].decoder.lock().unwrap() = Some(());
            slots[i].bytes.store(40, Relaxed);
            slots[i].used.store(used, Relaxed);
        };
        let runs = || [0, 1, 2, 3, 4, 5].map(|i| slots[i].bytes.load(Relaxed) > 0);
        let now = 100_000;
        run(0, 1);
        run(1, 2);
        pool.make_room(20, now);
        assert_eq!(runs()[..2], [true, true]);
        // The longest unused one goes.
        pool.make_room(40, now);
        assert_eq!(runs()[..2], [false, true]);
        // Recent ones have twice as much room.
        (1..5).for_each(|i| run(i, now + i as u64));
        pool.make_room(40, now);
        assert_eq!(runs(), [false, true, true, true, true, false]);
        // Then the busy ones stay.
        let busy = slots[1].decoder.lock().unwrap();
        pool.make_room(80, now);
        assert_eq!(runs(), [false, true, false, true, true, false]);
        drop(busy);

        assert!(pool.tidy(now + IDLE + 3));
        assert_eq!(runs(), [false, false, false, false, true, false]);
        assert!(!pool.tidy(now + IDLE + 4));
        assert_eq!(runs(), [false; 6]);
        let gone = Arc::downgrade(&slots[5]);
        drop(slots);
        assert!(gone.upgrade().is_none());
    }
}
