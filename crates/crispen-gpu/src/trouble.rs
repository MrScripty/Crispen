//! Errors of the graphics card that calls do not return, above all when its memory is
//! full. wgpu would end the program at the first one.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use wgpu::util::BufferInitDescriptor;

use crate::context::{Context, GpuError};

/// What has gone wrong on a device so far.
#[derive(Default)]
pub(crate) struct Trouble {
    out_of_memory: AtomicU64,
    others: AtomicU64,
    last: Mutex<String>,
}

/// The moment from which on [`Context::check`] looks for errors.
#[derive(Clone, Copy)]
pub struct Watch {
    out_of_memory: u64,
    others: u64,
}

impl Trouble {
    pub fn note(&self, e: wgpu::Error) {
        if let wgpu::Error::OutOfMemory { .. } = e {
            self.out_of_memory.fetch_add(1, Ordering::Relaxed);
            tracing::warn!("the memory of the graphics card is full");
            return;
        }
        // What could not be made cannot be used either. Anything else is a mistake here.
        let follows = self.out_of_memory.load(Ordering::Relaxed) > 0;
        assert!(follows || !cfg!(debug_assertions), "wgpu error: {e}");
        self.others.fetch_add(1, Ordering::Relaxed);
        tracing::debug!("graphics card: {e}");
        *self.last.lock().unwrap_or_else(PoisonError::into_inner) = e.to_string();
    }
}

impl Context {
    pub fn watch(&self) -> Watch {
        Watch {
            out_of_memory: self.trouble.out_of_memory.load(Ordering::Relaxed),
            others: self.trouble.others.load(Ordering::Relaxed),
        }
    }

    /// Whether everything made on this device since then can be used. Work that other
    /// threads did meanwhile counts too.
    pub fn check(&self, since: Watch) -> Result<(), GpuError> {
        let now = self.watch();
        if now.out_of_memory != since.out_of_memory {
            return Err(GpuError::OutOfMemory);
        }
        if now.others != since.others {
            let last = &self.trouble.last;
            let last = last.lock().unwrap_or_else(PoisonError::into_inner);
            return Err(GpuError::Failed(last.clone()));
        }
        Ok(())
    }
}

/// Like the trait of this name in wgpu, which panics when memory is full.
pub trait DeviceExt {
    /// A buffer with something in it.
    fn create_buffer_init(&self, d: &BufferInitDescriptor<'_>) -> wgpu::Buffer;
}

impl DeviceExt for wgpu::Device {
    fn create_buffer_init(&self, d: &BufferInitDescriptor<'_>) -> wgpu::Buffer {
        let len = d.contents.len();
        let size = (len as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let buffer = self.create_buffer(&wgpu::BufferDescriptor {
            label: d.label,
            size,
            usage: d.usage,
            mapped_at_creation: size > 0,
        });
        if size == 0 {
            return buffer;
        }
        // Otherwise the error has been noted.
        if let Ok(mut memory) = buffer.slice(..).get_mapped_range_mut() {
            memory.slice(..len).copy_from_slice(d.contents);
            drop(memory);
            buffer.unmap();
        }
        buffer
    }
}
