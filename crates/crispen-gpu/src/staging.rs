use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use wgpu::WriteOnly;

/// Buffers the CPU and GPU both reach, kept for the next picture. At 6K,
/// having the system clear new ones takes longer than filling them.
#[derive(Clone)]
pub(crate) struct Staging {
    device: wgpu::Device,
    queue: wgpu::Queue,
    up: Spare,
    down: Spare,
    work: Spare,
}

type Spare = Arc<Mutex<Vec<wgpu::Buffer>>>;

/// Unused buffers of one direction are kept up to this many bytes.
const LIMIT: u64 = 1 << 29;

fn take(spare: &Spare, size: u64) -> Option<wgpu::Buffer> {
    let mut spare = spare.lock().unwrap_or_else(|e| e.into_inner());
    let i = spare.iter().position(|b| b.size() == size)?;
    Some(spare.swap_remove(i))
}

fn put(spare: &Spare, buffer: wgpu::Buffer) {
    let mut spare = spare.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(buffer);
    while spare.iter().map(wgpu::Buffer::size).sum::<u64>() > LIMIT {
        spare.remove(0);
    }
}

/// Memory in parts of this size, of which the last may be shorter.
fn parts(mut memory: WriteOnly<[u8]>, size: usize) -> Vec<WriteOnly<[u8]>> {
    let mut parts = Vec::with_capacity(memory.len().div_ceil(size));
    while memory.len() > size {
        let (part, rest) = memory.split_at(size);
        parts.push(part);
        memory = rest;
    }
    parts.push(memory);
    parts
}

impl Staging {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            up: Default::default(),
            down: Default::default(),
            work: Default::default(),
        }
    }

    /// Let go of all buffers.
    pub fn clear(&self) {
        for spare in [&self.up, &self.down, &self.work] {
            spare.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// Fill a buffer and submit commands that read it.
    fn send(
        &self,
        size: u64,
        fill: impl FnOnce(WriteOnly<[u8]>),
        copy: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
    ) {
        let buffer = take(&self.up, size).unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("upload"),
                size,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            })
        });
        // Spare buffers are mapped. New ones are, unless memory is full.
        let Ok(mut memory) = buffer.slice(..).get_mapped_range_mut() else {
            return;
        };
        fill(memory.slice(..));
        drop(memory);
        buffer.unmap();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        copy(&mut encoder, &buffer);
        self.queue.submit([encoder.finish()]);
        // Mapped again once the GPU has read it, then ready for use.
        let (spare, again) = (self.up.clone(), buffer.clone());
        buffer.map_async(wgpu::MapMode::Write, .., move |mapped| {
            if mapped.is_ok() {
                put(&spare, again);
            }
        });
    }

    /// A buffer for the GPU alone, with anything in it. Hand it back with
    /// [`Staging::reuse`] once the commands using it are submitted.
    pub fn work(&self, size: u64) -> wgpu::Buffer {
        take(&self.work, size).unwrap_or_else(|| {
            use wgpu::BufferUsages as U;
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("work"),
                size,
                usage: U::STORAGE | U::COPY_DST | U::COPY_SRC,
                mapped_at_creation: false,
            })
        })
    }

    pub fn reuse(&self, buffer: wgpu::Buffer) {
        put(&self.work, buffer);
    }

    /// Fill a whole buffer.
    pub fn fill_buffer(&self, to: &wgpu::Buffer, fill: impl FnOnce(WriteOnly<[u8]>)) {
        self.send(to.size(), fill, |e, from| {
            e.copy_buffer_to_buffer(from, 0, to, 0, to.size())
        });
    }

    pub fn write_buffer(&self, data: &[u8], to: &wgpu::Buffer) {
        const PART: usize = 1 << 20;
        self.send(
            to.size(),
            |b| {
                let parts = parts(b.into_slice(..data.len()), PART);
                parts
                    .into_par_iter()
                    .zip(data.par_chunks(PART))
                    .for_each(|(mut to, from)| to.copy_from_slice(from));
            },
            |e, from| e.copy_buffer_to_buffer(from, 0, to, 0, to.size()),
        );
    }

    /// Fill a texture with rows of tightly packed pixels.
    pub fn write_texture(&self, data: &[u8], to: &wgpu::Texture) {
        let row = data.len() / to.height() as usize;
        let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
        self.send(
            stride as u64 * to.height() as u64,
            |b| {
                parts(b, stride)
                    .into_par_iter()
                    .zip(data.par_chunks_exact(row))
                    .for_each(|(mut to, from)| to.slice(..row).copy_from_slice(from));
            },
            |e, buffer| {
                e.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(stride as u32),
                            rows_per_image: None,
                        },
                    },
                    to.as_image_copy(),
                    to.size(),
                );
            },
        );
    }

    /// A buffer to copy results into. Give it back with [`Staging::done`].
    pub fn readback(&self, size: u64) -> wgpu::Buffer {
        take(&self.down, size).unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
    }

    pub fn done(&self, buffer: wgpu::Buffer) {
        buffer.unmap();
        put(&self.down, buffer);
    }
}
