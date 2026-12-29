//! What the neural networks written for the GPU have in common: reading weights
//! from ONNX files, and numbers in half precision.

use half::f16;
use half::slice::HalfFloatSliceExt as _;
use rayon::prelude::*;

use crate::context::{Context, GpuError};

/// What the shaders calculate with. Half precision takes half the memory, and
/// most of the time goes into reading it.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Numbers {
    Half,
    Single,
}

/// Numbers that are converted together.
const PART: usize = 4096;

impl Numbers {
    pub fn of(device: &wgpu::Device) -> Self {
        if device.features().contains(wgpu::Features::SHADER_F16) {
            Self::Half
        } else {
            Self::Single
        }
    }

    /// Bytes for a group of four channels.
    pub fn group(self) -> u64 {
        match self {
            Self::Half => 8,
            Self::Single => 16,
        }
    }

    /// `shader`, with the type `F`.
    pub fn shader(self, shader: &str) -> String {
        let header = match self {
            Self::Half => "enable f16;\nalias F = f16;\n",
            Self::Single => "alias F = f32;\n",
        };
        [header, shader].concat()
    }

    pub fn pack(self, values: &[f32]) -> Vec<u8> {
        match self {
            Self::Half => {
                let mut bytes = vec![0; values.len() * 2];
                let parts = bytes.par_chunks_mut(PART * 2).zip(values.par_chunks(PART));
                parts.for_each(|(to, from)| {
                    // Whole parts at once, which processors have instructions for.
                    let mut half = [f16::ZERO; PART];
                    let half = &mut half[..from.len()];
                    half.convert_from_f32_slice(from);
                    for (to, h) in to.as_chunks_mut().0.iter_mut().zip(half) {
                        *to = h.to_le_bytes();
                    }
                });
                bytes
            }
            Self::Single => bytemuck::cast_slice(values).to_vec(),
        }
    }

    pub fn unpack(self, bytes: &[u8]) -> Vec<[f32; 4]> {
        match self {
            Self::Half => {
                let mut values = vec![[0.0; 4]; bytes.len() / 8];
                let parts = values.par_chunks_mut(PART / 4);
                parts
                    .zip(bytes.par_chunks(PART * 2))
                    .for_each(|(to, from)| {
                        let mut half = [f16::ZERO; PART];
                        for (h, b) in half.iter_mut().zip(from.as_chunks().0) {
                            *h = f16::from_le_bytes(*b);
                        }
                        let to = to.as_flattened_mut();
                        half[..to.len()].convert_to_f32_slice(to);
                    });
                values
            }
            Self::Single => bytemuck::pod_collect_to_vec(bytes),
        }
    }

    /// Fetch groups of channels from a buffer.
    pub fn read(
        self,
        ctx: &Context,
        from: &wgpu::Buffer,
        first: usize,
        count: usize,
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        self.copy(ctx, from, first, count).read(ctx)
    }

    /// Have groups of channels copied. The buffer may change right after.
    pub fn copy(self, ctx: &Context, from: &wgpu::Buffer, first: usize, count: usize) -> Copied {
        let Context { device, queue, .. } = ctx;
        let bytes = count as u64 * self.group();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("network result"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(from, first as u64 * self.group(), &staging, 0, bytes);
        let submission = queue.submit([encoder.finish()]);
        Copied {
            numbers: self,
            staging,
            submission,
        }
    }
}

/// Groups of channels on their way from the GPU.
pub(crate) struct Copied {
    numbers: Numbers,
    staging: wgpu::Buffer,
    submission: Option<wgpu::SubmissionIndex>,
}

impl Copied {
    pub fn read(self, ctx: &Context) -> Result<Vec<[f32; 4]>, GpuError> {
        let Self {
            numbers, staging, ..
        } = self;
        let (send, receive) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        let failed = |e: &dyn std::fmt::Display| GpuError::Readback(e.to_string());
        // Not for work that others submitted since.
        let wait = wgpu::PollType::Wait {
            submission_index: self.submission,
            timeout: None,
        };
        ctx.device.poll(wait).map_err(|e| failed(&e))?;
        let mapped = receive.recv().map_err(|e| failed(&e))?;
        mapped.map_err(|e| failed(&e))?;
        let bytes = staging.slice(..).get_mapped_range();
        Ok(numbers.unpack(&bytes.map_err(|e| failed(&e))?))
    }
}

/// A shader for matrix units, of which `together` invocations share one.
pub(crate) fn for_units(together: u32, parts: &[&str]) -> String {
    let header = format!(
        "enable f16;\nenable wgpu_cooperative_matrix;\nconst ALL_TOGETHER: u32 = {together}u;\n"
    );
    [
        &header,
        include_str!("../shaders/tiles.wgsl"),
        &parts.concat(),
    ]
    .concat()
}

/// The weights in an ONNX file in their order, as little-endian `f32`. Large ones
/// may lie in a second file, `outside`. `None` if something is cut short.
pub(crate) fn tensors<'a>(file: &'a [u8], outside: &'a [u8]) -> Option<Vec<(&'a str, &'a [u8])>> {
    const GRAPH: u64 = 7;
    const INITIALIZER: u64 = 5;
    const NAME: u64 = 8;
    const RAW_DATA: u64 = 9;
    const EXTERNAL_DATA: u64 = 13;
    let find = |list: &[(u64, &'a [u8])], n: u64| list.iter().find(|f| f.0 == n).map(|f| f.1);
    let model = fields(file)?;
    let graph = fields(find(&model, GRAPH)?)?;
    let weights = graph.iter().filter(|f| f.0 == INITIALIZER);
    weights
        .map(|(_, tensor)| {
            let t = fields(tensor)?;
            let name = std::str::from_utf8(find(&t, NAME)?).ok()?;
            if let Some(data) = find(&t, RAW_DATA) {
                return Some((name, data));
            }
            let (mut offset, mut length) = (0, None);
            for (_, entry) in t.iter().filter(|f| f.0 == EXTERNAL_DATA) {
                let entry = fields(entry)?;
                let value = std::str::from_utf8(find(&entry, 2)?).ok()?;
                match find(&entry, 1)? {
                    b"offset" => offset = value.parse::<usize>().ok()?,
                    b"length" => length = Some(value.parse::<usize>().ok()?),
                    _ => {}
                }
            }
            // Some numbers are kept in other ways, which no network here uses.
            let Some(length) = length else {
                return Some((name, [].as_slice()));
            };
            let end = offset.checked_add(length)?;
            Some((name, outside.get(offset..end)?))
        })
        .collect()
}

/// The numbered parts of a protocol buffer message. Plain numbers are empty.
fn fields(mut b: &[u8]) -> Option<Vec<(u64, &[u8])>> {
    fn number(b: &mut &[u8]) -> Option<u64> {
        let mut v = 0;
        for shift in (0..64).step_by(7) {
            let (byte, rest) = b.split_first()?;
            *b = rest;
            v |= u64::from(byte & 127) << shift;
            if byte & 128 == 0 {
                return Some(v);
            }
        }
        None
    }
    let mut out = Vec::new();
    while !b.is_empty() {
        let key = number(&mut b)?;
        let size = match key & 7 {
            0 => {
                number(&mut b)?;
                0
            }
            1 => 8,
            2 => number(&mut b)? as usize,
            5 => 4,
            _ => return None,
        };
        let (part, rest) = b.split_at_checked(size)?;
        out.push((key >> 3, part));
        b = rest;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_damaged_file_is_not_read() {
        assert!(tensors(&[], &[]).is_none());
        // A graph that claims more bytes than there are.
        assert!(tensors(&[7 << 3 | 2, 200, 1], &[]).is_none());
        assert!(tensors(&[0xff; 30], &[]).is_none());
    }

    #[test]
    fn weights_may_lie_in_a_second_file() {
        let part = |n: u8, data: &[u8]| [&[n << 3 | 2, data.len() as u8], data].concat();
        let entry = |key: &[u8], value: &[u8]| part(13, &[part(1, key), part(2, value)].concat());
        let file = |length: &[u8]| {
            let place = [entry(b"offset", b"4"), entry(b"length", length)].concat();
            part(7, &part(5, &[part(8, b"far"), place].concat()))
        };
        let outside = [1, 2, 3, 4, 5, 6, 7, 8];
        let near = part(7, &part(5, &[part(8, b"near"), part(9, &[9; 4])].concat()));
        assert_eq!(
            tensors(&near, &[]).unwrap(),
            [("near", [9u8; 4].as_slice())]
        );
        let far = file(b"4");
        assert_eq!(tensors(&far, &outside).unwrap(), [("far", &outside[4..])]);
        assert!(tensors(&file(b"5"), &outside).is_none());
    }
}
