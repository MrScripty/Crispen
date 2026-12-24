//! Removes noise with DRUNet, a small neural network that is nothing but
//! convolutions, so it needs no library to run.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use crispen_core::Image;
use half::f16;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use wgpu::util::DeviceExt as _;

use crate::context::{Context, GpuError};

/// Name and SHA-256 of the file with the network's weights.
const FILE: (&str, &str) = (
    "drunet_color.onnx",
    "2ae3ab5eb15daac2ee79be984d584b908ce7f0f60b27be87d005f728c2aa0087",
);

/// Channels at full, half, quarter and eighth size.
const CHANNELS: [usize; 4] = [64, 128, 256, 512];
/// Both sides of what the network looks at are multiples of this.
const STEP: usize = 8;
/// Large pictures are cut into tiles, so that they fit into memory. They
/// overlap by twice this, and seams differ by less than 0.0001 on average.
const MARGIN: usize = 80;
const LARGEST_TILE: usize = 1280;
const SMALLEST_TILE: usize = 256;
/// Graphics memory for the network's layers.
const MEMORY: u64 = 1_200 << 20;
/// Work handed to the GPU at once, so that the system stays responsive.
const LAYERS_AT_ONCE: usize = 8;

/// The network goes wrong below black, where noise and wide colors reach, so it
/// sees pictures brighter by this. What is darker still is left alone.
const LIFT: f32 = 0.25;

const NOTHING: u32 = u32::MAX;

#[derive(Debug, thiserror::Error)]
pub enum DenoiseError {
    #[error("AI noise reduction needs the file {} (see \"AI noise reduction\" in the README)", .0.display())]
    Missing(PathBuf),
    #[error("{} is not the expected model file", .0.display())]
    WrongFile(PathBuf),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Matches `Layer` in `denoise.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Layer {
    size: [u32; 2],
    groups_in: u32,
    first_weight: u32,
    src: u32,
    dst: u32,
    plus: u32,
    cut: u32,
}

#[derive(Clone, Copy)]
enum Kind {
    Same,
    SameByFour,
    Last,
    Shrink,
    Enlarge,
    Join,
}

struct Step {
    kind: Kind,
    /// Level of the result: each has half the size of the one before.
    level: usize,
    groups_in: usize,
    /// Dispatches over the groups of the result.
    layers: usize,
    first_weight: u32,
    src: Slot,
    dst: Slot,
    plus: Option<Slot>,
    cut: bool,
}

/// What the shader calculates with. Half precision takes half the memory, and
/// differs by less than 0.001 on average.
#[derive(Clone, Copy)]
enum Numbers {
    Half,
    Single,
}

impl Numbers {
    /// Bytes for a group of four channels.
    fn group(self) -> u64 {
        match self {
            Self::Half => 8,
            Self::Single => 16,
        }
    }

    fn header(self) -> &'static str {
        match self {
            Self::Half => "enable f16;\nalias F = f16;\n",
            Self::Single => "alias F = f32;\n",
        }
    }

    fn pack(self, values: &[f32]) -> Vec<u8> {
        match self {
            Self::Half => values
                .par_iter()
                .flat_map_iter(|v| f16::from_f32(*v).to_le_bytes())
                .collect(),
            Self::Single => bytemuck::cast_slice(values).to_vec(),
        }
    }

    fn unpack(self, bytes: &[u8]) -> Vec<[f32; 4]> {
        match self {
            Self::Half => bytes
                .par_chunks_exact(8)
                .map(|p| {
                    std::array::from_fn(|i| f16::from_le_bytes([p[i * 2], p[i * 2 + 1]]).to_f32())
                })
                .collect(),
            Self::Single => bytemuck::pod_collect_to_vec(bytes),
        }
    }
}

/// A place for one level's channels.
#[derive(Clone, Copy)]
enum Slot {
    Input,
    /// Two groups for each pixel, which add up.
    Output,
    /// Kept from the way down for the way up.
    Kept(usize),
    Now(usize),
    Next(usize),
}

impl Slot {
    /// Where the slot starts for a tile, in groups of four channels.
    fn start(self, tile: [usize; 2]) -> usize {
        let pixels = tile[0] * tile[1];
        let level = |l: usize| (pixels >> (2 * l)) * CHANNELS[l] / 4;
        let below = |l: usize| (0..l).map(level).sum::<usize>();
        let all = below(CHANNELS.len());
        3 * pixels
            + match self {
                Slot::Input => return 0,
                Slot::Output => return pixels,
                Slot::Kept(l) => below(l),
                Slot::Now(l) => all + below(l),
                Slot::Next(l) => 2 * all + below(l),
            }
    }

    fn total(tile: [usize; 2]) -> usize {
        Slot::Next(CHANNELS.len()).start(tile)
    }
}

pub struct Denoiser {
    ctx: Context,
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 6],
    weights: wgpu::Buffer,
    numbers: Numbers,
    steps: Vec<Step>,
    largest_tile: usize,
    /// Kept between tiles and pictures.
    values: Mutex<Option<wgpu::Buffer>>,
}

impl Denoiser {
    /// Reads the weights from a folder and accepts only the exact file that
    /// this was written for.
    pub fn open(ctx: &Context, folder: &Path) -> Result<Self, DenoiseError> {
        let path = folder.join(FILE.0);
        let Ok(bytes) = std::fs::read(&path) else {
            return Err(DenoiseError::Missing(path));
        };
        let found: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let tensors = (found == FILE.1).then(|| tensors(&bytes)).flatten();
        let mut network = Network {
            tensors: tensors.ok_or(DenoiseError::WrongFile(path))?,
            weights: Vec::new(),
            steps: Vec::new(),
        };
        network.build();

        let device = &ctx.device;
        let limits = device.limits();
        let room = u64::from(limits.max_storage_buffer_binding_size)
            .min(limits.max_buffer_size)
            .min(MEMORY);
        let numbers = if device.features().contains(wgpu::Features::SHADER_F16) {
            Numbers::Half
        } else {
            Numbers::Single
        };
        let mut largest_tile = LARGEST_TILE;
        while Slot::total([largest_tile; 2]) as u64 * numbers.group() > room
            && largest_tile > SMALLEST_TILE
        {
            largest_tile -= STEP;
        }
        let weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoise weights"),
            contents: &numbers.pack(&network.weights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("denoise"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}{}",
                    numbers.header(),
                    include_str!("../shaders/denoise.wgsl")
                )
                .into(),
            ),
        });
        let entry = |binding, ty, dynamic| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("denoise"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform, true),
                entry(1, storage(true), false),
                entry(2, storage(false), false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("denoise"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipelines = ["same", "same_by_four", "last", "shrink", "enlarge", "join"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Ok(Self {
            ctx: ctx.clone(),
            layout,
            pipelines,
            weights,
            numbers,
            steps: network.steps,
            largest_tile,
            values: Mutex::new(None),
        })
    }

    /// Remove noise with a standard deviation of `level` from code values.
    /// Transparency stays as it is.
    pub fn run(&self, image: &Image, level: f32) -> Result<Image, GpuError> {
        self.run_in_tiles(image, level, self.largest_tile)
    }

    fn run_in_tiles(&self, image: &Image, level: f32, tile: usize) -> Result<Image, GpuError> {
        let size = [image.width as usize, image.height as usize];
        let [columns, rows] = size.map(|n| cut(n, tile));
        let mut out = image.clone();
        for row in &rows {
            for column in &columns {
                let done = self.tile(image, level, [column, row])?;
                let width = column.size;
                for y in row.keep.clone() {
                    for x in column.keep.clone() {
                        let v = done[(y - row.start) * width + x - column.start];
                        let to = &mut out.pixels[y * size[0] + x];
                        for c in 0..3 {
                            to[c] = v[c] - LIFT + (to[c] + LIFT).min(0.0);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn tile(
        &self,
        image: &Image,
        level: f32,
        [column, row]: [&Span; 2],
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        let tile = [column.size, row.size];
        let mut input = Vec::with_capacity(tile[0] * tile[1]);
        for y in row.start..row.start + row.size {
            for x in column.start..column.start + column.size {
                // Beyond the picture is its mirror image.
                let [r, g, b, _] = image.at(
                    mirror(x, image.width as usize) as u32,
                    mirror(y, image.height as usize) as u32,
                );
                let [r, g, b] = [r, g, b].map(|v| v.max(-LIFT) + LIFT);
                input.push([r, g, b, level]);
            }
        }
        let Context { device, queue, .. } = &self.ctx;
        let group_size = self.numbers.group();
        let needed = Slot::total(tile) as u64 * group_size;
        let mut values = self.values.lock().unwrap_or_else(PoisonError::into_inner);
        if values.as_ref().is_none_or(|b| b.size() < needed) {
            *values = None;
            *values = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("denoise values"),
                size: needed,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        let values = values.as_ref().expect("just made");
        let stride = (size_of::<Layer>() as u32)
            .next_multiple_of(device.limits().min_uniform_buffer_offset_alignment)
            as usize;
        let mut uniforms = vec![0u8; stride * self.steps.len()];
        for (s, bytes) in self.steps.iter().zip(uniforms.chunks_mut(stride)) {
            let start = |slot: Slot| slot.start(tile) as u32;
            let layer = Layer {
                size: tile.map(|n| (n >> s.level) as u32),
                groups_in: s.groups_in as u32,
                first_weight: s.first_weight,
                src: start(s.src),
                dst: start(s.dst),
                plus: s.plus.map_or(NOTHING, start),
                cut: s.cut as u32,
            };
            bytes[..size_of::<Layer>()].copy_from_slice(bytemuck::bytes_of(&layer));
        }
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoise layers"),
            contents: &uniforms,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("denoise"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniforms,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<Layer>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.weights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: values.as_entire_binding(),
                },
            ],
        });
        queue.write_buffer(values, 0, &self.numbers.pack(input.as_flattened()));
        for (n, steps) in self.steps.chunks(LAYERS_AT_ONCE).enumerate() {
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (i, s) in steps.iter().enumerate() {
                pass.set_pipeline(&self.pipelines[s.kind as usize]);
                pass.set_bind_group(0, &group, &[((n * LAYERS_AT_ONCE + i) * stride) as u32]);
                let [w, h] = tile.map(|n| ((n >> s.level) as u32).div_ceil(8));
                pass.dispatch_workgroups(w, h, s.layers as u32);
            }
            drop(pass);
            queue.submit([encoder.finish()]);
        }
        let bytes = (tile[0] * tile[1]) as u64 * 2 * group_size;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoised"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let from = Slot::Output.start(tile) as u64 * group_size;
        encoder.copy_buffer_to_buffer(values, from, &staging, 0, bytes);
        queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        let failed = |e: &dyn std::fmt::Display| GpuError::Readback(e.to_string());
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| failed(&e))?;
        let mapped = receive.recv().map_err(|e| failed(&e))?;
        mapped.map_err(|e| failed(&e))?;
        let view = staging.slice(..).get_mapped_range();
        let halves = self.numbers.unpack(&view);
        Ok(halves
            .par_chunks_exact(2)
            .map(|h| std::array::from_fn(|c| h[0][c] + h[1][c]))
            .collect())
    }
}

/// Part of a row or column that is worked on at once.
#[derive(Debug, Clone, PartialEq)]
struct Span {
    start: usize,
    size: usize,
    /// What is used of the result, in the picture.
    keep: std::ops::Range<usize>,
}

/// Cut a length into spans of at most `tile`, which overlap.
fn cut(length: usize, tile: usize) -> Vec<Span> {
    if length <= tile {
        return vec![Span {
            start: 0,
            size: length.next_multiple_of(STEP),
            keep: 0..length,
        }];
    }
    let inner = tile - 2 * MARGIN;
    let parts = (length - 2 * MARGIN).div_ceil(inner);
    let step = (length - 2 * MARGIN).div_ceil(parts).next_multiple_of(STEP);
    (0..parts)
        .map(|i| {
            let start = i * step;
            let first = if i == 0 { 0 } else { start + MARGIN };
            let last = i + 1 == parts;
            Span {
                start,
                size: if last {
                    (length - start).next_multiple_of(STEP)
                } else {
                    step + 2 * MARGIN
                },
                keep: first..if last { length } else { start + step + MARGIN },
            }
        })
        .collect()
}

fn mirror(i: usize, length: usize) -> usize {
    if i < length {
        i
    } else {
        (2 * length).saturating_sub(i + 2).min(length - 1)
    }
}

/// Lays the network out as steps and its weights in the order of their use.
struct Network<'a> {
    tensors: HashMap<&'a str, &'a [u8]>,
    weights: Vec<f32>,
    steps: Vec<Step>,
}

impl Network<'_> {
    fn build(&mut self) {
        use Slot::*;
        self.layer(Kind::Same, "m_head", 0, [4, 64], Input, Kept(0));
        for l in 0..3 {
            for i in 0..4 {
                let from = if i == 0 { Kept(l) } else { Now(l) };
                self.block(&format!("m_down{}.{i}", l + 1), l, from);
            }
            let name = format!("m_down{}.4", l + 1);
            let channels = [CHANNELS[l], CHANNELS[l + 1]];
            self.layer(Kind::Shrink, &name, l + 1, channels, Now(l), Kept(l + 1));
        }
        for i in 0..4 {
            let from = if i == 0 { Kept(3) } else { Now(3) };
            self.block(&format!("m_body.{i}"), 3, from);
        }
        for l in (0..3).rev() {
            self.join(l + 1);
            let name = format!("m_up{}.0", l + 1);
            let channels = [CHANNELS[l + 1], CHANNELS[l]];
            self.layer(Kind::Enlarge, &name, l, channels, Next(l + 1), Now(l));
            for i in 1..5 {
                self.block(&format!("m_up{}.{i}", l + 1), l, Now(l));
            }
        }
        self.join(0);
        self.layer(Kind::Last, "m_tail", 0, [64, 3], Next(0), Output);
    }

    /// Two layers whose result is added to what went in.
    fn block(&mut self, name: &str, level: usize, from: Slot) {
        let channels = [CHANNELS[level]; 2];
        let (first, second) = (format!("{name}.res.0"), format!("{name}.res.2"));
        let (now, next) = (Slot::Now(level), Slot::Next(level));
        self.layer(Kind::Same, &first, level, channels, from, next);
        self.steps.last_mut().expect("just added").cut = true;
        self.layer(Kind::Same, &second, level, channels, next, now);
        self.steps.last_mut().expect("just added").plus = Some(from);
    }

    /// Add what was kept on the way down.
    fn join(&mut self, level: usize) {
        self.steps.push(Step {
            kind: Kind::Join,
            level,
            groups_in: 0,
            layers: CHANNELS[level] / 4,
            first_weight: 0,
            src: Slot::Now(level),
            dst: Slot::Next(level),
            plus: Some(Slot::Kept(level)),
            cut: false,
        });
    }

    fn layer(
        &mut self,
        kind: Kind,
        name: &str,
        level: usize,
        [from, to]: [usize; 2],
        src: Slot,
        dst: Slot,
    ) {
        let first_weight = (self.weights.len() / 16) as u32;
        let tensor = self.tensors[format!("{name}.weight").as_str()];
        let value = |i: usize| f32::from_le_bytes(std::array::from_fn(|k| tensor[i * 4 + k]));
        let taps = match kind {
            Kind::Shrink | Kind::Enlarge => 4,
            _ => 9,
        };
        let (groups_in, groups_out) = (from.div_ceil(4), to.div_ceil(4));
        let (kind, layers) = match kind {
            Kind::Same if groups_out % 4 == 0 => (Kind::SameByFour, groups_out / 4),
            _ => (kind, groups_out),
        };
        for block in 0..groups_out * groups_in * taps {
            let (o, i) = (block / taps / groups_in, block / taps % groups_in);
            for k in 0..16 {
                let (i, o) = (i * 4 + k / 4, o * 4 + k % 4);
                let used = i < from && o < to;
                // Layers that enlarge list their inputs first.
                let pair = match kind {
                    Kind::Enlarge => i * to + o,
                    _ => o * from + i,
                };
                let weight = used.then(|| value(pair * taps + block % taps));
                self.weights.push(weight.unwrap_or(0.0));
            }
        }
        self.steps.push(Step {
            kind,
            level,
            groups_in,
            layers,
            first_weight,
            src,
            dst,
            plus: None,
            cut: false,
        });
    }
}

/// The weights in an ONNX file by name, as little-endian `f32`. `None` if it is
/// cut short.
fn tensors(file: &[u8]) -> Option<HashMap<&str, &[u8]>> {
    const GRAPH: u64 = 7;
    const INITIALIZER: u64 = 5;
    const NAME: u64 = 8;
    const RAW_DATA: u64 = 9;
    let find = |list: &[(u64, &'_ [u8])], n: u64| list.iter().position(|f| f.0 == n);
    let model = fields(file)?;
    let graph = fields(model[find(&model, GRAPH)?].1)?;
    let weights = graph.iter().filter(|f| f.0 == INITIALIZER);
    weights
        .map(|(_, tensor)| {
            let t = fields(tensor)?;
            let name = std::str::from_utf8(t[find(&t, NAME)?].1).ok()?;
            Some((name, t[find(&t, RAW_DATA)?].1))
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
    fn spans_cover_a_length_once() {
        for length in [1, 7, 256, 799, 801, 1080, 1920, 2160, 3840, 4096] {
            let spans = cut(length, LARGEST_TILE);
            let mut next = 0;
            for s in &spans {
                assert_eq!(s.keep.start, next, "{length}: {spans:?}");
                assert!(s.size <= LARGEST_TILE && s.size % STEP == 0 && s.start % STEP == 0);
                assert!(s.keep.start == 0 || s.keep.start >= s.start + MARGIN);
                let end = s.start + s.size;
                assert!(s.keep.end == length || s.keep.end + MARGIN <= end);
                assert!(end < length + STEP && !s.keep.is_empty());
                next = s.keep.end;
            }
            assert_eq!(next, length);
        }
    }

    #[test]
    fn a_damaged_file_is_not_read() {
        assert!(tensors(&[]).is_none());
        // A graph that claims more bytes than there are.
        assert!(tensors(&[7 << 3 | 2, 200, 1]).is_none());
        assert!(tensors(&[0xff; 30]).is_none());
    }

    /// Smooth color, also below black and above white, with noise that every program can make alike.
    fn noisy(width: u32, height: u32, amount: f32) -> Image {
        Image::from_fn(width, height, |x, y| {
            let n = |k: u32| {
                let h = (x * 73 + y * 179 + k * 283).wrapping_mul(2654435761) >> 16;
                (h & 255) as f32 / 255.0 - 0.5
            };
            let (u, v) = (x as f32 / 500.0, y as f32 / 64.0);
            let base = [0.3 + 0.9 * u, 0.4 + 0.1 * v, 0.6 - 0.8 * u];
            let c: [f32; 3] = std::array::from_fn(|k| base[k] + amount * n(k as u32));
            [c[0], c[1], c[2], 0.5]
        })
    }

    #[test]
    fn noise_goes_and_tiles_do_not_show() {
        let Some(folder) = std::env::var_os("CRISPEN_MODELS") else {
            eprintln!("skipped: CRISPEN_MODELS is not set");
            return;
        };
        let ctx = Context::headless().unwrap();
        let d = Denoiser::open(&ctx, folder.as_ref()).unwrap();
        let (clean, noise) = (noisy(500, 90, 0.0), noisy(500, 90, 0.2));
        let whole = d.run(&noise, 0.06).unwrap();
        let off = |a: &Image, b: &Image| {
            let all = a.pixels.iter().flatten().zip(b.pixels.iter().flatten());
            all.map(|(a, b)| (a - b).abs()).sum::<f32>() / (a.pixels.len() * 3) as f32
        };
        assert!(
            off(&whole, &clean) < off(&noise, &clean) * 0.2,
            "{} of {}",
            off(&whole, &clean),
            off(&noise, &clean)
        );
        assert!(whole.pixels.iter().all(|p| p[3] == 0.5));
        let tiled = d.run_in_tiles(&noise, 0.06, SMALLEST_TILE).unwrap();
        assert!(off(&tiled, &whole) < 3e-4, "{}", off(&tiled, &whole));
        // What ONNX Runtime makes of the same picture.
        for (x, y, want) in REFERENCE {
            let got = whole.at(x, y);
            for c in 0..3 {
                assert!((got[c] - want[c]).abs() < 2e-3, "{x},{y}: {got:?} {want:?}");
            }
        }
    }

    const REFERENCE: [(u32, u32, [f32; 3]); 4] = [
        (0, 0, [0.29263, 0.39951, 0.60867]),
        (77, 31, [0.43780, 0.44804, 0.47675]),
        (250, 60, [0.74356, 0.49595, 0.20815]),
        (499, 89, [1.19010, 0.53333, -0.17662]),
    ];
}
