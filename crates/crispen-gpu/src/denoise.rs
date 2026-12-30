//! Removes noise with DRUNet, a small neural network that is nothing but
//! convolutions, so it needs no library to run.

use std::collections::HashMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use crispen_core::Image;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::context::{Context, GpuError};
use crate::network::{Numbers, for_units, tensors};
use crate::trouble::DeviceExt as _;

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
/// The same while others want to use the graphics card as well.
const LAYERS_IN_BACKGROUND: usize = 2;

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

/// Matches `Layer` in `denoise_layer.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Layer {
    size: [u32; 2],
    groups_in: u32,
    groups_out: u32,
    first_weight: u32,
    src: u32,
    dst: u32,
    plus: u32,
    cut: u32,
    unused: u32,
}

#[derive(Clone, Copy)]
enum Kind {
    Same,
    SameInBlocks,
    Last,
    Shrink,
    Enlarge,
    Join,
    /// By matrix units.
    SameInTiles,
    ShrinkInTiles,
}

impl Kind {
    /// Columns and rows that one workgroup of its shader works out.
    fn pixels(self) -> [usize; 2] {
        match self {
            Self::SameInBlocks => [8 * BLOCK[0], 8 * BLOCK[1]],
            Self::SameInTiles | Self::ShrinkInTiles => [16, 4],
            _ => [8, 8],
        }
    }
}

/// Columns, rows and groups of results that `same_in_blocks` works out at once.
/// Of the sizes tried, this one was the fastest.
const BLOCK: [usize; 3] = [4, 2, 2];

/// The shader for 3×3 weights that reads each weight once for a block of pixels.
/// It is written out, because loops and matrices of pixels were slower.
fn blocks() -> String {
    let [width, height, groups] = BLOCK;
    let pixels = || (0..height).flat_map(move |y| (0..width).map(move |x| (x, y)));
    let mut code = format!(
        "@compute @workgroup_size(8, 8)
fn same_in_blocks(@builtin(global_invocation_id) id: vec3<u32>) {{
    let corner = id.xy * vec2<u32>({width}u, {height}u);
    if any(corner >= L.size) {{ return; }}
    let next = L.groups_in * 9u;
    var w = L.first_weight + id.z * {groups}u * next;
"
    );
    // Writing into a string cannot fail.
    let mut line = |text: std::fmt::Arguments| {
        code.push_str("    ");
        let _ = writeln!(code, "{text}");
    };
    for o in 0..groups {
        for (x, y) in pixels() {
            line(format_args!("var sum{o}_{x}{y} = vec4<F>(0.0);"));
        }
    }
    line(format_args!("for (var g = 0u; g < L.groups_in; g++) {{"));
    for y in 0..height + 2 {
        for x in 0..width + 2 {
            line(format_args!(
                "let v{x}{y} = input(vec2<i32>(corner) + vec2<i32>({x}, {y}) - 1, g);"
            ));
        }
    }
    for o in 0..groups {
        for tap in 0..9 {
            line(format_args!(
                "let m{o}_{tap} = W[w + {o}u * next + {tap}u];"
            ));
            for (x, y) in pixels() {
                let (from_x, from_y) = (x + tap % 3, y + tap / 3);
                line(format_args!(
                    "sum{o}_{x}{y} += m{o}_{tap} * v{from_x}{from_y};"
                ));
            }
        }
    }
    line(format_args!("w += 9u; }}"));
    for o in 0..groups {
        for (x, y) in pixels() {
            line(format_args!(
                "finish_inside(vec3<u32>(corner + vec2<u32>({x}u, {y}u), id.z * {groups}u + {o}u), sum{o}_{x}{y});"
            ));
        }
    }
    code.push_str("}\n");
    code
}

struct Step {
    kind: Kind,
    /// Level of the result: each has half the size of the one before.
    level: usize,
    groups_in: usize,
    groups_out: usize,
    /// Dispatches over the groups of the result.
    layers: usize,
    first_weight: u32,
    src: Slot,
    dst: Slot,
    plus: Option<Slot>,
    cut: bool,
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
    /// Where the slot starts for a tile, in groups of four channels. Layers may have a
    /// `border` all around.
    fn start(self, tile: [usize; 2], border: usize) -> usize {
        let pixels = |l: usize| ((tile[0] >> l) + 2 * border) * ((tile[1] >> l) + 2 * border);
        let level = |l: usize| pixels(l) * CHANNELS[l] / 4;
        let below = |l: usize| (0..l).map(level).sum::<usize>();
        let all = below(CHANNELS.len());
        pixels(0)
            + 2 * tile[0] * tile[1]
            + match self {
                Slot::Input => return 0,
                Slot::Output => return pixels(0),
                Slot::Kept(l) => below(l),
                Slot::Now(l) => all + below(l),
                Slot::Next(l) => 2 * all + below(l),
            }
    }

    fn total(tile: [usize; 2], border: usize) -> usize {
        // Matrix units read some pixels and rows that hang over the edge of the last layer.
        let level = CHANNELS.len() - 1;
        let behind = 6 * ((tile[0] >> level) + 18) * CHANNELS[level] / 4;
        Slot::Next(level + 1).start(tile, border) + border * behind
    }
}

pub struct Denoiser {
    ctx: Context,
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
    weights: wgpu::Buffer,
    numbers: Numbers,
    steps: Vec<Step>,
    largest_tile: usize,
    /// Pixels around each layer, see `place` in `denoise_layer.wgsl`.
    border: usize,
    /// Kept between tiles and pictures.
    values: Mutex<Option<wgpu::Buffer>>,
}

impl Denoiser {
    /// Reads the weights from a folder and accepts only the exact file that
    /// this was written for.
    pub fn open(ctx: &Context, folder: &Path) -> Result<Self, DenoiseError> {
        Self::with_numbers(ctx, folder, Numbers::of(&ctx.device))
    }

    fn with_numbers(ctx: &Context, folder: &Path, numbers: Numbers) -> Result<Self, DenoiseError> {
        let path = folder.join(FILE.0);
        let Ok(bytes) = std::fs::read(&path) else {
            return Err(DenoiseError::Missing(path));
        };
        let found: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let tensors = (found == FILE.1).then(|| tensors(&bytes, &[])).flatten();
        let units = ctx.matrix_units().filter(|_| numbers == Numbers::Half);
        let mut network = Network {
            for_units: units.is_some(),
            tensors: tensors
                .ok_or(DenoiseError::WrongFile(path))?
                .into_iter()
                .collect(),
            weights: Vec::new(),
            steps: Vec::new(),
        };
        network.build();

        let watch = ctx.watch();
        let device = &ctx.device;
        let limits = device.limits();
        let room = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            .min(MEMORY);
        let border = units.is_some() as usize;
        let mut largest_tile = LARGEST_TILE;
        while Slot::total([largest_tile; 2], border) as u64 * numbers.group() > room
            && largest_tile > SMALLEST_TILE
        {
            largest_tile -= STEP;
        }
        let weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoise weights"),
            contents: &numbers.pack(&network.weights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let common = format!(
            "const FOR_UNITS: bool = {};\n{}",
            units.is_some(),
            include_str!("../shaders/denoise_layer.wgsl")
        );
        let module = |source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("denoise"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let layers = [&common, include_str!("../shaders/denoise.wgsl"), &blocks()].concat();
        let layers = module(numbers.shader(&layers));
        let tiles = units.map(|together| {
            let tiles = include_str!("../shaders/denoise_matrices.wgsl");
            module(for_units(together, &[&common, tiles]))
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
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let entries = [
            "same",
            "same_in_blocks",
            "last",
            "shrink",
            "enlarge",
            "join",
        ];
        let entries = entries.map(|name| (&layers, name)).into_iter();
        let in_tiles = ["same_in_tiles", "shrink_in_tiles"].into_iter();
        let entries = entries.chain(
            tiles
                .iter()
                .flat_map(|m| in_tiles.clone().map(move |n| (m, n))),
        );
        let pipeline = |(module, name)| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = entries.map(pipeline).collect();
        ctx.check(watch)?;
        Ok(Self {
            ctx: ctx.clone(),
            layout,
            pipelines,
            weights,
            numbers,
            steps: network.steps,
            largest_tile,
            border,
            values: Mutex::new(None),
        })
    }

    /// Remove noise with a standard deviation of `level` from code values.
    /// Transparency stays as it is.
    pub fn run(&self, image: &Image, level: f32) -> Result<Image, GpuError> {
        self.run_in_tiles(image, level, self.largest_tile, false)
    }

    /// The same, but the graphics card stays free for other work in between.
    pub fn run_in_background(&self, image: &Image, level: f32) -> Result<Image, GpuError> {
        self.run_in_tiles(image, level, self.largest_tile, true)
    }

    fn run_in_tiles(
        &self,
        image: &Image,
        level: f32,
        tile: usize,
        background: bool,
    ) -> Result<Image, GpuError> {
        let size = [image.width as usize, image.height as usize];
        let [columns, rows] = size.map(|n| cut(n, tile));
        let mut out = image.clone();
        for row in &rows {
            for column in &columns {
                let done = self.tile(image, level, [column, row], background)?;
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
        background: bool,
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        let tile = [column.size, row.size];
        let border = self.border;
        let width = tile[0] + 2 * border;
        let mut input = vec![[0.0; 4]; width * (tile[1] + 2 * border)];
        let rows = input.chunks_exact_mut(width).skip(border);
        for (to, y) in rows.zip(row.start..row.start + row.size) {
            let to = to[border..].iter_mut();
            for (to, x) in to.zip(column.start..column.start + column.size) {
                // Beyond the picture is its mirror image.
                let [r, g, b, _] = image.at(
                    mirror(x, image.width as usize) as u32,
                    mirror(y, image.height as usize) as u32,
                );
                let [r, g, b] = [r, g, b].map(|v| v.max(-LIFT) + LIFT);
                *to = [r, g, b, level];
            }
        }
        let Context { device, queue, .. } = &self.ctx;
        let group_size = self.numbers.group();
        let needed = Slot::total(tile, border) as u64 * group_size;
        let mut values = self.values.lock().unwrap_or_else(PoisonError::into_inner);
        if values.as_ref().is_none_or(|b| b.size() < needed) {
            *values = None;
            let watch = self.ctx.watch();
            let new = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("denoise values"),
                size: needed,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.ctx.check(watch)?;
            *values = new;
        }
        let values = values.as_ref().expect("just made");
        let stride = (size_of::<Layer>() as u32)
            .next_multiple_of(device.limits().min_uniform_buffer_offset_alignment)
            as usize;
        let mut uniforms = vec![0u8; stride * self.steps.len()];
        for (s, bytes) in self.steps.iter().zip(uniforms.chunks_mut(stride)) {
            let start = |slot: Slot| slot.start(tile, border) as u32;
            let layer = Layer {
                size: tile.map(|n| (n >> s.level) as u32),
                groups_in: s.groups_in as u32,
                groups_out: s.groups_out as u32,
                first_weight: s.first_weight,
                src: start(s.src),
                dst: start(s.dst),
                plus: s.plus.map_or(NOTHING, start),
                cut: s.cut as u32,
                unused: 0,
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
        if border > 0 {
            // Nothing but this ever writes to the borders.
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_buffer(values, input.len() as u64 * group_size, None);
            queue.submit([encoder.finish()]);
        }
        let at_once = match background {
            true => LAYERS_IN_BACKGROUND,
            false => LAYERS_AT_ONCE,
        };
        let mut before = None;
        for (n, steps) in self.steps.chunks(at_once).enumerate() {
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (i, s) in steps.iter().enumerate() {
                pass.set_pipeline(&self.pipelines[s.kind as usize]);
                pass.set_bind_group(0, &group, &[((n * at_once + i) * stride) as u32]);
                let [w, h] = s.kind.pixels();
                let [w, h] = [(tile[0], w), (tile[1], h)]
                    .map(|(n, pixels)| (n >> s.level).div_ceil(pixels) as u32);
                pass.dispatch_workgroups(w, h, s.layers as u32);
            }
            drop(pass);
            let handed_in = queue.submit([encoder.finish()]);
            if !background {
                continue;
            }
            // Only little of it waits in line.
            if let Some(submission_index) = before.replace(handed_in) {
                let wait = wgpu::PollType::Wait {
                    submission_index,
                    timeout: None,
                };
                let waited = device.poll(wait);
                waited.map_err(|e| GpuError::Readback(e.to_string()))?;
            }
        }
        let start = Slot::Output.start(tile, border);
        let halves = self
            .numbers
            .read(&self.ctx, values, start, tile[0] * tile[1] * 2)?;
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
    for_units: bool,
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
            groups_out: CHANNELS[level] / 4,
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
            Kind::Same if self.for_units && from.is_multiple_of(16) => {
                (Kind::SameInTiles, groups_out / 16)
            }
            Kind::Shrink if self.for_units => (Kind::ShrinkInTiles, groups_out / 16),
            Kind::Same if groups_out % BLOCK[2] == 0 => (Kind::SameInBlocks, groups_out / BLOCK[2]),
            _ => (kind, groups_out),
        };
        let in_tiles = matches!(kind, Kind::SameInTiles | Kind::ShrinkInTiles);
        if in_tiles {
            let all = (0..taps).flat_map(|tap| (0..from * to).map(move |pair| (tap, pair)));
            let weights = all.map(|(tap, pair)| {
                let (i, o) = (pair / to, pair % to);
                value((o * from + i) * taps + tap)
            });
            self.weights.extend(weights);
        }
        let blocks = match in_tiles {
            true => 0,
            false => groups_out * groups_in * taps,
        };
        for block in 0..blocks {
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
            groups_out,
            layers,
            first_weight,
            src,
            dst,
            plus: None,
            cut: false,
        });
    }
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
        // Single precision never uses matrix units.
        for numbers in [Numbers::of(&ctx.device), Numbers::Single] {
            let d = Denoiser::with_numbers(&ctx, folder.as_ref(), numbers).unwrap();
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
            let tiled = d.run_in_tiles(&noise, 0.06, SMALLEST_TILE, false).unwrap();
            assert!(off(&tiled, &whole) < 3e-4, "{}", off(&tiled, &whole));
            // What ONNX Runtime makes of the same picture.
            for (x, y, want) in REFERENCE {
                let got = whole.at(x, y);
                for c in 0..3 {
                    assert!((got[c] - want[c]).abs() < 2e-3, "{x},{y}: {got:?} {want:?}");
                }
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
