//! Runs networks on pictures that are nothing but convolutions at several sizes, so
//! they need no library.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::sync::{Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use crate::context::{Context, GpuError};
use crate::network::{Numbers, for_units};
use crate::trouble::DeviceExt as _;

/// Work handed to the GPU at once, so that the system stays responsive.
const LAYERS_AT_ONCE: usize = 8;
/// The same while others want to use the graphics card as well.
const LAYERS_IN_BACKGROUND: usize = 2;

const NOTHING: u32 = u32::MAX;

/// Matches `Layer` in `denoise_layer.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Layer {
    size: [u32; 2],
    first_weight: u32,
    src: u32,
    dst: u32,
    plus: u32,
    cut: u32,
    offsets: u32,
}

/// What a layer does, in the order of the shaders' entry points.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    /// 3×3 weights.
    Same,
    SameInBlocks,
    /// The same for the finished picture, stored in two parts that add up.
    Last,
    /// 2×2 weights, to half the size.
    Shrink,
    /// 2×2 weights, to twice the size.
    Enlarge,
    /// The same for the finished picture, stored like [`Kind::Last`].
    LastEnlarge,
    /// No weights.
    Join,
    /// By matrix units.
    SameInTiles,
    ShrinkInTiles,
    EnlargeInTiles,
    /// The same for few channels.
    SameInFlatTiles,
}

impl Kind {
    /// Columns and rows that one workgroup of its shader works out.
    fn pixels(self) -> [usize; 2] {
        match self {
            Self::SameInBlocks => [8 * BLOCK[0], 8 * BLOCK[1]],
            Self::SameInTiles | Self::ShrinkInTiles => [16, 8],
            Self::EnlargeInTiles => [32, 16],
            Self::LastEnlarge => [16, 16],
            Self::SameInFlatTiles => [16, 8],
            _ => [8, 8],
        }
    }

    fn taps(self) -> usize {
        match self {
            Self::Same | Self::SameInBlocks | Self::Last => 9,
            Self::SameInTiles | Self::SameInFlatTiles => 9,
            _ => 4,
        }
    }
}

const ENTRIES: [&str; 7] = [
    "same",
    "same_in_blocks",
    "last",
    "shrink",
    "enlarge",
    "last_enlarge",
    "join",
];
const ENTRIES_IN_TILES: [&str; 4] = [
    "same_in_tiles",
    "shrink_in_tiles",
    "enlarge_in_tiles",
    "same_in_flat_tiles",
];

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
    let next = GROUPS_IN * 9u;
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
    line(format_args!("for (var g = 0u; g < GROUPS_IN; g++) {{"));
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

/// A place for a layer's results, which always has the same number of channels.
#[derive(Clone, Copy)]
pub(crate) struct Slot(usize);

struct Room {
    /// Each level has half the size of the one before.
    level: usize,
    groups: usize,
}

pub(crate) struct Step {
    kind: Kind,
    level: usize,
    groups_in: usize,
    groups_out: usize,
    /// Dispatches over the groups of the result.
    layers: usize,
    first_weight: u32,
    offsets: u32,
    src: Slot,
    dst: Slot,
    /// Something to add to the result.
    pub plus: Option<Slot>,
    /// Negative results become 0.
    pub cut: bool,
}

impl Step {
    /// Layers with the same can share a pipeline.
    fn pipeline(&self) -> (Kind, usize, usize) {
        (self.kind, self.groups_in, self.groups_out)
    }
}

/// Lays networks out as steps and their weights in the order of their use.
pub(crate) struct Plan {
    for_units: bool,
    weights: Vec<f32>,
    rooms: Vec<Room>,
    steps: Vec<Step>,
    /// Where each network ends.
    ends: Vec<usize>,
}

impl Plan {
    pub fn slot(&mut self, level: usize, channels: usize) -> Slot {
        let groups = channels.div_ceil(4);
        self.rooms.push(Room { level, groups });
        Slot(self.rooms.len() - 1)
    }

    /// The steps so far are a network of their own.
    pub fn end(&mut self) {
        self.ends.push(self.steps.len());
    }

    /// Add a layer from and to so many channels. `weight` tells the weight from an
    /// input to an output for a place in the kernel.
    pub fn layer(
        &mut self,
        kind: Kind,
        [from, to]: [usize; 2],
        src: Slot,
        dst: Slot,
        weight: impl Fn(usize, usize, usize) -> f32,
    ) -> &mut Step {
        let first_weight = (self.weights.len() / 16) as u32;
        let (groups_in, groups_out) = (from.div_ceil(4), to.div_ceil(4));
        // Matrix units work out 64 channels at a time, or 32.
        let flat = self.for_units && from.is_multiple_of(16) && to.is_multiple_of(32);
        let units = flat && to.is_multiple_of(64);
        let (kind, layers) = match kind {
            Kind::Same if units => (Kind::SameInTiles, groups_out / 16),
            Kind::Shrink if units => (Kind::ShrinkInTiles, groups_out / 16),
            // Each dispatch makes one of four pixels.
            Kind::Enlarge if units => (Kind::EnlargeInTiles, groups_out / 4),
            Kind::Same if flat => (Kind::SameInFlatTiles, groups_out / 8),
            // One invocation makes all channels.
            Kind::Enlarge if self.for_units => (kind, 1),
            Kind::Same if groups_out % BLOCK[2] == 0 => (Kind::SameInBlocks, groups_out / BLOCK[2]),
            _ => (kind, groups_out),
        };
        let taps = kind.taps();
        let in_tiles = [
            Kind::SameInTiles,
            Kind::ShrinkInTiles,
            Kind::EnlargeInTiles,
            Kind::SameInFlatTiles,
        ];
        if in_tiles.contains(&kind) {
            let all = (0..taps).flat_map(|tap| (0..from * to).map(move |pair| (tap, pair)));
            self.weights
                .extend(all.map(|(tap, pair)| weight(pair / to, pair % to, tap)));
        } else {
            let blocks = groups_out * groups_in * taps;
            for block in 0..blocks {
                let (o, i) = (block / taps / groups_in, block / taps % groups_in);
                for k in 0..16 {
                    let (i, o) = (i * 4 + k / 4, o * 4 + k % 4);
                    let used = i < from && o < to;
                    let weight = used.then(|| weight(i, o, block % taps));
                    self.weights.push(weight.unwrap_or(0.0));
                }
            }
        }
        self.steps.push(Step {
            kind,
            level: self.rooms[dst.0].level,
            groups_in,
            groups_out,
            layers,
            first_weight,
            offsets: NOTHING,
            src,
            dst,
            plus: None,
            cut: false,
        });
        self.steps.last_mut().expect("just added")
    }

    /// Have the last layer add a number to each channel.
    pub fn offsets(&mut self, numbers: &[f32]) -> &mut Step {
        let offsets = (self.weights.len() / 16) as u32;
        self.weights.extend(numbers);
        let whole = self.weights.len().next_multiple_of(16);
        self.weights.resize(whole, 0.0);
        let step = self.steps.last_mut().expect("follows a layer");
        step.offsets = offsets;
        step
    }

    /// Without weights: add up two slots.
    pub fn add(&mut self, src: Slot, plus: Slot, dst: Slot) {
        let to = &self.rooms[dst.0];
        self.steps.push(Step {
            kind: Kind::Join,
            level: to.level,
            groups_in: self.rooms[src.0].groups,
            groups_out: to.groups,
            layers: if self.for_units { 1 } else { to.groups },
            first_weight: 0,
            offsets: NOTHING,
            src,
            dst,
            plus: Some(plus),
            cut: false,
        });
    }
}

/// What the layers work on, for tiles of one size.
pub(crate) struct Values {
    pub buffer: wgpu::Buffer,
    tile: [usize; 2],
}

pub(crate) struct Unet {
    ctx: Context,
    numbers: Numbers,
    layout: wgpu::BindGroupLayout,
    /// By kind, groups that go in and groups that come out.
    pipelines: HashMap<(Kind, usize, usize), wgpu::ComputePipeline>,
    weights: wgpu::Buffer,
    rooms: Vec<Room>,
    steps: Vec<Step>,
    ends: Vec<usize>,
    /// Pixels around each layer, see `place` in `denoise_place.wgsl`.
    border: usize,
    /// Kept between tiles and pictures.
    values: Mutex<Option<Values>>,
}

impl Unet {
    pub fn new(
        ctx: &Context,
        numbers: Numbers,
        build: impl FnOnce(&mut Plan),
    ) -> Result<Self, GpuError> {
        let units = ctx.matrix_units().filter(|_| numbers == Numbers::Half);
        let mut plan = Plan {
            for_units: units.is_some(),
            weights: Vec::new(),
            rooms: Vec::new(),
            steps: Vec::new(),
            ends: Vec::new(),
        };
        build(&mut plan);

        let watch = ctx.watch();
        let device = &ctx.device;
        let weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoise weights"),
            contents: &numbers.pack(&plan.weights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let border = units.is_some() as usize;
        let common = [
            &place(border),
            include_str!("../shaders/denoise_layer.wgsl"),
        ]
        .concat();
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
        let needed: HashSet<_> = plan.steps.iter().map(Step::pipeline).collect();
        let pipeline = |needed: (Kind, usize, usize)| {
            let (kind, from, to) = needed;
            let (module, name) = match ENTRIES.get(kind as usize) {
                Some(name) => (&layers, *name),
                None => (
                    tiles.as_ref().expect("only planned for matrix units"),
                    ENTRIES_IN_TILES[kind as usize - ENTRIES.len()],
                ),
            };
            let groups = [("GROUPS_IN", from as f64), ("GROUPS_OUT", to as f64)];
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(name),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &groups,
                    ..Default::default()
                },
                cache: None,
            });
            (needed, pipeline)
        };
        // The driver translates each shader, on a processor of its own.
        let needed: Vec<_> = needed.into_iter().collect();
        let pipelines = needed.into_par_iter().map(pipeline).collect();
        ctx.check(watch)?;
        Ok(Self {
            ctx: ctx.clone(),
            numbers,
            layout,
            pipelines,
            weights,
            rooms: plan.rooms,
            steps: plan.steps,
            ends: plan.ends,
            border,
            values: Mutex::new(None),
        })
    }

    /// The start of shaders that use [`place`] as this does.
    pub fn place(&self) -> String {
        place(self.border)
    }

    /// Where a slot starts for a tile, in groups of four channels.
    pub fn start(&self, slot: Slot, tile: [usize; 2]) -> usize {
        self.groups(&self.rooms[..slot.0], tile)
    }

    fn groups(&self, rooms: &[Room], tile: [usize; 2]) -> usize {
        let side = |n: usize, r: &Room| (n >> r.level) + 2 * self.border;
        let groups = rooms
            .iter()
            .map(|r| side(tile[0], r) * side(tile[1], r) * r.groups);
        groups.sum()
    }

    /// Bytes for all slots.
    pub fn size(&self, tile: [usize; 2]) -> u64 {
        // Matrix units read some pixels and rows that hang over the edge of the last layer.
        let behind = |r: &Room| 16 * ((tile[0] >> r.level) + 18) * r.groups;
        let behind = self.rooms.iter().map(behind).max().unwrap_or(0) * self.border;
        (self.groups(&self.rooms, tile) + behind) as u64 * self.numbers.group()
    }

    /// Work with the slots for a tile. Nobody else can meanwhile.
    pub fn with_values<T>(
        &self,
        tile: [usize; 2],
        work: impl FnOnce(&Values) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let mut values = self.values.lock().unwrap_or_else(PoisonError::into_inner);
        let needed = self.size(tile);
        if values.as_ref().is_none_or(|v| v.buffer.size() < needed) {
            *values = None;
            let watch = self.ctx.watch();
            // New buffers are full of zeros.
            let new = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("denoise values"),
                size: needed,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.ctx.check(watch)?;
            *values = Some(Values { buffer: new, tile });
        }
        let values = values.as_mut().expect("just made");
        if values.tile != tile {
            values.tile = tile;
            if self.border > 0 {
                // Nothing but this ever writes to the borders.
                let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
                encoder.clear_buffer(&values.buffer, 0, None);
                self.ctx.queue.submit([encoder.finish()]);
            }
        }
        work(values)
    }

    /// Hand in the steps of a network. `background` leaves the graphics card free for
    /// other work in between.
    pub fn run(&self, network: usize, values: &Values, background: bool) -> Result<(), GpuError> {
        let first = network.checked_sub(1).map_or(0, |n| self.ends[n]);
        let steps = &self.steps[first..self.ends[network]];
        let tile = values.tile;
        let Context { device, queue, .. } = &self.ctx;
        let stride = (size_of::<Layer>() as u32)
            .next_multiple_of(device.limits().min_uniform_buffer_offset_alignment)
            as usize;
        let mut uniforms = vec![0u8; stride * steps.len()];
        for (s, bytes) in steps.iter().zip(uniforms.chunks_mut(stride)) {
            let start = |slot: Slot| self.start(slot, tile) as u32;
            let layer = Layer {
                size: tile.map(|n| (n >> s.level) as u32),
                first_weight: s.first_weight,
                src: start(s.src),
                dst: start(s.dst),
                plus: s.plus.map_or(NOTHING, start),
                cut: s.cut as u32,
                offsets: s.offsets,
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
                    resource: values.buffer.as_entire_binding(),
                },
            ],
        });
        let at_once = match background {
            true => LAYERS_IN_BACKGROUND,
            false => LAYERS_AT_ONCE,
        };
        let mut before = None;
        for (n, steps) in steps.chunks(at_once).enumerate() {
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (i, s) in steps.iter().enumerate() {
                pass.set_pipeline(&self.pipelines[&s.pipeline()]);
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
        Ok(())
    }
}

/// The shader that tells where a value lies.
pub(crate) fn place(border: usize) -> String {
    let place = include_str!("../shaders/denoise_place.wgsl");
    format!("const FOR_UNITS: bool = {};\n{place}", border > 0)
}
