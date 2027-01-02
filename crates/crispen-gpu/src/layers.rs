//! Runs neural networks that study pictures, layer by layer, and lays out their
//! weights. `shaders/layers.wgsl` holds the layers.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Mutex, MutexGuard, PoisonError};

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use crate::context::{Context, GpuError};
use crate::network::{Numbers, for_units, tensors};
use crate::trouble::DeviceExt as _;

pub(crate) const NOTHING: u32 = u32::MAX;
/// Work handed to the GPU at once, so that the system stays responsive.
const STEPS_AT_ONCE: usize = 12;

/// Matches `Step` in `layers.wgsl`, which explains the fields.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct Step {
    pub size: [u32; 2],
    pub from: [u32; 2],
    pub groups_in: u32,
    pub groups_out: u32,
    pub weights: u32,
    pub offsets: u32,
    pub src: u32,
    pub dst: u32,
    pub plus: u32,
    pub special: u32,
    pub heads: u32,
    pub queries: u32,
    pub keys: u32,
    pub count: u32,
    pub scores: u32,
    pub head: u32,
    pub together: u32,
    pub list: u32,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Patches,
    Norm,
    Linear,
    Pool,
    Score,
    Gather,
    Join,
    Conv,
    Enlarge,
    Stretch,
    Sum,
    FewKeys,
    ManyKeys,
    Compare,
    Weigh,
    Collect,
    Blend,
    Turn,
    AroundEach,
    ShareKeys,
    Place,
    Pick,
    WriteDown,
    // Those of `matrices.wgsl`.
    WideLinear,
    ShortLinear,
    FitKeys,
    MixKeys,
}

impl Step {
    /// The keys of the grid that attention looks at in this step, if it is one of several.
    fn keys_here(&self, kind: Kind, keys: u32) -> Option<u32> {
        let looks = matches!(
            kind,
            Kind::Weigh | Kind::Collect | Kind::FitKeys | Kind::ShareKeys | Kind::MixKeys
        );
        let before = self.count * MANY;
        (looks && self.offsets != NOTHING).then(|| keys.saturating_sub(before).min(MANY))
    }
}

/// How many keys there are this time, and how many there is room for.
#[derive(Clone, Copy)]
pub(crate) struct Keys {
    pub count: u32,
    pub room: u32,
}

/// Workgroups of a step that leave out the keys that are not there.
fn groups_for(kind: Kind, s: &Step, head: u32, keys: Option<Keys>) -> [u32; 3] {
    let Some(Keys { count, room }) = keys else {
        return groups(kind, s, head);
    };
    if let Some(here) = s.keys_here(kind, count) {
        let [x, y, z] = groups(kind, s, head);
        return match kind {
            _ if here == 0 => [0; 3],
            Kind::Weigh | Kind::FitKeys => [x, here.div_ceil(64), z],
            Kind::ShareKeys => [x, here.div_ceil(MANY / PARTS), z],
            _ => [x, y, here.div_ceil(MANY / PARTS)],
        };
    }
    if tokens(s) == room {
        let size = [count, 1];
        return groups(kind, &Step { size, ..*s }, head);
    }
    groups(kind, s, head)
}

/// The first of `matrices.wgsl`.
const MATRICES: usize = Kind::WideLinear as usize;

const ENTRIES: [&str; 27] = [
    "patches",
    "norm",
    "linear",
    "pool",
    "score",
    "gather",
    "join",
    "conv",
    "enlarge",
    "stretch",
    "sum",
    "few_keys",
    "many_keys",
    "compare",
    "weigh",
    "collect",
    "blend",
    "turn",
    "around_each",
    "share_keys",
    "place",
    "pick",
    "write_down",
    "wide_linear",
    "short_linear",
    "fit_keys",
    "mix_keys",
];

/// Channels of each head, and the room for them.
#[derive(Clone, Copy)]
pub(crate) struct Pad {
    pub own: u32,
    pub room: u32,
}

impl From<u32> for Pad {
    fn from(own: u32) -> Self {
        Self { own, room: own }
    }
}

impl Pad {
    /// Which of the channels is at a place in the room, if any.
    fn channel(self, place: usize) -> Option<usize> {
        let (own, room) = (self.own as usize, self.room as usize);
        (place % room < own).then_some(place / room * own + place % room)
    }

    /// How many channels all heads have room for.
    pub fn all(self, channels: u32) -> u32 {
        channels / self.own * self.room
    }
}

/// Parts of a grid of keys that are looked at by themselves, and groups that every query
/// keeps of one.
pub(crate) const PARTS: u32 = 4;
pub(crate) const PART: u32 = 1 + 64;

/// Workgroups along the three axes.
fn groups(kind: Kind, s: &Step, head: u32) -> [u32; 3] {
    let [w, h] = s.size.map(|n| n.div_ceil(8));
    let tokens = s.size[0] * s.size[1];
    let blocks = tokens.div_ceil(64);
    match kind {
        Kind::Patches
        | Kind::Pool
        | Kind::Sum
        | Kind::Join
        | Kind::Conv
        | Kind::Enlarge
        | Kind::AroundEach
        | Kind::Stretch => [w, h, s.groups_out],
        Kind::Weigh => {
            let eights = (s.size[0] * s.size[1]).div_ceil(64);
            [eights, eights, 1]
        }
        Kind::Collect => [(s.size[0] * s.size[1]).div_ceil(64), 64 / 2 / 8, PARTS],
        Kind::Blend => [
            (s.size[0] * s.size[1]).div_ceil(8),
            (head / 4).div_ceil(8),
            1,
        ],
        Kind::Turn | Kind::Place | Kind::Pick => [
            (s.size[0] * s.size[1]).div_ceil(8),
            s.groups_out.div_ceil(8),
            1,
        ],
        Kind::ShareKeys => [tokens, PARTS, 1],
        Kind::WideLinear | Kind::ShortLinear => [blocks, s.groups_out.div_ceil(16), 1],
        // Twice as many queries at a time.
        Kind::FitKeys => [blocks.div_ceil(2), blocks, 1],
        Kind::MixKeys => [blocks.div_ceil(2), head.div_ceil(64), PARTS],
        Kind::Norm | Kind::Compare | Kind::WriteDown => [w, h, 1],
        Kind::ManyKeys => [s.size[0] * s.size[1], s.heads, 1],
        Kind::FewKeys => [(s.size[0] * s.size[1]).div_ceil(8), s.heads.div_ceil(8), 1],
        Kind::Linear => [
            (s.size[0] * s.size[1]).div_ceil(32),
            s.groups_out.div_ceil(8),
            1,
        ],
        Kind::Score | Kind::Gather => {
            let shrink = 1 + s.special;
            let fours = (s.queries / shrink * (s.keys / shrink)).div_ceil(4);
            let rectangles = s.from[0] / s.queries * (s.from[1] / s.keys);
            let queries = (rectangles * fours).div_ceil(8);
            match kind {
                Kind::Score => [s.count.div_ceil(32), queries, s.together],
                _ => [queries, (head / 8).div_ceil(8), s.together],
            }
        }
    }
}

/// Holds values between two runs.
pub(crate) fn keeping(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("kept values"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// A network on the GPU, ready to run.
pub(crate) struct Machine {
    ctx: Context,
    numbers: Numbers,
    /// One for every kind of step, and of those for matrix units one for every size.
    pipelines: Vec<wgpu::ComputePipeline>,
    group: wgpu::BindGroup,
    values: wgpu::Buffer,
    stride: u32,
    steps: Vec<(Kind, Step)>,
    /// The pipeline of each step.
    ways: Vec<usize>,
    /// Channels of each head.
    head: u32,
    /// Whether others that need the GPU get their turn between the steps.
    pub patient: bool,
    /// One picture at a time.
    busy: Mutex<()>,
}

impl Machine {
    /// Whether there is room for this many groups of values.
    pub fn fits(ctx: &Context, numbers: Numbers, values: u32) -> bool {
        let limits = ctx.device.limits();
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        u64::from(values) * numbers.group() <= most
    }

    /// `None` if the graphics card has no room for it.
    pub fn new(
        ctx: &Context,
        numbers: Numbers,
        (mut weights, mut steps): (Vec<f32>, Vec<(Kind, Step)>),
        head: impl Into<Pad>,
        mut values: u32,
    ) -> Option<Self> {
        let Pad { own, room: head } = head.into();
        let watch = ctx.watch();
        let device = &ctx.device;
        let units = ctx.matrix_units().filter(|_| numbers == Numbers::Half);
        if units.is_some() {
            steps = for_matrix_units(steps, &mut weights, head / 4);
            // Tokens are read 64 at a time, also behind the last ones.
            values += 64 * steps.iter().map(|s| s.1.groups_in).max().unwrap_or(0);
        }
        let stride = (size_of::<Step>() as u32)
            .next_multiple_of(device.limits().min_uniform_buffer_offset_alignment);
        let mut uniforms = vec![0u8; stride as usize * steps.len()];
        for ((_, s), to) in steps.iter().zip(uniforms.chunks_mut(stride as usize)) {
            to[..size_of::<Step>()].copy_from_slice(bytemuck::bytes_of(s));
        }
        let filled = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let uniforms = filled("network steps", &uniforms, wgpu::BufferUsages::UNIFORM);
        let weights = numbers.pack(&weights);
        let weights = filled("network weights", &weights, wgpu::BufferUsages::STORAGE);
        let values = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("network values"),
            size: u64::from(values) * numbers.group(),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let common = include_str!("../shaders/step.wgsl");
        let common = format!(
            "const HEAD: u32 = {}u;\nconst SCALE: f32 = {:?};\n{common}",
            head / 4,
            1.0 / (own as f32).sqrt()
        );
        let source = [&common, include_str!("../shaders/layers.wgsl")].concat();
        let module = |source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("network"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let layers = module(numbers.shader(&source));
        let matrices = units.map(|together| {
            let matrices = include_str!("../shaders/matrices.wgsl");
            module(for_units(together, &[&common, matrices]))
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
            label: Some("network"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform, true),
                entry(1, storage(true), false),
                entry(2, storage(false), false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("network"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // Those that are used, and the sizes that they are made for.
        let mut known = Vec::new();
        let ways = steps.iter().map(|(kind, s)| {
            let sizes = match *kind as usize >= MATRICES {
                true => [s.groups_in, s.groups_out],
                false => [0; 2],
            };
            let found = known.iter().position(|k| *k == (*kind, sizes));
            found.unwrap_or_else(|| {
                known.push((*kind, sizes));
                known.len() - 1
            })
        });
        let ways = ways.collect();
        let pipeline = |(kind, [from, to]): (Kind, [u32; 2])| {
            let name = ENTRIES[kind as usize];
            let sizes = [("FROM", from.into()), ("TO", to.into())];
            let (module, constants) = match &matrices {
                Some(m) if kind as usize >= MATRICES => (m, &sizes[..]),
                _ => (&layers, &[][..]),
            };
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(name),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let pipelines = known.into_par_iter().map(pipeline).collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("network"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniforms,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<Step>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: weights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: values.as_entire_binding(),
                },
            ],
        });
        ctx.check(watch).ok()?;
        Some(Self {
            ctx: ctx.clone(),
            numbers,
            pipelines,
            group,
            values,
            stride,
            steps,
            ways,
            head,
            patient: false,
            busy: Mutex::new(()),
        })
    }

    /// Put values in their places, run all steps, and return a range of the values.
    pub fn run(
        &self,
        inputs: &[(u32, &[[f32; 4]])],
        result: Range<u32>,
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        self.run_with(inputs, &[], result)
    }

    /// The same with values that [`Machine::run_to_keep`] left on the GPU.
    pub fn run_with(
        &self,
        inputs: &[(u32, &[[f32; 4]])],
        kept: &[(u32, &wgpu::Buffer)],
        result: Range<u32>,
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        let alone = self.start(inputs, kept, None)?;
        let (first, count) = (result.start as usize, result.len());
        let copied = self.numbers.copy(&self.ctx, &self.values, first, count);
        // The next picture can start while this one is fetched.
        drop(alone);
        copied.read(&self.ctx)
    }

    /// The same with results that stay on the GPU, each given as its place and its groups.
    /// They may not be there yet, which later runs wait for.
    pub fn run_to_keep<const N: usize>(
        &self,
        inputs: &[(u32, &[[f32; 4]])],
        kept: &[(u32, &wgpu::Buffer)],
        results: [(u32, u32); N],
    ) -> Result<[wgpu::Buffer; N], GpuError> {
        self.run_keys(inputs, kept, results, None)
    }

    /// The same with attention to only so many keys.
    pub fn run_keys<const N: usize>(
        &self,
        inputs: &[(u32, &[[f32; 4]])],
        kept: &[(u32, &wgpu::Buffer)],
        results: [(u32, u32); N],
        keys: Option<Keys>,
    ) -> Result<[wgpu::Buffer; N], GpuError> {
        let _alone = self.start(inputs, kept, keys)?;
        let Context { device, queue, .. } = &self.ctx;
        let mut encoder = device.create_command_encoder(&Default::default());
        let results = results.map(|(at, groups)| {
            let [start, size] = [at, groups].map(|v| u64::from(v) * self.numbers.group());
            let kept = keeping(device, size);
            encoder.copy_buffer_to_buffer(&self.values, start, &kept, 0, size);
            kept
        });
        queue.submit([encoder.finish()]);
        Ok(results)
    }

    /// Put values in their places and hand in all steps. Nobody else may use the values
    /// until what is returned is gone.
    fn start(
        &self,
        inputs: &[(u32, &[[f32; 4]])],
        kept: &[(u32, &wgpu::Buffer)],
        keys: Option<Keys>,
    ) -> Result<MutexGuard<'_, ()>, GpuError> {
        let Context { device, queue, .. } = &self.ctx;
        let packed = inputs.iter().map(|(at, values)| {
            let start = u64::from(*at) * self.numbers.group();
            (start, self.numbers.pack(values.as_flattened()))
        });
        let packed: Vec<_> = packed.collect();
        let alone = self.busy.lock().unwrap_or_else(PoisonError::into_inner);
        for (start, bytes) in packed {
            queue.write_buffer(&self.values, start, &bytes);
        }
        if !kept.is_empty() {
            let mut encoder = device.create_command_encoder(&Default::default());
            for (at, from) in kept {
                let start = u64::from(*at) * self.numbers.group();
                encoder.copy_buffer_to_buffer(from, 0, &self.values, start, from.size());
            }
            queue.submit([encoder.finish()]);
        }
        let mut before = None;
        for (n, steps) in self.steps.chunks(STEPS_AT_ONCE).enumerate() {
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (i, (kind, s)) in steps.iter().enumerate() {
                let [x, y, z] = groups_for(*kind, s, self.head, keys);
                if x * y * z == 0 {
                    continue;
                }
                let number = n * STEPS_AT_ONCE + i;
                pass.set_pipeline(&self.pipelines[self.ways[number]]);
                pass.set_bind_group(0, &self.group, &[number as u32 * self.stride]);
                pass.dispatch_workgroups(x, y, z);
            }
            drop(pass);
            let handed_in = queue.submit([encoder.finish()]);
            if !self.patient {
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
        Ok(alone)
    }
}

/// The same steps in the way of `matrices.wgsl` where that is possible, which lies some
/// weights out in another order.
fn for_matrix_units(steps: Vec<(Kind, Step)>, weights: &mut [f32], head: u32) -> Vec<(Kind, Step)> {
    let mut out = Vec::with_capacity(steps.len() * 2);
    for (kind, s) in steps {
        match kind {
            Kind::Linear if linear_fits(&s) => {
                let (from, to) = (s.groups_in as usize * 4, s.groups_out as usize * 4);
                let own = &mut weights[s.weights as usize * 16..][..from * to];
                let blocks = own.to_vec();
                own.par_chunks_mut(to).enumerate().for_each(|(i, row)| {
                    for (o, w) in row.iter_mut().enumerate() {
                        let block = o / 4 * (from / 4) + i / 4;
                        *w = blocks[block * 16 + i % 4 * 4 + o % 4];
                    }
                });
                // What is added to the values that are carried through the network has to
                // be more exact: errors there add up from block to block.
                let short = s.plus == NOTHING || s.special == 1;
                let kind = match short {
                    true => Kind::ShortLinear,
                    false => Kind::WideLinear,
                };
                out.push((kind, s));
            }
            // Every token of a large grid looks at all others.
            Kind::Score if looks_everywhere(&s) => {
                let token = s.heads * head;
                let query = s.src + s.head * head;
                let s = Step {
                    src: query,
                    plus: query + token,
                    groups_in: 3 * token,
                    groups_out: token,
                    dst: s.dst + s.head * head,
                    offsets: NOTHING,
                    count: 0,
                    head: s.scores,
                    scores: s.scores + MANY * MANY / 4,
                    together: PARTS,
                    ..s
                };
                let plus = query + 2 * token;
                out.extend([
                    (Kind::FitKeys, s),
                    (Kind::ShareKeys, s),
                    (Kind::MixKeys, Step { plus, ..s }),
                    (Kind::Blend, s),
                ]);
            }
            Kind::Gather if looks_everywhere(&s) => {}
            Kind::Weigh if tokens(&s) == MANY => out.push((Kind::FitKeys, s)),
            Kind::Collect if tokens(&s) == MANY => {
                out.extend([(Kind::ShareKeys, s), (Kind::MixKeys, s)]);
            }
            _ => out.push((kind, s)),
        }
    }
    out
}

/// Whether channels come in whole sixteens, and start where matrix units can read them.
fn linear_fits(s: &Step) -> bool {
    let whole = [s.groups_in, s.groups_out];
    whole.iter().all(|n| n.is_multiple_of(4)) && s.src.is_multiple_of(2)
}

fn tokens(s: &Step) -> u32 {
    s.size[0] * s.size[1]
}

/// Tokens that attention by matrix units is for, in [`PARTS`].
const MANY: u32 = 64 * 64;

fn looks_everywhere(s: &Step) -> bool {
    tokens(s) == MANY && s.count == MANY && s.from == s.size && s.together == 1
}

pub(crate) fn numbers(bytes: &[u8]) -> Vec<f32> {
    bytemuck::pod_collect_to_vec(bytes)
}

/// Lays a network out as steps and its weights in the order of their use. Methods
/// return `None` when the file does not hold what they need.
pub(crate) struct Layers<'a> {
    named: HashMap<&'a str, &'a [u8]>,
    /// Weights without a name of their own, in the order of their use.
    nameless: std::vec::IntoIter<&'a [u8]>,
    weights: Vec<f32>,
    pub steps: Vec<(Kind, Step)>,
}

impl<'a> Layers<'a> {
    /// From an ONNX file, and a second one with weights if there is one.
    pub fn new(file: &'a [u8], outside: &'a [u8]) -> Option<Self> {
        let list = tensors(file, outside)?;
        let nameless = list
            .iter()
            .filter(|(name, _)| name.starts_with("onnx::MatMul_"));
        let nameless: Vec<_> = nameless.map(|(_, data)| *data).collect();
        Some(Self {
            nameless: nameless.into_iter(),
            named: list.into_iter().collect(),
            weights: Vec::new(),
            steps: Vec::new(),
        })
    }

    /// From a safetensors file.
    pub fn of_safetensors(file: &'a [u8]) -> Option<Self> {
        #[derive(serde::Deserialize)]
        struct Entry {
            dtype: String,
            data_offsets: [usize; 2],
        }
        let (length, rest) = file.split_first_chunk()?;
        let (header, data) =
            rest.split_at_checked(usize::try_from(u64::from_le_bytes(*length)).ok()?)?;
        let list: HashMap<&str, serde_json::Value> = serde_json::from_slice(header).ok()?;
        let named = list.into_iter().filter(|(name, _)| *name != "__metadata__");
        let named = named.map(|(name, entry)| {
            let entry: Entry = serde_json::from_value(entry).ok()?;
            let [start, end] = entry.data_offsets;
            (entry.dtype == "F32").then_some((name, data.get(start..end)?))
        });
        Some(Self {
            nameless: Vec::new().into_iter(),
            named: named.collect::<Option<_>>()?,
            weights: Vec::new(),
            steps: Vec::new(),
        })
    }

    /// The weights and the steps, if every weight was used.
    pub fn finish(mut self) -> Option<(Vec<f32>, Vec<(Kind, Step)>)> {
        let all = self.nameless.next().is_none();
        all.then_some((self.weights, self.steps))
    }

    /// Add up two places for values and one for weights, any of which but the first may
    /// be [`NOTHING`].
    pub fn sum(&mut self, size: [u32; 2], channels: u32, [src, plus, offsets]: [u32; 3], dst: u32) {
        let s = Step {
            size,
            groups_out: channels / 4,
            src,
            plus,
            offsets,
            dst,
            ..Step::default()
        };
        self.steps.push((Kind::Sum, s));
    }

    pub fn last(&mut self) -> &mut Step {
        &mut self.steps.last_mut().expect("just added").1
    }

    /// Tokens look at others in the same rectangle, `s.together` heads at once.
    pub fn attention(&mut self, s: Step) {
        for head in (0..s.heads).step_by(s.together as usize) {
            self.steps.push((Kind::Score, Step { head, ..s }));
            self.steps.push((Kind::Gather, Step { head, ..s }));
        }
    }

    /// Bring tokens to the same average and spread. A larger grid is filled up.
    pub fn norm(
        &mut self,
        name: &str,
        channels: u32,
        [from, size]: [[u32; 2]; 2],
        [src, dst]: [u32; 2],
    ) -> Option<()> {
        let vectors = self.offsets(&format!("{name}.weight"), channels as usize)?;
        let s = Step {
            size,
            from,
            groups_in: channels / 4,
            weights: vectors / 4,
            offsets: self.offsets(&format!("{name}.bias"), channels as usize)?,
            src,
            dst,
            ..Step::default()
        };
        self.steps.push((Kind::Norm, s));
        Some(())
    }

    /// A layer for each token by itself whose weights have no name. `scale` names
    /// numbers that its results are multiplied by.
    pub fn linear(
        &mut self,
        bias: &str,
        scale: Option<&str>,
        size: [u32; 2],
        [from, to]: [u32; 2],
        places: [u32; 2],
    ) -> Option<()> {
        let w = numbers(self.nameless.next()?);
        let (from, to) = (from as usize, to as usize);
        let mut offsets = self.named(bias, to)?;
        if w.len() != from * to {
            return None;
        }
        let scale = match scale {
            Some(name) => self.named(name, to)?,
            None => vec![1.0; to],
        };
        offsets.iter_mut().zip(&scale).for_each(|(o, s)| *o *= s);
        let weights = self.blocks(to, from, 1, |o, i, _| w[i * to + o] * scale[o]);
        let offsets = self.vectors(&offsets);
        let s = Self::layer(size, size, [from, to], [weights, offsets], places);
        self.steps.push((Kind::Linear, s));
        Some(())
    }

    /// The same with weights that have a name.
    pub fn named_linear(
        &mut self,
        name: &str,
        size: [u32; 2],
        channels: [u32; 2],
        places: [u32; 2],
    ) -> Option<()> {
        self.taps(Kind::Linear, name, [size; 2], channels, 1, places)
    }

    /// The same, with results that are spread over heads with room to spare.
    pub fn linear_to_heads(
        &mut self,
        name: &str,
        pad: Pad,
        size: [u32; 2],
        [from, to]: [u32; 2],
        places: [u32; 2],
    ) -> Option<()> {
        let (from, room) = (from as usize, pad.all(to) as usize);
        let w = self.named(&format!("{name}.weight"), from * to as usize)?;
        let b = self.named(&format!("{name}.bias"), to as usize)?;
        let weights = self.blocks(room, from, 1, |o, i, _| {
            pad.channel(o).map_or(0.0, |o| w[o * from + i])
        });
        let b: Vec<f32> = (0..room)
            .map(|o| pad.channel(o).map_or(0.0, |o| b[o]))
            .collect();
        let offsets = self.vectors(&b);
        let s = Self::layer(size, size, [from, room], [weights, offsets], places);
        self.steps.push((Kind::Linear, s));
        Some(())
    }

    /// The other way round.
    pub fn linear_from_heads(
        &mut self,
        name: &str,
        pad: Pad,
        size: [u32; 2],
        [from, to]: [u32; 2],
        places: [u32; 2],
    ) -> Option<()> {
        let (room, from, to) = (pad.all(from) as usize, from as usize, to as usize);
        let w = self.named(&format!("{name}.weight"), from * to)?;
        let weights = self.blocks(to, room, 1, |o, i, _| {
            pad.channel(i).map_or(0.0, |i| w[o * from + i])
        });
        let offsets = self.offsets(&format!("{name}.bias"), to)?;
        let s = Self::layer(size, size, [room, to], [weights, offsets], places);
        self.steps.push((Kind::Linear, s));
        Some(())
    }

    /// The same, with results that are multiplied by named numbers.
    pub fn scaled_linear(
        &mut self,
        name: &str,
        scale: &str,
        size: [u32; 2],
        [from, to]: [u32; 2],
        places: [u32; 2],
    ) -> Option<()> {
        let (from, to) = (from as usize, to as usize);
        let scale = self.named(scale, to)?;
        let w = self.named(&format!("{name}.weight"), from * to)?;
        let mut offsets = self.named(&format!("{name}.bias"), to)?;
        offsets.iter_mut().zip(&scale).for_each(|(o, s)| *o *= s);
        let weights = self.blocks(to, from, 1, |o, i, _| w[o * from + i] * scale[o]);
        let offsets = self.vectors(&offsets);
        let s = Self::layer(size, size, [from, to], [weights, offsets], places);
        self.steps.push((Kind::Linear, s));
        Some(())
    }

    /// A layer that looks at 7×7 places around each, every channel by itself.
    pub fn around_each(
        &mut self,
        name: &str,
        size: [u32; 2],
        channels: u32,
        places: [u32; 2],
    ) -> Option<()> {
        const TAPS: usize = 49;
        let count = channels as usize;
        let w = self.named(&format!("{name}.weight"), count * TAPS)?;
        // Four channels together, tap by tap.
        let w: Vec<f32> = (0..w.len())
            .map(|i| w[(i / (4 * TAPS) * 4 + i % 4) * TAPS + i / 4 % TAPS])
            .collect();
        let weights = self.vectors(&w) / 4;
        let offsets = self.offsets(&format!("{name}.bias"), count)?;
        let s = Self::layer(size, size, [count; 2], [weights, offsets], places);
        self.steps.push((Kind::AroundEach, s));
        Some(())
    }

    /// A layer that looks at 3×3 places around every `stride`th.
    pub fn conv(
        &mut self,
        name: &str,
        stride: u32,
        from: u32,
        channels: [u32; 2],
        places: [u32; 2],
    ) -> Option<()> {
        let grids = [[from; 2], [from.div_ceil(stride); 2]];
        self.taps(Kind::Conv, name, grids, channels, 3, places)?;
        self.last().queries = stride;
        Some(())
    }

    /// A layer that makes `side`² places of each.
    pub fn enlarge(
        &mut self,
        name: &str,
        side: u32,
        from: u32,
        channels: [u32; 2],
        places: [u32; 2],
    ) -> Option<()> {
        let grids = [[from; 2], [from * side; 2]];
        self.taps(Kind::Enlarge, name, grids, channels, side, places)
    }

    pub fn stretch(&mut self, [from, to]: [u32; 2], channels: u32, [src, dst]: [u32; 2]) {
        let s = Step {
            size: [to; 2],
            from: [from; 2],
            groups_out: channels / 4,
            src,
            dst,
            ..Step::default()
        };
        self.steps.push((Kind::Stretch, s));
    }

    fn taps(
        &mut self,
        kind: Kind,
        name: &str,
        [from_grid, size]: [[u32; 2]; 2],
        [from, to]: [u32; 2],
        side: u32,
        places: [u32; 2],
    ) -> Option<()> {
        let (from, to, taps) = (from as usize, to as usize, (side * side) as usize);
        let w = self.named(&format!("{name}.weight"), from * to * taps)?;
        let weights = self.blocks(to, from, taps, |o, i, tap| {
            // Layers that enlarge list their inputs first.
            let pair = match kind {
                Kind::Enlarge => i * to + o,
                _ => o * from + i,
            };
            w[pair * taps + tap]
        });
        // Some layers add nothing.
        let bias = format!("{name}.bias");
        let offsets = match self.named.contains_key(bias.as_str()) {
            true => self.offsets(&bias, to)?,
            false => self.vectors(&vec![0.0; to]),
        };
        let mut s = Self::layer(size, from_grid, [from, to], [weights, offsets], places);
        s.keys = side;
        self.steps.push((kind, s));
        Some(())
    }

    fn layer(
        size: [u32; 2],
        from_grid: [u32; 2],
        [from, to]: [usize; 2],
        [weights, offsets]: [u32; 2],
        [src, dst]: [u32; 2],
    ) -> Step {
        Step {
            size,
            from: from_grid,
            groups_in: from.div_ceil(4) as u32,
            groups_out: to.div_ceil(4) as u32,
            weights,
            offsets,
            src,
            dst,
            plus: NOTHING,
            ..Step::default()
        }
    }

    pub fn named(&self, name: &str, count: usize) -> Option<Vec<f32>> {
        let data = numbers(self.named.get(name)?);
        (data.len() == count).then_some(data)
    }

    /// Append named numbers, and return the first group of four.
    pub fn offsets(&mut self, name: &str, count: usize) -> Option<u32> {
        let v = self.named(name, count)?;
        Some(self.vectors(&v))
    }

    pub fn vectors(&mut self, v: &[f32]) -> u32 {
        let at = self.weights.len() / 4;
        self.weights.extend(v);
        // Blocks of 4×4 start at whole blocks.
        self.weights
            .resize(self.weights.len().next_multiple_of(16), 0.0);
        at as u32
    }

    /// Append weights as blocks that take four inputs to four outputs, and return
    /// the first block.
    pub fn blocks(
        &mut self,
        to: usize,
        from: usize,
        taps: usize,
        weight: impl Fn(usize, usize, usize) -> f32 + Sync,
    ) -> u32 {
        let at = self.weights.len() / 16;
        let row = from.div_ceil(4) * taps * 16;
        self.weights.resize(at * 16 + to.div_ceil(4) * row, 0.0);
        let rows = self.weights[at * 16..].par_chunks_mut(row);
        rows.enumerate().for_each(|(group, row)| {
            for (n, w) in row.iter_mut().enumerate() {
                let (block, k) = (n / 16, n % 16);
                let (o, i) = (group * 4 + k % 4, block / taps * 4 + k / 4);
                if i < from && o < to {
                    *w = weight(o, i, block % taps);
                }
            }
        });
        at as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Half precision takes the way of matrix units if there are some, and single
    /// precision the other.
    #[test]
    fn matrix_units_do_the_same() {
        let Ok(ctx) = Context::headless() else {
            return;
        };
        let wave = |i: usize, rate: f32| (i as f32 * rate).sin() * (i as f32 * 0.0137).cos();
        // One whole grid of keys and four single ones.
        let (queries, keys) = (4096, 4096 + 16);
        let (q, k, v) = (0, queries * 64, (queries + keys) * 64);
        let count = v + keys * 64;
        let fits = count + 4;
        let found_in = fits + queries * queries / 4;
        let parts = 2 * PARTS;
        let dst = found_in + queries * parts * PART;
        let total = dst + queries * 64;
        let mut input: Vec<[f32; 4]> = (0..count as usize)
            .map(|i| std::array::from_fn(|c| wave(i * 4 + c, 0.731) * 1.5))
            .collect();
        input.push([1.0, 4.0, 0.0, 0.0]);
        let s = Step {
            size: [64; 2],
            src: q,
            plus: k,
            scores: found_in,
            offsets: count,
            head: fits,
            groups_in: 64,
            groups_out: 64,
            together: parts,
            dst,
            ..Step::default()
        };
        let mut steps = Vec::new();
        for count in 0..2 {
            steps.push((Kind::Weigh, Step { count, ..s }));
            let plus = v;
            steps.push((Kind::Collect, Step { count, plus, ..s }));
        }
        steps.push((Kind::Blend, s));
        let run = |numbers, range| {
            let m =
                Machine::new(&ctx, numbers, (vec![0.0; 16], steps.clone()), 256, total).unwrap();
            m.run(&[(0, &input)], range).unwrap()
        };
        let of = |numbers| run(numbers, dst..total);
        let (a, b) = (of(Numbers::of(&ctx.device)), of(Numbers::Single));
        let far = a.iter().zip(&b).map(|(a, b)| (a[0] - b[0]).abs());
        let far = far.fold(0.0, f32::max);
        assert!(far < 0.01, "{far}");
    }
}
