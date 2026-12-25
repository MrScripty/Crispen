//! Runs neural networks that study pictures, layer by layer, and lays out their
//! weights. `shaders/layers.wgsl` holds the layers.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt as _;

use crate::context::{Context, GpuError};
use crate::network::{Numbers, tensors};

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
    pub scores: u32,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Patches,
    Norm,
    Linear,
    Pool,
    Attend,
    Score,
    Weigh,
    Gather,
    Join,
    Conv,
    Enlarge,
    Stretch,
}

const ENTRIES: [&str; 12] = [
    "patches", "norm", "linear", "pool", "attend", "score", "weigh", "gather", "join", "conv",
    "enlarge", "stretch",
];

/// Workgroups along the three axes.
fn groups(kind: Kind, s: &Step, head: u32) -> [u32; 3] {
    let [w, h] = s.size.map(|n| n.div_ceil(8));
    let four = s.from[0] * s.from[1] / 4;
    match kind {
        Kind::Patches | Kind::Pool | Kind::Join | Kind::Conv | Kind::Enlarge | Kind::Stretch => {
            [w, h, s.groups_out]
        }
        Kind::Norm => [w, h, 1],
        Kind::Linear => [
            (s.size[0] * s.size[1]).div_ceil(32),
            s.groups_out.div_ceil(8),
            1,
        ],
        Kind::Attend => [w, h, s.heads],
        Kind::Score => [four.div_ceil(8), four.div_ceil(8), 1],
        Kind::Weigh => [(four * 4).div_ceil(64), 1, 1],
        Kind::Gather => [four.div_ceil(8), (head / 4).div_ceil(8), 1],
    }
}

/// A network on the GPU, ready to run.
pub(crate) struct Machine {
    ctx: Context,
    numbers: Numbers,
    pipelines: Vec<wgpu::ComputePipeline>,
    group: wgpu::BindGroup,
    values: wgpu::Buffer,
    stride: u32,
    steps: Vec<(Kind, Step)>,
    /// Channels of each head.
    head: u32,
    /// One picture at a time.
    busy: Mutex<()>,
}

impl Machine {
    /// Whether there is room for this many groups of values.
    pub fn fits(ctx: &Context, numbers: Numbers, values: u32) -> bool {
        let limits = ctx.device.limits();
        let most = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        u64::from(values) * numbers.group() <= most
    }

    pub fn new(
        ctx: &Context,
        numbers: Numbers,
        (weights, steps): (Vec<f32>, Vec<(Kind, Step)>),
        head: u32,
        values: u32,
    ) -> Self {
        let device = &ctx.device;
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
        let source = format!(
            "const HEAD: u32 = {}u;\nconst SCALE: f32 = {:?};\n{}",
            head / 4,
            1.0 / (head as f32).sqrt(),
            include_str!("../shaders/layers.wgsl")
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("network"),
            source: wgpu::ShaderSource::Wgsl(numbers.shader(&source).into()),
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
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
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
        Self {
            ctx: ctx.clone(),
            numbers,
            pipelines: ENTRIES.map(pipeline).into(),
            group,
            values,
            stride,
            steps,
            head,
            busy: Mutex::new(()),
        }
    }

    /// Put values in their places, run all steps, and return a range of the values.
    pub fn run(
        &self,
        inputs: &[(u32, &[[f32; 4]])],
        result: Range<u32>,
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        let Context { device, queue, .. } = &self.ctx;
        let _alone = self.busy.lock().unwrap_or_else(PoisonError::into_inner);
        for (at, values) in inputs {
            let start = u64::from(*at) * self.numbers.group();
            let bytes = self.numbers.pack(values.as_flattened());
            queue.write_buffer(&self.values, start, &bytes);
        }
        for (n, steps) in self.steps.chunks(STEPS_AT_ONCE).enumerate() {
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (i, (kind, s)) in steps.iter().enumerate() {
                let offset = (n * STEPS_AT_ONCE + i) as u32 * self.stride;
                pass.set_pipeline(&self.pipelines[*kind as usize]);
                pass.set_bind_group(0, &self.group, &[offset]);
                let [x, y, z] = groups(*kind, s, self.head);
                pass.dispatch_workgroups(x, y, z);
            }
            drop(pass);
            queue.submit([encoder.finish()]);
        }
        self.numbers
            .read(&self.ctx, &self.values, result.start as usize, result.len())
    }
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

    /// The weights and the steps, if every weight was used.
    pub fn finish(mut self) -> Option<(Vec<f32>, Vec<(Kind, Step)>)> {
        let all = self.nameless.next().is_none();
        all.then_some((self.weights, self.steps))
    }

    pub fn last(&mut self) -> &mut Step {
        &mut self.steps.last_mut().expect("just added").1
    }

    /// Tokens look at the whole grid, one head after the other.
    pub fn attention(&mut self, mut s: Step) {
        for head in 0..s.heads {
            s.special = head;
            for kind in [Kind::Score, Kind::Weigh, Kind::Gather] {
                self.steps.push((kind, s));
            }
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
        weight: impl Fn(usize, usize, usize) -> f32,
    ) -> u32 {
        let at = self.weights.len() / 16;
        for o in (0..to).step_by(4) {
            for i in (0..from).step_by(4) {
                for tap in 0..taps {
                    for k in 0..16 {
                        let (o, i) = (o + k % 4, i + k / 4);
                        let used = i < from && o < to;
                        self.weights
                            .push(if used { weight(o, i, tap) } else { 0.0 });
                    }
                }
            }
        }
        at as u32
    }
}
