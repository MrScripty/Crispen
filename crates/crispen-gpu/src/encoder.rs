//! The image encoder of SAM 2.1 (small): what the network that outlines objects
//! makes of a picture before anyone points at something in it. It takes nearly
//! all of the time, and there is a lot less of it on the GPU.
//!
//! The network is Hiera, a transformer in four stages. Each has half the grid
//! and twice the channels of the one before.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt as _;

use crate::context::{Context, GpuError};
use crate::network::{Numbers, tensors};

/// Rows and columns of the picture that it looks at.
pub const PICTURE_SIDE: usize = 1024;

/// Rows and columns of tokens, channels and blocks of the stages.
const STAGES: [(u32, u32, u32); 4] = [(256, 96, 1), (128, 192, 2), (64, 384, 11), (32, 768, 2)];
/// Sides of the squares that tokens look around in, by stage.
const SQUARES: [u32; 4] = [8, 4, 14, 7];
/// Blocks whose tokens look at the whole picture.
const EVERYWHERE: [u32; 3] = [7, 10, 13];
/// Channels of each head.
const HEAD: u32 = 96;
/// Channels and sides of the three results, finest first.
const RESULTS: [(usize, usize); 3] = [(32, 256), (64, 128), (256, 64)];

/// Places for values, in groups of four channels.
const TOKENS: u32 = 0;
const NEXT: u32 = 256 * 256 * 24;
const WORK: u32 = NEXT + 256 * 256 * 24;
/// Scores of a head over the whole grid, behind its queries, keys and values.
const SCORES: u32 = WORK + 64 * 64 * 288;
const RESULT: u32 = WORK + 256 * 256 * 144;
const TOTAL: u32 = RESULT + 256 * 256 * 8 + 128 * 128 * 16 + 64 * 64 * 64;

const NOTHING: u32 = u32::MAX;
/// Work handed to the GPU at once, so that the system stays responsive.
const STEPS_AT_ONCE: usize = 12;

/// Matches `Step` in `encoder.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Step {
    size: [u32; 2],
    from: [u32; 2],
    groups_in: u32,
    groups_out: u32,
    weights: u32,
    offsets: u32,
    src: u32,
    dst: u32,
    plus: u32,
    special: u32,
    heads: u32,
    queries: u32,
    keys: u32,
    scores: u32,
}

#[derive(Clone, Copy)]
enum Kind {
    Patches,
    Norm,
    Linear,
    Pool,
    Attend,
    Score,
    Weigh,
    Gather,
    Join,
}

const ENTRIES: [&str; 9] = [
    "patches", "norm", "linear", "pool", "attend", "score", "weigh", "gather", "join",
];

/// Workgroups along the three axes.
fn groups(kind: Kind, s: &Step) -> [u32; 3] {
    let [w, h] = s.size.map(|n| n.div_ceil(8));
    let four = s.from[0] * s.from[1] / 4;
    match kind {
        Kind::Patches | Kind::Pool | Kind::Join => [w, h, s.groups_out],
        Kind::Norm => [w, h, 1],
        Kind::Linear => [
            (s.size[0] * s.size[1]).div_ceil(32),
            s.groups_out.div_ceil(8),
            1,
        ],
        Kind::Attend => [w, h, s.heads],
        Kind::Score => [four.div_ceil(8), four.div_ceil(8), 1],
        Kind::Weigh => [(four * 4).div_ceil(64), 1, 1],
        Kind::Gather => [four.div_ceil(8), (HEAD / 4).div_ceil(8), 1],
    }
}

pub struct ObjectEncoder {
    ctx: Context,
    numbers: Numbers,
    pipelines: Vec<wgpu::ComputePipeline>,
    group: wgpu::BindGroup,
    values: wgpu::Buffer,
    stride: u32,
    steps: Vec<(Kind, Step)>,
    /// One picture at a time.
    busy: Mutex<()>,
}

impl ObjectEncoder {
    /// From the encoder's ONNX file and the one with its weights. `None` if they
    /// are not of the network that this was written for, or the GPU cannot hold it.
    pub fn new(ctx: &Context, structure: &[u8], weights: &[u8]) -> Option<Self> {
        Self::with_numbers(ctx, Numbers::of(&ctx.device), structure, weights)
    }

    fn with_numbers(
        ctx: &Context,
        numbers: Numbers,
        structure: &[u8],
        weights: &[u8],
    ) -> Option<Self> {
        let device = &ctx.device;
        let bytes = u64::from(TOTAL) * numbers.group();
        let limits = device.limits();
        if bytes > u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size) {
            return None;
        }
        let list = tensors(structure, weights)?;
        let mut network = Network {
            named: list.iter().copied().collect(),
            nameless: list
                .iter()
                .filter(|(name, _)| name.starts_with("onnx::MatMul_"))
                .map(|(_, data)| *data)
                .collect::<Vec<_>>()
                .into_iter(),
            weights: Vec::new(),
            steps: Vec::new(),
        };
        network.build()?;

        let stride =
            (size_of::<Step>() as u32).next_multiple_of(limits.min_uniform_buffer_offset_alignment);
        let mut uniforms = vec![0u8; stride as usize * network.steps.len()];
        for ((_, s), to) in network
            .steps
            .iter()
            .zip(uniforms.chunks_mut(stride as usize))
        {
            to[..size_of::<Step>()].copy_from_slice(bytemuck::bytes_of(s));
        }
        let filled = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let uniforms = filled("object steps", &uniforms, wgpu::BufferUsages::UNIFORM);
        let weights = numbers.pack(&network.weights);
        let weights = filled("object weights", &weights, wgpu::BufferUsages::STORAGE);
        let values = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("object values"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("object encoder"),
            source: wgpu::ShaderSource::Wgsl(
                numbers
                    .shader(include_str!("../shaders/encoder.wgsl"))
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
            label: Some("object encoder"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform, true),
                entry(1, storage(true), false),
                entry(2, storage(false), false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("object encoder"),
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
            label: Some("object encoder"),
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
        Some(Self {
            ctx: ctx.clone(),
            numbers,
            pipelines: ENTRIES.map(pipeline).into(),
            group,
            values,
            stride,
            steps: network.steps,
            busy: Mutex::new(()),
        })
    }

    /// Study a picture of [`PICTURE_SIDE`]² pixels, scaled as the network expects.
    /// The three results follow each other, each channel by channel.
    pub fn run(&self, picture: &[[f32; 4]]) -> Result<Vec<f32>, GpuError> {
        if picture.len() != PICTURE_SIDE * PICTURE_SIDE {
            return Err(GpuError::BadPixels);
        }
        let Context { device, queue, .. } = &self.ctx;
        let _alone = self.busy.lock().unwrap_or_else(PoisonError::into_inner);
        let start = u64::from(WORK) * self.numbers.group();
        queue.write_buffer(
            &self.values,
            start,
            &self.numbers.pack(picture.as_flattened()),
        );
        for (n, steps) in self.steps.chunks(STEPS_AT_ONCE).enumerate() {
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for (i, (kind, s)) in steps.iter().enumerate() {
                let offset = (n * STEPS_AT_ONCE + i) as u32 * self.stride;
                pass.set_pipeline(&self.pipelines[*kind as usize]);
                pass.set_bind_group(0, &self.group, &[offset]);
                let [x, y, z] = groups(*kind, s);
                pass.dispatch_workgroups(x, y, z);
            }
            drop(pass);
            queue.submit([encoder.finish()]);
        }
        let count = (TOTAL - RESULT) as usize;
        let tokens = self
            .numbers
            .read(&self.ctx, &self.values, RESULT as usize, count)?;
        let mut rest = tokens.as_flattened();
        let mut out = Vec::with_capacity(count * 4);
        for (channels, side) in RESULTS {
            let (part, after) = rest.split_at(channels * side * side);
            for c in 0..channels {
                out.extend(part.iter().skip(c).step_by(channels));
            }
            rest = after;
        }
        Ok(out)
    }
}

/// Lays the network out as steps and its weights in the order of their use.
struct Network<'a> {
    named: HashMap<&'a str, &'a [u8]>,
    /// Weights without a name of their own, in the order of their use.
    nameless: std::vec::IntoIter<&'a [u8]>,
    weights: Vec<f32>,
    steps: Vec<(Kind, Step)>,
}

fn numbers(bytes: &[u8]) -> Vec<f32> {
    bytemuck::pod_collect_to_vec(bytes)
}

impl Network<'_> {
    fn build(&mut self) -> Option<()> {
        const ENCODER: &str = "model.vision_encoder";
        let mut before = STAGES[0];
        let patch = format!("{ENCODER}.backbone.patch_embed.projection");
        let kernel = self.named(&format!("{patch}.weight"), 96 * 3 * 49)?;
        let s = Step {
            size: [256; 2],
            from: [PICTURE_SIDE as u32; 2],
            groups_out: 24,
            weights: self.blocks(96, 3, 49, |o, i, tap| kernel[(o * 3 + i) * 49 + tap]),
            offsets: self.offsets(&format!("{patch}.bias"), 96)?,
            src: WORK,
            dst: TOKENS,
            plus: self.offsets(
                "/vision_encoder/backbone/Transpose_output_0",
                256 * 256 * 96,
            )?,
            ..Step::default()
        };
        self.steps.push((Kind::Patches, s));
        let mut block = 0;
        for (stage, now) in STAGES.into_iter().enumerate() {
            for i in 0..now.2 {
                let name = format!("{ENCODER}.backbone.blocks.{block}");
                let square = match (EVERYWHERE.contains(&block), i) {
                    (true, _) => None,
                    // The first block still has the squares of the stage before.
                    (_, 0) => Some(SQUARES[stage.saturating_sub(1)]),
                    _ => Some(SQUARES[stage]),
                };
                self.block(&name, before, now, square)?;
                before = now;
                block += 1;
            }
            self.result(stage, now)?;
        }
        self.nameless.next().is_none().then_some(())
    }

    /// Attention, and two layers for each token by itself. Both are added to what
    /// went in. `square` is `None` when tokens look at the whole grid.
    fn block(
        &mut self,
        name: &str,
        (side, channels, _): (u32, u32, u32),
        (new_side, new_channels, _): (u32, u32, u32),
        square: Option<u32>,
    ) -> Option<()> {
        let shrinks = new_side != side;
        // The grid is filled up to whole squares.
        let filled = square.map_or(side, |s| side.next_multiple_of(s));
        let grid = |side: u32| [side; 2];
        self.norm(&format!("{name}.layer_norm1"), channels, side, side)?;
        if shrinks {
            let bias = format!("{name}.proj.bias");
            self.linear(&bias, grid(side), [channels, new_channels], NEXT, WORK)?;
            let s = Step {
                size: grid(new_side),
                from: grid(side),
                groups_out: new_channels / 4,
                src: WORK,
                dst: TOKENS,
                ..Step::default()
            };
            self.steps.push((Kind::Pool, s));
        }
        if filled != side {
            // Made again with a border, from what the shortcut did not need.
            let norm = self
                .steps
                .iter()
                .rposition(|(k, _)| matches!(k, Kind::Norm))?;
            if shrinks {
                // The tokens are gone by now, so this has to come first.
                let (_, mut s) = self.steps[norm];
                s.size = grid(filled);
                s.dst = NEXT + side * side * channels / 4;
                self.steps.insert(norm + 1, (Kind::Norm, s));
            } else {
                self.steps[norm].1.size = grid(filled);
            }
        }
        let normed = if shrinks && filled != side {
            NEXT + side * side * channels / 4
        } else {
            NEXT
        };
        let bias = format!("{name}.attn.qkv.bias");
        let three = [channels, new_channels * 3];
        self.linear(&bias, grid(filled), three, normed, WORK)?;
        let mut s = Step {
            size: grid(new_side),
            from: grid(filled),
            heads: new_channels / HEAD,
            src: WORK,
            dst: NEXT,
            ..Step::default()
        };
        if let Some(square) = square {
            s.special = shrinks as u32;
            s.keys = square;
            s.queries = if shrinks { square / 2 } else { square };
            self.steps.push((Kind::Attend, s));
        } else {
            s.scores = SCORES;
            for head in 0..s.heads {
                s.special = head;
                for kind in [Kind::Score, Kind::Weigh, Kind::Gather] {
                    self.steps.push((kind, s));
                }
            }
        }
        let bias = format!("{name}.attn.proj.bias");
        self.linear(&bias, grid(new_side), [new_channels; 2], NEXT, TOKENS)?;
        self.last().plus = TOKENS;

        self.norm(
            &format!("{name}.layer_norm2"),
            new_channels,
            new_side,
            new_side,
        )?;
        let wide = [new_channels, new_channels * 4];
        let bias = format!("{name}.mlp.proj_in.bias");
        self.linear(&bias, grid(new_side), wide, NEXT, WORK)?;
        self.last().special = 1;
        let bias = format!("{name}.mlp.proj_out.bias");
        self.linear(&bias, grid(new_side), [wide[1], wide[0]], WORK, TOKENS)?;
        self.last().plus = TOKENS;
        Some(())
    }

    /// What is kept of a stage.
    fn result(&mut self, stage: usize, (side, channels, _): (u32, u32, u32)) -> Option<()> {
        let neck = format!("model.vision_encoder.neck.convs.{}", 3 - stage);
        let starts = [
            RESULT,
            RESULT + 256 * 256 * 8,
            RESULT + 256 * 256 * 8 + 128 * 128 * 16,
        ];
        let dst = if stage == 2 { starts[2] } else { WORK };
        self.layer(&neck, side, [channels, 256], TOKENS, dst)?;
        if stage < 2 {
            let name = format!("model.mask_decoder.conv_s{stage}");
            let to = RESULTS[stage].0 as u32;
            self.layer(&name, side, [256, to], WORK, starts[stage])?;
        }
        if stage == 3 {
            let s = Step {
                size: [side * 2; 2],
                from: [side; 2],
                groups_out: 64,
                offsets: self.offsets("model.no_memory_embedding", 256)?,
                src: WORK,
                dst: starts[2],
                ..Step::default()
            };
            self.steps.push((Kind::Join, s));
        }
        Some(())
    }

    fn last(&mut self) -> &mut Step {
        &mut self.steps.last_mut().expect("just added").1
    }

    fn norm(&mut self, name: &str, channels: u32, side: u32, filled: u32) -> Option<()> {
        let vectors = self.offsets(&format!("{name}.weight"), channels as usize)?;
        let s = Step {
            size: [filled; 2],
            from: [side; 2],
            groups_in: channels / 4,
            weights: vectors / 4,
            offsets: self.offsets(&format!("{name}.bias"), channels as usize)?,
            src: TOKENS,
            dst: NEXT,
            ..Step::default()
        };
        self.steps.push((Kind::Norm, s));
        Some(())
    }

    /// A layer whose weights have no name.
    fn linear(
        &mut self,
        bias: &str,
        size: [u32; 2],
        [from, to]: [u32; 2],
        src: u32,
        dst: u32,
    ) -> Option<()> {
        let w = numbers(self.nameless.next()?);
        let (from, to) = (from as usize, to as usize);
        if w.len() != from * to {
            return None;
        }
        let weights = self.blocks(to, from, 1, |o, i, _| w[i * to + o]);
        self.step(bias, size, [from, to], weights, src, dst)
    }

    /// A layer whose weights list outputs first.
    fn layer(
        &mut self,
        name: &str,
        side: u32,
        [from, to]: [u32; 2],
        src: u32,
        dst: u32,
    ) -> Option<()> {
        let (from, to) = (from as usize, to as usize);
        let w = self.named(&format!("{name}.weight"), from * to)?;
        let weights = self.blocks(to, from, 1, |o, i, _| w[o * from + i]);
        let bias = format!("{name}.bias");
        self.step(&bias, [side; 2], [from, to], weights, src, dst)
    }

    fn step(
        &mut self,
        bias: &str,
        size: [u32; 2],
        [from, to]: [usize; 2],
        weights: u32,
        src: u32,
        dst: u32,
    ) -> Option<()> {
        let s = Step {
            size,
            from: size,
            groups_in: from as u32 / 4,
            groups_out: to as u32 / 4,
            weights,
            offsets: self.offsets(bias, to)?,
            src,
            dst,
            plus: NOTHING,
            ..Step::default()
        };
        self.steps.push((Kind::Linear, s));
        Some(())
    }

    fn named(&self, name: &str, count: usize) -> Option<Vec<f32>> {
        let data = numbers(self.named.get(name)?);
        (data.len() == count).then_some(data)
    }

    /// Append named numbers, and return the first group of four.
    fn offsets(&mut self, name: &str, count: usize) -> Option<u32> {
        let v = self.named(name, count)?;
        Some(self.vectors(&v))
    }

    fn vectors(&mut self, v: &[f32]) -> u32 {
        let at = self.weights.len() / 4;
        self.weights.extend(v);
        // Blocks of 4×4 start at whole blocks.
        self.weights
            .resize(self.weights.len().next_multiple_of(16), 0.0);
        at as u32
    }

    /// Append weights as blocks that take four inputs to four outputs, and return
    /// the first block.
    fn blocks(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_files_are_refused() {
        let Ok(ctx) = Context::headless() else {
            return;
        };
        assert!(ObjectEncoder::new(&ctx, &[], &[]).is_none());
        assert!(ObjectEncoder::new(&ctx, b"something else", &[]).is_none());
    }

    #[test]
    fn results_are_those_of_onnx_runtime() {
        let Some(folder) = std::env::var_os("CRISPEN_MODELS") else {
            eprintln!("skipped: CRISPEN_MODELS is not set");
            return;
        };
        let folder = std::path::Path::new(&folder).join("sam2.1_small");
        let read = |name| std::fs::read(folder.join(name)).unwrap();
        let (structure, weights) = (
            read("vision_encoder.onnx"),
            read("vision_encoder.onnx_data"),
        );
        let side = PICTURE_SIDE;
        let picture: Vec<[f32; 4]> = (0..side * side)
            .map(|i| {
                let (x, y) = (i % side, i / side);
                let (u, v) = (x as f32, y as f32);
                let check = ((x / 64 + y / 64) % 2) as f32;
                let red = (u / 37.0).sin() + 0.3 * check;
                let green = (v / 51.0).cos() * (u / 90.0).sin();
                [red, green, (u + v) / 1024.0 - 1.0, 0.0]
            })
            .collect();
        let ctx = Context::headless().unwrap();
        for numbers in [Numbers::of(&ctx.device), Numbers::Single] {
            let e = ObjectEncoder::with_numbers(&ctx, numbers, &structure, &weights).unwrap();
            assert!(matches!(e.run(&picture[1..]), Err(GpuError::BadPixels)));
            let out = e.run(&picture).unwrap();
            for (part, [channel, y, x], want) in REFERENCE {
                let start: usize = RESULTS[..part].iter().map(|(c, s)| c * s * s).sum();
                let side = RESULTS[part].1;
                let got = out[start + (channel * side + y) * side + x];
                assert!(
                    (got - want).abs() < 0.015,
                    "{part} {channel} {y} {x}: {got} {want}"
                );
            }
        }
    }

    /// Result, then channel, row and column in it.
    const REFERENCE: [(usize, [usize; 3], f32); 9] = [
        (0, [0, 0, 0], 0.02183),
        (0, [31, 255, 255], 0.11841),
        (0, [17, 85, 128], 0.09646),
        (1, [0, 0, 0], 0.10342),
        (1, [63, 127, 127], 0.03328),
        (1, [33, 42, 64], 0.03061),
        (2, [0, 0, 0], -0.18941),
        (2, [255, 63, 63], -1.10727),
        (2, [129, 21, 32], 0.53727),
    ];
}
