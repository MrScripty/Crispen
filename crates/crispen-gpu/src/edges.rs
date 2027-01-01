//! Runs the network for hair and other fine edges, which
//! [`crispen_core::engine::edges`] describes.

use bytemuck::{Pod, Zeroable};
use crispen_core::engine::edges::{self, INPUTS, LIMITS, MIDDLE, STEP, Tile, layers};

use crate::context::{Context, GpuError};
use crate::network::Numbers;
use crate::trouble::DeviceExt as _;
use crate::unet::{Kind, Plan, Slot, Unet};

/// Matches `Ends` in `edges.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ends {
    size: [u32; 2],
    corner: [u32; 2],
    tile: [u32; 2],
    first: [u32; 2],
    end: [u32; 2],
    input: u32,
    output: u32,
    middle: f32,
    offset: f32,
    limits: [f32; 2],
}

/// Entry points of `edges.wgsl` with the bindings that each uses.
const ENDS: [(&str, &[u32]); 3] = [
    ("keep", &[0, 2, 4]),
    ("fill", &[0, 1, 2, 3, 5]),
    ("finish_edges", &[0, 2, 3, 4]),
];

const KEEP: usize = 0;
const FILL: usize = 1;
const FINISH: usize = 2;

pub(crate) struct EdgeNetwork {
    unet: Unet,
    input: Slot,
    output: Slot,
    ends: [wgpu::ComputePipeline; 3],
}

/// Lay out the layers. Returns where the input and the result are.
fn build(plan: &mut Plan) -> (Slot, Slot) {
    let (input, output) = (plan.slot(0, INPUTS), plan.slot(0, 8));
    let levels = STEP.ilog2() as usize + 1;
    let channels = |level| {
        let at = layers().iter().find(|l| l.level == level);
        at.expect("every size has layers").to
    };
    let slots: Vec<_> = (0..levels)
        .map(|l| [(); 3].map(|()| plan.slot(l, channels(l))))
        .collect();
    // What a level keeps lies in its first place, the others take turns.
    let mut now = input;
    let mut turn = 0;
    let mut kept = Vec::new();
    let last = layers().len() - 1;
    for (i, layer) in layers().iter().enumerate() {
        let [keep, a, b] = slots[layer.level];
        let next = &layers()[(i + 1).min(last)];
        let to = if i == last {
            output
        } else if next.kind == edges::Kind::Shrink {
            kept.push(keep);
            keep
        } else {
            turn ^= 1;
            [a, b][turn]
        };
        let kind = match layer.kind {
            edges::Kind::Same if i == last => Kind::Last,
            edges::Kind::Same => Kind::Same,
            edges::Kind::Shrink => Kind::Shrink,
            edges::Kind::Enlarge => Kind::Enlarge,
        };
        plan.layer(kind, [layer.from, layer.to], now, to, |from, to, tap| {
            layer.weight(from, to, tap)
        });
        if i < last {
            let step = plan.offsets(&layer.offsets);
            step.cut = layer.cut;
            if kind == Kind::Enlarge {
                step.plus = kept.pop();
            }
        }
        now = to;
    }
    plan.end();
    (input, output)
}

impl EdgeNetwork {
    pub fn new(ctx: &Context) -> Result<Self, GpuError> {
        Self::with_numbers(ctx, Numbers::of(&ctx.device))
    }

    fn with_numbers(ctx: &Context, numbers: Numbers) -> Result<Self, GpuError> {
        let mut slots = None;
        let unet = Unet::new(ctx, numbers, |p| slots = Some(build(p)))?;
        let (input, output) = slots.expect("just built");
        let source = [&unet.place(), include_str!("../shaders/edges.wgsl")].concat();
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("edges"),
                source: wgpu::ShaderSource::Wgsl(numbers.shader(&source).into()),
            });
        let ends = ENDS.map(|(name, _)| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
        });
        Ok(Self {
            unet,
            input,
            output,
            ends,
        })
    }

    /// Hand in the work for a finer matte. Outside the tiles it stays as it is.
    pub fn run(
        &self,
        ctx: &Context,
        tiles: &[Tile],
        [picture, within, matte]: [&wgpu::TextureView; 3],
        to: &wgpu::TextureView,
        size: [u32; 2],
    ) -> Result<(), GpuError> {
        let step = |i: usize, ends: &Ends, values: Option<&wgpu::Buffer>| {
            use wgpu::BindingResource::TextureView;
            let ends_buffer = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("edges"),
                    contents: bytemuck::bytes_of(ends),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let all = [
                Some(ends_buffer.as_entire_binding()),
                Some(TextureView(picture)),
                Some(TextureView(matte)),
                values.map(|v| v.as_entire_binding()),
                Some(TextureView(to)),
                Some(TextureView(within)),
            ];
            let entries = all.into_iter().zip(0..);
            let entries =
                entries
                    .filter(|(_, b)| ENDS[i].1.contains(b))
                    .filter_map(|(resource, binding)| {
                        let resource = resource?;
                        Some(wgpu::BindGroupEntry { binding, resource })
                    });
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("edges"),
                layout: &self.ends[i].get_bind_group_layout(0),
                entries: &entries.collect::<Vec<_>>(),
            });
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.ends[i]);
            pass.set_bind_group(0, &group, &[]);
            let [x, y] = ends.tile.map(|n| n.div_ceil(8));
            pass.dispatch_workgroups(x, y, 1);
            drop(pass);
            ctx.queue.submit([encoder.finish()]);
        };
        let whole = Ends {
            size,
            tile: size,
            ..Zeroable::zeroed()
        };
        step(KEEP, &whole, None);
        for Tile { column, row } in tiles {
            let tile = [column.size, row.size];
            let both = |x: usize, y: usize| [x as u32, y as u32];
            let ends = Ends {
                size,
                corner: both(column.start, row.start),
                tile: both(column.size, row.size),
                first: both(column.keep.start, row.keep.start),
                end: both(column.keep.end, row.keep.end),
                input: self.unet.start(self.input, tile) as u32,
                output: self.unet.start(self.output, tile) as u32,
                middle: MIDDLE,
                offset: layers().last().expect("there are layers").offsets[0],
                limits: LIMITS,
            };
            self.unet.with_values(tile, |values| {
                step(FILL, &ends, Some(&values.buffer));
                self.unet.run(0, values, false)?;
                step(FINISH, &ends, Some(&values.buffer));
                Ok(())
            })?;
        }
        Ok(())
    }
}
