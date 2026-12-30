//! ProRes on the GPU. A frame's slices do not depend on each other, so all are
//! coded at once.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use crispen_core::prores::{self, FrameLayout, HEADER, SCAN, STEPS};

use crate::staging::Staging;
use crate::trouble::DeviceExt as _;

/// Matches `Frame` in `prores.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    size: [u32; 4],
    kind: [u32; 4],
    at: [u32; 4],
}

/// Added before a level is cut to a whole number. Less than a half, since small
/// levels cost more to code than they add.
const ROUNDING: f32 = 0.46;

/// Step sizes measured before all of them are.
const WINDOW: u32 = 4;

/// Invocations in a group.
const GROUP: u32 = 64;

pub(crate) struct ProRes {
    layout: wgpu::BindGroupLayout,
    read_parts: wgpu::ComputePipeline,
    draw_blocks: wgpu::ComputePipeline,
    encode_layout: wgpu::BindGroupLayout,
    again_layout: wgpu::BindGroupLayout,
    transform_blocks: wgpu::ComputePipeline,
    measure_parts: wgpu::ComputePipeline,
    choose_step: wgpu::ComputePipeline,
    write_parts: wgpu::ComputePipeline,
    /// The step size of the last frame. It only decides what is tried first.
    step: Arc<AtomicU32>,
    dividers: wgpu::Buffer,
}

/// What a pass of the encoder runs over.
enum Work {
    Groups(u32, u32),
    Choose,
    /// As many groups as the choice asked for.
    Again,
}

impl ProRes {
    pub fn new(device: &wgpu::Device) -> Self {
        let scan: Vec<String> = SCAN
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| format!("{}u", u32::from_le_bytes(*b)))
            .collect();
        let source = [
            &format!(
                "const STEPS = {}u;\nconst HEADER = {HEADER}u;\n",
                STEPS.len()
            ),
            &format!("const WINDOW = {WINDOW}u;\n"),
            &format!("const ROUNDING = {ROUNDING:?};\n"),
            include_str!("../shaders/prores.wgsl"),
            include_str!("../shaders/prores_encode.wgsl"),
        ]
        .concat()
        .replace("SCAN_WORDS", &scan.join(","));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prores"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let bind_group_layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("prores"),
                entries,
            })
        };
        let uniform = entry(0, wgpu::BufferBindingType::Uniform);
        let layout = bind_group_layout(&[
            uniform,
            entry(1, storage(true)),
            entry(2, storage(false)),
            entry(3, storage(false)),
        ]);
        let encode_layout = bind_group_layout(&[
            uniform,
            entry(4, storage(true)),
            entry(5, storage(false)),
            entry(6, storage(true)),
            entry(7, storage(false)),
            entry(8, storage(false)),
            entry(9, storage(false)),
        ]);
        let again_layout = bind_group_layout(&[entry(0, storage(false))]);
        let pipeline = |name, groups: &[&wgpu::BindGroupLayout]| {
            let groups: Vec<_> = groups.iter().copied().map(Some).collect();
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("prores"),
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        // Coefficients are kept times 16; a level is worth `weight * scale / 8`.
        let mut dividers = Vec::new();
        for (step, (_, scale)) in STEPS.iter().enumerate() {
            let weights = prores::weights(step);
            let of = |i: &u8| 0.5 / (weights[*i as usize] as f32 * *scale as f32);
            dividers.extend(SCAN.iter().map(of));
        }
        dividers.extend(STEPS.iter().map(|(_, scale)| *scale as f32));
        Self {
            read_parts: pipeline("read_parts", &[&layout]),
            draw_blocks: pipeline("draw_blocks", &[&layout]),
            transform_blocks: pipeline("transform_blocks", &[&encode_layout]),
            measure_parts: pipeline("measure_parts", &[&encode_layout]),
            choose_step: pipeline("choose_step", &[&encode_layout, &again_layout]),
            write_parts: pipeline("write_parts", &[&encode_layout]),
            step: Arc::default(),
            again_layout,
            dividers: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("prores dividers"),
                contents: bytemuck::cast_slice(&dividers),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            encode_layout,
            layout,
        }
    }

    /// Decode a frame into planes of 16-bit samples with this many bits in use, and
    /// tell whether one of alpha follows, which uses all 16. `None` when the frame is of a kind that is left to FFmpeg.
    pub fn decode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        staging: &Staging,
        frame: &[u8],
        depth: u32,
    ) -> Option<([u32; 2], bool, wgpu::Buffer)> {
        let l = FrameLayout::parse(frame)?;
        let kinds = if l.alpha > 0 { 4 } else { 3 };
        // Every row of every plane has to fill whole words.
        let words = if l.full_chroma { 2 } else { 4 };
        if !l.width.is_multiple_of(words) {
            return None;
        }
        let [across, down] = l.macroblocks();
        let chroma_blocks = if l.full_chroma { 4 } else { 2 };
        let macroblocks = across * down;
        let blocks = macroblocks * (4 + 2 * chroma_blocks);
        let chroma_width = l.width * chroma_blocks / 4;
        let alpha_width = if l.alpha > 0 { l.width } else { 0 };
        let samples = (l.width + 2 * chroma_width + alpha_width) * l.height;
        let (levels_size, planes_size) = (blocks as u64 * 128, samples as u64 * 2);

        let mut words: Vec<u32> = l.weights.iter().flatten().map(|w| *w as u32).collect();
        let parts = words.len() as u32;
        for p in l.parts.iter().flat_map(|p| &p[..kinds]) {
            words.extend([p.start, p.len, p.first, p.macroblocks]);
        }
        let scales = words.len() as u32;
        for (part, scale) in l.parts.iter().zip(&l.scales) {
            words.extend((0..part[0].macroblocks).map(|_| *scale as u32));
        }
        let code = words.len() as u32;
        let head = words.len() * 4;
        // Lengths differ a little from frame to frame, and buffers of equal size
        // are used again.
        let size = (head + frame.len()).next_multiple_of(1 << 20) as u64;
        let limits = device.limits();
        let limit = limits.max_storage_buffer_binding_size;
        let part_count = (l.parts.len() * kinds) as u32;
        let groups = [part_count, blocks].map(|n| n.div_ceil(GROUP));
        if [levels_size, planes_size, size].iter().any(|s| *s > limit)
            || groups[1] > limits.max_compute_workgroups_per_dimension
        {
            return None;
        }

        let [data, levels, planes] =
            [size, levels_size, planes_size].map(|size| staging.work(size));
        staging.fill_buffer(&data, |mut b| {
            b.slice(..head)
                .copy_from_slice(bytemuck::cast_slice(&words));
            b.slice(head..head + frame.len()).copy_from_slice(frame);
            b.slice(head + frame.len()..).fill(0);
        });
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prores"),
            contents: bytemuck::bytes_of(&Uniform {
                size: [l.width, l.height, across, down],
                kind: [chroma_blocks, depth, part_count, blocks],
                at: [parts, scales, code, l.alpha],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let entries = [&uniform, &data, &levels, &planes];
        let entries: [_; 4] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: entries[i].as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prores"),
            layout: &self.layout,
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&levels, 0, None);
        for (pipeline, groups) in [&self.read_parts, &self.draw_blocks]
            .into_iter()
            .zip(groups)
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        queue.submit([encoder.finish()]);
        staging.reuse(data);
        staging.reuse(levels);
        Some(([l.width, l.height], l.alpha > 0, planes))
    }

    /// Where to store the step size a frame got, so later ones start there.
    pub fn last_step(&self) -> Arc<AtomicU32> {
        self.step.clone()
    }

    /// Encode planes of 16-bit samples with `depth` bits in use: 4:4:4 and alpha of 16
    /// bits if they are `clear`, and else 4:2:2. The first
    /// words of the result hold the step size and length instead of the header.
    /// `None` when the picture is too large for the card.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        staging: &Staging,
        planes: &wgpu::Buffer,
        [width, height]: [u32; 2],
        depth: u32,
        clear: bool,
    ) -> Option<wgpu::Buffer> {
        let macroblocks = [width, height].map(|v| v.div_ceil(16));
        let (chroma_blocks, kinds, alpha) = if clear { (4, 4, 16) } else { (2, 3, 0) };
        let blocks = macroblocks[0] * macroblocks[1] * (4 + 2 * chroma_blocks);
        let slices = prores::slice_count(macroblocks);
        let parts = slices * kinds;
        let budget = prores::budget(macroblocks, clear);
        let most = match clear {
            true => budget as u64 + prores::most_alpha(macroblocks) as u64,
            false => budget as u64,
        };
        let steps = STEPS.len() as u32;
        let words = [
            blocks as u64 * 32,
            (parts * steps) as u64,
            ((1 + macroblocks[1]) * steps + macroblocks[1]) as u64,
            most.div_ceil(4),
        ];
        let limits = device.limits();
        if words
            .iter()
            .any(|w| *w * 4 > limits.max_storage_buffer_binding_size)
            || blocks.div_ceil(GROUP) > limits.max_compute_workgroups_per_dimension
        {
            return None;
        }
        let last = self.step.load(Ordering::Relaxed);
        let first = last.saturating_sub(1).min(steps - WINDOW);
        let [coefs, sizes, sums, code] = words.map(|words| staging.work(words * 4));
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prores"),
            contents: bytemuck::bytes_of(&Uniform {
                size: [width, height, macroblocks[0], macroblocks[1]],
                kind: [chroma_blocks, depth, parts, blocks],
                at: [budget, first, 0, alpha],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let entries = [
            (0, &uniform),
            (4, planes),
            (5, &coefs),
            (6, &self.dividers),
            (7, &sizes),
            (8, &sums),
            (9, &code),
        ]
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prores"),
            layout: &self.encode_layout,
            entries: &entries,
        });
        let again = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prores second measurement"),
            size: 12,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let again_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prores"),
            layout: &self.again_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: again.as_entire_binding(),
            }],
        });
        let parts = parts.div_ceil(GROUP);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&sums, 0, None);
        encoder.clear_buffer(&code, 0, None);
        let mut run = |pipeline, work: Work| {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            match work {
                Work::Groups(x, y) => pass.dispatch_workgroups(x, y, 1),
                Work::Again => pass.dispatch_workgroups_indirect(&again, 0),
                Work::Choose => {
                    pass.set_bind_group(1, &again_group, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
        };
        run(
            &self.transform_blocks,
            Work::Groups(blocks.div_ceil(GROUP), 1),
        );
        run(&self.measure_parts, Work::Groups(parts, WINDOW));
        run(&self.choose_step, Work::Choose);
        run(&self.measure_parts, Work::Again);
        run(&self.choose_step, Work::Choose);
        run(&self.write_parts, Work::Groups(parts, 1));
        queue.submit([encoder.finish()]);
        for buffer in [coefs, sizes, sums] {
            staging.reuse(buffer);
        }
        Some(code)
    }
}
