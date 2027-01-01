//! Removes noise with neural networks: Crispen's own, which looks at two frames before and
//! after, and DRUNet, which is larger and sees one picture alone.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use bytemuck::{Pod, Zeroable};
use crispen_core::Image;
use crispen_core::engine::plan::DENOISE_REACH;
use crispen_core::engine::tiles::{Span, cut};
use half::f16;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::context::{Context, GpuError};
use crate::network::{Numbers, tensors};
use crate::trouble::DeviceExt as _;
use crate::unet::{Kind, Plan, Slot, Step, Unet, Values};

/// Name and SHA-256 of the file with DRUNet's weights.
const DRUNET: (&str, &str) = (
    "drunet_color.onnx",
    "2ae3ab5eb15daac2ee79be984d584b908ce7f0f60b27be87d005f728c2aa0087",
);
/// Weights of the network for video in half precision, layer after layer.
const WEIGHTS: &[u8] = include_bytes!("../data/noise.bin");

/// Graphics memory for the networks' layers.
const MEMORY: u64 = 1_200 << 20;

/// Pictures that the network for video sees, with the one to clean in the middle.
const FRAMES: usize = 2 * DENOISE_REACH as usize + 1;

#[derive(Debug, thiserror::Error)]
pub enum DenoiseError {
    #[error("AI noise reduction needs the file {} (see \"AI noise reduction\" in the README)", .0.display())]
    Missing(PathBuf),
    #[error("{} is not the expected model file", .0.display())]
    WrongFile(PathBuf),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Matches `Ends` in `denoise_ends.wgsl`.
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
    level: f32,
    lift: f32,
    frames: u32,
    rest: u32,
}

/// Entry points of `denoise_ends.wgsl` with the bindings that each uses.
const ENDS: [(&str, &[u32]); 6] = [
    ("count", &[0, 1, 11]),
    ("find_middle", &[11, 12]),
    ("settle", &[11, 12, 13]),
    ("fill", &[0, 1, 2, 3, 4, 5, 6, 7]),
    ("finish_picture", &[0, 1, 6, 10]),
    ("finish_noise", &[0, 1, 6, 10]),
];
const COUNT: usize = 0;
const FIND_MIDDLE: usize = 1;
const SETTLE: usize = 2;
const FILL: usize = 3;
const FINISH_PICTURE: usize = 4;
const FINISH_NOISE: usize = 5;

/// Like in the shader.
const BINS: u32 = 48;
const KINDS: u32 = 80;

pub struct Denoiser {
    ctx: Context,
    unet: Unet,
    input: Slot,
    output: Slot,
    fast: bool,
    /// Both sides of what the network looks at are multiples of this.
    step: usize,
    /// Large pictures are cut into tiles, so that they fit into memory. They overlap by
    /// twice this.
    margin: usize,
    /// Bytes for the layers.
    room: u64,
    lift: f32,
    /// What the network has to hear of the noise's strength. DRUNet cleans best when told
    /// of twice as much as there is, and the same strength should suit both.
    share: f32,
    /// Whether to measure how the noise depends on brightness.
    measures: bool,
    ends: Vec<wgpu::ComputePipeline>,
}

impl Denoiser {
    /// The `fast` one needs [`DENOISE_REACH`] more pictures on each side. The other
    /// reads its weights from a folder and accepts only the exact file that this was
    /// written for.
    pub fn open(ctx: &Context, folder: &Path, fast: bool) -> Result<Self, DenoiseError> {
        Self::with_numbers(ctx, folder, fast, Numbers::of(&ctx.device))
    }

    fn with_numbers(
        ctx: &Context,
        folder: &Path,
        fast: bool,
        numbers: Numbers,
    ) -> Result<Self, DenoiseError> {
        let mut slots = None;
        let unet = if fast {
            Unet::new(ctx, numbers, |p| slots = Some(ForVideo::build(p)))
        } else {
            let bytes = drunet(folder)?;
            let wrong = || DenoiseError::WrongFile(folder.join(DRUNET.0));
            let tensors = tensors(&bytes, &[]).ok_or_else(wrong)?;
            let tensors = tensors.into_iter().collect();
            Unet::new(ctx, numbers, |p| slots = Some(Drunet::build(p, tensors)))
        };
        let (unet, (input, output)) = (unet?, slots.expect("just built"));

        let watch = ctx.watch();
        let device = &ctx.device;
        let limits = device.limits();
        let room = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            .min(MEMORY);
        let source = [&unet.place(), include_str!("../shaders/denoise_ends.wgsl")].concat();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("denoise ends"),
            source: wgpu::ShaderSource::Wgsl(numbers.shader(&source).into()),
        });
        let ends = ENDS.par_iter().map(|(name, _)| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        ctx.check(watch)?;
        Ok(Self {
            ctx: ctx.clone(),
            unet,
            input,
            output,
            fast,
            step: if fast { 16 } else { 8 },
            // What lies farther away does not matter to the fast one. For the other, seams
            // differ by less than 0.0001 on average.
            margin: if fast { 40 } else { 80 },
            room,
            lift: if fast { 0.1 } else { 0.25 },
            share: if fast { 0.5 } else { 1.0 },
            measures: true,
            ends: ends.collect(),
        })
    }

    /// Remove noise with a standard deviation of `level` from code values, on average:
    /// how it depends on brightness is measured. Transparency stays as it is.
    pub fn run(&self, pictures: &[&Image], level: f32) -> Result<Image, GpuError> {
        self.run_on_images(pictures, level, self.room, false)
    }

    /// The same, but the graphics card stays free for other work in between.
    pub fn run_in_background(&self, pictures: &[&Image], level: f32) -> Result<Image, GpuError> {
        self.run_on_images(pictures, level, self.room, true)
    }

    fn run_on_images(
        &self,
        pictures: &[&Image],
        level: f32,
        room: u64,
        background: bool,
    ) -> Result<Image, GpuError> {
        let watch = self.ctx.watch();
        let first = pictures[0];
        let size = [first.width, first.height];
        let views: Vec<_> = pictures
            .iter()
            .map(|i| {
                let t = self.texture(size, wgpu::TextureUsages::TEXTURE_BINDING);
                self.ctx.queue.write_texture(
                    t.as_image_copy(),
                    bytemuck::cast_slice(&i.pixels),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size[0] * 16),
                        rows_per_image: None,
                    },
                    t.size(),
                );
                t.create_view(&Default::default())
            })
            .collect();
        let clean = self.texture(size, wgpu::TextureUsages::STORAGE_BINDING);
        let to = clean.create_view(&Default::default());
        self.run_in_tiles(
            &views.iter().collect::<Vec<_>>(),
            size,
            level,
            &to,
            room,
            background,
        )?;
        self.ctx.check(watch)?;
        self.read(&clean)
    }

    fn texture(&self, [width, height]: [u32; 2], usage: wgpu::TextureUsages) -> wgpu::Texture {
        self.ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("denoise picture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: usage | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    fn read(&self, from: &wgpu::Texture) -> Result<Image, GpuError> {
        let Context { device, queue, .. } = &self.ctx;
        let (width, height) = (from.width(), from.height());
        let row = (width * 16).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoise result"),
            size: row as u64 * height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            from.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            from.size(),
        );
        queue.submit([encoder.finish()]);
        let per_row = row as usize / 16;
        let all = Numbers::Single.read(&self.ctx, &buffer, 0, per_row * height as usize)?;
        let rows = all.chunks_exact(per_row);
        Ok(Image {
            width,
            height,
            pixels: rows.flat_map(|r| &r[..width as usize]).copied().collect(),
        })
    }

    /// The same for pictures on the graphics card. The work is only handed in.
    pub fn run_here(
        &self,
        pictures: &[&wgpu::TextureView],
        size: [u32; 2],
        level: f32,
        to: &wgpu::TextureView,
    ) -> Result<(), GpuError> {
        self.run_in_tiles(pictures, size, level, to, self.room, false)
    }

    fn run_in_tiles(
        &self,
        pictures: &[&wgpu::TextureView],
        size: [u32; 2],
        level: f32,
        to: &wgpu::TextureView,
        room: u64,
        background: bool,
    ) -> Result<(), GpuError> {
        assert_eq!(pictures.len(), if self.fast { FRAMES } else { 1 });
        let middle = pictures[pictures.len() / 2];
        let strength = self.strength(middle, size);
        // One picture takes the places of the others as well.
        let all: [_; FRAMES] = std::array::from_fn(|i| *pictures.get(i).unwrap_or(&middle));
        let [earliest, before, _, after, latest] = all;
        let seen = [
            (1, middle),
            (2, earliest),
            (3, before),
            (4, after),
            (5, latest),
        ];
        let result = [(1, middle), (10, to)];
        let finish = match self.fast {
            true => FINISH_NOISE,
            false => FINISH_PICTURE,
        };
        let [columns, rows] = self.tiles(size.map(|n| n as usize), room);
        for row in &rows {
            for column in &columns {
                let tile = [column.size, row.size];
                let ends = Ends {
                    size,
                    corner: [column.start, row.start].map(|n| n as u32),
                    tile: tile.map(|n| n as u32),
                    first: [column.keep.start, row.keep.start].map(|n| n as u32),
                    end: [column.keep.end, row.keep.end].map(|n| n as u32),
                    input: self.unet.start(self.input, tile) as u32,
                    output: self.unet.start(self.output, tile) as u32,
                    level: level * self.share,
                    lift: self.lift,
                    frames: pictures.len() as u32,
                    rest: 0,
                };
                self.unet.with_values(tile, |values| {
                    self.end(FILL, &seen, &[(7, &strength)], values, ends);
                    self.unet.run(0, values, background)?;
                    self.end(finish, &result, &[], values, ends);
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    /// Cut a picture into the fewest columns and rows of tiles whose layers fit into so
    /// many bytes, and of these into the ones with the least that is worked out twice.
    fn tiles(&self, size: [usize; 2], room: u64) -> [Vec<Span>; 2] {
        let parts = |length: usize, n: usize| {
            let both = 2 * self.margin;
            let inner = length.saturating_sub(both).div_ceil(n);
            let tile = match n {
                1 => length,
                _ => inner.next_multiple_of(self.step) + both,
            };
            cut(length, tile, self.margin, self.step)
        };
        let largest = |spans: &[Span]| spans.iter().map(|s| s.size).max().unwrap_or(0);
        let total = |spans: &[Span]| spans.iter().map(|s| s.size).sum::<usize>();
        (1..)
            .find_map(|count| {
                let all = (1..=count).filter(|n| count % n == 0);
                let all = all.map(|n| [parts(size[0], n), parts(size[1], count / n)]);
                let fit = all.filter(|t| {
                    let tile = t.each_ref().map(|spans| largest(spans));
                    self.unet.size(tile) <= room
                });
                fit.min_by_key(|t| total(&t[0]) * total(&t[1]))
            })
            .expect("small tiles fit")
    }

    fn buffer(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Measure how strong the noise is at each brightness.
    fn strength(&self, picture: &wgpu::TextureView, size: [u32; 2]) -> wgpu::Buffer {
        if !self.measures {
            let even = wgpu::util::BufferInitDescriptor {
                label: Some("noise strength"),
                contents: bytemuck::cast_slice(&[1f32; BINS as usize]),
                usage: wgpu::BufferUsages::STORAGE,
            };
            return self.ctx.device.create_buffer_init(&even);
        }
        let ends = self.uniform(Ends {
            size,
            ..Zeroable::zeroed()
        });
        let counts = self.buffer("noise counts", (BINS * KINDS * 4) as u64);
        let middles = self.buffer("noise middles", BINS as u64 * 4);
        let settled = self.buffer("noise strength", BINS as u64 * 4);
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let buffers = [(0, &ends), (11, &counts), (12, &middles), (13, &settled)];
        let mut run = |step, groups: [u32; 2]| {
            self.dispatch(&mut pass, step, &[(1, picture)], &buffers, groups);
        };
        run(COUNT, size.map(|n| n.div_ceil(16)));
        run(FIND_MIDDLE, [BINS, 1]);
        run(SETTLE, [1, 1]);
        drop(pass);
        self.ctx.queue.submit([encoder.finish()]);
        settled
    }

    fn uniform(&self, ends: Ends) -> wgpu::Buffer {
        let ends = wgpu::util::BufferInitDescriptor {
            label: Some("denoise ends"),
            contents: bytemuck::bytes_of(&ends),
            usage: wgpu::BufferUsages::UNIFORM,
        };
        self.ctx.device.create_buffer_init(&ends)
    }

    /// Run a step between pictures and a tile.
    fn end(
        &self,
        step: usize,
        views: &[(u32, &wgpu::TextureView)],
        buffers: &[(u32, &wgpu::Buffer)],
        values: &Values,
        ends: Ends,
    ) {
        let uniform = self.uniform(ends);
        let buffers = [buffers, &[(0, &uniform), (6, &values.buffer)]].concat();
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let groups = ends.tile.map(|n| n.div_ceil(8));
        self.dispatch(&mut pass, step, views, &buffers, groups);
        drop(pass);
        self.ctx.queue.submit([encoder.finish()]);
    }

    /// Run one of [`ENDS`] with those of the bindings that it uses.
    fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass,
        step: usize,
        views: &[(u32, &wgpu::TextureView)],
        buffers: &[(u32, &wgpu::Buffer)],
        [x, y]: [u32; 2],
    ) {
        let used = |binding: &u32| ENDS[step].1.contains(binding);
        let views = views.iter().filter(|(b, _)| used(b));
        let views = views.map(|(binding, v)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: wgpu::BindingResource::TextureView(v),
        });
        let buffers = buffers.iter().filter(|(b, _)| used(b));
        let buffers = buffers.map(|(binding, b)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: b.as_entire_binding(),
        });
        let pipeline = &self.ends[step];
        let group = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("denoise ends"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &views.chain(buffers).collect::<Vec<_>>(),
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
}

/// The file with DRUNet.
fn drunet(folder: &Path) -> Result<Vec<u8>, DenoiseError> {
    let (name, sum) = DRUNET;
    let path = folder.join(name);
    let Ok(bytes) = std::fs::read(&path) else {
        return Err(DenoiseError::Missing(path));
    };
    let found: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    match found == sum {
        true => Ok(bytes),
        false => Err(DenoiseError::WrongFile(path)),
    }
}

fn number(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(std::array::from_fn(|k| bytes[i * 4 + k]))
}

/// DRUNet, with its weights by name.
struct Drunet<'a> {
    plan: &'a mut Plan,
    tensors: HashMap<&'a str, &'a [u8]>,
    now: [Slot; 4],
    next: [Slot; 4],
}

impl Drunet<'_> {
    /// Channels at full, half, quarter and eighth size.
    const CHANNELS: [usize; 4] = [64, 128, 256, 512];

    /// Returns where its input and its result are.
    fn build(plan: &mut Plan, tensors: HashMap<&str, &[u8]>) -> (Slot, Slot) {
        let (input, output) = (plan.slot(0, 4), plan.slot(0, 8));
        let mut slots = || [0, 1, 2, 3].map(|l| plan.slot(l, Self::CHANNELS[l]));
        let (kept, now, next) = (slots(), slots(), slots());
        let mut n = Drunet {
            plan,
            tensors,
            now,
            next,
        };
        let c = Self::CHANNELS;
        n.layer(Kind::Same, "m_head", [4, c[0]], input, kept[0]);
        for l in 0..3 {
            for i in 0..4 {
                let from = if i == 0 { kept[l] } else { now[l] };
                n.block(&format!("m_down{}.{i}", l + 1), l, from);
            }
            let name = format!("m_down{}.4", l + 1);
            n.layer(Kind::Shrink, &name, [c[l], c[l + 1]], now[l], kept[l + 1]);
        }
        for i in 0..4 {
            let from = if i == 0 { kept[3] } else { now[3] };
            n.block(&format!("m_body.{i}"), 3, from);
        }
        for l in (0..3).rev() {
            n.plan.add(now[l + 1], kept[l + 1], next[l + 1]);
            let name = format!("m_up{}.0", l + 1);
            n.layer(Kind::Enlarge, &name, [c[l + 1], c[l]], next[l + 1], now[l]);
            for i in 1..5 {
                n.block(&format!("m_up{}.{i}", l + 1), l, now[l]);
            }
        }
        n.plan.add(now[0], kept[0], next[0]);
        n.layer(Kind::Last, "m_tail", [c[0], 3], next[0], output);
        n.plan.end();
        (input, output)
    }

    fn layer(
        &mut self,
        kind: Kind,
        name: &str,
        [from, to]: [usize; 2],
        src: Slot,
        dst: Slot,
    ) -> &mut Step {
        let tensor = self.tensors[format!("{name}.weight").as_str()];
        self.plan.layer(kind, [from, to], src, dst, |i, o, tap| {
            let at = match kind {
                Kind::Same | Kind::Last => (o * from + i) * 9,
                // Layers that enlarge list their inputs first.
                Kind::Enlarge => (i * to + o) * 4,
                _ => (o * from + i) * 4,
            };
            number(tensor, at + tap)
        })
    }

    /// Two layers whose result is added to what went in.
    fn block(&mut self, name: &str, level: usize, from: Slot) {
        let channels = [Self::CHANNELS[level]; 2];
        let (now, next) = (self.now[level], self.next[level]);
        let first = format!("{name}.res.0");
        self.layer(Kind::Same, &first, channels, from, next).cut = true;
        let second = format!("{name}.res.2");
        self.layer(Kind::Same, &second, channels, next, now).plus = Some(from);
    }
}

/// Crispen's own network for video. `docs/noise-network.md` tells how it was made.
struct ForVideo<'a> {
    plan: &'a mut Plan,
    /// Weights that no layer has taken yet.
    left: &'a [f32],
}

impl ForVideo<'_> {
    /// Five pictures and the strength of the noise.
    const INPUTS: usize = 3 * FRAMES + 1;
    /// Channels at half, quarter, eighth and sixteenth size, and layers that work there on
    /// the way down and up.
    const CHANNELS: [usize; 4] = [64, 128, 192, 256];
    const DOWN: [usize; 4] = [1, 2, 2, 3];
    const UP: [usize; 3] = [1, 2, 2];

    /// Returns where the input and the result are.
    fn build(plan: &mut Plan) -> (Slot, Slot) {
        let c = Self::CHANNELS;
        let (input, output) = (plan.slot(0, Self::INPUTS), plan.slot(0, 8));
        // The first slot of each size keeps what is added on the way up, and the others
        // take turns.
        let slots = std::array::from_fn::<_, 4, _>(|l| [(); 3].map(|()| plan.slot(l + 1, c[l])));
        let numbers = WEIGHTS.as_chunks().0.iter();
        let numbers: Vec<f32> = numbers.map(|b| f16::from_le_bytes(*b).to_f32()).collect();
        let mut n = ForVideo {
            plan,
            left: &numbers,
        };
        let mut now = input;
        for (l, [kept, a, b]) in slots.into_iter().enumerate() {
            let before = if l == 0 { Self::INPUTS } else { c[l - 1] };
            for i in 0..=Self::DOWN[l] {
                let to = if i == Self::DOWN[l] {
                    kept
                } else {
                    [a, b][i % 2]
                };
                let (kind, from) = match i {
                    0 => (Kind::Shrink, before),
                    _ => (Kind::Same, c[l]),
                };
                n.layer(kind, [from, c[l]], now, to).cut = true;
                now = to;
            }
        }
        for (l, layers) in Self::UP.into_iter().enumerate().rev() {
            let [kept, a, b] = slots[l];
            n.layer(Kind::Enlarge, [c[l + 1], c[l]], now, a).plus = Some(kept);
            now = a;
            for i in 0..layers {
                let to = [b, a][i % 2];
                n.layer(Kind::Same, [c[l]; 2], now, to).cut = true;
                now = to;
            }
        }
        n.layer(Kind::LastEnlarge, [c[0], 3], now, output);
        assert!(n.left.is_empty(), "the file fits the layers");
        n.plan.end();
        (input, output)
    }

    fn layer(&mut self, kind: Kind, [from, to]: [usize; 2], src: Slot, dst: Slot) -> &mut Step {
        let taps = if kind == Kind::Same { 9 } else { 4 };
        let (weights, left) = self.left.split_at(from * to * taps);
        let (offsets, left) = left.split_at(to);
        self.left = left;
        self.plan.layer(kind, [from, to], src, dst, |i, o, tap| {
            weights[(o * from + i) * taps + tap]
        });
        self.plan.offsets(offsets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smooth color, also below black and above white, with noise that every program can make alike.
    fn noisy(width: u32, height: u32, amount: f32, frame: u32) -> Image {
        Image::from_fn(width, height, |x, y| {
            let n = |k: u32| {
                let k = k + 3 * frame;
                let h = (x * 73 + y * 179 + k * 283).wrapping_mul(2654435761) >> 16;
                (h & 255) as f32 / 255.0 - 0.5
            };
            let (u, v) = (x as f32 / 500.0, y as f32 / 64.0);
            let base = [0.3 + 0.9 * u, 0.4 + 0.1 * v, 0.6 - 0.8 * u];
            let c: [f32; 3] = std::array::from_fn(|k| base[k] + amount * n(k as u32));
            [c[0], c[1], c[2], 0.5]
        })
    }

    fn off(a: &Image, b: &Image) -> f32 {
        let all = a.pixels.iter().flatten().zip(b.pixels.iter().flatten());
        all.map(|(a, b)| (a - b).abs()).sum::<f32>() / (a.pixels.len() * 3) as f32
    }

    type Reference = [(u32, u32, [f32; 3]); 4];

    fn assert_like(got: &Image, wanted: &Reference) {
        for (x, y, want) in wanted {
            let got = got.at(*x, *y);
            for c in 0..3 {
                assert!((got[c] - want[c]).abs() < 2e-3, "{x},{y}: {got:?} {want:?}");
            }
        }
    }

    /// With half precision, and with single precision, which never uses matrix units.
    fn each(fast: bool, test: impl Fn(Denoiser)) {
        let folder = std::env::var_os("CRISPEN_MODELS");
        if !fast && folder.is_none() {
            eprintln!("skipped: CRISPEN_MODELS is not set");
            return;
        }
        let folder = PathBuf::from(folder.unwrap_or_default());
        let ctx = Context::headless().unwrap();
        for numbers in [Numbers::of(&ctx.device), Numbers::Single] {
            test(Denoiser::with_numbers(&ctx, &folder, fast, numbers).unwrap());
        }
    }

    #[test]
    fn noise_goes_and_tiles_do_not_show() {
        each(false, |mut d| {
            let (clean, noise) = (noisy(500, 90, 0.0, 0), noisy(500, 90, 0.2, 0));
            let whole = d.run(&[&noise], 0.06).unwrap();
            assert!(off(&whole, &clean) < off(&noise, &clean) * 0.2);
            assert!(whole.pixels.iter().all(|p| p[3] == 0.5));
            let room = d.unet.size([256; 2]);
            let tiled = d.run_on_images(&[&noise], 0.06, room, true).unwrap();
            assert!(off(&tiled, &whole) < 3e-4, "{}", off(&tiled, &whole));
            // What ONNX Runtime makes of the same picture.
            d.measures = false;
            assert_like(&d.run(&[&noise], 0.06).unwrap(), &DRUNET_REFERENCE);
        });
    }

    #[test]
    fn several_frames_clean_each_other() {
        each(true, |mut d| {
            let clean = noisy(496, 96, 0.0, 0);
            let frames: [_; FRAMES] = std::array::from_fn(|i| noisy(496, 96, 0.2, i as u32));
            let frames = frames.each_ref();
            let whole = d.run(&frames, 0.12).unwrap();
            assert!(off(&whole, &clean) < off(frames[2], &clean) * 0.25);
            assert!(whole.pixels.iter().all(|p| p[3] == 0.5));
            let room = d.unet.size([256; 2]);
            let tiled = d.run_on_images(&frames, 0.12, room, true).unwrap();
            assert!(off(&tiled, &whole) < 3e-4, "{}", off(&tiled, &whole));
            // What the same network makes of them in PyTorch.
            d.measures = false;
            d.share = 1.0;
            assert_like(&d.run(&frames, 0.06).unwrap(), &EVEN_REFERENCE);
        });
    }

    const DRUNET_REFERENCE: Reference = [
        (0, 0, [0.29263, 0.39951, 0.60867]),
        (77, 31, [0.43780, 0.44804, 0.47675]),
        (250, 60, [0.74356, 0.49595, 0.20815]),
        (499, 89, [1.19010, 0.53333, -0.17662]),
    ];
    const EVEN_REFERENCE: Reference = [
        (0, 0, [0.32759, 0.40270, 0.58697]),
        (77, 31, [0.43957, 0.45286, 0.48122]),
        (250, 60, [0.74897, 0.49711, 0.20465]),
        (495, 95, [1.15741, 0.60211, -0.22695]),
    ];
}
