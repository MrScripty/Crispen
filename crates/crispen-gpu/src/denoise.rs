//! Removes noise with neural networks: FastDVDnet, which looks at two frames before and
//! after, and DRUNet, which is larger and sees one picture alone.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use crispen_core::Image;
use crispen_core::engine::plan::DENOISE_REACH;
use sha2::{Digest, Sha256};

use crate::context::{Context, GpuError};
use crate::network::{Numbers, tensors};
use crate::trouble::DeviceExt as _;
use crate::unet::{Kind, Plan, Slot, Step, Unet, Values};

/// Name and SHA-256 of the files with the networks' weights.
const DRUNET: (&str, &str) = (
    "drunet_color.onnx",
    "2ae3ab5eb15daac2ee79be984d584b908ce7f0f60b27be87d005f728c2aa0087",
);
const FASTDVDNET: (&str, &str) = (
    "fastdvdnet.pth",
    "9d9d8413c33e3d9d961d07c530237befa1197610b9d60602ff42fd77975d2a17",
);

/// Both sides of what the networks look at are multiples of this.
const STEP: usize = 8;
const LARGEST_TILE: usize = 1480;
const SMALLEST_TILE: usize = 256;
/// Graphics memory for the networks' layers.
const MEMORY: u64 = 1_200 << 20;

/// Pictures that FastDVDnet sees, with the one to clean in the middle.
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
    second: u32,
}

/// Entry points of `denoise_ends.wgsl` with the bindings that each uses.
const ENDS: [(&str, &[u32]); 7] = [
    ("count", &[0, 2, 11]),
    ("find_middle", &[11, 12]),
    ("settle", &[11, 12, 13]),
    ("fill", &[0, 1, 2, 3, 4, 5, 6, 7, 8]),
    ("finish_picture", &[0, 2, 4, 10]),
    ("finish_first", &[0, 4, 9]),
    ("finish_second", &[0, 2, 4, 7, 10]),
];
const COUNT: usize = 0;
const FIND_MIDDLE: usize = 1;
const SETTLE: usize = 2;
const FILL: usize = 3;
const FINISH_PICTURE: usize = 4;
const FINISH_FIRST: usize = 5;
const FINISH_SECOND: usize = 6;

/// Like in the shader.
const BINS: u32 = 48;
const KINDS: u32 = 80;

/// A picture on the graphics card. Two with the same mark are the same.
#[derive(Clone, Copy)]
pub struct Seen<'a> {
    pub view: &'a wgpu::TextureView,
    pub mark: Option<u64>,
}

/// What FastDVDnet's first network made of three pictures.
struct First {
    marks: [Option<u64>; 3],
    level: f32,
    size: [u32; 2],
    /// Noise that it found in the middle one.
    found: wgpu::Buffer,
    /// How strong the noise is at each brightness.
    strength: wgpu::Buffer,
}

pub struct Denoiser {
    ctx: Context,
    numbers: Numbers,
    unet: Unet,
    input: Slot,
    output: Slot,
    fast: bool,
    /// Large pictures are cut into tiles, so that they fit into memory. They overlap by
    /// twice this.
    margin: usize,
    largest_tile: usize,
    lift: f32,
    /// Whether to measure how the noise depends on brightness.
    measures: bool,
    ends: Vec<wgpu::ComputePipeline>,
    /// Kept for the next frame, which needs most of it again.
    firsts: Mutex<Vec<First>>,
}

impl Denoiser {
    /// Reads the weights from a folder and accepts only the exact file that this was
    /// written for. The `fast` one needs [`DENOISE_REACH`] more pictures on each side.
    pub fn open(ctx: &Context, folder: &Path, fast: bool) -> Result<Self, DenoiseError> {
        Self::with_numbers(ctx, folder, fast, Numbers::of(&ctx.device))
    }

    fn with_numbers(
        ctx: &Context,
        folder: &Path,
        fast: bool,
        numbers: Numbers,
    ) -> Result<Self, DenoiseError> {
        let (name, sum) = if fast { FASTDVDNET } else { DRUNET };
        let path = folder.join(name);
        let Ok(bytes) = std::fs::read(&path) else {
            return Err(DenoiseError::Missing(path));
        };
        let found: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if found != sum {
            return Err(DenoiseError::WrongFile(path));
        }
        let mut slots = None;
        let unet = if fast {
            Unet::new(ctx, numbers, |p| slots = Some(FastDvdNet::build(p, &bytes)))
        } else {
            let tensors = tensors(&bytes, &[]).ok_or(DenoiseError::WrongFile(path))?;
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
        let mut largest_tile = LARGEST_TILE;
        while unet.size([largest_tile; 2]) > room && largest_tile > SMALLEST_TILE {
            largest_tile -= STEP;
        }
        let source = [&unet.place(), include_str!("../shaders/denoise_ends.wgsl")].concat();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("denoise ends"),
            source: wgpu::ShaderSource::Wgsl(numbers.shader(&source).into()),
        });
        let ends = ENDS.map(|(name, _)| {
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
            numbers,
            unet,
            input,
            output,
            fast,
            // What lies farther away does not matter to the fast one. For the other, seams
            // differ by less than 0.0001 on average.
            margin: if fast { 40 } else { 80 },
            largest_tile,
            lift: if fast { 0.1 } else { 0.25 },
            measures: true,
            ends: ends.into(),
            firsts: Mutex::default(),
        })
    }

    /// Remove noise with a standard deviation of `level` from code values, on average:
    /// how it depends on brightness is measured. Transparency stays as it is.
    pub fn run(&self, pictures: &[&Image], level: f32) -> Result<Image, GpuError> {
        self.run_on_images(pictures, level, self.largest_tile, false)
    }

    /// The same, but the graphics card stays free for other work in between.
    pub fn run_in_background(&self, pictures: &[&Image], level: f32) -> Result<Image, GpuError> {
        self.run_on_images(pictures, level, self.largest_tile, true)
    }

    fn run_on_images(
        &self,
        pictures: &[&Image],
        level: f32,
        tile: usize,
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
        let seen = views.iter().map(|view| Seen { view, mark: None });
        let clean = self.texture(size, wgpu::TextureUsages::STORAGE_BINDING);
        let to = clean.create_view(&Default::default());
        self.run_in_tiles(
            &seen.collect::<Vec<_>>(),
            size,
            level,
            &to,
            tile,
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
        pictures: &[Seen],
        size: [u32; 2],
        level: f32,
        to: &wgpu::TextureView,
    ) -> Result<(), GpuError> {
        self.run_in_tiles(pictures, size, level, to, self.largest_tile, false)
    }

    fn run_in_tiles(
        &self,
        pictures: &[Seen],
        size: [u32; 2],
        level: f32,
        to: &wgpu::TextureView,
        tile: usize,
        background: bool,
    ) -> Result<(), GpuError> {
        assert_eq!(pictures.len(), if self.fast { FRAMES } else { 1 });
        let tiles = size.map(|n| cut(n as usize, tile, self.margin));
        // Numbers for pictures without a first network.
        let nothing = self.buffer("nothing", 16);
        if !self.fast {
            let strength = self.strength(&pictures[0], size);
            return self.tiles(&tiles, |values, ends| {
                let ends = Ends {
                    level,
                    size,
                    ..ends
                };
                let view = pictures[0].view;
                self.fill([view; 3], [&nothing; 3], &strength, values, ends);
                self.unet.run(0, values, background)?;
                let result = [(2, view), (10, to)];
                self.end(FINISH_PICTURE, &result, &[], values, ends);
                Ok(())
            });
        }
        let mut firsts = self.firsts.lock().unwrap_or_else(PoisonError::into_inner);
        let mut old = std::mem::take(&mut *firsts);
        old.retain(|f| f.size == size);
        let wanted =
            |i: usize| -> [Option<u64>; 3] { std::array::from_fn(|k| pictures[i + k].mark) };
        let mut found: [Option<First>; 3] = std::array::from_fn(|i| {
            let known = |f: &First| {
                f.level == level && f.marks == wanted(i) && f.marks.iter().all(Option::is_some)
            };
            let at = old.iter().position(known)?;
            Some(old.swap_remove(at))
        });
        for (i, found) in found.iter_mut().enumerate() {
            if found.is_some() {
                continue;
            }
            let views = [0, 1, 2].map(|k| pictures[i + k].view);
            let strength = self.strength(&pictures[i + 1], size);
            let buffer = match old.pop() {
                Some(f) => f.found,
                None => {
                    let pixels = size[0] as u64 * size[1] as u64;
                    self.buffer("noise found", pixels * self.numbers.group())
                }
            };
            self.tiles(&tiles, |values, ends| {
                let ends = Ends {
                    level,
                    size,
                    ..ends
                };
                self.fill(views, [&nothing; 3], &strength, values, ends);
                self.unet.run(0, values, background)?;
                self.end(FINISH_FIRST, &[], &[(9, &buffer)], values, ends);
                Ok(())
            })?;
            *found = Some(First {
                marks: wanted(i),
                level,
                size,
                found: buffer,
                strength,
            });
        }
        let found = found.map(|f| f.expect("all were made"));
        let views = [1, 2, 3].map(|k| pictures[k].view);
        self.tiles(&tiles, |values, ends| {
            let ends = Ends {
                level,
                size,
                second: 1,
                ..ends
            };
            let less = found.each_ref().map(|f| &f.found);
            self.fill(views, less, &found[1].strength, values, ends);
            self.unet.run(1, values, background)?;
            let result = [(2, views[1]), (10, to)];
            self.end(FINISH_SECOND, &result, &[(7, less[1])], values, ends);
            Ok(())
        })?;
        *firsts = found.into();
        Ok(())
    }

    /// Run something on every tile.
    fn tiles(
        &self,
        [columns, rows]: &[Vec<Span>; 2],
        work: impl Fn(&Values, Ends) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        for row in rows {
            for column in columns {
                let tile = [column.size, row.size];
                let ends = Ends {
                    size: [0; 2],
                    corner: [column.start, row.start].map(|n| n as u32),
                    tile: tile.map(|n| n as u32),
                    first: [column.keep.start, row.keep.start].map(|n| n as u32),
                    end: [column.keep.end, row.keep.end].map(|n| n as u32),
                    input: self.unet.start(self.input, tile) as u32,
                    output: self.unet.start(self.output, tile) as u32,
                    level: 0.0,
                    lift: self.lift,
                    frames: if self.fast { 3 } else { 1 },
                    second: 0,
                };
                self.unet.with_values(tile, |values| work(values, ends))?;
            }
        }
        Ok(())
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
    fn strength(&self, picture: &Seen, size: [u32; 2]) -> wgpu::Buffer {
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
            self.dispatch(&mut pass, step, &[(2, picture.view)], &buffers, groups);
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

    /// Put a tile of three pictures where the network finds them.
    fn fill(
        &self,
        views: [&wgpu::TextureView; 3],
        less: [&wgpu::Buffer; 3],
        strength: &wgpu::Buffer,
        values: &Values,
        ends: Ends,
    ) {
        let views = [(1, views[0]), (2, views[1]), (3, views[2])];
        let buffers = [(5, strength), (6, less[0]), (7, less[1]), (8, less[2])];
        self.end(FILL, &views, &buffers, values, ends);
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
        let buffers = [buffers, &[(0, &uniform), (4, &values.buffer)]].concat();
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

/// Part of a row or column that is worked on at once.
#[derive(Debug, Clone, PartialEq)]
struct Span {
    start: usize,
    size: usize,
    /// What is used of the result, in the picture.
    keep: std::ops::Range<usize>,
}

/// Cut a length into spans of at most `tile`, which overlap by twice the margin.
fn cut(length: usize, tile: usize, margin: usize) -> Vec<Span> {
    if length <= tile {
        return vec![Span {
            start: 0,
            size: length.next_multiple_of(STEP),
            keep: 0..length,
        }];
    }
    let inner = tile - 2 * margin;
    let parts = (length - 2 * margin).div_ceil(inner);
    let step = (length - 2 * margin).div_ceil(parts).next_multiple_of(STEP);
    (0..parts)
        .map(|i| {
            let start = i * step;
            let first = if i == 0 { 0 } else { start + margin };
            let last = i + 1 == parts;
            Span {
                start,
                size: if last {
                    (length - start).next_multiple_of(STEP)
                } else {
                    step + 2 * margin
                },
                keep: first..if last { length } else { start + step + margin },
            }
        })
        .collect()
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
            n.plan.add(Kind::Join, now[l + 1], kept[l + 1], next[l + 1]);
            let name = format!("m_up{}.0", l + 1);
            n.layer(Kind::Enlarge, &name, [c[l + 1], c[l]], next[l + 1], now[l]);
            for i in 1..5 {
                n.block(&format!("m_up{}.{i}", l + 1), l, now[l]);
            }
        }
        n.plan.add(Kind::Join, now[0], kept[0], next[0]);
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

/// Where the weights of FastDVDnet's two networks lie in its file: for each layer the
/// weights, and the scale, offset, mean and variance of the normalization that follows it,
/// if one does.
const FASTDVDNET_LAYERS: [[[usize; 5]; 16]; 2] = [
    [
        [4084095, 363759, 213503, 214007, 193495],
        [2284631, 215335, 214375, 213871, 366495],
        [9897823, 212711, 212975, 213239, 366231],
        [35863, 215471, 215039, 214775, 214511],
        [3936631, 364407, 364143, 363495, 363231],
        [5675335, 364671, 186591, 184111, 185551],
        [1694799, 365711, 365191, 191759, 189631],
        [7149911, 183327, 187639, 191223, 190687],
        [4981815, 207479, 211911, 211391, 210351],
        [8664839, 192711, 193863, 196063, 205775],
        [2683239, 0, 0, 0, 0],
        [215735, 212431, 198167, 195799, 197247],
        [7927543, 200999, 183847, 203415, 207999],
        [9254671, 0, 0, 0, 0],
        [9860951, 198031, 189479, 208263, 207079],
        [7739743, 0, 0, 0, 0],
    ],
    [
        [9700519, 186071, 194903, 208663, 185183],
        [5571647, 196847, 199391, 199791, 186439],
        [3862895, 202087, 196583, 207215, 196983],
        [9553055, 199527, 202351, 206815, 187375],
        [957503, 202615, 195271, 198847, 192447],
        [4097063, 204199, 202895, 188423, 194383],
        [367671, 190151, 203679, 206295, 188943],
        [8075007, 199959, 200479, 197511, 204719],
        [4391983, 209831, 366631, 367151, 205239],
        [1104967, 210871, 201567, 184663, 209047],
        [5970255, 0, 0, 0, 0],
        [9713487, 187111, 208399, 195535, 209567],
        [7743207, 199111, 188159, 198431, 193231],
        [2388319, 0, 0, 0, 0],
        [7890671, 201431, 201295, 198711, 192311],
        [9549591, 0, 0, 0, 0],
    ],
];

/// FastDVDnet's two networks, the first for three pictures and the second for three
/// results of the first.
struct FastDvdNet<'a> {
    plan: &'a mut Plan,
    file: &'a [u8],
    layers: std::slice::Iter<'a, [usize; 5]>,
}

impl FastDvdNet<'_> {
    /// The first layer makes 30 channels of each picture. Two more, which are always 0,
    /// make them groups of four.
    const PACKED: usize = 3 * 32;
    const IN_FILE: usize = 3 * 30;

    /// Returns where the input and the result of both are.
    fn build(plan: &mut Plan, file: &[u8]) -> (Slot, Slot) {
        let (input, output) = (plan.slot(0, 12), plan.slot(0, 8));
        let first = plan.slot(0, Self::PACKED);
        let [full, full_2] = [32; 2].map(|c| plan.slot(0, c));
        let [half, half_2, half_3] = [64; 3].map(|c| plan.slot(1, c));
        let half_wide = plan.slot(1, 128);
        let [quarter, quarter_2] = [128; 2].map(|c| plan.slot(2, c));
        let quarter_wide = plan.slot(2, 256);
        for layers in &FASTDVDNET_LAYERS {
            let mut n = FastDvdNet {
                plan: &mut *plan,
                file,
                layers: layers.iter(),
            };
            n.normalized(Kind::Apart, [4, Self::PACKED], input, first);
            n.normalized(Kind::Same, [Self::PACKED, 32], first, full);
            n.normalized(Kind::ShrinkWide, [32, 64], full, half_2);
            n.normalized(Kind::Same, [64, 64], half_2, half_3);
            n.normalized(Kind::Same, [64, 64], half_3, half);
            n.normalized(Kind::ShrinkWide, [64, 128], half, quarter);
            for _ in 0..2 {
                n.normalized(Kind::Same, [128, 128], quarter, quarter_2);
                n.normalized(Kind::Same, [128, 128], quarter_2, quarter);
            }
            n.fourfold([128, 256], quarter, quarter_wide);
            n.plan.add(Kind::Spread, quarter_wide, half, half_2);
            n.normalized(Kind::Same, [64, 64], half_2, half_3);
            n.normalized(Kind::Same, [64, 64], half_3, half_2);
            n.fourfold([64, 128], half_2, half_wide);
            n.plan.add(Kind::Spread, half_wide, full, full_2);
            n.normalized(Kind::Same, [32, 32], full_2, full);
            n.layer(Kind::Last, [32, 3], full, output, |_| 1.0, |o| o);
            n.plan.end();
        }
        (input, output)
    }

    /// Where a channel is in the file, or `None` for one that is always 0.
    fn unpacked(channel: usize, of: usize) -> Option<usize> {
        match (of, channel % 32) {
            (Self::PACKED, 30..) => None,
            (Self::PACKED, c) => Some(channel / 32 * 30 + c),
            _ => Some(channel),
        }
    }

    /// Add the next layer. Each of its results is multiplied by `scale`, and is what the
    /// file has for the channel `in_file`.
    fn layer(
        &mut self,
        kind: Kind,
        [from, to]: [usize; 2],
        src: Slot,
        dst: Slot,
        scale: impl Fn(usize) -> f32,
        in_file: impl Fn(usize) -> usize,
    ) -> [usize; 5] {
        let layer = *self
            .layers
            .next()
            .expect("there are as many as in the file");
        let count = |n| if n == Self::PACKED { Self::IN_FILE } else { n };
        let (all_in, all_out) = (count(from), count(to));
        let (plan, file) = (&mut self.plan, &self.file[layer[0]..]);
        plan.layer(kind, [from, to], src, dst, |i, o, tap| {
            let channels = (Self::unpacked(i, from), Self::unpacked(o, to));
            let (Some(i), Some(file_o)) = channels else {
                return 0.0;
            };
            let (x, y) = (tap % 3, tap / 3);
            let at = in_file(file_o) + all_out * (i + all_in * (x + 3 * y));
            number(file, at) * scale(file_o)
        });
        layer
    }

    /// The next layer with its normalization, which becomes a part of the weights, and
    /// with negative results cut to 0.
    fn normalized(&mut self, kind: Kind, channels: [usize; 2], src: Slot, dst: Slot) {
        let file = self.file;
        let [_, scale, offset, mean, variance] = self.layers.as_slice()[0];
        let value = move |at: usize, i| number(&file[at..], i);
        let scale = |o| value(scale, o) / (value(variance, o) + 1e-5).sqrt();
        self.layer(kind, channels, src, dst, scale, |o| o);
        let to = channels[1];
        let offsets = (0..to).map(|o| match Self::unpacked(o, to) {
            Some(o) => value(offset, o) - value(mean, o) * scale(o),
            None => 0.0,
        });
        self.plan.offsets(&offsets.collect::<Vec<_>>()).cut = true;
    }

    /// The next layer, whose results become four pixels each. In the file these lie next
    /// to each other, and here all channels of a pixel do.
    fn fourfold(&mut self, [from, to]: [usize; 2], src: Slot, dst: Slot) {
        let quarter = to / 4;
        let in_file = |o| o % quarter * 4 + o / quarter;
        self.layer(Kind::Same, [from, to], src, dst, |_| 1.0, in_file);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_cover_a_length_once() {
        for (length, margin) in [1, 7, 256, 799, 801, 1080, 1920, 2160, 3840, 4096]
            .into_iter()
            .flat_map(|l| [(l, 40), (l, 80)])
        {
            let spans = cut(length, LARGEST_TILE, margin);
            let mut next = 0;
            for s in &spans {
                assert_eq!(s.keep.start, next, "{length}: {spans:?}");
                assert!(s.size <= LARGEST_TILE && s.size % STEP == 0 && s.start % STEP == 0);
                assert!(s.keep.start == 0 || s.keep.start >= s.start + margin);
                let end = s.start + s.size;
                assert!(s.keep.end == length || s.keep.end + margin <= end);
                assert!(end < length + STEP && !s.keep.is_empty());
                next = s.keep.end;
            }
            assert_eq!(next, length);
        }
    }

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
        let Some(folder) = std::env::var_os("CRISPEN_MODELS") else {
            eprintln!("skipped: CRISPEN_MODELS is not set");
            return;
        };
        let ctx = Context::headless().unwrap();
        for numbers in [Numbers::of(&ctx.device), Numbers::Single] {
            test(Denoiser::with_numbers(&ctx, folder.as_ref(), fast, numbers).unwrap());
        }
    }

    #[test]
    fn noise_goes_and_tiles_do_not_show() {
        each(false, |mut d| {
            let (clean, noise) = (noisy(500, 90, 0.0, 0), noisy(500, 90, 0.2, 0));
            let whole = d.run(&[&noise], 0.06).unwrap();
            assert!(off(&whole, &clean) < off(&noise, &clean) * 0.2);
            assert!(whole.pixels.iter().all(|p| p[3] == 0.5));
            let tiled = d
                .run_on_images(&[&noise], 0.06, SMALLEST_TILE, true)
                .unwrap();
            assert!(off(&tiled, &whole) < 3e-4, "{}", off(&tiled, &whole));
            // What ONNX Runtime makes of the same picture.
            d.measures = false;
            assert_like(&d.run(&[&noise], 0.06).unwrap(), &DRUNET_REFERENCE);
        });
    }

    #[test]
    fn several_frames_clean_each_other() {
        each(true, |mut d| {
            let clean = noisy(496, 88, 0.0, 0);
            let frames: [_; FRAMES] = std::array::from_fn(|i| noisy(496, 88, 0.2, i as u32));
            let frames = frames.each_ref();
            let whole = d.run(&frames, 0.06).unwrap();
            assert!(off(&whole, &clean) < off(frames[2], &clean) * 0.25);
            assert!(whole.pixels.iter().all(|p| p[3] == 0.5));
            let tiled = d.run_on_images(&frames, 0.06, SMALLEST_TILE, true).unwrap();
            assert!(off(&tiled, &whole) < 3e-4, "{}", off(&tiled, &whole));
            // What the same network makes of them in NumPy.
            assert_like(&whole, &MEASURED_REFERENCE);
            d.measures = false;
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
        (0, 0, [0.33014, 0.41640, 0.59904]),
        (77, 31, [0.43232, 0.44016, 0.46982]),
        (250, 60, [0.74592, 0.48361, 0.19143]),
        (495, 87, [1.16321, 0.56175, -0.08189]),
    ];
    const MEASURED_REFERENCE: Reference = [
        (0, 0, [0.33074, 0.41694, 0.59966]),
        (77, 31, [0.43249, 0.44022, 0.46997]),
        (250, 60, [0.74586, 0.48360, 0.19130]),
        (495, 87, [1.16317, 0.56090, -0.08220]),
    ];
}
