use std::any::Any;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use bytemuck::{Pod, Zeroable};
use crispen_core::color::ColorSpace;
use crispen_core::engine::plan::{
    EffectCall, EffectError, EffectHost, EffectInput, EffectKind, NoEffects, Op, Plan, SourceFrame,
};
use crispen_core::image::Image;
use crispen_core::prores::HEADER;
use crispen_core::scopes::{self, Scopes};
use crispen_core::spare;
use crispen_core::yuv::YuvFormat;
use rayon::prelude::*;

use crate::between::{Between, Gap};
use crate::context::{Context, GpuError};
use crate::edges::EdgeNetwork;
use crate::prores::ProRes;
use crate::script::Scripts;
use crate::staging::Staging;
use crate::trouble::{DeviceExt as _, Watch};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const GROUP: u32 = 8;

const OPS: [(Op, &str); 127] = [
    (Op::Resample, "resample"),
    (Op::Chain, "chain"),
    (Op::Qualify, "qualify_matte"),
    (Op::MatteClip, "clip_levels"),
    (Op::MatteTone, "tone_levels"),
    (Op::MattePack, "pack_matte"),
    (Op::MatteSpread, "matte_spread"),
    (Op::Average, "average"),
    (Op::MatteFit, "fit_matte"),
    (Op::MatteApply, "apply_matte"),
    (Op::Grade, "grade_only"),
    (Op::ToneLevel, "tone_level"),
    (Op::ToneSolve, "tone_solve"),
    (Op::PopSolve, "pop_solve"),
    (Op::ContrastPop, "contrast_pop"),
    (Op::BandShare, "band_share"),
    (Op::BandSmooth, "band_smooth"),
    (Op::BandMix, "band_mix"),
    (Op::Halve, "halve"),
    (Op::TextureBand, "texture_band"),
    (Op::Opponent, "opponent"),
    (Op::Morph, "morph"),
    (Op::Grow, "grow"),
    (Op::Down, "down"),
    (Op::Blur, "blur"),
    (Op::Atrous, "atrous"),
    (Op::GuideMean, "guide_mean"),
    (Op::GuideSolve, "guide_solve"),
    (Op::GuideApply, "guide_apply"),
    (Op::FilterPack, "filter_pack"),
    (Op::FilterSolve, "filter_solve"),
    (Op::FilterApply, "filter_apply"),
    (Op::Lerp, "lerp"),
    (Op::Retouch, "retouch"),
    (Op::FlickerLevel, "flicker_level"),
    (Op::FlickerShift, "flicker_shift"),
    (Op::FlickerSum, "flicker_sum"),
    (Op::FlickerFix, "flicker_fix"),
    (Op::HazeArea, "haze_area"),
    (Op::HazeLight, "haze_light"),
    (Op::HazeDark, "haze_dark"),
    (Op::HazePack, "haze_pack"),
    (Op::HazeSolve, "haze_solve"),
    (Op::Dehaze, "dehaze"),
    (Op::ScreenColor, "screen_color"),
    (Op::ScreenWeigh, "screen_weigh"),
    (Op::ScreenFill, "screen_fill"),
    (Op::ScreenKey, "screen_key"),
    (Op::PatchGap, "patch_gap"),
    (Op::PatchRelax, "patch_relax"),
    (Op::PatchFill, "patch_fill"),
    (Op::LensPrepare, "lens_prepare"),
    (Op::LensBlur, "lens_blur"),
    (Op::LensApply, "lens_apply"),
    (Op::Sharpen, "sharpen"),
    (Op::Steps, "find_steps"),
    (Op::Tilt, "tilt"),
    (Op::Damage, "film_damage"),
    (Op::GlowExtract, "glow_extract"),
    (Op::GlowAdd, "glow_add"),
    (Op::RaysLight, "rays_light"),
    (Op::Rays, "rays"),
    (Op::RaysAdd, "rays_add"),
    (Op::Sweep, "sweep"),
    (Op::Distort, "distort"),
    (Op::Paint, "paint"),
    (Op::Stylize, "stylize"),
    (Op::Trail, "trail"),
    (Op::SkyPicture, "sky_picture"),
    (Op::SkyDraw, "sky_draw"),
    (Op::SkyShare, "sky_share"),
    (Op::SkyGain, "sky_gain"),
    (Op::SkyGaps, "sky_gaps"),
    (Op::SkyJoin, "sky_join"),
    (Op::GateFill, "gate_fill"),
    (Op::Gate, "gate"),
    (Op::HaloPack, "halo_pack"),
    (Op::HaloEdge, "halo_edge"),
    (Op::HaloMend, "halo_mend"),
    (Op::TvBand, "tv_band"),
    (Op::JpegWaves, "jpeg_waves"),
    (Op::JpegRound, "jpeg_round"),
    (Op::JpegJoin, "jpeg_join"),
    (Op::DetailStat, "detail_stat"),
    (Op::DetailFit, "detail_fit"),
    (Op::DetailBest, "detail_best"),
    (Op::DetailFrom, "detail_from"),
    (Op::DetailLack, "detail_lack"),
    (Op::DetailAdd, "detail_add"),
    (Op::Tv, "tv"),
    (Op::Prism, "prism"),
    (Op::MosaicCells, "mosaic_cells"),
    (Op::Mosaic, "mosaic"),
    (Op::Reflect, "reflect_light"),
    (Op::AddLight, "add_light"),
    (Op::Fourier, "fourier"),
    (Op::StarPattern, "star_pattern"),
    (Op::StarTimes, "star_times"),
    (Op::Flare, "flare_add"),
    (Op::Finish, "finish_node"),
    (Op::Parallel, "parallel"),
    (Op::Layer, "layer"),
    (Op::Combine, "combine"),
    (Op::KeyMix, "key_mix"),
    (Op::Object, "object_mask"),
    (Op::ObjectSides, "object_sides"),
    (Op::ObjectSolve, "object_solve"),
    (Op::ObjectFit, "object_fit"),
    (Op::StrandGrid, "strand_grid"),
    (Op::StrandReach, "strand_reach"),
    (Op::StrandKeep, "strand_keep"),
    (Op::ObjectKey, "object_key"),
    (Op::Depth, "fit_depth"),
    (Op::DepthRange, "depth_range"),
    (Op::Slope, "find_slope"),
    (Op::Relight, "relight"),
    (Op::MatteKey, "matte_key"),
    (Op::Repair, "repair"),
    (Op::Lens, "lens"),
    (Op::Warp, "follow"),
    (Op::Eyes, "eyes"),
    (Op::FindDirt, "find_dirt"),
    (Op::FixDirt, "fix_dirt"),
    (Op::Motion, "motion"),
    (Op::Fastest, "fastest"),
    (Op::MotionBlur, "motion_blur"),
    (Op::Temporal, "temporal"),
];

/// Matches `Pass` in `passes.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    size: [u32; 4],
    u: [u32; 8],
    f: [f32; 8],
}

pub(crate) struct Pipelines {
    image_layout: wgpu::BindGroupLayout,
    scope_layout: wgpu::BindGroupLayout,
    pack_layout: wgpu::BindGroupLayout,
    yuv_layout: wgpu::BindGroupLayout,
    ops: Vec<wgpu::ComputePipeline>,
    scopes: wgpu::ComputePipeline,
    quantize: wgpu::ComputePipeline,
    from_yuv: wgpu::ComputePipeline,
    to_yuv: wgpu::ComputePipeline,
    prores: OnceLock<ProRes>,
    lay_over: OnceLock<wgpu::ComputePipeline>,
    edges: Mutex<Option<Arc<EdgeNetwork>>>,
    between: Mutex<Option<Arc<Between>>>,
}

impl Pipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("crispen"),
            source: wgpu::ShaderSource::Wgsl(crate::shader_source().into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(size_of::<Uniform>() as u64),
        };
        let read = buffer(wgpu::BufferBindingType::Storage { read_only: true });
        let write = buffer(wgpu::BufferBindingType::Storage { read_only: false });
        let texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let target = wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let image_layout = layout(
            "image pass",
            &[
                entry(0, uniform),
                entry(1, read),
                entry(2, read),
                entry(3, texture),
                entry(4, texture),
                entry(5, texture),
                entry(6, texture),
                entry(7, target),
            ],
        );
        let scope_layout = layout(
            "scopes",
            &[
                entry(0, uniform),
                entry(1, read),
                entry(3, texture),
                entry(8, write),
            ],
        );
        let pack_layout = layout(
            "quantize",
            &[entry(0, uniform), entry(3, texture), entry(9, write)],
        );
        let yuv_layout = layout(
            "video planes",
            &[entry(0, uniform), entry(7, target), entry(10, read)],
        );
        let pipeline = |name: &str, group: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(group)],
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
        // Translating and compiling so many takes seconds on one thread.
        let images = OPS.iter().map(|(_, name)| (*name, &image_layout));
        let others = [
            ("scopes", &scope_layout),
            ("quantize", &pack_layout),
            ("from_yuv", &yuv_layout),
            ("to_yuv", &pack_layout),
        ];
        let all: Vec<_> = images.chain(others).collect();
        let all = all
            .into_par_iter()
            .map(|(name, group)| pipeline(name, group));
        let mut all: Vec<_> = all.collect();
        let mut last = || all.pop().expect("one for each name");
        let [to_yuv, from_yuv, quantize, scopes] = [last(), last(), last(), last()];
        Self {
            ops: all,
            scopes,
            quantize,
            from_yuv,
            to_yuv,
            prores: OnceLock::new(),
            lay_over: OnceLock::new(),
            edges: Mutex::default(),
            between: Mutex::default(),
            image_layout,
            scope_layout,
            pack_layout,
            yuv_layout,
        }
    }

    fn between(&self, ctx: &Context) -> Result<Arc<Between>, GpuError> {
        let mut between = self.between.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(match &*between {
            Some(b) => b.clone(),
            None => between.insert(Arc::new(Between::new(ctx)?)).clone(),
        })
    }

    /// The network for fine edges, made when it is first needed.
    fn edges(&self, ctx: &Context) -> Result<Arc<EdgeNetwork>, GpuError> {
        let mut edges = self.edges.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(e) = &*edges {
            return Ok(e.clone());
        }
        Ok(edges.insert(Arc::new(EdgeNetwork::new(ctx)?)).clone())
    }

    fn op(&self, op: Op) -> &wgpu::ComputePipeline {
        let i = OPS
            .iter()
            .position(|(o, _)| *o == op)
            .expect("every op has a pipeline");
        &self.ops[i]
    }
}

/// Pixel data in the forms decoders produce, always RGBA.
#[derive(Debug, Clone, Copy)]
pub enum Pixels<'a> {
    U8(&'a [[u8; 4]]),
    U16(&'a [[u16; 4]]),
    F32(&'a [[f32; 4]]),
    /// Planes of a video frame, converted on the GPU.
    Yuv(YuvFormat, &'a [u8]),
}

/// A picture on the GPU, as decoded from its file.
#[derive(Clone)]
pub struct Source {
    view: wgpu::TextureView,
    /// Keeps memory that is reused from being so too early.
    _target: Option<Arc<dyn Any + Send + Sync>>,
    pub width: u32,
    pub height: u32,
}

impl Source {
    /// A picture drawn by someone else on the same device. `keep` is held as long
    /// as the picture is in use.
    pub fn external(
        view: wgpu::TextureView,
        [width, height]: [u32; 2],
        keep: Option<Arc<dyn Any + Send + Sync>>,
    ) -> Self {
        Self {
            view,
            _target: keep,
            width,
            height,
        }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }
}

/// Runs the effects of a plan, some of them on the graphics card.
pub trait GpuEffects: EffectHost {
    /// Hand in the work for an effect whose pictures can stay on the graphics card:
    /// its input, and what it wants to see of other frames. `None` if it needs images.
    fn run_here(
        &mut self,
        _call: &EffectCall,
        _pictures: &[&wgpu::TextureView],
        _size: [u32; 2],
        _to: &wgpu::TextureView,
    ) -> Option<Result<(), EffectError>> {
        None
    }
}

impl GpuEffects for NoEffects {}

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// A finished render. Its memory is reused once every clone is dropped.
#[derive(Clone)]
pub struct Frame {
    target: Arc<Target>,
    pub width: u32,
    pub height: u32,
}

impl Frame {
    pub fn view(&self) -> &wgpu::TextureView {
        &self.target.view
    }

    /// Use the picture as input of another plan.
    pub fn source(&self) -> Source {
        Source {
            view: self.target.view.clone(),
            _target: Some(self.target.clone()),
            width: self.width,
            height: self.height,
        }
    }
}

/// Scope counts on the GPU: histogram, waveform, vectorscope and CIE plot,
/// back to back in the order and layout of [`Scopes`].
#[derive(Clone)]
pub struct ScopeData {
    pub buffer: wgpu::Buffer,
    pub pixels: u32,
}

/// Buffer that is rewritten every frame and grows when needed.
struct Upload {
    buffer: wgpu::Buffer,
    usage: wgpu::BufferUsages,
}

impl Upload {
    fn new(device: &wgpu::Device, usage: wgpu::BufferUsages) -> Self {
        Self {
            buffer: Self::allocate(device, usage, 4096),
            usage,
        }
    }
    fn allocate(device: &wgpu::Device, usage: wgpu::BufferUsages, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crispen upload"),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
    fn write(&mut self, ctx: &Context, bytes: &[u8]) {
        let size = bytes.len() as u64;
        if size > self.buffer.size() {
            self.buffer = Self::allocate(&ctx.device, self.usage, size.next_power_of_two());
        }
        ctx.queue.write_buffer(&self.buffer, 0, bytes);
    }
}

/// A texture that later plans may need again.
struct Kept {
    key: u64,
    target: Arc<Target>,
    /// Renders since it was last needed.
    age: u32,
}

/// Renders plans. Keep one per stream of work; textures and tables are reused
/// between frames.
pub struct Renderer {
    ctx: Context,
    pool: Mutex<Vec<Arc<Target>>>,
    params: Upload,
    luts: Upload,
    luts_key: u64,
    uniforms: Upload,
    staging: Staging,
    scripts: Scripts,
    kept: Vec<Kept>,
}

impl Renderer {
    pub fn new(ctx: &Context) -> Self {
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            pool: Mutex::default(),
            params: Upload::new(&ctx.device, storage),
            luts: Upload::new(&ctx.device, storage),
            luts_key: 0,
            uniforms: Upload::new(&ctx.device, wgpu::BufferUsages::UNIFORM),
            staging: Staging::new(&ctx.device, &ctx.queue),
            scripts: Scripts::default(),
            kept: Vec::new(),
            ctx: ctx.clone(),
        }
    }

    pub fn context(&self) -> &Context {
        &self.ctx
    }

    /// Let go of all memory that is not needed right now, and of what could not be made
    /// for want of memory.
    pub fn clear(&mut self) {
        self.pool = Mutex::default();
        self.kept.clear();
        self.luts_key = 0;
        self.staging.clear();
        self.scripts = Scripts::default();
        for b in [&mut self.params, &mut self.luts, &mut self.uniforms] {
            *b = Upload::new(&self.ctx.device, b.usage);
        }
        // Memory returns once nothing uses it any more.
        if let Err(e) = self.wait() {
            tracing::warn!("{e}");
        }
    }

    /// Fail if anything went wrong on the graphics card meanwhile.
    fn watched<T>(&self, f: impl FnOnce() -> Result<T, GpuError>) -> Result<T, GpuError> {
        let watch = self.ctx.watch();
        let done = f();
        self.ctx
            .check(watch)
            .inspect_err(|_| self.staging.clear())?;
        done
    }

    fn check_size(&self, [width, height]: [u32; 2]) -> Result<(), GpuError> {
        let limits = self.ctx.device.limits();
        let side = limits.max_texture_dimension_2d;
        if width > side || height > side {
            return Err(GpuError::TooLarge {
                width,
                height,
                limit: format!("{side} pixels a side"),
            });
        }
        Ok(())
    }

    /// Copy a picture to the GPU without changing its precision.
    pub fn upload(&self, width: u32, height: u32, pixels: Pixels) -> Result<Source, GpuError> {
        self.watched(|| self.place(width, height, pixels))
    }

    fn place(&self, width: u32, height: u32, pixels: Pixels) -> Result<Source, GpuError> {
        self.check_size([width, height])?;
        let has_unorm16 = self
            .ctx
            .device
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
        let widened: Vec<[f32; 4]>;
        let converted: Image;
        let (count, format, bytes): (usize, _, &[u8]) = match pixels {
            Pixels::U8(p) => (
                p.len(),
                wgpu::TextureFormat::Rgba8Unorm,
                bytemuck::cast_slice(p),
            ),
            Pixels::U16(p) if has_unorm16 => (
                p.len(),
                wgpu::TextureFormat::Rgba16Unorm,
                bytemuck::cast_slice(p),
            ),
            Pixels::U16(p) => {
                widened = p.iter().map(|p| p.map(|v| v as f32 / 65535.0)).collect();
                (p.len(), FORMAT, bytemuck::cast_slice(&widened))
            }
            Pixels::F32(p) => (p.len(), FORMAT, bytemuck::cast_slice(p)),
            Pixels::Yuv(f, data) => {
                if data.len() != f.bytes(width as usize, height as usize) {
                    return Err(GpuError::BadPixels);
                }
                let limit = self.ctx.device.limits().max_storage_buffer_binding_size as usize;
                if data.len() < limit {
                    return Ok(self.convert(width, height, f, data));
                }
                converted = f.to_image(data, width, height);
                let p = &converted.pixels;
                (p.len(), FORMAT, bytemuck::cast_slice(p))
            }
        };
        if count == 0 || count != width as usize * height as usize {
            return Err(GpuError::BadPixels);
        }
        let texture = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("source"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.staging.write_texture(bytes, &texture);
        Ok(Source {
            view: texture.create_view(&Default::default()),
            _target: None,
            width,
            height,
        })
    }

    fn convert(&self, width: u32, height: u32, f: YuvFormat, data: &[u8]) -> Source {
        // Shaders read whole words.
        let planes = self.staging.work(data.len().next_multiple_of(4) as u64);
        self.staging.write_buffer(data, &planes);
        let source = self.convert_planes([width, height], f, false, &planes);
        self.staging.reuse(planes);
        source
    }

    /// Decode a ProRes frame. `layout` tells what its colors mean; samples keep
    /// 12 bits. `None` for kinds of frames that FFmpeg has to decode.
    pub fn upload_prores(
        &self,
        frame: &[u8],
        layout: &YuvFormat,
    ) -> Result<Option<Source>, GpuError> {
        self.watched(|| self.place_prores(frame, layout))
    }

    fn place_prores(&self, frame: &[u8], layout: &YuvFormat) -> Result<Option<Source>, GpuError> {
        let ctx = &self.ctx;
        let prores = ctx
            .pipelines
            .prores
            .get_or_init(|| ProRes::new(&ctx.device));
        let depth = 12;
        let done = prores.decode(&ctx.device, &ctx.queue, &self.staging, frame, depth);
        let Some((size, clear, planes)) = done else {
            return Ok(None);
        };
        self.check_size(size)?;
        let f = YuvFormat { depth, ..*layout };
        let source = self.convert_planes(size, f, clear, &planes);
        self.staging.reuse(planes);
        Ok(Some(source))
    }

    fn convert_planes(
        &self,
        [width, height]: [u32; 2],
        f: YuvFormat,
        clear: bool,
        planes: &wgpu::Buffer,
    ) -> Source {
        let ctx = &self.ctx;
        let target = self.target([width, height]);
        let source = Source {
            view: target.view.clone(),
            _target: Some(target),
            width,
            height,
        };
        let [cw, ch] = f.chroma_size(width as usize, height as usize);
        let [(hx, hy), (lx, ly)] = [f.half, f.on_luma].map(|[x, y]| (x, y));
        let flags = [hx, hy, lx, ly, clear, f.paired]
            .into_iter()
            .enumerate()
            .fold(f.raised() << 8, |bits, (i, on)| bits | (on as u32) << i);
        let m = f.matrix();
        let uniform = self.uniform(
            [width, height],
            [
                cw as u32,
                ch as u32,
                if f.depth > 8 { 2 } else { 1 },
                flags,
                0,
                0,
                0,
                0,
            ],
            [
                m.black, m.y_gain, m.c_gain, m.grey, m.r_cr, m.g_cb, m.g_cr, m.b_cb,
            ],
        );
        self.dispatch(
            [width, height],
            &ctx.pipelines.from_yuv,
            &ctx.pipelines.yuv_layout,
            &[
                uniform_entry(&uniform),
                texture_entry(7, &source.view),
                buffer_entry(10, planes),
            ],
        );
        source
    }

    fn target(&self, [width, height]: [u32; 2]) -> Arc<Target> {
        let free = |t: &Arc<Target>| {
            Arc::strong_count(t) == 1 && [t.texture.width(), t.texture.height()] == [width, height]
        };
        let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(t) = pool.iter().find(|t| free(t)) {
            return t.clone();
        }
        let texture = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("render target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        let t = Arc::new(Target { texture, view });
        pool.push(t.clone());
        t
    }

    /// A frame to write to, with anything in it.
    #[cfg(test)]
    pub(crate) fn blank(&self, [width, height]: [u32; 2]) -> Frame {
        Frame {
            target: self.target([width, height]),
            width,
            height,
        }
    }

    /// Submit a plan that needs one frame and no effects.
    pub fn render(&mut self, plan: &Plan, source: &Source) -> Result<Frame, GpuError> {
        self.render_with(plan, &[source], &mut NoEffects)
    }

    /// Submit a plan. `sources` are the frames listed in [`Plan::sources`].
    /// Returns as soon as the work is queued, unless there are effects that need images:
    /// those run here, on copies.
    pub fn render_with(
        &mut self,
        plan: &Plan,
        sources: &[&Source],
        effects: &mut dyn GpuEffects,
    ) -> Result<Frame, GpuError> {
        let watch = self.ctx.watch();
        let done = self.submit(plan, sources, effects, watch);
        self.ctx.check(watch).inspect_err(|_| self.clear())?;
        done
    }

    fn submit(
        &mut self,
        plan: &Plan,
        sources: &[&Source],
        effects: &mut dyn GpuEffects,
        watch: Watch,
    ) -> Result<Frame, GpuError> {
        let fits =
            |(f, s): (&SourceFrame, &&Source)| plan.textures[f.texture] == [s.width, s.height];
        if plan.sources.len() != sources.len() || !plan.sources.iter().zip(sources).all(fits) {
            return Err(GpuError::BadPixels);
        }
        for size in &plan.textures {
            self.check_size(*size)?;
        }
        self.params
            .write(&self.ctx, bytemuck::cast_slice(&plan.params));
        if plan.luts_key != self.luts_key && plan.luts_key != 0 {
            self.luts.write(&self.ctx, bytemuck::cast_slice(&plan.luts));
            self.luts_key = plan.luts_key;
        }
        let stride = (size_of::<Uniform>() as u32)
            .next_multiple_of(self.ctx.device.limits().min_uniform_buffer_offset_alignment)
            as usize;
        let mut bytes = vec![0u8; stride * plan.passes.len()];
        let mut last_use = vec![0; plan.textures.len()];
        for (i, p) in plan.passes.iter().enumerate() {
            let [w, h] = plan.textures[p.output];
            let uniform = Uniform {
                size: [w, h, 0, 0],
                u: p.u,
                f: p.f,
            };
            bytes[i * stride..][..size_of::<Uniform>()]
                .copy_from_slice(bytemuck::bytes_of(&uniform));
            for t in plan.read_by(p) {
                last_use[t] = i;
            }
        }
        self.uniforms.write(&self.ctx, &bytes);

        let mut live: Vec<Option<Arc<Target>>> = vec![None; plan.textures.len()];
        let ctx = self.ctx.clone();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let mut known = vec![false; plan.passes.len()];
        let mut made = Vec::new();
        for k in &plan.kept {
            if let Some(found) = self.kept.iter_mut().find(|found| found.key == k.key) {
                found.age = 0;
                live[k.texture] = Some(found.target.clone());
                known[k.passes.clone()].fill(true);
            }
        }
        for (i, p) in plan.passes.iter().enumerate() {
            if known[i] {
                continue;
            }
            let [w, h] = plan.textures[p.output];
            let output = self.target([w, h]);
            let view = |id: usize| match &live[id] {
                Some(t) => &t.view,
                None => {
                    let i = plan.sources.iter().position(|s| s.texture == id);
                    &sources[i.expect("passes are ordered")].view
                }
            };
            let input = |slot: usize| {
                let id = p.inputs[slot].or(p.inputs[0]);
                view(id.expect("every pass has an input"))
            };
            let call = (p.op == Op::Effect).then(|| &plan.effects[p.u[0] as usize]);
            if let Some(call) = call
                && let EffectKind::Script(script, params) = &call.kind
            {
                let views = [input(0), call.key.map_or(input(0), view), &output.view];
                let uniform = script.uniform([w, h], call.frame, call.key.is_some(), params);
                self.scripts
                    .run(&ctx, &mut encoder, script, &uniform, views, [w, h]);
            } else if let Some(call) = call {
                let frame = |id: usize| Frame {
                    target: live[id].clone().expect("effects follow a pass"),
                    width: w,
                    height: h,
                };
                let next = ctx.device.create_command_encoder(&Default::default());
                let before = std::mem::replace(&mut encoder, next);
                ctx.queue.submit([before.finish()]);
                let input = p.inputs[0].expect("an effect has an input");
                let all = std::iter::once(input).chain(call.others.iter().map(|o| o.1));
                let targets: Vec<_> = all.map(frame).collect();
                let seen: Vec<_> = targets.iter().map(Frame::view).collect();
                if let Some(done) = effects.run_here(call, &seen, [w, h], &output.view) {
                    done?;
                } else {
                    let others = call.others.iter();
                    let others = others.map(|(f, id)| Ok((*f, self.read(&frame(*id))?)));
                    let input = EffectInput {
                        picture: self.read(&frame(input))?,
                        key: call.key.map(|id| self.read(&frame(id))).transpose()?,
                        others: others.collect::<Result<_, GpuError>>()?,
                    };
                    // An effect may take long, and may keep what it finds for a picture.
                    self.ctx.check(watch)?;
                    let image = effects.run(call, input)?;
                    if [image.width, image.height] != [w, h] {
                        return Err(GpuError::BadPixels);
                    }
                    let bytes = bytemuck::cast_slice(&image.pixels);
                    self.staging.write_texture(bytes, &output.texture);
                }
            } else if p.op == Op::Edges {
                let next = ctx.device.create_command_encoder(&Default::default());
                let before = std::mem::replace(&mut encoder, next);
                ctx.queue.submit([before.finish()]);
                let views = [input(0), input(1), input(2)];
                let network = ctx.pipelines.edges(&ctx)?;
                let tiles = &plan.edges[p.u[0] as usize];
                network.run(&ctx, tiles, views, &output.view, [w, h])?;
            } else {
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &ctx.pipelines.image_layout,
                    entries: &[
                        uniform_entry(&self.uniforms.buffer),
                        buffer_entry(1, &self.params.buffer),
                        buffer_entry(2, &self.luts.buffer),
                        texture_entry(3, input(0)),
                        texture_entry(4, input(1)),
                        texture_entry(5, input(2)),
                        texture_entry(6, input(3)),
                        texture_entry(7, &output.view),
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(ctx.pipelines.op(p.op));
                pass.set_bind_group(0, &group, &[(i * stride) as u32]);
                pass.dispatch_workgroups(w.div_ceil(GROUP), h.div_ceil(GROUP), 1);
            }
            if let Some(k) = plan.kept.iter().find(|k| k.texture == p.output) {
                let (key, target) = (k.key, output.clone());
                made.push(Kept {
                    key,
                    target,
                    age: 0,
                });
            }
            live[p.output] = Some(output);
            for t in plan.read_by(p) {
                if last_use[t] == i && t != plan.output {
                    live[t] = None;
                }
            }
        }
        ctx.queue.submit([encoder.finish()]);
        let [width, height] = plan.textures[plan.output];
        let target = live[plan.output].take().expect("the output was rendered");
        drop(live);
        self.keep(made);
        self.trim();
        Ok(Frame {
            target,
            width,
            height,
        })
    }

    /// Keep textures for later renders. Some may take turns, such as the picture and its
    /// thumbnail, but changing settings must not pile textures up.
    fn keep(&mut self, made: Vec<Kept>) {
        const MOST: usize = 3;
        const OLDEST: u32 = 8;
        for k in &mut self.kept {
            k.age += 1;
        }
        self.kept.extend(made);
        self.kept.retain(|k| k.age <= OLDEST);
        self.kept.sort_by_key(|k| k.age);
        self.kept.truncate(MOST);
    }

    /// Release targets left over from other image sizes.
    fn trim(&self) {
        const IDLE_LIMIT: usize = 12;
        let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        let mut idle = pool.iter().filter(|t| Arc::strong_count(t) == 1).count();
        pool.retain(|t| {
            let drop = idle > IDLE_LIMIT && Arc::strong_count(t) == 1;
            idle -= drop as usize;
            !drop
        });
    }

    /// Queue a measurement of a finished frame encoded in `space`.
    pub fn measure(&self, frame: &Frame, space: ColorSpace) -> ScopeData {
        let device = &self.ctx.device;
        // New buffers start out zeroed.
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scopes"),
            size: (scopes::WORDS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scope params"),
            contents: bytemuck::cast_slice(&scopes::params(space)),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let uniform = self.uniform([frame.width, frame.height], [0; 8], [0.0; 8]);
        self.dispatch(
            [frame.width, frame.height],
            &self.ctx.pipelines.scopes,
            &self.ctx.pipelines.scope_layout,
            &[
                uniform_entry(&uniform),
                buffer_entry(1, &params),
                texture_entry(3, frame.view()),
                buffer_entry(8, &buffer),
            ],
        );
        ScopeData {
            buffer,
            pixels: frame.width * frame.height,
        }
    }

    fn uniform(&self, [w, h]: [u32; 2], u: [u32; 8], f: [f32; 8]) -> wgpu::Buffer {
        self.ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&Uniform {
                    size: [w, h, 0, 0],
                    u,
                    f,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    fn dispatch(
        &self,
        [w, h]: [u32; 2],
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        entries: &[wgpu::BindGroupEntry],
    ) {
        let group = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries,
            });
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[0]);
            pass.dispatch_workgroups(w.div_ceil(GROUP), h.div_ceil(GROUP), 1);
        }
        self.ctx.queue.submit([encoder.finish()]);
    }

    /// Wait for a measurement and copy it back.
    pub fn read_scopes(&self, data: &ScopeData) -> Result<Scopes, GpuError> {
        self.watched(|| self.fetch_scopes(data))
    }

    fn fetch_scopes(&self, data: &ScopeData) -> Result<Scopes, GpuError> {
        self.read_buffer(&data.buffer, |bytes| {
            let words: &[u32] = bytemuck::cast_slice(bytes);
            let (histogram, rest) = words.split_at(scopes::LEVELS * 4);
            let (waveform, rest) = rest.split_at(scopes::WAVEFORM_COLUMNS * scopes::LEVELS * 4);
            let (vectorscope, cie) =
                rest.split_at(scopes::VECTORSCOPE_SIZE * scopes::VECTORSCOPE_SIZE);
            Scopes {
                histogram: bytemuck::cast_slice(histogram).to_vec(),
                waveform: bytemuck::cast_slice(waveform).to_vec(),
                vectorscope: vectorscope.to_vec(),
                cie: cie.to_vec(),
            }
        })
    }

    /// Read a work buffer and hand it back.
    fn read_work<T>(&self, src: wgpu::Buffer, f: impl FnOnce(&[u8]) -> T) -> Result<T, GpuError> {
        let read = self.read_buffer(&src, f);
        self.staging.reuse(src);
        read
    }

    fn read_buffer<T>(
        &self,
        src: &wgpu::Buffer,
        f: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, GpuError> {
        let staging = self.staging(src.size())?;
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, src.size());
        self.ctx.queue.submit([encoder.finish()]);
        self.map(staging, f)
    }

    fn staging(&self, size: u64) -> Result<wgpu::Buffer, GpuError> {
        let limit = self.ctx.device.limits().max_buffer_size;
        if size > limit {
            return Err(GpuError::Readback(format!(
                "{size} bytes exceeds the buffer limit of {limit}"
            )));
        }
        Ok(self.staging.readback(size))
    }

    fn map<T>(&self, staging: wgpu::Buffer, f: impl FnOnce(&[u8]) -> T) -> Result<T, GpuError> {
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let failed = |e: String| GpuError::Readback(e);
        self.ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| failed(e.to_string()))?;
        rx.recv()
            .map_err(|e| failed(e.to_string()))?
            .map_err(|e| failed(e.to_string()))?;
        let result = f(&slice
            .get_mapped_range()
            .map_err(|e| failed(e.to_string()))?);
        self.staging.done(staging);
        Ok(result)
    }

    /// Wait for a frame and copy it back at full precision.
    pub fn read(&self, frame: &Frame) -> Result<Image, GpuError> {
        self.watched(|| self.fetch(frame))
    }

    fn fetch(&self, frame: &Frame) -> Result<Image, GpuError> {
        let row = frame.width * 16;
        let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = self.staging(stride as u64 * frame.height as u64)?;
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            frame.target.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
            },
            frame.target.texture.size(),
        );
        self.ctx.queue.submit([encoder.finish()]);
        self.map(staging, |bytes| {
            // Rows are padded to a whole number of pixels.
            let padded: &[[f32; 4]] = bytemuck::cast_slice(bytes);
            let (w, wide) = (frame.width as usize, stride as usize / 16);
            let pixels = (0..w * frame.height as usize)
                .into_par_iter()
                .with_min_len(1 << 14)
                .map(|i| padded[i / w * wide + i % w])
                .collect();
            Image {
                width: frame.width,
                height: frame.height,
                pixels,
            }
        })
    }

    /// Run a pass that packs a frame into `size` bytes, and read them.
    /// Pack a picture into a work buffer of this many bytes.
    fn packed(
        &self,
        picture: &Source,
        pipeline: &wgpu::ComputePipeline,
        (size, groups): (u64, [u32; 2]),
        uniform: &wgpu::Buffer,
    ) -> Result<wgpu::Buffer, GpuError> {
        let limit = self.ctx.device.limits().max_storage_buffer_binding_size;
        if size > limit {
            let (width, height) = (picture.width, picture.height);
            return Err(GpuError::TooLarge {
                width,
                height,
                limit: format!("{limit} byte buffers"),
            });
        }
        let buffer = self.staging.work(size);
        self.dispatch(
            groups,
            pipeline,
            &self.ctx.pipelines.pack_layout,
            &[
                uniform_entry(uniform),
                texture_entry(3, &picture.view),
                buffer_entry(9, &buffer),
            ],
        );
        Ok(buffer)
    }

    fn quantized<T>(
        &self,
        frame: &Frame,
        bits: u32,
        f: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, GpuError> {
        let size = [frame.width, frame.height];
        let bytes = frame.width as u64 * frame.height as u64 * (bits as u64 / 2);
        let uniform = self.uniform(size, [bits, 0, 0, 0, 0, 0, 0, 0], [0.0; 8]);
        let pipeline = &self.ctx.pipelines.quantize;
        let buffer = self.packed(&frame.source(), pipeline, (bytes, size), &uniform)?;
        self.read_work(buffer, f)
    }

    /// Wait for a frame and copy it back as planes for a video encoder, like
    /// [`YuvFormat::encode`]. `None` if a row does not fill whole 32-bit words.
    pub fn read_yuv(&self, picture: &Source, f: &YuvFormat) -> Result<Option<Vec<u8>>, GpuError> {
        let pending = self.start_yuv(picture, f)?;
        pending.map(|p| p.wait()?.copy()).transpose()
    }

    /// [`Self::read_yuv`] without waiting, so another frame can start meanwhile.
    pub fn start_yuv(&self, picture: &Source, f: &YuvFormat) -> Result<Option<Pending>, GpuError> {
        self.watched(|| self.begin_yuv(picture, f))
    }

    fn begin_yuv(&self, picture: &Source, f: &YuvFormat) -> Result<Option<Pending>, GpuError> {
        let copy = |from: &[u8]| {
            let mut to = spare::take(from.len());
            const PART: usize = 1 << 18;
            let parts = to.par_chunks_mut(PART).zip(from.par_chunks(PART));
            parts.for_each(|(to, from)| to.copy_from_slice(from));
            Some(to)
        };
        let planes = self.planes(picture, f, false)?;
        planes.map(|b| self.start_read(b, copy)).transpose()
    }

    fn start_read(
        &self,
        src: wgpu::Buffer,
        copy: impl FnOnce(&[u8]) -> Option<Vec<u8>> + Send + 'static,
    ) -> Result<Pending, GpuError> {
        let buffer = self.staging(src.size())?;
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&src, 0, &buffer, 0, src.size());
        let submission = self.ctx.queue.submit([encoder.finish()]);
        self.staging.reuse(src);
        let (tx, mapped) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        Ok(Pending {
            device: self.ctx.device.clone(),
            submission,
            mapped,
            arrived: Arrived {
                staging: self.staging.clone(),
                buffer,
                copy: Box::new(copy),
            },
        })
    }

    /// Encode a picture as a ProRes frame: 422 HQ, or 4444 with alpha if chroma has
    /// its full width. `layout` tells how its colors
    /// become planes, and `colors` are the code points naming them. `None` for
    /// sizes that FFmpeg has to encode.
    pub fn encode_prores(
        &self,
        picture: &Source,
        layout: &YuvFormat,
        colors: [u8; 3],
    ) -> Result<Option<Vec<u8>>, GpuError> {
        let pending = self.start_prores(picture, layout, colors)?;
        pending.map(|p| p.wait()?.copy()).transpose()
    }

    /// [`Self::encode_prores`] without waiting, so another frame can start
    /// meanwhile.
    pub fn start_prores(
        &self,
        picture: &Source,
        layout: &YuvFormat,
        colors: [u8; 3],
    ) -> Result<Option<Pending>, GpuError> {
        self.watched(|| self.begin_prores(picture, layout, colors))
    }

    fn begin_prores(
        &self,
        picture: &Source,
        layout: &YuvFormat,
        colors: [u8; 3],
    ) -> Result<Option<Pending>, GpuError> {
        let size = [picture.width, picture.height];
        // The encoder rounds later, so it gets more than the format's ten bits.
        let depth = 12;
        let clear = !layout.half[0];
        if layout.half[1] || size.iter().any(|v| *v > u16::MAX as u32) {
            return Ok(None);
        }
        let Some(planes) = self.planes(picture, &YuvFormat { depth, ..*layout }, clear)? else {
            return Ok(None);
        };
        let ctx = &self.ctx;
        let prores = ctx
            .pipelines
            .prores
            .get_or_init(|| ProRes::new(&ctx.device));
        let code = prores.encode(
            &ctx.device,
            &ctx.queue,
            &self.staging,
            &planes,
            size,
            depth,
            clear,
        );
        let Some(code) = code else {
            return Ok(None);
        };
        self.staging.reuse(planes);
        let last_step = prores.last_step();
        let pending = self.start_read(code, move |b| {
            let word = |i: usize| u32::from_le_bytes(*b[i * 4..].first_chunk().expect("a header"));
            let (step, len) = (word(0) as usize, word(1));
            last_step.store(step as u32, Ordering::Relaxed);
            let mut frame = copied(b.get(..len as usize)?);
            let head = crispen_core::prores::header(size, step, len, colors, clear);
            frame[..HEADER].copy_from_slice(&head);
            Some(frame)
        });
        pending.map(Some)
    }

    /// Convert a picture to planes, with alpha of 16 bits behind them if it is `clear`.
    /// `None` if a row does not fill whole words.
    fn planes(
        &self,
        picture: &Source,
        f: &YuvFormat,
        clear: bool,
    ) -> Result<Option<wgpu::Buffer>, GpuError> {
        let (w, h) = (picture.width as usize, picture.height as usize);
        let per_word = if f.depth > 8 { 2 } else { 4 };
        if !w.is_multiple_of(per_word << f.half[0] as usize) {
            return Ok(None);
        }
        let m = f.matrix();
        let flag = |b: bool| b as u32;
        let ([half_x, half_y], [on_x, on_y]) = (f.half.map(flag), f.on_luma.map(flag));
        let uniform = self.uniform(
            [picture.width, picture.height],
            [
                f.depth,
                half_x,
                half_y,
                flag(f.paired),
                on_x,
                on_y,
                flag(clear),
                0,
            ],
            [
                f.weights[0],
                f.weights[1],
                m.y_gain,
                m.black,
                m.c_gain,
                m.grey,
                m.r_cr,
                m.b_cb,
            ],
        );
        let groups = [picture.width / per_word as u32, picture.height];
        let alpha = if clear { w * h * 2 } else { 0 };
        let size = ((f.bytes(w, h) + alpha) as u64, groups);
        let pipeline = &self.ctx.pipelines.to_yuv;
        self.packed(picture, pipeline, size, &uniform).map(Some)
    }

    /// Wait for a frame and copy it back as 8-bit RGBA.
    pub fn read_rgba8(&self, frame: &Frame) -> Result<Vec<u8>, GpuError> {
        self.watched(|| self.quantized(frame, 8, copied))
    }

    /// Wait for a frame and copy it back as 16-bit RGBA.
    pub fn read_rgba16(&self, frame: &Frame) -> Result<Vec<u16>, GpuError> {
        self.watched(|| self.quantized(frame, 16, |b| copied(bytemuck::cast_slice(b))))
    }

    /// What lies between two frames of the same size, `moment` of the way from the first to
    /// the last, with everything on its way. `light` says that the values are light and not
    /// codes.
    pub fn between(
        &self,
        frames: [&Frame; 2],
        moment: f32,
        light: bool,
    ) -> Result<Frame, GpuError> {
        self.gap(frames, moment, light, |b, gap| b.run(&self.ctx, gap))
    }

    /// Two frames of the same size that show through each other: the first alone at 0, the
    /// last at 1. `limited` ones end at black and white before.
    pub fn blend(
        &self,
        frames: [&Frame; 2],
        moment: f32,
        limited: bool,
    ) -> Result<Frame, GpuError> {
        self.gap(frames, moment, false, |b, gap| {
            b.blend(&self.ctx, gap, limited);
            Ok(())
        })
    }

    fn gap(
        &self,
        [first, last]: [&Frame; 2],
        moment: f32,
        light: bool,
        fill: impl FnOnce(&Between, &Gap) -> Result<(), GpuError>,
    ) -> Result<Frame, GpuError> {
        let size = [first.width, first.height];
        if size != [last.width, last.height] {
            return Err(GpuError::BadPixels);
        }
        self.watched(|| {
            let target = self.target(size);
            let gap = Gap {
                first: first.view(),
                last: last.view(),
                size,
                moment,
                light,
                to: &target.view,
            };
            fill(&*self.ctx.pipelines.between(&self.ctx)?, &gap)?;
            Ok(Frame { target, ..*first })
        })
    }

    pub fn black(&self, [width, height]: [u32; 2]) -> Result<Frame, GpuError> {
        self.check_size([width, height])?;
        self.watched(|| {
            let target = self.target([width, height]);
            let between = self.ctx.pipelines.between(&self.ctx)?;
            between.black(&self.ctx, [width, height], &target.view);
            Ok(Frame {
                target,
                width,
                height,
            })
        })
    }

    /// The frame with small pictures over it, each with the place of its upper left corner.
    /// Their colors are already multiplied by their opacity. With `limited` the frame ends
    /// at black and white below them. `frame` stays as it is.
    pub fn lay_over(
        &self,
        frame: &Frame,
        pictures: &[(&Source, [u32; 2])],
        limited: bool,
    ) -> Result<Frame, GpuError> {
        self.watched(|| {
            let fits = |(p, at): &(&Source, [u32; 2])| {
                at[0] + p.width <= frame.width && at[1] + p.height <= frame.height
            };
            if !pictures.iter().all(fits) {
                return Err(GpuError::BadPixels);
            }
            let device = &self.ctx.device;
            let pipeline = self.ctx.pipelines.lay_over.get_or_init(|| {
                let source = include_str!("../shaders/lay_over.wgsl");
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            });
            let out = self.target([frame.width, frame.height]);
            let mut encoder = device.create_command_encoder(&Default::default());
            let size = |width, height| wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            encoder.copy_texture_to_texture(
                frame.target.texture.as_image_copy(),
                out.texture.as_image_copy(),
                size(frame.width, frame.height),
            );
            for (picture, [x, y]) in pictures {
                let [w, h] = [picture.width, picture.height];
                // What is there so far, also of the pictures before.
                let under = self.target([w, h]);
                let from = wgpu::TexelCopyTextureInfo {
                    origin: wgpu::Origin3d { x: *x, y: *y, z: 0 },
                    ..out.texture.as_image_copy()
                };
                encoder.copy_texture_to_texture(from, under.texture.as_image_copy(), size(w, h));
                let place = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&[*x, *y, w, h, limited as u32, 0]),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
                let view = wgpu::BindingResource::TextureView;
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        entry(0, place.as_entire_binding()),
                        entry(1, view(&picture.view)),
                        entry(2, view(&under.view)),
                        entry(3, view(&out.view)),
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            self.ctx.queue.submit([encoder.finish()]);
            Ok(Frame {
                target: out,
                ..*frame
            })
        })
    }

    /// Block until everything submitted so far has finished.
    pub fn wait(&self) -> Result<(), GpuError> {
        let r = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        r.map(|_| ()).map_err(|e| GpuError::Readback(e.to_string()))
    }
}

/// A result the GPU is still working on.
pub struct Pending {
    device: wgpu::Device,
    submission: Option<wgpu::SubmissionIndex>,
    mapped: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    arrived: Arrived,
}

impl Pending {
    /// Wait until the GPU is done with it. Starting other work on another thread
    /// waits as well meanwhile, so start that first.
    pub fn wait(self) -> Result<Arrived, GpuError> {
        let failed = |e: String| GpuError::Readback(e);
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: self.submission,
                timeout: None,
            })
            .map_err(|e| failed(e.to_string()))?;
        self.mapped
            .recv()
            .map_err(|e| failed(e.to_string()))?
            .map_err(|e| failed(e.to_string()))?;
        Ok(self.arrived)
    }
}

/// A finished result in memory shared with the GPU.
pub struct Arrived {
    staging: Staging,
    buffer: wgpu::Buffer,
    copy: Box<dyn FnOnce(&[u8]) -> Option<Vec<u8>> + Send>,
}

impl Arrived {
    /// Copy it to ordinary memory. This can happen on any thread.
    pub fn copy(self) -> Result<Vec<u8>, GpuError> {
        let view = self.buffer.slice(..).get_mapped_range();
        let view = view.map_err(|e| GpuError::Readback(e.to_string()))?;
        let bytes = (self.copy)(&view);
        drop(view);
        self.staging.done(self.buffer);
        bytes.ok_or_else(|| GpuError::Readback("a frame is larger than its memory".into()))
    }
}

/// Copy a picture on all cores; most of the time goes into touching new memory.
fn copied<T: Copy + Send + Sync>(from: &[T]) -> Vec<T> {
    from.par_iter().with_min_len(1 << 17).copied().collect()
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn uniform_entry(buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding: 0,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: wgpu::BufferSize::new(size_of::<Uniform>() as u64),
        }),
    }
}

fn texture_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}
