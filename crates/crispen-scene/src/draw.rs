//! Draws a scene with four samples a pixel, and remembers which object each
//! sample shows.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use crispen_core::Image;
use crispen_gpu::DeviceExt as _;
use crispen_gpu::{Context, GpuError, Source, wgpu};
use glam::{Mat4, Vec3, Vec4};
use rayon::prelude::*;

use crate::light::{LEVELS, SHARES, Surroundings, mirror_shares};
use crate::pose::Pose;
use crate::{
    Alpha, ColorMap, LightKind, MapUse, Material, Scene, SceneError, SceneSettings, Texels, Vertex,
    Wrap,
};

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const IDS: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Uint;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SAMPLES: u32 = 4;
const SHADOW_SIDE: u32 = 4096;
/// Where the sun of the settings comes from.
const KEY_FROM: Vec3 = Vec3::new(-0.5, 0.8, 0.55);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameData {
    projection: Mat4,
    backward: Mat4,
    shadow: Mat4,
    eye: Vec4,
    background: Vec4,
    around: Vec4,
    scale: Vec4,
    counts: [u32; 4],
    matte: [Vec4; 9],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightData {
    at: Vec4,
    toward: Vec4,
    color: Vec4,
    cone: Vec4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectData {
    matrices: u32,
    skinned: u32,
    id: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialData {
    base: Vec4,
    emission: Vec4,
    surface: Vec4,
    flags: Vec4,
    maps: [[Vec4; 2]; 5],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Layer {
    Solid,
    Glass,
    GlassId,
    Shadow,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Kind {
    layer: Layer,
    /// Which side of the triangles is left out: none, back or front.
    hidden: Option<bool>,
}

struct Pipelines {
    surfaces: HashMap<Kind, wgpu::RenderPipeline>,
    backdrop: wgpu::RenderPipeline,
    halve: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    adopt: wgpu::RenderPipeline,
    covered: wgpu::RenderPipeline,
    picked: wgpu::RenderPipeline,
    frame_layout: wgpu::BindGroupLayout,
    material_layout: wgpu::BindGroupLayout,
}

struct PartData {
    /// `None` where the shape changes; those are kept by the renderer.
    vertices: Option<wgpu::Buffer>,
    indices: wgpu::Buffer,
    count: u32,
    center: Vec3,
}

/// A scene on a graphics card, for any number of renderers.
pub struct SharedScene {
    ctx: Context,
    pub scene: Arc<Scene>,
    pipelines: Pipelines,
    meshes: Vec<Vec<PartData>>,
    /// By texture: as color and as plain numbers, where used so.
    pictures: Vec<[Option<wgpu::TextureView>; 2]>,
    white: wgpu::TextureView,
    shares: wgpu::TextureView,
    materials: Vec<wgpu::BindGroup>,
    smooth: wgpu::Sampler,
}

/// A graded color map, ready to be drawn with.
#[derive(Clone)]
pub struct GradedMap(wgpu::TextureView);

/// A scene drawn once.
#[derive(Clone)]
pub struct Drawn {
    color: Arc<wgpu::Texture>,
    ids: Arc<wgpu::Texture>,
}

impl Drawn {
    /// The picture in linear Rec.709.
    pub fn picture(&self) -> Source {
        source(&self.color)
    }
}

fn source(t: &Arc<wgpu::Texture>) -> Source {
    let view = t.create_view(&Default::default());
    Source::external(view, [t.width(), t.height()], Some(t.clone()))
}

fn layout(
    device: &wgpu::Device,
    label: &str,
    stages: wgpu::ShaderStages,
    entries: impl IntoIterator<Item = (u32, wgpu::BindingType)>,
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = entries
        .into_iter()
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: stages,
            ty,
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn buffer_type(ty: wgpu::BufferBindingType) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn texture_type(sample_type: wgpu::TextureSampleType, multisampled: bool) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled,
    }
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = |label, code: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            })
        };
        let scene = module("scene", include_str!("../shaders/scene.wgsl"));
        let pictures = module("pictures", include_str!("../shaders/pictures.wgsl"));
        let filtered = texture_type(wgpu::TextureSampleType::Float { filterable: true }, false);
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let uniform = buffer_type(wgpu::BufferBindingType::Uniform);
        let storage = buffer_type(wgpu::BufferBindingType::Storage { read_only: true });
        let frame_layout = layout(
            device,
            "scene",
            wgpu::ShaderStages::VERTEX_FRAGMENT,
            [
                (0, uniform),
                (1, storage),
                (2, storage),
                (3, storage),
                (4, filtered),
                (5, sampler),
                (6, texture_type(wgpu::TextureSampleType::Depth, false)),
                (
                    7,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                ),
                (8, filtered),
            ],
        );
        // The shadow is drawn while it cannot be read.
        let shadow_layout = layout(
            device,
            "shadow",
            wgpu::ShaderStages::VERTEX_FRAGMENT,
            [(0, uniform), (2, storage), (3, storage)],
        );
        let material_layout = layout(
            device,
            "material",
            wgpu::ShaderStages::FRAGMENT,
            std::iter::once((0, uniform))
                .chain((1..=5).map(|i| (i, filtered)))
                .chain((6..=10).map(|i| (i, sampler))),
        );
        let join = |groups: &[&wgpu::BindGroupLayout]| {
            let groups: Vec<_> = groups.iter().copied().map(Some).collect();
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scene"),
                bind_group_layouts: &groups,
                immediate_size: 0,
            })
        };
        let (whole, whole_shadow) = (
            join(&[&frame_layout, &material_layout]),
            join(&[&shadow_layout, &material_layout]),
        );
        let vertices = wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x4,
                4 => Float32x4, 5 => Uint16x4, 6 => Float32x4
            ],
        };
        let target = |format, blend, on| {
            Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: if on {
                    wgpu::ColorWrites::ALL
                } else {
                    wgpu::ColorWrites::empty()
                },
            })
        };
        let surface = |k: Kind| {
            let over = wgpu::BlendState::ALPHA_BLENDING;
            let targets = match k.layer {
                Layer::Solid => vec![target(COLOR, None, true), target(IDS, None, true)],
                Layer::Glass => vec![target(COLOR, Some(over), true), target(IDS, None, false)],
                Layer::GlassId => vec![target(COLOR, None, false), target(IDS, None, true)],
                Layer::Shadow => Vec::new(),
            };
            let shadow = k.layer == Layer::Shadow;
            let (vertex, fragment) = match k.layer {
                Layer::Solid => ("place", "solid"),
                Layer::Glass => ("place", "glass"),
                Layer::GlassId => ("place", "glass_id"),
                Layer::Shadow => ("place_shadow", "cut_shadow"),
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: Some(if shadow { &whole_shadow } else { &whole }),
                vertex: wgpu::VertexState {
                    module: &scene,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: &[Some(vertices.clone())],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: k.hidden.map(|front| {
                        if front {
                            wgpu::Face::Front
                        } else {
                            wgpu::Face::Back
                        }
                    }),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(matches!(k.layer, Layer::Solid | Layer::Shadow)),
                    // Seen from the camera, near is 1 and far 0.
                    depth_compare: Some(if shadow {
                        wgpu::CompareFunction::LessEqual
                    } else {
                        wgpu::CompareFunction::GreaterEqual
                    }),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: if shadow { 2 } else { 0 },
                        slope_scale: if shadow { 2.0 } else { 0.0 },
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState {
                    count: if shadow { 1 } else { SAMPLES },
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &scene,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let mut surfaces = HashMap::new();
        for layer in [Layer::Solid, Layer::Glass, Layer::GlassId, Layer::Shadow] {
            for hidden in [None, Some(false), Some(true)] {
                let k = Kind { layer, hidden };
                surfaces.insert(k, surface(k));
            }
        }
        // `None` as layout: made from what the shader uses.
        let cover =
            |module, entry, layout, targets: &[Option<wgpu::ColorTargetState>], behind: bool| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(entry),
                    layout,
                    vertex: wgpu::VertexState {
                        module,
                        entry_point: Some("cover"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: behind.then(|| wgpu::DepthStencilState {
                        format: DEPTH,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: if behind { SAMPLES } else { 1 },
                        ..Default::default()
                    },
                    fragment: Some(wgpu::FragmentState {
                        module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
        let simple =
            |entry, format| cover(&pictures, entry, None, &[target(format, None, true)], false);
        let formats = [COLOR, wgpu::TextureFormat::Rgba8Unorm];
        Self {
            backdrop: cover(
                &scene,
                "backdrop",
                Some(&whole),
                &[target(COLOR, None, true), target(IDS, None, true)],
                true,
            ),
            halve: formats
                .into_iter()
                .map(|f| (f, simple("halve", f)))
                .collect(),
            adopt: simple("adopt", COLOR),
            covered: simple("covered", COLOR),
            picked: simple("picked", wgpu::TextureFormat::R32Uint),
            surfaces,
            frame_layout,
            material_layout,
        }
    }
}

fn target_texture(
    device: &wgpu::Device,
    size: [u32; 2],
    levels: u32,
    samples: u32,
    format: wgpu::TextureFormat,
    more: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | more,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Draw one triangle over a whole picture.
fn fill(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    entries: &[wgpu::BindGroupEntry],
    to: &wgpu::TextureView,
) {
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries,
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: to,
            depth_slice: None,
            resolve_target: None,
            ops: Default::default(),
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.draw(0..3, 0..1);
}

fn bind(binding: u32, resource: wgpu::BindingResource) -> wgpu::BindGroupEntry {
    wgpu::BindGroupEntry { binding, resource }
}

fn view_of(t: &wgpu::Texture, level: u32) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor {
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

impl SharedScene {
    pub fn new(ctx: &Context, scene: Arc<Scene>) -> Result<Arc<Self>, SceneError> {
        let device = &ctx.device;
        let side = device.limits().max_texture_dimension_2d;
        for t in &scene.textures {
            let [width, height] = t.size;
            if width > side || height > side {
                let limit = format!("{side} pixels a side");
                return Err(GpuError::TooLarge {
                    width,
                    height,
                    limit,
                }
                .into());
            }
        }
        let largest = device.limits().max_buffer_size;
        let buffer = |bytes: &[u8], usage| {
            if bytes.len() as u64 > largest {
                let e = format!("a mesh needs more than the {largest} bytes this GPU allows");
                return Err(SceneError::Settings(e));
            }
            Ok(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mesh"),
                    contents: bytes,
                    usage,
                }),
            )
        };
        let part = |p: &crate::Part| {
            let vertices = p.shapes.is_empty().then(|| {
                buffer(
                    bytemuck::cast_slice(&p.vertices),
                    wgpu::BufferUsages::VERTEX,
                )
            });
            let sum: Vec3 = p.vertices.iter().map(|v| v.at).sum();
            Ok::<_, SceneError>(PartData {
                vertices: vertices.transpose()?,
                indices: buffer(bytemuck::cast_slice(&p.indices), wgpu::BufferUsages::INDEX)?,
                count: p.indices.len() as u32,
                center: sum / p.vertices.len().max(1) as f32,
            })
        };
        let meshes = scene
            .meshes
            .iter()
            .map(|m| m.iter().map(part).collect::<Result<Vec<_>, _>>())
            .collect::<Result<Vec<_>, _>>()?;
        let pipelines = Pipelines::new(device);
        let smooth = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let table = |label, side: usize, format, texels: &[u8]| {
            let side = side as u32;
            let t = wgpu::util::DeviceExt::create_texture_with_data(
                device,
                &ctx.queue,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                texels,
            );
            t.create_view(&Default::default())
        };
        let white = table("white", 1, wgpu::TextureFormat::Rgba8Unorm, &[255; 4]);
        let shares = table(
            "mirror shares",
            SHARES,
            wgpu::TextureFormat::Rg16Float,
            bytemuck::cast_slice(&mirror_shares()),
        );
        let mut shared = Self {
            ctx: ctx.clone(),
            pipelines,
            meshes,
            pictures: vec![[None, None]; scene.textures.len()],
            white,
            shares,
            materials: Vec::new(),
            smooth,
            scene: scene.clone(),
        };
        for m in &scene.materials {
            let uses = [
                (&m.base_map, 0),
                (&m.emission_map, 0),
                (&m.rough_map, 1),
                (&m.normal_map, 1),
                (&m.occlusion_map, 1),
            ];
            for (map, numbers) in uses {
                if let Some(t) = map.map(|m| m.texture)
                    && shared.pictures[t][numbers].is_none()
                {
                    shared.pictures[t][numbers] = Some(shared.picture(t, numbers == 0));
                }
            }
        }
        shared.materials = scene
            .materials
            .iter()
            .map(|m| shared.material(m, [None, None]))
            .collect();
        Ok(Arc::new(shared))
    }

    fn picture(&self, texture: usize, color: bool) -> wgpu::TextureView {
        let t = &self.scene.textures[texture];
        let half = half::f16::from_f32;
        let linear = |v: f32| half(if color { crate::to_linear(v) } else { v });
        let wide: Vec<[half::f16; 4]>;
        let (format, row, bytes): (_, _, &[u8]) = match &t.texels {
            // Graphics cards decode sRGB textures to within 0.3% only.
            Texels::U8(p) if color => {
                let table: Vec<_> = (0..256).map(|v| linear(v as f32 / 255.0)).collect();
                let decode = |&[r, g, b, a]: &[u8; 4]| {
                    let [r, g, b] = [r, g, b].map(|v| table[usize::from(v)]);
                    [r, g, b, half(f32::from(a) / 255.0)]
                };
                wide = p.par_iter().map(decode).collect();
                (COLOR, 8, bytemuck::cast_slice(&wide))
            }
            Texels::U8(p) => (wgpu::TextureFormat::Rgba8Unorm, 4, bytemuck::cast_slice(p)),
            Texels::U16(p) => {
                let decode = |p: &[u16; 4]| {
                    let [r, g, b, a] = p.map(|v| f32::from(v) / 65535.0);
                    [linear(r), linear(g), linear(b), half(a)]
                };
                wide = p.par_iter().map(decode).collect();
                (COLOR, 8, bytemuck::cast_slice(&wide))
            }
        };
        let texture = self.with_levels(t.size, format);
        self.ctx.queue.write_texture(
            texture.as_image_copy(),
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(t.size[0] * row),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: t.size[0],
                height: t.size[1],
                depth_or_array_layers: 1,
            },
        );
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        self.halve(&mut encoder, &texture);
        self.ctx.queue.submit([encoder.finish()]);
        texture.create_view(&Default::default())
    }

    fn with_levels(&self, size: [u32; 2], format: wgpu::TextureFormat) -> wgpu::Texture {
        let levels = size[0].max(size[1]).ilog2() + 1;
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        target_texture(&self.ctx.device, size, levels, 1, format, usage)
    }

    fn halve(&self, encoder: &mut wgpu::CommandEncoder, t: &wgpu::Texture) {
        for level in 1..t.mip_level_count() {
            let from = view_of(t, level - 1);
            let entries = [
                bind(0, wgpu::BindingResource::TextureView(&from)),
                bind(1, wgpu::BindingResource::Sampler(&self.smooth)),
            ];
            let pipeline = &self.pipelines.halve[&t.format()];
            fill(
                &self.ctx.device,
                encoder,
                pipeline,
                &entries,
                &view_of(t, level),
            );
        }
    }

    /// A material, drawn with graded color maps where given. Those have the plain
    /// color in them already.
    fn material(&self, m: &Material, graded: [Option<&GradedMap>; 2]) -> wgpu::BindGroup {
        let device = &self.ctx.device;
        let maps = [
            &m.base_map,
            &m.emission_map,
            &m.rough_map,
            &m.normal_map,
            &m.occlusion_map,
        ];
        let place = |i: usize| {
            let m = maps[i];
            let [u, v] = m.map_or([Vec3::X, Vec3::Y], |m| m.place);
            [
                u.extend(m.map_or(0.0, |m| m.uv as f32)),
                v.extend(m.is_some() as u32 as f32),
            ]
        };
        let base = match graded[0] {
            Some(_) => Vec3::ONE.extend(m.base.w),
            None => m.base,
        };
        let emission = if graded[1].is_some() {
            Vec3::ONE
        } else {
            m.emission
        };
        let cutoff = if let Alpha::Cut(a) = m.alpha { a } else { -1.0 };
        let data = MaterialData {
            base,
            emission: emission.extend(m.emission_strength),
            surface: Vec4::new(m.metallic, m.roughness, m.normal_scale, m.occlusion),
            flags: Vec4::new(cutoff, m.unlit as u32 as f32, 0.0, 0.0),
            maps: std::array::from_fn(place),
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("material"),
            contents: bytemuck::bytes_of(&data),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let view = |i: usize| -> &wgpu::TextureView {
            if let Some(Some(g)) = graded.get(i) {
                return &g.0;
            }
            let numbers = (i >= 2) as usize;
            maps[i]
                .and_then(|m| self.pictures[m.texture][numbers].as_ref())
                .unwrap_or(&self.white)
        };
        let samplers = maps.map(|m| self.sampler(m.as_ref()));
        let mut entries = vec![bind(0, uniform.as_entire_binding())];
        for i in 0..5 {
            entries.push(bind(
                1 + i as u32,
                wgpu::BindingResource::TextureView(view(i)),
            ));
        }
        for (i, s) in samplers.iter().enumerate() {
            entries.push(bind(6 + i as u32, wgpu::BindingResource::Sampler(s)));
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material"),
            layout: &self.pipelines.material_layout,
            entries: &entries,
        })
    }

    fn sampler(&self, m: Option<&MapUse>) -> wgpu::Sampler {
        let wrap = |w| match w {
            Wrap::Repeat => wgpu::AddressMode::Repeat,
            Wrap::Mirror => wgpu::AddressMode::MirrorRepeat,
            Wrap::Clamp => wgpu::AddressMode::ClampToEdge,
        };
        let smooth = m.is_none_or(|m| m.smooth);
        let filter = if smooth {
            wgpu::FilterMode::Linear
        } else {
            wgpu::FilterMode::Nearest
        };
        let [u, v] = m.map_or([Wrap::Repeat; 2], |m| m.wrap).map(wrap);
        self.ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("texture"),
            address_mode_u: u,
            address_mode_v: v,
            mag_filter: filter,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: if smooth { 16 } else { 1 },
            ..Default::default()
        })
    }

    /// Take over a graded [`Scene::color_picture`], in linear Rec.709.
    pub fn adopt(&self, material: usize, map: ColorMap, graded: &Source) -> GradedMap {
        let size = [graded.width, graded.height];
        let texture = self.with_levels(size, COLOR);
        let original = self.scene.materials[material]
            .color_map(map)
            .and_then(|m| self.pictures[m.texture][0].as_ref())
            .unwrap_or(&self.white);
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        let entries = [
            bind(0, wgpu::BindingResource::TextureView(graded.view())),
            bind(2, wgpu::BindingResource::TextureView(original)),
        ];
        let to = view_of(&texture, 0);
        fill(
            &self.ctx.device,
            &mut encoder,
            &self.pipelines.adopt,
            &entries,
            &to,
        );
        self.halve(&mut encoder, &texture);
        self.ctx.queue.submit([encoder.finish()]);
        GradedMap(texture.create_view(&Default::default()))
    }
}

struct Targets {
    size: [u32; 2],
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
}

/// Which graded maps an object is drawn with, by object, material and map.
pub type GradedMaps = HashMap<(u32, usize, ColorMap), GradedMap>;

/// Draws one stream of pictures of a scene.
pub struct SceneRenderer {
    shared: Arc<SharedScene>,
    targets: Option<Targets>,
    /// Finished pictures and their ids, reused once nobody holds them.
    finished: Vec<Arc<wgpu::Texture>>,
    around: wgpu::TextureView,
    around_matte: [Vec3; 9],
    shadow: wgpu::TextureView,
    /// Parts that change shape: by object and part, with the weights they have.
    moving: HashMap<(usize, usize), (wgpu::Buffer, Vec<f32>)>,
}

/// One part of one object.
struct Draw {
    object: usize,
    part: usize,
    material: usize,
    alpha: Alpha,
    hidden: Option<bool>,
    /// Towards the viewer.
    near: f32,
}

impl SceneRenderer {
    pub fn new(shared: Arc<SharedScene>) -> Self {
        let device = &shared.ctx.device;
        let usage = wgpu::TextureUsages::TEXTURE_BINDING;
        let side = SHADOW_SIDE.min(device.limits().max_texture_dimension_2d);
        let shadow = target_texture(device, [side; 2], 1, 1, DEPTH, usage);
        let mut new = Self {
            targets: None,
            finished: Vec::new(),
            around: shared.white.clone(),
            around_matte: [Vec3::ZERO; 9],
            shadow: shadow.create_view(&Default::default()),
            moving: HashMap::new(),
            shared,
        };
        new.set_environment(None);
        new
    }

    pub fn shared(&self) -> &Arc<SharedScene> {
        &self.shared
    }

    pub fn scene(&self) -> &Arc<Scene> {
        &self.shared.scene
    }

    /// Light from an equirectangular picture in linear Rec.709, or the studio.
    pub fn set_environment(&mut self, picture: Option<&Image>) {
        let s = picture.map_or_else(Surroundings::studio, Surroundings::from_picture);
        let ctx = &self.shared.ctx;
        let mut texture = None;
        for (level, ([w, h], pixels)) in s.levels().enumerate() {
            let extent = wgpu::Extent3d {
                width: w as u32,
                height: h as u32,
                depth_or_array_layers: 1,
            };
            let t = texture.get_or_insert_with(|| {
                ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("surroundings"),
                    size: extent,
                    mip_level_count: LEVELS as u32,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: COLOR,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            });
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    mip_level: level as u32,
                    ..t.as_image_copy()
                },
                bytemuck::cast_slice(&pixels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w as u32 * 8),
                    rows_per_image: None,
                },
                extent,
            );
        }
        self.around = texture
            .expect("there are levels")
            .create_view(&Default::default());
        self.around_matte = s.matte;
    }

    fn finished(&mut self, size: [u32; 2], format: wgpu::TextureFormat) -> Arc<wgpu::Texture> {
        self.finished
            .retain(|t| Arc::strong_count(t) > 1 || [t.width(), t.height()] == size);
        let free = self
            .finished
            .iter()
            .find(|t| Arc::strong_count(t) == 1 && t.format() == format);
        if let Some(t) = free {
            return t.clone();
        }
        let samples = if format == IDS { SAMPLES } else { 1 };
        let usage = wgpu::TextureUsages::TEXTURE_BINDING;
        let t = target_texture(&self.shared.ctx.device, size, 1, samples, format, usage);
        let t = Arc::new(t);
        self.finished.push(t.clone());
        t
    }

    /// Bring the parts that change shape up to date.
    fn reshape(&mut self, pose: &Pose) {
        let shared = &self.shared;
        for (i, o) in shared.scene.objects.iter().enumerate() {
            for (j, p) in shared.scene.meshes[o.mesh].iter().enumerate() {
                if p.shapes.is_empty() {
                    continue;
                }
                let weights = &pose.shapes[o.node];
                let known = self.moving.get(&(i, j));
                if known.is_some_and(|(_, w)| w == weights) {
                    continue;
                }
                let mut vertices = p.vertices.clone();
                for (shape, w) in p.shapes.iter().zip(weights).filter(|(_, w)| **w != 0.0) {
                    for (v, [at, normal]) in vertices.iter_mut().zip(shape) {
                        v.at += *at * *w;
                        v.normal += *normal * *w;
                    }
                }
                let bytes = bytemuck::cast_slice(&vertices);
                let buffer =
                    match known {
                        Some((b, _)) => {
                            shared.ctx.queue.write_buffer(b, 0, bytes);
                            b.clone()
                        }
                        None => shared.ctx.device.create_buffer_init(
                            &wgpu::util::BufferInitDescriptor {
                                label: Some("moving mesh"),
                                contents: bytes,
                                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                            },
                        ),
                    };
                self.moving.insert((i, j), (buffer, weights.clone()));
            }
        }
    }

    /// The lights of the file and the settings, and which one casts a shadow.
    fn lights(&self, settings: &SceneSettings, pose: &Pose) -> (Vec<LightData>, Option<Vec3>, u32) {
        let mut suns = Vec::new();
        let mut lights: Vec<LightData> = self
            .shared
            .scene
            .lights
            .iter()
            .map(|l| {
                let m = pose.world[l.node];
                let toward = m.transform_vector3(-Vec3::Z).normalize_or(-Vec3::Y);
                let (kind, cone) = match l.kind {
                    LightKind::Sun => (0.0, Vec4::ZERO),
                    LightKind::Point => (1.0, Vec4::ZERO),
                    LightKind::Spot { inner, outer } => {
                        let scale = 1.0 / (inner.cos() - outer.cos()).max(1e-3);
                        (2.0, Vec4::new(scale, -outer.cos() * scale, 0.0, 0.0))
                    }
                };
                LightData {
                    at: m.w_axis.truncate().extend(l.range),
                    toward: toward.extend(kind),
                    color: l.color.extend(0.0),
                    cone,
                }
            })
            .collect();
        if settings.key_light > 0.0 {
            lights.push(LightData {
                at: Vec4::ZERO,
                toward: (-KEY_FROM.normalize()).extend(0.0),
                color: Vec3::splat(settings.key_light).extend(0.0),
                cone: Vec4::ZERO,
            });
        }
        for (i, l) in lights.iter().enumerate().filter(|(_, l)| l.toward.w == 0.0) {
            suns.push((l.color.max_element(), i, l.toward.truncate()));
        }
        let sun = suns.into_iter().max_by(|a, b| a.0.total_cmp(&b.0));
        (lights, sun.map(|s| s.2), sun.map_or(0, |s| s.1 as u32 + 1))
    }

    /// Draw the scene as it is `seconds` after its start.
    pub fn draw(
        &mut self,
        settings: &SceneSettings,
        seconds: f64,
        graded: &GradedMaps,
    ) -> Result<Drawn, SceneError> {
        let shared = self.shared.clone();
        let (scene, device) = (&shared.scene, &shared.ctx.device);
        settings.check(scene)?;
        let side = device.limits().max_texture_dimension_2d;
        let [width, height] = settings.size;
        if width.max(height) > side {
            let limit = format!("{side} pixels a side");
            return Err(GpuError::TooLarge {
                width,
                height,
                limit,
            }
            .into());
        }
        let pose = scene.pose(settings.animation, seconds as f32);
        self.reshape(&pose);
        let (eye, lens) = settings.eye(scene, &pose);
        let projection = lens * eye.inverse();

        let mut matrices: Vec<Mat4> = Vec::new();
        let mut objects = Vec::new();
        let mut draws = Vec::new();
        for (i, o) in scene.objects.iter().enumerate() {
            let own = scene.matrices(o, &pose);
            objects.push(ObjectData {
                matrices: matrices.len() as u32,
                skinned: o.skin.is_some() as u32,
                id: i as u32 + 1,
                pad: 0,
            });
            let mirrored = own[0].determinant() < 0.0;
            for (j, p) in scene.meshes[o.mesh].iter().enumerate() {
                let m = &scene.materials[p.material];
                let center = own[0].transform_point3(shared.meshes[o.mesh][j].center);
                draws.push(Draw {
                    object: i,
                    part: j,
                    material: p.material,
                    alpha: m.alpha,
                    hidden: (!m.two_sided).then_some(mirrored),
                    near: (center - eye.w_axis.truncate()).dot(eye.z_axis.truncate()),
                });
            }
            matrices.extend(own);
        }
        // Transparent ones from back to front.
        draws.sort_by(
            |a, b| match (a.alpha == Alpha::Blend, b.alpha == Alpha::Blend) {
                (true, true) => a.near.total_cmp(&b.near),
                (a, b) => a.cmp(&b),
            },
        );
        let first_glass = draws.partition_point(|d| d.alpha != Alpha::Blend);
        if objects.len() > u16::MAX as usize {
            let e = format!("{} objects are more than can be told apart", objects.len());
            return Err(SceneError::Settings(e));
        }

        let (mut lights, sun, caster) = self.lights(settings, &pose);
        let count = lights.len() as u32;
        if lights.is_empty() {
            lights.push(Zeroable::zeroed());
        }
        let (center, radius) = scene.bounds;
        let shadow = sun.map_or(Mat4::IDENTITY, |toward| {
            let up = toward.any_orthonormal_vector();
            let r = radius * 1.05;
            Mat4::orthographic_rh(-r, r, -r, r, 0.0, 2.0 * r)
                * Mat4::look_to_rh(center - toward * r, toward, up)
        });
        let parallel = lens.w_axis.w == 1.0;
        let from = if parallel { eye.z_axis } else { eye.w_axis };
        let turn = settings.environment.rotation.to_radians();
        let frame = FrameData {
            projection,
            backward: projection.inverse(),
            shadow,
            eye: from.truncate().extend(if parallel { 0.0 } else { 1.0 }),
            background: Vec3::from(settings.background)
                .extend(settings.environment.visible as u32 as f32),
            around: Vec4::new(
                settings.environment.intensity,
                turn.sin(),
                turn.cos(),
                (LEVELS - 1) as f32,
            ),
            scale: Vec4::new(
                settings.exposure.exp2(),
                2.1 * radius / SHADOW_SIDE.min(side) as f32,
                0.0,
                0.0,
            ),
            counts: [count, caster, 0, 0],
            matte: self.around_matte.map(|v| v.extend(0.0)),
        };
        let buffer = |bytes: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scene"),
                contents: bytes,
                usage,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let frame = buffer(bytemuck::bytes_of(&frame), wgpu::BufferUsages::UNIFORM);
        let lights = buffer(bytemuck::cast_slice(&lights), storage);
        let objects = buffer(bytemuck::cast_slice(&objects), storage);
        let matrices = buffer(bytemuck::cast_slice(&matrices), storage);
        let compare = device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene"),
            layout: &shared.pipelines.frame_layout,
            entries: &[
                bind(0, frame.as_entire_binding()),
                bind(1, lights.as_entire_binding()),
                bind(2, objects.as_entire_binding()),
                bind(3, matrices.as_entire_binding()),
                bind(4, wgpu::BindingResource::TextureView(&self.around)),
                bind(5, wgpu::BindingResource::Sampler(&shared.smooth)),
                bind(6, wgpu::BindingResource::TextureView(&self.shadow)),
                bind(7, wgpu::BindingResource::Sampler(&compare)),
                bind(8, wgpu::BindingResource::TextureView(&shared.shares)),
            ],
        });
        // Objects with maps of their own get their own materials.
        let own: HashMap<(usize, usize), wgpu::BindGroup> = draws
            .iter()
            .filter_map(|d| {
                let id = scene.objects[d.object].id;
                let maps =
                    [ColorMap::Base, ColorMap::Emission].map(|m| graded.get(&(id, d.material, m)));
                let m = &scene.materials[d.material];
                let any = maps.iter().any(Option::is_some);
                any.then(|| ((d.object, d.material), shared.material(m, maps)))
            })
            .collect();

        if self
            .targets
            .as_ref()
            .is_none_or(|t| t.size != settings.size)
        {
            let make = |format| {
                let none = wgpu::TextureUsages::empty();
                target_texture(device, settings.size, 1, SAMPLES, format, none)
                    .create_view(&Default::default())
            };
            self.targets = Some(Targets {
                size: settings.size,
                color: make(COLOR),
                depth: make(DEPTH),
            });
        }
        let color = self.finished(settings.size, COLOR);
        let ids = self.finished(settings.size, IDS);
        let (color_view, ids_view) = (
            color.create_view(&Default::default()),
            ids.create_view(&Default::default()),
        );
        let targets = self.targets.as_ref().expect("made above");
        let moving = &self.moving;
        let draw = |pass: &mut wgpu::RenderPass, d: &Draw, layer: Layer| {
            let part = &shared.meshes[scene.objects[d.object].mesh][d.part];
            let vertices = part
                .vertices
                .as_ref()
                .unwrap_or_else(|| &moving[&(d.object, d.part)].0);
            let hidden = d.hidden.filter(|_| layer != Layer::Shadow);
            pass.set_pipeline(&shared.pipelines.surfaces[&Kind { layer, hidden }]);
            let material = own.get(&(d.object, d.material));
            pass.set_bind_group(1, material.unwrap_or(&shared.materials[d.material]), &[]);
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_index_buffer(part.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..part.count, 0, d.object as u32..d.object as u32 + 1);
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        if sun.is_some() {
            let pipeline = Kind {
                layer: Layer::Shadow,
                hidden: None,
            };
            let layout = shared.pipelines.surfaces[&pipeline].get_bind_group_layout(0);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow"),
                layout: &layout,
                entries: &[
                    bind(0, frame.as_entire_binding()),
                    bind(2, objects.as_entire_binding()),
                    bind(3, matrices.as_entire_binding()),
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &group, &[]);
            for d in &draws[..first_glass] {
                draw(&mut pass, d, Layer::Shadow);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &targets.color,
                        depth_slice: None,
                        resolve_target: Some(&color_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Discard,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &ids_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &group, &[]);
            for d in &draws[..first_glass] {
                draw(&mut pass, d, Layer::Solid);
            }
            pass.set_pipeline(&shared.pipelines.backdrop);
            pass.set_bind_group(1, &shared.materials[0], &[]);
            pass.draw(0..3, 0..1);
            for d in &draws[first_glass..] {
                draw(&mut pass, d, Layer::Glass);
            }
            for d in &draws[first_glass..] {
                draw(&mut pass, d, Layer::GlassId);
            }
        }
        shared.ctx.queue.submit([encoder.finish()]);
        Ok(Drawn { color, ids })
    }

    fn number(&self, object: u32) -> Option<u32> {
        let at = self.scene().objects.iter().position(|o| o.id == object);
        at.map(|i| i as u32 + 1)
    }

    fn ask(
        &self,
        drawn: &Drawn,
        pipeline: &wgpu::RenderPipeline,
        chosen: [u32; 4],
        to: &wgpu::Texture,
    ) -> wgpu::CommandEncoder {
        let device = &self.shared.ctx.device;
        let chosen = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&chosen),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let ids = drawn.ids.create_view(&Default::default());
        let entries = [
            bind(3, wgpu::BindingResource::TextureView(&ids)),
            bind(4, chosen.as_entire_binding()),
        ];
        let mut encoder = device.create_command_encoder(&Default::default());
        fill(
            device,
            &mut encoder,
            pipeline,
            &entries,
            &to.create_view(&Default::default()),
        );
        encoder
    }

    /// How much of each pixel an object covers, in grey.
    pub fn coverage(&mut self, drawn: &Drawn, object: u32) -> Option<Source> {
        let number = self.number(object)?;
        let to = self.finished([drawn.ids.width(), drawn.ids.height()], COLOR);
        let pipeline = &self.shared.pipelines.covered;
        let encoder = self.ask(drawn, pipeline, [number, 0, 0, 0], &to);
        self.shared.ctx.queue.submit([encoder.finish()]);
        Some(source(&to))
    }

    /// The object at a pixel of a drawn picture.
    pub fn pick(&self, drawn: &Drawn, [x, y]: [u32; 2]) -> Result<Option<u32>, SceneError> {
        let ctx = &self.shared.ctx;
        if x >= drawn.ids.width() || y >= drawn.ids.height() {
            return Ok(None);
        }
        let (format, usage) = (wgpu::TextureFormat::R32Uint, wgpu::TextureUsages::COPY_SRC);
        let one = target_texture(&ctx.device, [1; 2], 1, 1, format, usage);
        let mut encoder = self.ask(drawn, &self.shared.pipelines.picked, [0, x, y, 0], &one);
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            one.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: Default::default(),
            },
            Default::default(),
        );
        ctx.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let failed = |e: String| SceneError::Gpu(GpuError::Readback(e));
        let wait = wgpu::PollType::wait_indefinitely();
        ctx.device.poll(wait).map_err(|e| failed(e.to_string()))?;
        rx.recv()
            .map_err(|e| failed(e.to_string()))?
            .map_err(|e| failed(e.to_string()))?;
        let bytes = buffer.slice(..).get_mapped_range();
        let bytes = bytes.map_err(|e| failed(e.to_string()))?;
        let number = bytemuck::pod_read_unaligned::<u32>(&bytes);
        let object = (number as usize).checked_sub(1);
        Ok(object.map(|i| self.scene().objects[i].id))
    }
}

// Checked here because the shader reads these by position.
const _: () = assert!(size_of::<FrameData>() == 64 * 3 + 16 * 5 + 16 * 9);
const _: () = assert!(size_of::<MaterialData>() == 16 * 14);
