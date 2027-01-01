//! Drawing: a list of shapes, text and pictures rendered in one pass.

use std::collections::HashMap;

use ab_glyph::{Font as _, FontRef, GlyphId, PxScale, ScaleFont as _};
use bytemuck::{Pod, Zeroable};
use crispen::core::color::{ColorSpace, Gamut, Transfer};
use crispen::core::math::to_f32;
use crispen::core::{bands, scopes};
use crispen::gpu::{Context, wgpu};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

pub const fn rect(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect { x, y, w, h }
}

impl Rect {
    pub fn right(&self) -> f32 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
    pub fn center(&self) -> [f32; 2] {
        [self.x + self.w * 0.5, self.y + self.h * 0.5]
    }
    pub fn contains(&self, p: [f32; 2]) -> bool {
        p[0] >= self.x && p[1] >= self.y && p[0] < self.right() && p[1] < self.bottom()
    }
    pub fn inset(&self, d: f32) -> Rect {
        rect(
            self.x + d,
            self.y + d,
            (self.w - 2.0 * d).max(0.0),
            (self.h - 2.0 * d).max(0.0),
        )
    }
    pub fn intersect(&self, o: Rect) -> Rect {
        let (x, y) = (self.x.max(o.x), self.y.max(o.y));
        rect(
            x,
            y,
            (self.right().min(o.right()) - x).max(0.0),
            (self.bottom().min(o.bottom()) - y).max(0.0),
        )
    }
    /// Cut a piece off one side and return it.
    pub fn take_top(&mut self, h: f32) -> Rect {
        let r = rect(self.x, self.y, self.w, h.min(self.h));
        self.y += r.h;
        self.h -= r.h;
        r
    }
    pub fn take_bottom(&mut self, h: f32) -> Rect {
        let h = h.min(self.h);
        self.h -= h;
        rect(self.x, self.bottom(), self.w, h)
    }
    pub fn take_left(&mut self, w: f32) -> Rect {
        let r = rect(self.x, self.y, w.min(self.w), self.h);
        self.x += r.w;
        self.w -= r.w;
        r
    }
    pub fn take_right(&mut self, w: f32) -> Rect {
        let w = w.min(self.w);
        self.w -= w;
        rect(self.right(), self.y, w, self.h)
    }
    /// The `i`th of `n` equal columns.
    pub fn column(&self, i: usize, n: usize, gap: f32) -> Rect {
        let w = (self.w - gap * (n - 1) as f32) / n as f32;
        rect(self.x + i as f32 * (w + gap), self.y, w, self.h)
    }
}

pub type Color = [f32; 4];

/// Matches `Item` in `ui.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Item {
    rect: [f32; 4],
    clip: [f32; 4],
    color: Color,
    color2: Color,
    params: [f32; 4],
    kind: u32,
    radius: f32,
    width: f32,
    extra: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

const ATLAS: u32 = 1024;
pub const THUMB: [u32; 2] = [160, 90];
const THUMB_COLUMNS: u32 = 12;
const THUMB_ROWS: u32 = 22;
pub const THUMB_SLOTS: usize = (THUMB_COLUMNS * THUMB_ROWS) as usize;

#[derive(Clone, Copy)]
struct Glyph {
    uv: [f32; 4],
    offset: [f32; 2],
    size: [f32; 2],
}

struct Font {
    font: FontRef<'static>,
    glyphs: HashMap<(GlyphId, u32), Option<Glyph>>,
    pixels: Vec<u8>,
    cursor: [u32; 3],
    dirty: bool,
}

impl Font {
    fn new() -> Self {
        let font = FontRef::try_from_slice(include_bytes!("../assets/UbuntuSans.ttf"))
            .expect("the bundled font is valid");
        Self {
            font,
            glyphs: HashMap::new(),
            pixels: vec![0; (ATLAS * ATLAS) as usize],
            cursor: [1, 1, 0],
            dirty: true,
        }
    }

    fn glyph(&mut self, id: GlyphId, px: u32) -> Option<Glyph> {
        if let Some(g) = self.glyphs.get(&(id, px)) {
            return *g;
        }
        let outline = self
            .font
            .outline_glyph(id.with_scale(PxScale::from(px as f32)));
        let made = outline.and_then(|o| {
            let b = o.px_bounds();
            let (w, h) = (b.width().ceil() as u32 + 1, b.height().ceil() as u32 + 1);
            let [mut x, mut y, mut row] = self.cursor;
            if x + w + 1 > ATLAS {
                (x, y, row) = (1, y + row + 1, 0);
            }
            if y + h + 1 > ATLAS {
                return None;
            }
            o.draw(|gx, gy, v| {
                if gx < w && gy < h {
                    self.pixels[((y + gy) * ATLAS + x + gx) as usize] = (v * 255.0) as u8;
                }
            });
            self.cursor = [x + w + 1, y, row.max(h)];
            self.dirty = true;
            let k = 1.0 / ATLAS as f32;
            Some(Glyph {
                uv: [
                    x as f32 * k,
                    y as f32 * k,
                    (x + w) as f32 * k,
                    (y + h) as f32 * k,
                ],
                offset: [b.min.x, b.min.y],
                size: [w as f32, h as f32],
            })
        });
        self.glyphs.insert((id, px), made);
        made
    }
}

/// Collects one frame of drawing. Positions are logical pixels.
pub struct Draw {
    items: Vec<Item>,
    /// Drawn after everything else, for menus.
    above: Vec<Item>,
    pub on_top: bool,
    clip: Vec<Rect>,
    pub scale: f32,
    font: Font,
}

impl Default for Draw {
    fn default() -> Self {
        Self::new()
    }
}

impl Draw {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            above: Vec::new(),
            on_top: false,
            clip: Vec::new(),
            scale: 1.0,
            font: Font::new(),
        }
    }

    pub fn begin(&mut self, scale: f32) {
        self.items.clear();
        self.above.clear();
        self.clip.clear();
        self.on_top = false;
        self.scale = scale;
    }

    pub fn push_clip(&mut self, r: Rect) {
        self.clip.push(self.clip_rect().intersect(r));
    }
    pub fn pop_clip(&mut self) {
        self.clip.pop();
    }
    pub fn clip_rect(&self) -> Rect {
        self.clip
            .last()
            .copied()
            .unwrap_or(rect(-1e5, -1e5, 2e5, 2e5))
    }

    fn push(&mut self, r: Rect, kind: u32, f: impl FnOnce(&mut Item)) {
        let c = if self.on_top {
            rect(-1e5, -1e5, 2e5, 2e5)
        } else {
            self.clip_rect()
        };
        let visible = c.intersect(rect(r.x - 1.0, r.y - 1.0, r.w + 2.0, r.h + 2.0));
        if visible.w <= 0.0 || visible.h <= 0.0 {
            return;
        }
        let s = self.scale;
        let mut i = Item {
            rect: [r.x * s, r.y * s, r.w * s, r.h * s],
            clip: [c.x * s, c.y * s, c.right() * s, c.bottom() * s],
            color: [1.0; 4],
            color2: [1.0; 4],
            params: [0.0; 4],
            kind,
            radius: 0.0,
            width: 0.0,
            extra: 0.0,
        };
        f(&mut i);
        if self.on_top {
            self.above.push(i)
        } else {
            self.items.push(i)
        }
    }

    pub fn fill(&mut self, r: Rect, radius: f32, color: Color) {
        self.gradient(r, radius, color, color);
    }
    pub fn gradient(&mut self, r: Rect, radius: f32, top: Color, bottom: Color) {
        let s = self.scale;
        self.push(r, 0, |i| {
            (i.radius, i.color, i.color2) = (radius * s, top, bottom)
        });
    }
    pub fn stroke(&mut self, r: Rect, radius: f32, width: f32, color: Color) {
        let s = self.scale;
        self.push(r, 1, |i| {
            (i.radius, i.width, i.color) = (radius * s, width * s, color)
        });
    }
    pub fn disc(&mut self, c: [f32; 2], radius: f32, color: Color) {
        self.fill(
            rect(c[0] - radius, c[1] - radius, radius * 2.0, radius * 2.0),
            radius,
            color,
        );
    }
    pub fn circle(&mut self, c: [f32; 2], radius: f32, width: f32, color: Color) {
        self.stroke(
            rect(c[0] - radius, c[1] - radius, radius * 2.0, radius * 2.0),
            radius,
            width,
            color,
        );
    }
    pub fn line(&mut self, a: [f32; 2], b: [f32; 2], width: f32, color: Color) {
        let s = self.scale;
        let r = rect(
            a[0].min(b[0]) - width,
            a[1].min(b[1]) - width,
            (a[0] - b[0]).abs() + width * 2.0,
            (a[1] - b[1]).abs() + width * 2.0,
        );
        self.push(r, 3, |i| {
            i.params = [a[0] * s, a[1] * s, b[0] * s, b[1] * s];
            (i.width, i.color) = (width * s, color);
        });
    }
    pub fn polyline(&mut self, points: &[[f32; 2]], width: f32, color: Color) {
        for w in points.windows(2) {
            self.line(w[0], w[1], width, color);
        }
    }
    /// The hue ring and disc of a color wheel.
    pub fn wheel(&mut self, r: Rect, ring: f32, alpha: f32) {
        let s = self.scale;
        self.push(r, 6, |i| (i.width, i.color[3]) = (ring * s, alpha));
    }
    pub fn hue_strip(&mut self, r: Rect, radius: f32, alpha: f32, fade: f32) {
        let s = self.scale;
        self.push(r, 7, |i| {
            (i.radius, i.color[3], i.extra) = (radius * s, alpha, fade)
        });
    }
    /// The hues of the qualifier.
    pub fn key_hue_strip(&mut self, r: Rect, radius: f32) {
        let s = self.scale;
        self.push(r, 7, |i| {
            (i.radius, i.color[3], i.width) = (radius * s, 1.0, 1.0)
        });
    }
    /// Black to `color`, left to right.
    pub fn ramp(&mut self, r: Rect, radius: f32, color: Color) {
        let s = self.scale;
        self.push(r, 10, |i| (i.radius, i.color) = (radius * s, color));
    }
    /// Grey to a saturated hue (red at 0), left to right.
    pub fn saturation_ramp(&mut self, r: Rect, radius: f32, hue: f32) {
        let s = self.scale;
        self.push(r, 11, |i| (i.radius, i.extra) = (radius * s, hue));
    }
    pub fn warp_plane(&mut self, r: Rect) {
        self.push(r, 9, |_| {});
    }
    pub fn scope(&mut self, r: Rect, kind: u32, gain: f32) {
        self.push(r, 8, |i| (i.extra, i.width) = (kind as f32, gain));
    }
    /// The rendered frame placed at `image`, seen through `r`. Left of `wipe`
    /// (0..1 of the picture) the reference shows instead.
    /// `clear` shows transparent parts as a checkerboard.
    pub fn picture(&mut self, r: Rect, image: Rect, mode: u32, wipe: f32, clear: bool) {
        let s = self.scale;
        self.push(r, 4, |i| {
            i.params = [image.x * s, image.y * s, image.w * s, image.h * s];
            i.color[1] = if clear { 8.0 * s } else { 0.0 };
            (i.color[0], i.extra) = (mode as f32, wipe);
        });
    }
    pub fn thumb(&mut self, r: Rect, radius: f32, slot: usize, alpha: f32) {
        let s = self.scale;
        let (c, l) = (slot as u32 % THUMB_COLUMNS, slot as u32 / THUMB_COLUMNS);
        let (w, h) = (
            (THUMB[0] * THUMB_COLUMNS) as f32,
            (THUMB[1] * THUMB_ROWS) as f32,
        );
        let (x, y) = ((c * THUMB[0]) as f32, (l * THUMB[1]) as f32);
        self.push(r, 5, |i| {
            i.params = [
                (x + 0.5) / w,
                (y + 0.5) / h,
                (x + THUMB[0] as f32 - 0.5) / w,
                (y + THUMB[1] as f32 - 0.5) / h,
            ];
            (i.radius, i.color[3]) = (radius * s, alpha);
        });
    }

    pub fn text_width(&self, text: &str, size: f32) -> f32 {
        let f = self
            .font
            .font
            .as_scaled(PxScale::from((size * self.scale).round()));
        let mut last = None;
        let mut w = 0.0;
        for c in text.chars() {
            let id = f.glyph_id(c);
            w += last.map_or(0.0, |l| f.kern(l, id)) + f.h_advance(id);
            last = Some(id);
        }
        w / self.scale
    }

    /// Text centered vertically in `r`, shortened with an ellipsis to fit.
    pub fn text(&mut self, r: Rect, text: &str, size: f32, color: Color, align: Align) {
        let mut shown = std::borrow::Cow::Borrowed(text);
        let mut width = self.text_width(text, size);
        if width > r.w + 0.5 {
            let mut n = text.chars().count();
            while n > 0 && width > r.w {
                n -= 1;
                shown = (text
                    .chars()
                    .take(n)
                    .collect::<String>()
                    .trim_end()
                    .to_owned()
                    + "…")
                    .into();
                width = self.text_width(&shown, size);
            }
        }
        let s = self.scale;
        let px = (size * s).round();
        let scaled = self.font.font.as_scaled(PxScale::from(px));
        let (ascent, descent) = (scaled.ascent(), scaled.descent());
        let x = match align {
            Align::Left => r.x,
            Align::Center => r.x + (r.w - width) * 0.5,
            Align::Right => r.right() - width,
        };
        let baseline = ((r.y + r.h * 0.5) * s + (ascent + descent) * 0.5).round();
        let mut pen = (x * s).round();
        let mut last = None;
        for c in shown.chars() {
            let scaled = self.font.font.as_scaled(PxScale::from(px));
            let id = scaled.glyph_id(c);
            pen += last.map_or(0.0, |l| scaled.kern(l, id));
            let advance = scaled.h_advance(id);
            last = Some(id);
            if let Some(g) = self.font.glyph(id, px as u32) {
                let q = rect(
                    (pen + g.offset[0]).round() / s,
                    (baseline + g.offset[1]).round() / s,
                    g.size[0] / s,
                    g.size[1] / s,
                );
                self.push(q, 2, |i| (i.params, i.color) = (g.uv, color));
            }
            pen += advance;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    size: [f32; 2],
    seed: f32,
    pixels: f32,
    columns: f32,
    white: f32,
    picture_light: f32,
    tf_kind: u32,
    tf_a: [f32; 4],
    tf_b: [f32; 4],
    /// Columns, each padded to four.
    to_709: [[f32; 4]; 3],
    luma: [f32; 4],
}

/// Surface values are multiples of this many nits (scRGB).
const SCRGB_NITS: f32 = 80.0;

/// How code values become light on an HDR surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light {
    /// Brightness of the interface's white, and of white in SDR pictures.
    pub white_nits: f32,
    /// Encoding of the picture.
    pub space: ColorSpace,
}

/// What the scopes show.
#[derive(Clone, Copy)]
pub struct Measured<'a> {
    pub bins: &'a wgpu::Buffer,
    /// Of the picture.
    pub size: [u32; 2],
    pub gamut: Gamut,
}

/// What the picture and scope shapes refer to.
#[derive(Default)]
pub struct Inputs<'a> {
    pub picture: Option<&'a wgpu::TextureView>,
    pub reference: Option<&'a wgpu::TextureView>,
    pub scopes: Option<Measured<'a>>,
    /// Set when painting on an [`HDR_FORMAT`] surface.
    pub light: Option<Light>,
}

/// Format of a surface that takes linear light beyond SDR white.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub struct Painter {
    ctx: Context,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    module: wgpu::ShaderModule,
    pipeline: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    items: wgpu::Buffer,
    atlas: wgpu::Texture,
    thumbs: wgpu::Texture,
    sampler: wgpu::Sampler,
    blank: wgpu::TextureView,
    no_scopes: wgpu::Buffer,
    frame: u32,
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ui"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ui"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fragment"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Painter {
    /// Paint on surfaces of another format from now on.
    pub fn set_format(&mut self, format: wgpu::TextureFormat) {
        self.pipeline = pipeline(&self.device, &self.layout, &self.module, format);
    }

    pub fn new(ctx: &Context, format: wgpu::TextureFormat) -> Self {
        let device = ctx.device.clone();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ui"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    crispen::gpu::TRANSFER_WGSL,
                    &scopes::wgsl_constants(),
                    &bands::wgsl(),
                    include_str!("../shaders/ui.wgsl"),
                ]
                .concat()
                .into(),
            ),
        });
        let stages = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: stages,
            ty,
            count: None,
        };
        let storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let texture = |filterable| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui"),
            entries: &[
                entry(0, uniform),
                entry(1, storage),
                entry(2, texture(true)),
                entry(3, texture(true)),
                entry(
                    4,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(5, texture(false)),
                entry(6, texture(false)),
                entry(7, storage),
            ],
        });
        let pipeline = pipeline(&device, &layout, &module, format);
        let texture = |label, w, h, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            globals: buffer(
                "globals",
                size_of::<Globals>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            items: buffer("items", 1 << 16, wgpu::BufferUsages::STORAGE),
            atlas: texture("glyphs", ATLAS, ATLAS, wgpu::TextureFormat::R8Unorm),
            thumbs: texture(
                "thumbnails",
                THUMB[0] * THUMB_COLUMNS,
                THUMB[1] * THUMB_ROWS,
                wgpu::TextureFormat::Rgba8Unorm,
            ),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            blank: texture("blank", 1, 1, wgpu::TextureFormat::Rgba32Float)
                .create_view(&Default::default()),
            no_scopes: buffer(
                "no scopes",
                (scopes::WORDS * 4) as u64,
                wgpu::BufferUsages::STORAGE,
            ),
            ctx: ctx.clone(),
            queue: ctx.queue.clone(),
            layout,
            module,
            pipeline,
            device,
            frame: 0,
        }
    }

    pub fn set_thumb(&self, slot: usize, rgba: &[u8]) {
        let (c, l) = (slot as u32 % THUMB_COLUMNS, slot as u32 / THUMB_COLUMNS);
        self.write(&self.thumbs, [c * THUMB[0], l * THUMB[1]], THUMB, rgba, 4);
    }

    fn write(
        &self,
        t: &wgpu::Texture,
        [x, y]: [u32; 2],
        [w, h]: [u32; 2],
        bytes: &[u8],
        texel: u32,
    ) {
        let mut at = t.as_image_copy();
        at.origin = wgpu::Origin3d { x, y, z: 0 };
        self.queue.write_texture(
            at,
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * texel),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn paint(
        &mut self,
        d: &mut Draw,
        target: &wgpu::TextureView,
        size: [u32; 2],
        background: Color,
        inputs: &Inputs,
    ) {
        if std::mem::take(&mut d.font.dirty) {
            self.write(&self.atlas, [0, 0], [ATLAS, ATLAS], &d.font.pixels, 1);
        }
        d.items.append(&mut d.above);
        let bytes: &[u8] = bytemuck::cast_slice(&d.items);
        if bytes.len() as u64 > self.items.size() {
            let watch = self.ctx.watch();
            let larger = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("items"),
                size: (bytes.len() as u64).next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if self.ctx.check(watch).is_err() {
                // Skip this frame rather than keep a buffer that does not work.
                d.font.dirty = true;
                return;
            }
            self.items = larger;
        }
        self.queue.write_buffer(&self.items, 0, bytes);
        self.frame = (self.frame + 1) % 64;
        let measured = inputs.scopes.unwrap_or(Measured {
            bins: &self.no_scopes,
            size: [1, 1],
            gamut: Gamut::Rec709,
        });
        let [columns, rows] = measured.size;
        let [r, g, b] = measured.gamut.luma();
        let plain = Light {
            white_nits: 0.0,
            space: ColorSpace::SRGB,
        };
        let light = inputs.light.unwrap_or(plain);
        let white = light.white_nits / SCRGB_NITS;
        let tf = light.space.transfer.params();
        let m = to_f32(&light.space.gamut.convert_to(Gamut::Rec709));
        let globals = Globals {
            white,
            // HDR encodings decode to multiples of 100 nits.
            picture_light: if light.space.transfer.is_hdr_display() {
                100.0 / SCRGB_NITS
            } else {
                white
            },
            tf_kind: tf.kind,
            tf_a: [tf.p[0], tf.p[1], tf.p[2], tf.p[3]],
            tf_b: [tf.p[4], tf.p[5], tf.p[6], tf.p[7]],
            luma: [r, g, b, 0.0],
            to_709: [0, 1, 2].map(|c| [m[c], m[3 + c], m[6 + c], 0.0]),
            size: size.map(|v| v as f32),
            seed: self.frame as f32,
            pixels: (columns * rows) as f32,
            columns: columns as f32,
        };
        self.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let (atlas, thumbs) = (view(&self.atlas), view(&self.thumbs));
        let tex = wgpu::BindingResource::TextureView;
        let resources = [
            self.globals.as_entire_binding(),
            self.items.as_entire_binding(),
            tex(&atlas),
            tex(&thumbs),
            wgpu::BindingResource::Sampler(&self.sampler),
            tex(inputs.picture.unwrap_or(&self.blank)),
            tex(inputs.reference.unwrap_or(&self.blank)),
            measured.bins.as_entire_binding(),
        ];
        let entries: Vec<_> = resources
            .into_iter()
            .enumerate()
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource,
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let [r, g, b, a] = match inputs.light {
                None => background,
                Some(_) => background.map(|v| Transfer::Srgb.decode(v) * white),
            }
            .map(f64::from);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..4, 0..d.items.len() as u32);
        }
        self.queue.submit([encoder.finish()]);
    }
}
