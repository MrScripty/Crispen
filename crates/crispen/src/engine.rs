use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crispen_core::color::{ColorSpace, OutputTransform};
use crispen_core::engine::cpu;
#[cfg(feature = "ofx")]
use crispen_core::engine::plan::EffectReach;
use crispen_core::engine::plan::{Eyes, Plan, join_eyes, plan};
use crispen_core::grade::NodeId;
use crispen_core::grade::animate::at_frame;
use crispen_core::grade::{MatteFile, SkyKind};
use crispen_core::scopes::{self, Scopes};
use crispen_core::yuv::YuvFormat;
use crispen_core::{Image, Lens, LutLibrary, MatteInfo, NodeGraph, RenderRequest, Sizing, View};
use crispen_io::{Media, MediaInfo, Picture, PixelBuffer, RawSettings};
use crispen_scene::Scene;
#[cfg(all(feature = "objects", feature = "gpu"))]
use crispen_segment::View as Seen;

#[cfg(feature = "gpu")]
use crate::burn::Patch;
use crate::film::Values;
use crate::live::{Live, LiveColor, is_live};
use crate::masks::ClipMasks;
use crate::project::{Clip, ColorSettings, Grade, Group, Scope};
use crate::{Error, Result, not_found};

/// Which picture of a clip to render.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameView {
    #[default]
    Final,
    /// Color management only.
    Ungraded,
    /// The image after one node; node 0 is the image entering the grade.
    Node { scope: Scope, node: NodeId },
    /// A node's key in grey.
    Matte { scope: Scope, node: NodeId },
    /// What a node affects, in color over grey.
    Highlight { scope: Scope, node: NodeId },
}

#[derive(Debug, Clone, Default)]
pub struct FrameOptions {
    pub view: FrameView,
    /// What to show of a stereoscopic shot.
    pub eyes: Eyes,
    /// Largest output size; smaller sources are not enlarged.
    pub fit: Option<[u32; 2]>,
    /// Exact output size instead of `fit`. The picture is centered in it as
    /// large as it goes, with black around.
    pub canvas: Option<[u32; 2]>,
    /// Leave the result in the timeline's space.
    pub timeline_signal: bool,
    /// Show the whole source: no sizing, steadying or blanking.
    pub unframed: bool,
    /// Without repairing dead pixels and correcting the lens.
    pub as_recorded: bool,
    /// Render for another display than the project's.
    pub output: Option<OutputTransform>,
    /// Do not wait for slow effects. They are worked out in the background, and the
    /// picture comes without them until they are ready. [`Engine::unfinished`] tells.
    pub quick: bool,
}

impl FrameOptions {
    pub fn fit(width: u32, height: u32) -> Self {
        Self {
            fit: Some([width, height]),
            ..Self::default()
        }
    }
    pub fn view(mut self, view: FrameView) -> Self {
        self.view = view;
        self
    }
}

/// A finished frame, wherever it was computed.
#[derive(Clone)]
pub enum Rendered {
    #[cfg(feature = "gpu")]
    Gpu(crispen_gpu::Frame),
    Cpu(Arc<Image>),
}

impl Rendered {
    pub fn size(&self) -> [u32; 2] {
        match self {
            #[cfg(feature = "gpu")]
            Self::Gpu(f) => [f.width, f.height],
            Self::Cpu(i) => [i.width, i.height],
        }
    }
}

enum Backend {
    #[cfg(feature = "gpu")]
    Gpu(Box<crispen_gpu::Renderer>),
    Cpu,
}

#[derive(Clone)]
enum Loaded {
    #[cfg(feature = "gpu")]
    Gpu(crispen_gpu::Source),
    Cpu(Arc<Image>),
}

struct Cached {
    path: PathBuf,
    layer: String,
    frame: u32,
    raw: RawSettings,
    /// What a 3D scene looked like, 0 for files.
    look: u64,
    size: [u32; 2],
    bytes: usize,
    data: Loaded,
}

/// Decoded frames are kept up to this many bytes.
const CACHE_BYTES: usize = 2 << 30;

/// Decodes and renders. Holds open files and recently used frames.
pub struct Engine {
    backend: Backend,
    /// By path and layer.
    media: HashMap<(PathBuf, String), Media>,
    /// What is known of files, also of those no longer open.
    infos: HashMap<(PathBuf, String), MediaInfo>,
    /// Most recently used last.
    cache: Vec<Cached>,
    pub(crate) scenes: HashMap<PathBuf, Arc<Scene>>,
    /// Pictures from the host program.
    live: HashMap<PathBuf, Live>,
    #[cfg(feature = "gpu")]
    pub(crate) stages: HashMap<PathBuf, crate::scene::Stage>,
    effects: crate::effects::Effects,
}

/// The grades and settings that turn one source frame into a picture.
#[derive(Clone, Copy)]
pub(crate) struct Shot<'a> {
    pub clip: &'a Clip,
    pub group: Option<&'a Group>,
    pub timeline: &'a Grade,
    pub color: &'a ColorSettings,
    pub blanking: Option<f32>,
    pub luts: &'a LutLibrary,
    pub masks: ClipMasks<'a>,
    pub frame: u32,
}

impl Shot<'_> {
    /// Graphs in processing order, evaluated at the shot's frame.
    pub fn graphs(&self) -> Vec<(Scope, NodeGraph)> {
        let all = [
            (Scope::GroupPre, self.group.map(|g| &g.pre)),
            (Scope::Clip, Some(self.clip.grade())),
            (Scope::GroupPost, self.group.map(|g| &g.post)),
            (Scope::Timeline, Some(self.timeline)),
        ];
        all.into_iter()
            .filter_map(|(s, g)| g.map(|g| (s, at_frame(&g.graph, &g.animation, self.frame))))
            .collect()
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// Use the GPU if there is one, otherwise the CPU.
    pub fn new() -> Self {
        #[cfg(feature = "gpu")]
        match crispen_gpu::Context::headless() {
            Ok(ctx) => return Self::on_gpu(&ctx),
            Err(e) => tracing::warn!("rendering on the CPU: {e}"),
        }
        Self::on_cpu()
    }

    pub fn on_cpu() -> Self {
        Self::with_backend(Backend::Cpu)
    }

    fn with_backend(backend: Backend) -> Self {
        Self {
            backend,
            media: HashMap::new(),
            infos: HashMap::new(),
            cache: Vec::new(),
            scenes: HashMap::new(),
            live: HashMap::new(),
            #[cfg(feature = "gpu")]
            stages: HashMap::new(),
            effects: Default::default(),
        }
    }

    #[cfg(feature = "gpu")]
    pub fn on_gpu(ctx: &crispen_gpu::Context) -> Self {
        Self::with_backend(Backend::Gpu(Box::new(crispen_gpu::Renderer::new(ctx))))
    }

    /// Another engine on the same device, for work on another thread.
    pub fn sibling(&self) -> Self {
        let mut new = match &self.backend {
            #[cfg(feature = "gpu")]
            Backend::Gpu(r) => Self::on_gpu(r.context()),
            Backend::Cpu => Self::on_cpu(),
        };
        new.infos = self.infos.clone();
        new.scenes = self.scenes.clone();
        new.live = self.live.clone();
        #[cfg(feature = "gpu")]
        for (path, s) in &self.stages {
            new.stages.insert(path.clone(), s.sibling());
        }
        new.effects = self.effects.sibling();
        new
    }

    /// The GPU for neural networks. `None` if there is none, or it is only a
    /// program that imitates one.
    #[cfg(all(feature = "objects", feature = "gpu"))]
    fn network_gpu(&self) -> Option<&crispen_gpu::Context> {
        let Backend::Gpu(r) = &self.backend else {
            return None;
        };
        let kind = r.context().adapter.get_info().device_type;
        (kind != crispen_gpu::wgpu::DeviceType::Cpu).then(|| r.context())
    }

    /// Whether there is a GPU that networks can run on.
    #[cfg(all(feature = "objects", feature = "gpu"))]
    pub(crate) fn runs_networks(&self) -> bool {
        self.network_gpu().is_some()
    }

    #[cfg(all(feature = "objects", not(feature = "gpu")))]
    pub(crate) fn runs_networks(&self) -> bool {
        false
    }

    /// Finds objects on this engine's GPU, if it can.
    #[cfg(all(feature = "objects", feature = "gpu"))]
    pub(crate) fn object_network(&self, file: &[u8]) -> Option<crispen_segment::Elsewhere> {
        let ctx = self.network_gpu()?;
        let ((study, outline), memory) = rayon::join(
            || {
                rayon::join(
                    || crispen_gpu::ObjectEncoder::new(ctx, file),
                    || crispen_gpu::OutlineNetwork::new(ctx, file),
                )
            },
            || crispen_gpu::ObjectMemory::new(ctx, file),
        );
        let (study, outline, memory) = (study?, outline?, memory?);
        Some(crispen_segment::Elsewhere {
            study: Box::new(move |p| {
                let seen = study.run(p).map_err(|e| e.to_string())?;
                Ok(Seen::There(Arc::new(seen)))
            }),
            outline: Box::new(move |view, points| {
                let most = crispen_gpu::MOST_POINTS;
                if points.len() > most {
                    return Err(format!("no more than {most} points can be used"));
                }
                let o = outline
                    .run(studied(view)?, points)
                    .map_err(|e| e.to_string())?;
                Ok(crispen_segment::Drawn {
                    scores: o.scores,
                    outlines: o.outlines,
                    notes: o.notes,
                })
            }),
            memory: Some(Box::new(Remembering(memory))),
        })
    }

    /// Judges depth on this engine's GPU, if it can. The side of the pictures that
    /// it takes comes first.
    #[cfg(all(feature = "objects", feature = "gpu"))]
    pub(crate) fn depth_network(&self, file: &[u8]) -> Option<(usize, crispen_segment::Encode)> {
        let d = crispen_gpu::DepthNetwork::new(self.network_gpu()?, file)?;
        let run = move |p: &[[f32; 4]]| d.run(p).map_err(|e| e.to_string());
        Some((crispen_gpu::DEPTH_PICTURE_SIDE, Box::new(run)))
    }

    #[cfg(all(feature = "objects", not(feature = "gpu")))]
    pub(crate) fn object_network(&self, _: &[u8]) -> Option<crispen_segment::Elsewhere> {
        None
    }

    #[cfg(all(feature = "objects", not(feature = "gpu")))]
    pub(crate) fn depth_network(&self, _: &[u8]) -> Option<(usize, crispen_segment::Encode)> {
        None
    }

    /// Use other OpenFX plug-ins than the ones installed on the machine.
    #[cfg(feature = "ofx")]
    pub fn with_plugins(mut self, registry: Arc<crispen_ofx::Registry>) -> Self {
        self.effects.set_registry(registry);
        self
    }

    /// OpenFX plug-ins that can be added as nodes.
    #[cfg(feature = "ofx")]
    pub fn plugins(&self) -> &Arc<crispen_ofx::Registry> {
        self.effects.registry()
    }

    pub fn device_name(&self) -> String {
        match &self.backend {
            #[cfg(feature = "gpu")]
            Backend::Gpu(r) => r.context().name(),
            Backend::Cpu => "CPU".into(),
        }
    }

    pub(crate) fn set_live(&mut self, picture: Live) {
        let path = picture.info.path.clone();
        self.forget(&path);
        self.live.insert(path, picture);
    }

    pub(crate) fn live(&self, path: &Path) -> Result<&Live> {
        let missing = || not_found("live picture from the host program", path.display());
        self.live.get(path).ok_or_else(missing)
    }

    pub fn info(&mut self, path: &Path) -> Result<&MediaInfo> {
        if is_live(path) {
            return Ok(&self.live(path)?.info);
        }
        self.file_info(path, "")
    }

    /// About a file used as a matte.
    pub fn matte_info(&mut self, file: &MatteFile) -> Result<&MediaInfo> {
        let path = Path::new(&file.path);
        if is_live(path) {
            return self.info(path);
        }
        self.file_info(path, &file.layer)
    }

    fn file_info(&mut self, path: &Path, layer: &str) -> Result<&MediaInfo> {
        let key = (path.to_owned(), layer.to_owned());
        if !self.infos.contains_key(&key) {
            self.media(path, layer)?;
        }
        Ok(&self.infos[&key])
    }

    /// Learn about many files at once, for [`info`](Self::info) to know. Opening a
    /// video takes a moment that is mostly spent waiting. Those that cannot be
    /// read are left for `info` to report.
    pub fn look_at(&mut self, files: impl IntoIterator<Item = PathBuf>) {
        const AT_ONCE: usize = 8;
        let mut new: Vec<_> = files.into_iter().map(|f| (f, String::new())).collect();
        new.sort();
        new.dedup();
        new.retain(|key| {
            let known = self.infos.contains_key(key) || is_live(&key.0);
            !known && !crispen_scene::is_scene(&key.0)
        });
        if new.len() < 2 {
            return;
        }
        let next = Mutex::new(new.into_iter());
        let found = Mutex::new(&mut self.infos);
        std::thread::scope(|threads| {
            for _ in 0..AT_ONCE {
                threads.spawn(|| {
                    loop {
                        let key = next.lock().ok().and_then(|mut n| n.next());
                        let Some(key) = key else { break };
                        if let Ok(media) = Media::open(&key.0)
                            && let Ok(mut found) = found.lock()
                        {
                            found.insert(key, media.info().clone());
                        }
                    }
                });
            }
        });
    }

    fn media(&mut self, path: &Path, layer: &str) -> Result<&mut Media> {
        let key = (path.to_owned(), layer.to_owned());
        if !self.media.contains_key(&key) {
            if self.media.len() >= 32 {
                self.media.clear();
            }
            let media = Media::open_layer(path, layer)?;
            self.infos.insert(key.clone(), media.info().clone());
            self.media.insert(key.clone(), media);
        }
        Ok(self.media.get_mut(&key).expect("just inserted"))
    }

    /// Forget a file, for example because it changed on disk.
    pub fn forget(&mut self, path: &Path) {
        self.media.retain(|(p, _), _| p != path);
        self.infos.retain(|(p, _), _| p != path);
        self.scenes.remove(path);
        #[cfg(feature = "gpu")]
        self.stages.remove(path);
        self.cache.retain(|c| c.path != path);
    }

    fn load(
        &mut self,
        path: &Path,
        layer: &str,
        frame: u32,
        raw: &RawSettings,
    ) -> Result<(Loaded, [u32; 2])> {
        if let Some(found) = self.recall(path, layer, frame, raw, 0) {
            return Ok(found);
        }
        let (data, size, bits) = self.decode(path, layer, frame, raw)?;
        let bytes = size[0] as usize * size[1] as usize * bits / 2;
        self.keep(Cached {
            path: path.to_owned(),
            layer: layer.to_owned(),
            frame,
            raw: *raw,
            look: 0,
            size,
            bytes,
            data: data.clone(),
        });
        Ok((data, size))
    }

    fn recall(
        &mut self,
        path: &Path,
        layer: &str,
        frame: u32,
        raw: &RawSettings,
        look: u64,
    ) -> Option<(Loaded, [u32; 2])> {
        let i = self.cache.iter().position(|c| {
            (c.frame, c.look) == (frame, look)
                && c.raw == *raw
                && c.path == path
                && c.layer == layer
        })?;
        let hit = self.cache.remove(i);
        let found = (hit.data.clone(), hit.size);
        self.cache.push(hit);
        Some(found)
    }

    fn keep(&mut self, c: Cached) {
        self.cache.push(c);
        while self.cache.len() > 1
            && self.cache.iter().map(|c| c.bytes).sum::<usize>() > CACHE_BYTES
        {
            self.cache.remove(0);
        }
    }

    /// A 3D scene or, as a layer, how much of each pixel an object covers.
    #[cfg(feature = "gpu")]
    fn load_scene(&mut self, shot: &Shot, layer: &str, graded: bool) -> Result<Loaded> {
        let look = self.look(shot, graded)?;
        let (path, raw) = (&shot.clip.path, RawSettings::default());
        // Frames that look the same are kept once.
        if let Some((data, _)) = self.recall(path, layer, 0, &raw, look.key) {
            return Ok(data);
        }
        let source = self.draw_scene(shot, &look, layer)?;
        let size = [source.width, source.height];
        let data = Loaded::Gpu(source);
        self.keep(Cached {
            path: path.clone(),
            layer: layer.to_owned(),
            frame: 0,
            raw,
            look: look.key,
            size,
            bytes: size[0] as usize * size[1] as usize * 8,
            data: data.clone(),
        });
        Ok(data)
    }

    #[cfg(not(feature = "gpu"))]
    fn load_scene(&mut self, _: &Shot, _: &str, _: bool) -> Result<Loaded> {
        Err(crate::scene::needs_gpu())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu(&self) -> Result<&crispen_gpu::Context> {
        match &self.backend {
            Backend::Gpu(r) => Ok(r.context()),
            Backend::Cpu => Err(crate::scene::needs_gpu()),
        }
    }

    /// A frame with its size, and the bits of a channel it takes once placed.
    fn decode(
        &mut self,
        path: &Path,
        layer: &str,
        frame: u32,
        raw: &RawSettings,
    ) -> Result<(Loaded, [u32; 2], usize)> {
        if is_live(path) {
            return self.place_live(self.live(path)?, layer);
        }
        #[cfg(feature = "gpu")]
        if matches!(self.backend, Backend::Gpu(_))
            && let Some((layout, code)) = self.media(path, layer)?.coded(frame)
            && let Backend::Gpu(r) = &self.backend
            && let Some(s) = r.upload_prores(&code, &layout)?
        {
            let size = [s.width, s.height];
            return Ok((Loaded::Gpu(s), size, 32));
        }
        let picture = self.media(path, layer)?.develop(frame, raw)?;
        let size = [picture.width, picture.height];
        let bits = match &picture.pixels {
            PixelBuffer::Yuv(..) => 32,
            p => p.bits() as usize,
        };
        Ok((self.place(picture)?, size, bits))
    }

    fn place_live(&self, live: &Live, layer: &str) -> Result<(Loaded, [u32; 2], usize)> {
        let [width, height] = [live.info.width, live.info.height];
        if !layer.is_empty() {
            let matte = Picture {
                width,
                height,
                pixels: PixelBuffer::U16(live.matte(layer)),
                space: None,
            };
            return Ok((self.place(matte)?, [width, height], 16));
        }
        let data = match (&live.color, &self.backend) {
            (LiveColor::Image(i), Backend::Cpu) => Loaded::Cpu(i.clone()),
            #[cfg(feature = "gpu")]
            (LiveColor::Image(i), Backend::Gpu(r)) => {
                Loaded::Gpu(r.upload(width, height, crispen_gpu::Pixels::F32(&i.pixels))?)
            }
            #[cfg(feature = "gpu")]
            (LiveColor::Texture(s), Backend::Gpu(_)) => Loaded::Gpu(s.clone()),
            #[cfg(feature = "gpu")]
            (LiveColor::Texture(_), Backend::Cpu) => {
                let e = "a texture needs an engine on the same GPU device";
                return Err(Error::Invalid(e.into()));
            }
        };
        Ok((data, [width, height], 32))
    }

    fn place(&self, p: Picture) -> Result<Loaded> {
        Ok(match &self.backend {
            #[cfg(feature = "gpu")]
            Backend::Gpu(r) => {
                let pixels = match &p.pixels {
                    PixelBuffer::U8(v) => crispen_gpu::Pixels::U8(v),
                    PixelBuffer::U16(v) => crispen_gpu::Pixels::U16(v),
                    PixelBuffer::Braw(v) => crispen_gpu::Pixels::U16(v),
                    PixelBuffer::F32(v) => crispen_gpu::Pixels::F32(v),
                    PixelBuffer::Yuv(f, v) => crispen_gpu::Pixels::Yuv(*f, v),
                };
                let loaded = Loaded::Gpu(r.upload(p.width, p.height, pixels)?);
                if let PixelBuffer::Yuv(_, bytes) = p.pixels {
                    crispen_core::spare::give(bytes);
                }
                loaded
            }
            Backend::Cpu => Loaded::Cpu(Arc::new(match p.pixels {
                PixelBuffer::F32(pixels) => Image {
                    width: p.width,
                    height: p.height,
                    pixels,
                },
                _ => p.to_image(),
            })),
        })
    }

    /// Render a frame. If the graphics card runs out of memory, everything kept there is
    /// let go before a second attempt.
    pub(crate) fn render(&mut self, shot: &Shot, o: &FrameOptions) -> Result<Rendered> {
        self.effects.begin(o.quick);
        #[cfg(feature = "gpu")]
        for last in [false, true] {
            let Backend::Gpu(r) = &self.backend else {
                break;
            };
            let (ctx, watch) = (r.context().clone(), r.context().watch());
            let done = self.render_eyes(shot, o);
            let Err(e) = ctx.check(watch) else {
                return done;
            };
            // Some of what is kept may be unusable.
            drop(done);
            self.let_go();
            if last {
                return Err(e.into());
            }
        }
        self.render_eyes(shot, o)
    }

    /// Whether the last picture lacks effects that are still being worked out. Render it
    /// again later. Only happens with [`FrameOptions::quick`].
    pub fn unfinished(&self) -> bool {
        self.effects.unfinished()
    }

    pub(crate) fn lacks_some(&mut self) {
        self.effects.lacks_some();
    }

    /// Whether an effect is being worked out in the background.
    pub fn working(&self) -> bool {
        self.effects.busy()
    }

    #[cfg(feature = "gpu")]
    fn let_go(&mut self) {
        self.cache.clear();
        self.stages.clear();
        self.effects.let_go();
        if let Backend::Gpu(r) = &mut self.backend {
            r.clear();
        }
    }

    fn render_eyes(&mut self, shot: &Shot, o: &FrameOptions) -> Result<Rendered> {
        let Some(stereo) = &shot.clip.stereo else {
            return self.render_eye(shot, o);
        };
        let left = shot.clip.eye(false);
        let left = Shot {
            clip: &left,
            ..*shot
        };
        if o.eyes == Eyes::Left {
            return self.render_eye(&left, o);
        }
        let last = self.info(&stereo.right)?.frames.max(1) - 1;
        let right = shot.clip.eye(true);
        let right = Shot {
            clip: &right,
            frame: shot.frame.min(last),
            ..*shot
        };
        if o.eyes == Eyes::Right {
            return self.render_eye(&right, o);
        }
        let left = self.render_eye(&left, o)?;
        // The eyes may have been recorded at different sizes.
        let o = FrameOptions {
            canvas: Some(left.size()),
            ..o.clone()
        };
        let right = self.render_eye(&right, &o)?;
        let Some(plan) = join_eyes(o.eyes, left.size()) else {
            return Ok(left);
        };
        let sources = [&left, &right].map(|r| match r {
            #[cfg(feature = "gpu")]
            Rendered::Gpu(f) => Loaded::Gpu(f.source()),
            Rendered::Cpu(i) => Loaded::Cpu(i.clone()),
        });
        self.run(&plan, &sources, 1, 24.0)
    }

    fn render_eye(&mut self, shot: &Shot, o: &FrameOptions) -> Result<Rendered> {
        let (path, raw) = (&shot.clip.path, &shot.clip.raw);
        let info = self.clip_info(shot.clip)?;
        let (frames, fps) = (info.frames, info.fps);
        let is_scene = shot.clip.scene.is_some();
        let graded = o.view != FrameView::Ungraded;
        let (data, size) = if is_scene {
            let data = self.load_scene(shot, "", graded)?;
            (data, [info.width, info.height])
        } else {
            self.load(path, "", shot.frame, raw)?
        };
        let graphs = shot.graphs();
        let find = |scope: Scope| {
            if let Scope::Textures(_) = scope {
                let e = "graded textures are seen on the finished picture";
                return Err(Error::Invalid(e.into()));
            }
            let i = graphs.iter().position(|(s, _)| *s == scope);
            i.ok_or_else(|| Error::Invalid("the clip is not in a group".into()))
        };
        let view = match o.view {
            FrameView::Final => View::Final,
            FrameView::Ungraded => View::Ungraded,
            FrameView::Node { scope, node } => View::Node {
                graph: find(scope)?,
                node,
            },
            FrameView::Matte { scope, node } => View::Matte {
                graph: find(scope)?,
                node,
            },
            FrameView::Highlight { scope, node } => View::Highlight {
                graph: find(scope)?,
                node,
            },
        };
        let output = o.output.as_ref().unwrap_or(&shot.color.output);
        // The table was made for the project's own output.
        let table = if o.output.is_some() {
            None
        } else {
            shot.color.output_lut.as_deref()
        };
        let mut mattes = HashMap::new();
        for (_, g) in &graphs {
            for c in g.nodes.iter().filter_map(|n| n.corrector()) {
                let sky = c.sky.is_active() && c.sky.kind == SkyKind::Picture;
                let files = [
                    c.matte.is_active().then(|| c.matte.file()),
                    sky.then(|| c.sky.file()),
                ];
                for file in files.into_iter().flatten() {
                    if mattes.contains_key(&file) {
                        continue;
                    }
                    let info = if is_scene && Path::new(&file.path) == path {
                        info.clone()
                    } else {
                        self.matte_info(&file)?.clone()
                    };
                    let about = MatteInfo {
                        size: [info.width, info.height],
                        frames: info.frames,
                        space: info.assumed_space(),
                    };
                    mattes.insert(file, about);
                }
            }
        }
        let sizing = if o.unframed {
            Sizing::default()
        } else {
            shot.clip.sizing
        };
        let output_size = match o.canvas {
            Some(c) => c,
            None => o.fit.map_or(size, |f| fit(size, f)),
        };
        #[cfg(feature = "ofx")]
        let reach = {
            let scale = output_size[1] as f64 / size[1] as f64;
            let job = crispen_ofx::Job {
                size: output_size,
                scale,
                frame: shot.frame,
                frames,
                fps,
            };
            let graphs = graphs.iter().map(|(_, g)| g).filter(|_| graded);
            let on = graphs.flat_map(|g| g.nodes.iter().filter(|n| g.is_on(n)));
            self.reach(on, &job)
        };
        #[cfg(not(feature = "ofx"))]
        let reach = Vec::new();
        let steadied = shot.clip.steadied();
        let request = RenderRequest {
            reach: &reach,
            graphs: &graphs.iter().map(|(_, g)| g).collect::<Vec<_>>(),
            luts: shot.luts,
            source_size: size,
            output_size,
            source_space: shot.clip.source_space,
            timeline: shot.color.timeline,
            output,
            output_lut: table,
            dead: if o.as_recorded {
                &[]
            } else {
                &shot.clip.dead_pixels
            },
            lens: if o.as_recorded {
                Lens::default()
            } else {
                shot.clip.lens
            },
            sizing,
            stabilizer: (!o.unframed).then_some(&steadied),
            blanking: shot.blanking.filter(|_| !o.unframed && !o.timeline_signal),
            mattes: &mattes,
            masks: &shot.masks,
            frame: shot.frame,
            view,
            frames,
            keep_timeline: o.timeline_signal,
        };
        let plan = plan(&request)?;
        // In order of time, so a video decoder never has to go back.
        let mut wanted: Vec<_> = plan.sources.iter().enumerate().skip(1).collect();
        wanted.sort_by_key(|(_, s)| s.frame);
        let mut sources = vec![data; plan.sources.len()];
        for (i, s) in wanted {
            let at = Shot {
                frame: s.frame,
                ..*shot
            };
            sources[i] = match &s.matte {
                None if is_scene => self.load_scene(&at, "", graded)?,
                Some(m) if is_scene && Path::new(&m.path) == path => {
                    self.load_scene(&at, &m.layer, graded)?
                }
                None => self.load(path, "", s.frame, raw)?.0,
                Some(m) => {
                    let raw = RawSettings::default();
                    self.load(Path::new(&m.path), &m.layer, s.frame, &raw)?.0
                }
            };
        }
        self.run(&plan, &sources, frames, fps)
    }

    /// The other frames that the effects of these nodes want to see.
    #[cfg(feature = "ofx")]
    fn reach<'a>(
        &mut self,
        nodes: impl Iterator<Item = &'a crispen_core::grade::Node>,
        job: &crispen_ofx::Job,
    ) -> Vec<EffectReach> {
        let mut all = Vec::new();
        for n in nodes {
            let effect = n.effect().filter(|e| e.script().is_none());
            let Some(effect) = effect else { continue };
            let keyed = n.key_input.is_some();
            let frames = self.effects.frames(effect, job, keyed);
            if !frames.is_empty() {
                let effect = effect.clone();
                all.push(EffectReach { effect, frames });
            }
        }
        all
    }

    /// Render a picture that is already in memory.
    pub fn render_image(&mut self, image: Image, request: &RenderRequest) -> Result<Rendered> {
        let (width, height) = (image.width, image.height);
        let data = self.place(Picture {
            width,
            height,
            pixels: PixelBuffer::F32(image.pixels),
            space: None,
        })?;
        self.effects.begin(false);
        self.run(&plan(request)?, &[data], 1, 24.0)
    }

    fn run(&mut self, p: &Plan, sources: &[Loaded], frames: u32, fps: f64) -> Result<Rendered> {
        let mut host = crate::effects::Host {
            effects: &mut self.effects,
            #[cfg(feature = "gpu")]
            gpu: match &self.backend {
                Backend::Gpu(r) => Some(r.context().clone()),
                Backend::Cpu => None,
            },
            frames,
            fps,
        };
        // Sources are placed by the same engine, so all are of one kind.
        match &mut self.backend {
            #[cfg(feature = "gpu")]
            Backend::Gpu(r) => {
                let sources: Vec<_> = sources
                    .iter()
                    .filter_map(|s| match s {
                        Loaded::Gpu(s) => Some(s),
                        Loaded::Cpu(_) => None,
                    })
                    .collect();
                match r.render_with(p, &sources, &mut host) {
                    Err(crispen_gpu::GpuError::Effect(e)) => Err(e.into()),
                    r => Ok(Rendered::Gpu(r?)),
                }
            }
            Backend::Cpu => {
                let images: Vec<_> = sources
                    .iter()
                    .filter_map(|s| match s {
                        Loaded::Cpu(i) => Some(&**i),
                        #[cfg(feature = "gpu")]
                        Loaded::Gpu(_) => None,
                    })
                    .collect();
                let image = cpu::render_with(p, &images, &mut host)?;
                Ok(Rendered::Cpu(Arc::new(image)))
            }
        }
    }

    pub fn read(&self, frame: &Rendered) -> Result<Arc<Image>> {
        match (&self.backend, frame) {
            #[cfg(feature = "gpu")]
            (Backend::Gpu(r), Rendered::Gpu(f)) => Ok(Arc::new(r.read(f)?)),
            (_, Rendered::Cpu(i)) => Ok(i.clone()),
            #[cfg(feature = "gpu")]
            _ => Err(foreign()),
        }
    }

    pub fn read_rgba8(&self, frame: &Rendered) -> Result<Vec<u8>> {
        match (&self.backend, frame) {
            #[cfg(feature = "gpu")]
            (Backend::Gpu(r), Rendered::Gpu(f)) => Ok(r.read_rgba8(f)?),
            (_, Rendered::Cpu(i)) => Ok(quantize(i, 255.0).map(|v| v as u8).collect()),
            #[cfg(feature = "gpu")]
            _ => Err(foreign()),
        }
    }

    pub fn read_rgba16(&self, frame: &Rendered) -> Result<Vec<u16>> {
        match (&self.backend, frame) {
            #[cfg(feature = "gpu")]
            (Backend::Gpu(r), Rendered::Gpu(f)) => Ok(r.read_rgba16(f)?),
            (_, Rendered::Cpu(i)) => Ok(quantize(i, 65535.0).map(|v| v as u16).collect()),
            #[cfg(feature = "gpu")]
            _ => Err(foreign()),
        }
    }

    /// What lies between two frames, `moment` of the way from the first to the last. Things
    /// `follow` their way, or both show through each other.
    pub(crate) fn between(
        &self,
        [first, last]: [&Rendered; 2],
        moment: f32,
        follow: bool,
        values: Values,
    ) -> Result<Rendered> {
        match (&self.backend, first, last) {
            #[cfg(feature = "gpu")]
            (Backend::Gpu(r), Rendered::Gpu(a), Rendered::Gpu(b)) => {
                Ok(Rendered::Gpu(match follow {
                    true => r.between([a, b], moment, values.light)?,
                    false => r.blend([a, b], moment, values.limited)?,
                }))
            }
            (_, Rendered::Cpu(a), Rendered::Cpu(b)) => {
                let limit = |v: f32| if values.limited { v.clamp(0.0, 1.0) } else { v };
                let mut mixed = Image::clone(a);
                let all = mixed.pixels.as_flattened_mut().iter_mut();
                for (a, b) in all.zip(b.pixels.as_flattened()) {
                    let [from, to] = [*a, *b].map(limit);
                    *a = from + (to - from) * moment;
                }
                let _ = follow;
                Ok(Rendered::Cpu(Arc::new(mixed)))
            }
            #[cfg(feature = "gpu")]
            _ => Err(foreign()),
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn black_on_gpu(&self, size: [u32; 2]) -> Result<Option<Rendered>> {
        Ok(match &self.backend {
            Backend::Gpu(r) => Some(Rendered::Gpu(r.black(size)?)),
            Backend::Cpu => None,
        })
    }

    /// The frame with `patches` over it, or nothing if it is not on the graphics card.
    #[cfg(feature = "gpu")]
    pub(crate) fn lay_over(
        &self,
        frame: &Rendered,
        patches: &mut dyn Iterator<Item = &mut Patch>,
        limited: bool,
    ) -> Result<Option<Rendered>> {
        let (Backend::Gpu(r), Rendered::Gpu(f)) = (&self.backend, frame) else {
            return Ok(None);
        };
        let mut all = Vec::new();
        for p in patches {
            if p.ready.is_none() {
                let pixels = crispen_gpu::Pixels::F32(&p.pixels);
                let [w, h] = p.size.map(|v| v as u32);
                p.ready = Some(r.upload(w, h, pixels)?);
            }
            all.extend(p.ready.as_ref().map(|s| (s, p.at.map(|v| v as u32))));
        }
        Ok(Some(Rendered::Gpu(r.lay_over(f, &all, limited)?)))
    }

    /// A frame as planes for a video encoder. `None` for sizes that the GPU does
    /// not pack; read those as RGBA.
    #[cfg_attr(not(feature = "gpu"), expect(unused_variables))]
    pub(crate) fn start_yuv(&self, frame: &Rendered, f: &YuvFormat) -> Result<Option<Pending>> {
        match (&self.backend, frame) {
            #[cfg(feature = "gpu")]
            (Backend::Gpu(r), Rendered::Gpu(frame)) => {
                Ok(r.start_yuv(&frame.source(), f)?.map(pending))
            }
            _ => Ok(None),
        }
    }

    /// A frame as ProRes, whose kind `layout` tells. `None` where FFmpeg has to encode it.
    #[cfg_attr(not(feature = "gpu"), expect(unused_variables))]
    pub(crate) fn start_prores(
        &self,
        frame: &Rendered,
        layout: &YuvFormat,
        colors: [u8; 3],
    ) -> Result<Option<Pending>> {
        match (&self.backend, frame) {
            #[cfg(feature = "gpu")]
            (Backend::Gpu(r), Rendered::Gpu(f)) => {
                Ok(r.start_prores(&f.source(), layout, colors)?.map(pending))
            }
            _ => Ok(None),
        }
    }

    /// Scope counts of a frame whose values are encoded in `space`.
    pub fn scopes(&self, frame: &Rendered, space: ColorSpace) -> Result<Scopes> {
        match (&self.backend, frame) {
            #[cfg(feature = "gpu")]
            (Backend::Gpu(r), Rendered::Gpu(f)) => Ok(r.read_scopes(&r.measure(f, space))?),
            (_, Rendered::Cpu(i)) => Ok(scopes::measure(i, space)),
            #[cfg(feature = "gpu")]
            _ => Err(foreign()),
        }
    }

    /// Start measuring without waiting; the counts stay on the GPU.
    #[cfg(feature = "gpu")]
    pub fn measure_on_gpu(
        &self,
        frame: &Rendered,
        space: ColorSpace,
    ) -> Option<crispen_gpu::ScopeData> {
        match (&self.backend, frame) {
            (Backend::Gpu(r), Rendered::Gpu(f)) => {
                let watch = r.context().watch();
                let counts = r.measure(f, space);
                r.context().check(watch).ok().map(|()| counts)
            }
            _ => None,
        }
    }
}

/// Bytes the GPU is still working on: wait for them, then copy them, which can
/// happen on another thread.
pub(crate) type Pending = Box<dyn FnOnce() -> Result<Arrived> + Send>;
pub(crate) type Arrived = Box<dyn FnOnce() -> Result<Vec<u8>> + Send>;

#[cfg(feature = "gpu")]
fn pending(p: crispen_gpu::Pending) -> Pending {
    Box::new(|| {
        let arrived = p.wait()?;
        Ok(Box::new(|| Ok(arrived.copy()?)))
    })
}

#[cfg(feature = "gpu")]
fn foreign() -> Error {
    Error::Invalid("the frame belongs to another engine".into())
}

fn quantize(i: &Image, scale: f32) -> impl Iterator<Item = f32> + '_ {
    i.pixels
        .iter()
        .flatten()
        .map(move |v| (v.clamp(0.0, 1.0) * scale).round())
}

pub(crate) fn fit([w, h]: [u32; 2], [mw, mh]: [u32; 2]) -> [u32; 2] {
    let k = (mw as f64 / w as f64).min(mh as f64 / h as f64).min(1.0);
    [w, h].map(|v| ((v as f64 * k).round() as u32).max(1))
}

/// The network's memory on the GPU.
#[cfg(all(feature = "objects", feature = "gpu"))]
struct Remembering(crispen_gpu::ObjectMemory);

#[cfg(all(feature = "objects", feature = "gpu"))]
fn studied(v: &Seen) -> std::result::Result<&crispen_gpu::Studied, String> {
    let there = match v {
        Seen::There(v) => v.downcast_ref(),
        Seen::Here(_) => None,
    };
    there.ok_or_else(|| "this was studied by another network".into())
}

#[cfg(all(feature = "objects", feature = "gpu"))]
fn kept(k: &crispen_segment::Kept) -> std::result::Result<&crispen_gpu::Remembered, String> {
    k.downcast_ref()
        .ok_or_else(|| "this was kept by another memory".into())
}

#[cfg(all(feature = "objects", feature = "gpu"))]
impl crispen_segment::Memory for Remembering {
    fn presence(&self, notes: &[f32]) -> f32 {
        self.0.presence(notes)
    }

    fn remember(
        &self,
        view: &Seen,
        outline: &[f32],
        note: &[f32],
        given: bool,
    ) -> std::result::Result<crispen_segment::Kept, String> {
        let r = self.0.remember(studied(view)?, outline, Some(note), given);
        Ok(Arc::new(r.map_err(|e| e.to_string())?))
    }

    fn recall(
        &self,
        view: &Seen,
        (first, age): (&crispen_segment::Kept, u32),
        pictures: &[&crispen_segment::Kept],
        pointers: &[(&crispen_segment::Kept, u32)],
    ) -> std::result::Result<Seen, String> {
        let pictures = pictures.iter().map(|k| kept(k));
        let pictures = pictures.collect::<std::result::Result<Vec<_>, _>>()?;
        let pointers = pointers.iter().map(|(k, age)| Ok((kept(k)?, *age)));
        let pointers = pointers.collect::<std::result::Result<Vec<_>, String>>()?;
        let seen = (self.0).recall(studied(view)?, (kept(first)?, age), &pictures, &pointers);
        let seen = seen.map_err(|e| e.to_string())?;
        Ok(Seen::There(Arc::new(seen)))
    }
}
