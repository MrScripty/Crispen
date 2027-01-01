//! 3D scenes as clips: drawing them, and grading single objects either in the
//! finished picture or in their textures.

#[cfg(feature = "gpu")]
use std::collections::HashMap;
#[cfg(feature = "gpu")]
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
#[cfg(feature = "gpu")]
use std::path::PathBuf;
use std::sync::Arc;

use crispen_core::color::ColorSpace;
use crispen_core::grade::{Corrector, MatteFile, NodeId};
#[cfg(feature = "gpu")]
use crispen_core::{
    Image, NodeGraph, RenderRequest, Sizing, View,
    color::{Gamut, OutputTransform, ToneMap, transfer::decode_rgb},
    grade::animate::at_frame,
    math::{apply, to_f32},
};
use crispen_io::{MediaInfo, MediaKind};
#[cfg(feature = "gpu")]
use crispen_scene::{ColorMap, Drawn, GradedMap, SceneRenderer, SharedScene};
use crispen_scene::{Object, Scene, SceneSettings};

use crate::engine::Engine;
#[cfg(feature = "gpu")]
use crate::engine::{Rendered, Shot};
use crate::live::is_live;
#[cfg(feature = "gpu")]
use crate::project::Grade;
use crate::project::{Clip, ClipId, Scope, Target};
use crate::{Error, Result, Session, not_found};

/// Scenes are drawn in this.
const SPACE: ColorSpace = ColorSpace::LINEAR_SRGB;

pub(crate) fn needs_gpu() -> Error {
    Error::Invalid("3D scenes can only be drawn by a GPU".into())
}

fn info(scene: &Scene, s: &SceneSettings) -> MediaInfo {
    MediaInfo {
        path: scene.path.clone(),
        kind: MediaKind::Scene,
        width: s.size[0],
        height: s.size[1],
        frames: s.frames(scene),
        fps: s.fps,
        timecode: None,
        codec: "3D scene".into(),
        bits: 16,
        tagged_space: Some(SPACE),
        raw: None,
    }
}

impl Engine {
    pub fn scene(&mut self, path: &Path) -> Result<Arc<Scene>> {
        if let Some(s) = self.scenes.get(path) {
            return Ok(s.clone());
        }
        let scene = Scene::open(path)?;
        self.scenes.insert(path.to_owned(), scene.clone());
        Ok(scene)
    }

    #[cfg(not(feature = "gpu"))]
    pub(crate) fn open_scene(&mut self, _: &Path) -> Result<(SceneSettings, MediaInfo)> {
        Err(needs_gpu())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn open_scene(&mut self, path: &Path) -> Result<(SceneSettings, MediaInfo)> {
        self.gpu()?;
        let scene = self.scene(path)?;
        let settings = SceneSettings::suited(&scene);
        let info = info(&scene, &settings);
        Ok((settings, info))
    }

    /// About a clip's media, as the clip uses it.
    pub fn clip_info(&mut self, clip: &Clip) -> Result<MediaInfo> {
        match &clip.scene {
            Some(s) => Ok(info(&*self.scene(&clip.path)?, s)),
            None => Ok(self.info(&clip.path)?.clone()),
        }
    }

    /// Whether a matte can be read from this file.
    pub(crate) fn check_matte(&mut self, file: &MatteFile) -> Result<()> {
        let path = Path::new(&file.path);
        if is_live(path) {
            return self.live(path)?.check(&file.layer);
        }
        if crispen_scene::is_scene(path) {
            let scene = self.scene(path)?;
            let found = scene.named(&file.layer);
            return found
                .map(|_| ())
                .ok_or_else(|| not_found("object", &file.layer));
        }
        self.matte_info(file).map(|_| ())
    }
}

/// A scene on the GPU with what was last drawn of it.
#[cfg(feature = "gpu")]
pub(crate) struct Stage {
    renderer: SceneRenderer,
    /// The picture that lights it.
    environment: Option<PathBuf>,
    /// Graded color maps, and what they were made from.
    maps: HashMap<(u32, usize, ColorMap), (u64, GradedMap)>,
    last: Option<(u64, Drawn)>,
}

#[cfg(feature = "gpu")]
impl Stage {
    fn new(shared: Arc<SharedScene>) -> Self {
        Self {
            renderer: SceneRenderer::new(shared),
            environment: None,
            maps: HashMap::new(),
            last: None,
        }
    }

    /// For another thread. What takes memory is shared.
    pub fn sibling(&self) -> Self {
        Self::new(self.renderer.shared().clone())
    }
}

/// Everything that decides what a scene looks like at a moment.
#[cfg(feature = "gpu")]
pub(crate) struct Look {
    pub key: u64,
    seconds: f64,
    /// Graphs for the textures of objects, each with a number for its content.
    textures: Vec<(u32, NodeGraph, u64)>,
}

#[cfg(feature = "gpu")]
fn number(parts: &[&dyn Fn(&mut DefaultHasher)]) -> u64 {
    let mut h = DefaultHasher::new();
    parts.iter().for_each(|p| p(&mut h));
    h.finish()
}

#[cfg(feature = "gpu")]
fn written(v: &impl serde::Serialize) -> String {
    serde_json::to_string(v).expect("project data can be written")
}

#[cfg(feature = "gpu")]
fn settings<'a>(shot: &Shot<'a>) -> Result<&'a SceneSettings> {
    let scene = shot.clip.scene.as_ref();
    scene.ok_or_else(|| Error::Invalid(format!("clip {} is not a 3D scene", shot.clip.id)))
}

#[cfg(feature = "gpu")]
impl Engine {
    pub(crate) fn look(&mut self, shot: &Shot, graded: bool) -> Result<Look> {
        let settings = settings(shot)?;
        let own = &shot.clip.versions[shot.clip.active_version].textures;
        let neutral = Grade::default();
        let textures: Vec<_> = own
            .iter()
            .filter(|(_, g)| graded && **g != neutral)
            .map(|(object, g)| {
                let graph = at_frame(&g.graph, &g.animation, shot.frame);
                let text = written(&(&graph, shot.color.timeline));
                let tables = |h: &mut DefaultHasher| {
                    for n in graph.nodes.iter().filter_map(|n| n.corrector()) {
                        let lut = n.lut.as_ref().and_then(|l| shot.luts.get(&l.name));
                        lut.map(|l| std::ptr::from_ref(l) as usize).hash(h);
                    }
                };
                let key = number(&[&|h| text.hash(h), &tables]);
                (*object, graph, key)
            })
            .collect();
        let seconds = settings.time(shot.frame);
        let text = written(settings);
        let key = number(&[&|h| text.hash(h), &|h| seconds.to_bits().hash(h), &|h| {
            textures.iter().for_each(|(o, _, k)| (o, k).hash(h))
        }]);
        Ok(Look {
            key,
            seconds,
            textures,
        })
    }

    /// Draw a scene, unless it was the last one drawn.
    fn stage(&mut self, shot: &Shot, look: &Look) -> Result<(&mut Stage, Drawn)> {
        let path = &shot.clip.path;
        let settings = settings(shot)?;
        let mut stage = match self.stages.remove(path) {
            Some(s) => s,
            None => {
                let scene = self.scene(path)?;
                Stage::new(SharedScene::new(self.gpu()?, scene)?)
            }
        };
        let drawn = match &stage.last {
            Some((key, drawn)) if *key == look.key => Ok(drawn.clone()),
            _ => self.redraw(shot, settings, look, &mut stage),
        };
        let stage = self
            .stages
            .entry(path.clone())
            .insert_entry(stage)
            .into_mut();
        Ok((stage, drawn?))
    }

    fn redraw(
        &mut self,
        shot: &Shot,
        settings: &SceneSettings,
        look: &Look,
        stage: &mut Stage,
    ) -> Result<Drawn> {
        if stage.environment != settings.environment.path {
            let picture = settings.environment.path.as_deref();
            let picture = picture.map(surroundings).transpose()?;
            stage.renderer.set_environment(picture.as_ref());
            stage.environment = settings.environment.path.clone();
        }
        let scene = stage.renderer.scene().clone();
        let mut maps = HashMap::new();
        for (id, graph, key) in &look.textures {
            let Some(object) = scene.object(*id) else {
                continue;
            };
            for (material, map) in scene.color_maps(object) {
                let at = (*id, material, map);
                let made = match stage.maps.get(&at) {
                    Some((k, m)) if k == key => m.clone(),
                    _ => {
                        let Rendered::Gpu(f) =
                            self.grade_map(shot, graph, &scene, material, map)?
                        else {
                            return Err(needs_gpu());
                        };
                        stage.renderer.shared().adopt(material, map, &f.source())
                    }
                };
                maps.insert(at, (*key, made));
            }
        }
        stage.maps = maps;
        let graded = stage
            .maps
            .iter()
            .map(|(k, (_, m))| (*k, m.clone()))
            .collect();
        let drawn = stage.renderer.draw(settings, look.seconds, &graded)?;
        stage.last = Some((look.key, drawn.clone()));
        Ok(drawn)
    }

    /// A color map after an object's texture grade, in linear Rec.709.
    fn grade_map(
        &mut self,
        shot: &Shot,
        graph: &NodeGraph,
        scene: &Scene,
        material: usize,
        map: ColorMap,
    ) -> Result<Rendered> {
        let picture = scene.color_picture(material, map);
        let size = [picture.width, picture.height];
        let output = OutputTransform {
            space: SPACE,
            tone_map: ToneMap::None,
            gamut_compress: false,
            gamut_limit: None,
            ..Default::default()
        };
        self.render_image(
            picture,
            &RenderRequest {
                reach: &[],
                graphs: &[graph],
                luts: shot.luts,
                source_size: size,
                output_size: size,
                source_space: ColorSpace::SRGB,
                timeline: shot.color.timeline,
                output: &output,
                output_lut: None,
                dead: &[],
                lens: Default::default(),
                sizing: Sizing::default(),
                stabilizer: None,
                blanking: None,
                mattes: &HashMap::new(),
                masks: &shot.masks,
                frame: shot.frame,
                view: View::Final,
                frames: 1,
                keep_timeline: false,
            },
        )
    }

    pub(crate) fn draw_scene(
        &mut self,
        shot: &Shot,
        look: &Look,
        layer: &str,
    ) -> Result<crispen_gpu::Source> {
        let (stage, drawn) = self.stage(shot, look)?;
        if layer.is_empty() {
            return Ok(drawn.picture());
        }
        let id = stage.renderer.scene().named(layer).map(|o| o.id);
        let covered = id.and_then(|id| stage.renderer.coverage(&drawn, id));
        covered.ok_or_else(|| not_found("object", layer))
    }

    fn pick(&mut self, shot: &Shot, at: [f32; 2]) -> Result<Option<u32>> {
        let look = self.look(shot, true)?;
        let size = settings(shot)?.size;
        if at.iter().any(|v| !(0.0..1.0).contains(v)) {
            return Ok(None);
        }
        let (stage, drawn) = self.stage(shot, &look)?;
        let pixel = std::array::from_fn(|i| (at[i] * size[i] as f32) as u32);
        Ok(stage.renderer.pick(&drawn, pixel)?)
    }
}

/// A picture of all directions, in linear Rec.709.
#[cfg(feature = "gpu")]
fn surroundings(path: &Path) -> Result<Image> {
    let picture = crispen_io::load(path)?;
    let space = picture.space.unwrap_or(ColorSpace::SRGB);
    let mut image = picture.to_image();
    let (t, m) = (
        space.transfer.params(),
        to_f32(&space.gamut.convert_to(Gamut::Rec709)),
    );
    for p in &mut image.pixels {
        let [r, g, b] = apply(&m, decode_rgb(&t, [p[0], p[1], p[2]]));
        *p = [r, g, b, 1.0];
    }
    Ok(image)
}

impl Session {
    /// The 3D scene a clip shows.
    pub fn scene(&mut self, clip: ClipId) -> Result<Arc<Scene>> {
        let c = self.project().clip(clip)?;
        if c.scene.is_none() {
            return Err(Error::Invalid(format!("clip {clip} is not a 3D scene")));
        }
        let path = c.path.clone();
        self.engine.scene(&path)
    }

    /// Change how a scene is seen and lit.
    pub fn set_scene(
        &mut self,
        clip: ClipId,
        settings: SceneSettings,
        merge: Option<&str>,
    ) -> Result<()> {
        settings.check(&*self.scene(clip)?)?;
        if let Some(path) = &settings.environment.path {
            self.engine.info(path)?;
        }
        self.edit(merge, |p| {
            p.clip_mut(clip)?.scene = Some(settings);
            Ok(())
        })
    }

    /// The object at a place in the drawn picture, in fractions from its upper
    /// left corner, before the clip's sizing.
    #[cfg(feature = "gpu")]
    pub fn pick_object(
        &mut self,
        clip: ClipId,
        frame: u32,
        at: [f32; 2],
    ) -> Result<Option<Object>> {
        let scene = self.scene(clip)?;
        let (project, luts, masks) = self.parts();
        let shot = crate::session::shot(&project, &luts, &masks, clip, frame)?;
        let id = self.engine.pick(&shot, at)?;
        Ok(id.and_then(|id| scene.object(id).cloned()))
    }

    fn scene_object(&mut self, clip: ClipId, object: u32) -> Result<Object> {
        let scene = self.scene(clip)?;
        let found = scene.object(object).cloned();
        found.ok_or_else(|| not_found("object", object))
    }

    /// Add a node that grades one object in the finished picture. Its matte is
    /// exactly what the object covers.
    pub fn grade_object(&mut self, clip: ClipId, object: u32) -> Result<NodeId> {
        let layer = self.scene_object(clip, object)?.name;
        self.add_matte_node(clip, layer)
    }

    /// The layers with the objects seen at a place in a rendered picture, in
    /// fractions from its upper left corner, before the clip's sizing. Renderers
    /// write them into OpenEXR files as Cryptomattes; host programs pass them to
    /// [`set_live`](Self::set_live).
    pub fn rendered_objects(
        &mut self,
        clip: ClipId,
        frame: u32,
        at: [f32; 2],
    ) -> Result<Vec<String>> {
        let path = self.project().clip(clip)?.path.clone();
        if is_live(&path) {
            return Ok(self.engine.live(&path)?.at(at).into_iter().collect());
        }
        Ok(crispen_io::Media::objects_at(&path, frame, at)?)
    }

    /// Add a node limited to a layer of the clip's own file, such as one from
    /// [`rendered_objects`](Self::rendered_objects).
    pub fn grade_layer(&mut self, clip: ClipId, layer: &str) -> Result<NodeId> {
        let path = self.project().clip(clip)?.path.clone();
        self.engine.check_matte(&MatteFile {
            path: path.to_string_lossy().into_owned(),
            layer: layer.to_owned(),
        })?;
        self.add_matte_node(clip, layer.to_owned())
    }

    fn add_matte_node(&mut self, clip: ClipId, layer: String) -> Result<NodeId> {
        self.edit(None, |p| {
            let path = p.clip(clip)?.path.to_string_lossy().into_owned();
            let graph = &mut p.grade_mut(Target::clip(clip))?.graph;
            let mut c = Corrector::default();
            (c.matte.path, c.matte.layer) = (path, layer.clone());
            let id = graph.append(c);
            let short = layer.rsplit('/').next().unwrap_or_default();
            graph.node_mut(id)?.label = short.to_owned();
            Ok(id)
        })
    }

    /// The grade that an object's color textures go through before the scene is
    /// lit.
    pub fn object_textures(&mut self, clip: ClipId, object: u32) -> Result<Target> {
        self.scene_object(clip, object)?;
        Ok(Target {
            clip,
            scope: Scope::Textures(object),
        })
    }

    /// Write the graded color textures of an object as PNG files, and return
    /// their paths. The scene's own files stay as they are.
    #[cfg(feature = "gpu")]
    pub fn export_textures(
        &mut self,
        clip: ClipId,
        object: u32,
        folder: &Path,
        overwrite: bool,
    ) -> Result<Vec<PathBuf>> {
        let own = self.scene_object(clip, object)?;
        let scene = self.scene(clip)?;
        let (project, luts, masks) = self.parts();
        let shot = crate::session::shot(&project, &luts, &masks, clip, 0)?;
        let grade = project.clip(clip)?.textures(object)?;
        let graph = at_frame(&grade.graph, &grade.animation, 0);
        let mut files: Vec<(PathBuf, usize, ColorMap)> = Vec::new();
        for (material, map) in scene.color_maps(&own) {
            let name = scene.color_map_name(material, map);
            let mut path = folder.join(format!("{name}.png"));
            let mut n = 2;
            while files.iter().any(|f| f.0 == path) {
                path = folder.join(format!("{name} {n}.png"));
                n += 1;
            }
            self.guard_output(&path, overwrite)?;
            files.push((path, material, map));
        }
        for (path, material, map) in &files {
            let original = scene.color_picture(*material, *map);
            let out = self
                .engine
                .grade_map(&shot, &graph, &scene, *material, *map)?;
            let mut out = Arc::unwrap_or_clone(self.engine.read(&out)?);
            for (p, o) in out.pixels.iter_mut().zip(&original.pixels) {
                let [r, g, b, _] = *p;
                let [r, g, b] = [r, g, b].map(|v| ColorSpace::SRGB.transfer.encode(v));
                *p = [r, g, b, o[3]];
            }
            let pixels = out.pixels.iter();
            let pixels = pixels.map(|p| p.map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16));
            crispen_io::save(
                path,
                crispen_io::StillFormat::Png16,
                out.width,
                out.height,
                &crispen_io::PixelBuffer::U16(pixels.collect()),
                ColorSpace::SRGB,
            )?;
        }
        Ok(files.into_iter().map(|f| f.0).collect())
    }
}
