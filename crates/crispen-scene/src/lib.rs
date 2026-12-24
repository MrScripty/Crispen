//! 3D scenes as pictures to grade: reads a file, poses and draws it in
//! scene-linear light, and tells exactly which object covers which pixel.

mod convert;
mod load;
mod pose;
mod settings;

#[cfg(feature = "gpu")]
mod draw;
#[cfg(feature = "gpu")]
mod light;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crispen_core::Image;
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};

pub use convert::blender_available;
#[cfg(feature = "gpu")]
pub use draw::{Drawn, GradedMap, GradedMaps, SceneRenderer, SharedScene};
pub use settings::{Environment, Orbit, SceneCamera, SceneSettings};

#[derive(Debug, thiserror::Error)]
pub enum SceneError {
    #[error("{path}: {reason}")]
    Read { path: PathBuf, reason: String },
    #[error("{0}")]
    Settings(String),
    #[cfg(feature = "gpu")]
    #[error(transparent)]
    Gpu(#[from] crispen_gpu::GpuError),
}

fn extension(path: &Path) -> String {
    let ext = path.extension().and_then(|e| e.to_str());
    ext.unwrap_or("").to_ascii_lowercase()
}

/// Whether a file is a 3D scene, by its name.
pub fn is_scene(path: &Path) -> bool {
    let ext = extension(path);
    matches!(&*ext, "glb" | "gltf") || convert::FORMATS.contains(&&*ext)
}

/// Something in the scene that can be selected and graded on its own. The number
/// follows from the name, so that grades find their object again in a newer
/// version of the file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Object {
    pub id: u32,
    pub name: String,
    pub triangles: usize,
    /// Whether it has color textures, rather than plain colors.
    pub textured: bool,
    #[serde(skip)]
    pub(crate) node: usize,
    #[serde(skip)]
    pub(crate) mesh: usize,
    #[serde(skip)]
    pub(crate) skin: Option<usize>,
}

/// A color map of a material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ColorMap {
    Base,
    Emission,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NamedCamera {
    pub name: String,
    #[serde(skip)]
    pub(crate) node: usize,
    #[serde(skip)]
    pub(crate) lens: Lens,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Lens {
    Perspective { fov: f32, near: f32 },
    Parallel { height: f32, near: f32, far: f32 },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Animation {
    pub name: String,
    pub seconds: f32,
    #[serde(skip)]
    pub(crate) channels: Vec<Channel>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Channel {
    pub node: usize,
    pub times: Vec<f32>,
    pub steps: Steps,
    pub values: Values,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Steps {
    Hold,
    Linear,
    /// Values come in threes: tangent in, value, tangent out.
    Cubic,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Values {
    Move(Vec<Vec3>),
    Turn(Vec<Quat>),
    Scale(Vec<Vec3>),
    /// As many for each key as the mesh has shapes.
    Shapes(Vec<f32>),
}

#[derive(Debug, Clone)]
pub(crate) struct Node {
    /// Comes earlier in the list.
    pub parent: Option<usize>,
    pub place: Place,
    pub shapes: Vec<f32>,
    /// Whether the file's scene contains it.
    pub shown: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Place {
    pub at: Vec3,
    pub turn: Quat,
    pub scale: Vec3,
}

impl Place {
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.turn, self.at)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Vertex {
    pub at: Vec3,
    pub normal: Vec3,
    /// Handedness in w; 0 if the file has no tangents.
    pub tangent: [f32; 4],
    pub uv: [Vec2; 2],
    pub color: [f32; 4],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

/// Triangles of one material.
#[derive(Debug, Clone)]
pub(crate) struct Part {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material: usize,
    /// Offsets of position and normal for each vertex of each shape.
    #[cfg_attr(not(feature = "gpu"), expect(dead_code))]
    pub shapes: Vec<Vec<[Vec3; 2]>>,
}

#[derive(Debug, Clone)]
pub(crate) struct Skin {
    pub joints: Vec<usize>,
    pub inverse: Vec<Mat4>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Alpha {
    Opaque,
    Cut(f32),
    Blend,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MapUse {
    pub texture: usize,
    pub uv: u32,
    /// Two rows that turn a position into one in the picture.
    pub place: [Vec3; 2],
    /// Repeat, mirror or stop at the edge, across and down.
    pub wrap: [Wrap; 2],
    pub smooth: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Wrap {
    Repeat,
    Mirror,
    Clamp,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Material {
    pub name: String,
    pub base: Vec4,
    pub metallic: f32,
    pub roughness: f32,
    pub emission: Vec3,
    pub emission_strength: f32,
    pub normal_scale: f32,
    pub occlusion: f32,
    pub alpha: Alpha,
    pub two_sided: bool,
    pub unlit: bool,
    pub base_map: Option<MapUse>,
    pub emission_map: Option<MapUse>,
    pub rough_map: Option<MapUse>,
    pub normal_map: Option<MapUse>,
    pub occlusion_map: Option<MapUse>,
}

impl Material {
    pub fn color_map(&self, map: ColorMap) -> Option<&MapUse> {
        match map {
            ColorMap::Base => self.base_map.as_ref(),
            ColorMap::Emission => self.emission_map.as_ref(),
        }
    }
    /// The plain color a map is multiplied with, in linear light.
    pub fn factor(&self, map: ColorMap) -> Vec3 {
        match map {
            ColorMap::Base => self.base.truncate(),
            ColorMap::Emission => self.emission,
        }
    }
}

/// A picture as the file holds it, always RGBA.
#[derive(Debug, Clone)]
pub(crate) enum Texels {
    U8(Vec<[u8; 4]>),
    U16(Vec<[u16; 4]>),
}

#[derive(Debug, Clone)]
pub(crate) struct Texture {
    pub name: String,
    pub size: [u32; 2],
    pub texels: Texels,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum LightKind {
    Sun,
    Point,
    Spot { inner: f32, outer: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Light {
    pub node: usize,
    pub kind: LightKind,
    pub color: Vec3,
    /// 0 for no limit.
    pub range: f32,
}

/// A scene as its file describes it.
#[derive(Debug)]
pub struct Scene {
    pub path: PathBuf,
    pub objects: Vec<Object>,
    pub cameras: Vec<NamedCamera>,
    pub animations: Vec<Animation>,
    pub(crate) lights: Vec<Light>,
    pub(crate) nodes: Vec<Node>,
    /// Parents before children.
    pub(crate) order: Vec<usize>,
    pub(crate) meshes: Vec<Vec<Part>>,
    pub(crate) skins: Vec<Skin>,
    pub(crate) materials: Vec<Material>,
    pub(crate) textures: Vec<Texture>,
    /// Center and radius of a sphere around everything at rest.
    pub(crate) bounds: (Vec3, f32),
}

impl Scene {
    pub fn open(path: &Path) -> Result<Arc<Self>, SceneError> {
        let kind = extension(path);
        if !convert::FORMATS.contains(&&*kind) {
            return load::load(path).map(Arc::new);
        }
        let fail = |reason| SceneError::Read {
            path: path.to_owned(),
            reason,
        };
        let folder = convert::convert(path, &kind).map_err(fail)?;
        let mut scene = load::load(&folder.scene())?;
        scene.path = path.to_owned();
        Ok(Arc::new(scene))
    }

    pub fn object(&self, id: u32) -> Option<&Object> {
        self.objects.iter().find(|o| o.id == id)
    }

    /// The first object with this name.
    pub fn named(&self, name: &str) -> Option<&Object> {
        self.objects.iter().find(|o| o.name == name)
    }

    pub fn has_lights(&self) -> bool {
        !self.lights.is_empty()
    }

    /// The color maps of an object, by material, without repetition.
    pub fn color_maps(&self, object: &Object) -> Vec<(usize, ColorMap)> {
        let mut found: Vec<_> = self.meshes[object.mesh]
            .iter()
            .flat_map(|p| {
                let m = &self.materials[p.material];
                let glows = m.emission.max_element() * m.emission_strength > 0.0;
                [
                    Some((p.material, ColorMap::Base)),
                    glows.then_some((p.material, ColorMap::Emission)),
                ]
            })
            .flatten()
            .collect();
        found.sort_unstable();
        found.dedup();
        found
    }

    /// A color map as a picture to grade, encoded as sRGB, with the material's
    /// plain color applied. A material without a texture gives a single pixel.
    pub fn color_picture(&self, material: usize, map: ColorMap) -> Image {
        let m = &self.materials[material];
        let factor = m.factor(map).to_array();
        let Some(used) = m.color_map(map) else {
            let [r, g, b] = factor.map(to_srgb);
            return Image::from_fn(1, 1, |_, _| [r, g, b, 1.0]);
        };
        let t = &self.textures[used.texture];
        let plain = factor == [1.0; 3];
        let color = |v: [f32; 4]| {
            let mut out = v;
            if !plain {
                for c in 0..3 {
                    out[c] = to_srgb(to_linear(v[c]) * factor[c]);
                }
            }
            out
        };
        let pixels = match &t.texels {
            Texels::U8(p) => p
                .iter()
                .map(|p| color(p.map(|v| f32::from(v) / 255.0)))
                .collect(),
            Texels::U16(p) => p
                .iter()
                .map(|p| color(p.map(|v| f32::from(v) / 65535.0)))
                .collect(),
        };
        Image {
            width: t.size[0],
            height: t.size[1],
            pixels,
        }
    }

    /// A name for a color map's file, without its ending.
    pub fn color_map_name(&self, material: usize, map: ColorMap) -> String {
        let m = &self.materials[material];
        let texture = m
            .color_map(map)
            .map(|u| self.textures[u.texture].name.clone());
        let name = texture.filter(|n| !n.is_empty()).unwrap_or_else(|| {
            let what = match map {
                ColorMap::Base => "color",
                ColorMap::Emission => "emission",
            };
            format!("{}-{what}", m.name)
        });
        name.replace(|c: char| !c.is_alphanumeric() && !"-_ .".contains(c), "_")
    }
}

pub(crate) fn to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}
