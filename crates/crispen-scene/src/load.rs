//! glTF 2.0, as text or binary.

use std::collections::HashSet;
use std::path::Path;

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use gltf::animation::util::ReadOutputs;
use gltf::image::Format;
use rayon::prelude::*;
use serde::Deserialize;

use crate::{
    Alpha, Animation, Channel, Lens, Light, LightKind, MapUse, Material, NamedCamera, Node, Object,
    Part, Place, Scene, SceneError, Skin, Steps, Texels, Texture, Values, Vertex, Wrap,
};

/// A number for a name (FNV-1a), the next free one if it is taken.
fn number(name: &str, taken: &[Object]) -> u32 {
    let hash = name.bytes().fold(0x811c_9dc5_u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    });
    // Short enough to be read and typed.
    let mut id = hash % 1_000_000;
    while taken.iter().any(|o| o.id == id) {
        id += 1;
    }
    id
}

pub(crate) fn load(path: &Path) -> Result<Scene, SceneError> {
    let fail = |reason: String| SceneError::Read {
        path: path.to_owned(),
        reason,
    };
    let bytes = std::fs::read(path).map_err(|e| fail(e.to_string()))?;
    let gltf::Gltf { document, blob } =
        gltf::Gltf::from_slice(&bytes).map_err(|e| fail(explain(&bytes, &e)))?;
    let folder = path.parent();
    let buffers = gltf::import_buffers(&document, folder, blob).map_err(|e| fail(e.to_string()))?;
    let images: Vec<gltf::image::Image> = document.images().collect();
    let textures = images
        .par_iter()
        .map(|i| {
            let data = gltf::image::Data::from_source(i.source(), folder, &buffers)
                .map_err(|e| fail(format!("texture {}: {e}", i.index())))?;
            texture(i, data).ok_or_else(|| fail(format!("texture {} is damaged", i.index())))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut materials: Vec<Material> = document.materials().map(|m| material(&m)).collect();
    // What parts without a material get.
    let plain = materials.len();
    materials.push(plain_material());

    let meshes = document
        .meshes()
        .map(|m| {
            m.primitives()
                .filter_map(|p| part(&p, &buffers, plain).transpose())
                .collect::<Result<Vec<_>, String>>()
                .map_err(|e| {
                    fail(format!(
                        "mesh {}: {e}",
                        m.name().unwrap_or("without a name")
                    ))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let shown = document
        .default_scene()
        .or_else(|| document.scenes().next());
    let Some(shown) = shown else {
        return Err(fail("the file has no scene".into()));
    };
    let mut nodes: Vec<Node> = document
        .nodes()
        .map(|n| {
            let (at, turn, scale) = n.transform().decomposed();
            let shapes = n.weights().or_else(|| n.mesh().and_then(|m| m.weights()));
            Node {
                parent: None,
                place: Place {
                    at: at.into(),
                    turn: Quat::from_array(turn).normalize(),
                    scale: scale.into(),
                },
                shapes: shapes.unwrap_or_default().to_vec(),
                shown: false,
            }
        })
        .collect();
    let mut order = Vec::new();
    let mut waiting: Vec<(gltf::Node, Option<usize>)> = shown.nodes().map(|n| (n, None)).collect();
    waiting.reverse();
    while let Some((n, parent)) = waiting.pop() {
        let i = n.index();
        if nodes[i].shown {
            return Err(fail(format!("node {i} has more than one parent")));
        }
        (nodes[i].shown, nodes[i].parent) = (true, parent);
        order.push(i);
        let children: Vec<_> = n.children().map(|c| (c, Some(i))).collect();
        waiting.extend(children.into_iter().rev());
    }

    let mut names = HashSet::new();
    let mut objects = Vec::new();
    let mut cameras = Vec::new();
    let mut lights = Vec::new();
    for i in &order {
        let n = document.nodes().nth(*i).expect("an index of this file");
        if let Some(mesh) = n.mesh().filter(|m| !meshes[m.index()].is_empty()) {
            let parts = &meshes[mesh.index()];
            let name = n.name().or(mesh.name()).unwrap_or("Object").to_owned();
            let name = unique(&mut names, name);
            objects.push(Object {
                id: number(&name, &objects),
                name,
                node: *i,
                triangles: parts.iter().map(|p| p.indices.len() / 3).sum(),
                textured: parts.iter().any(|p| {
                    let m = &materials[p.material];
                    m.base_map.is_some() || m.emission_map.is_some()
                }),
                mesh: mesh.index(),
                skin: n.skin().map(|s| s.index()),
            });
        }
        if let Some(c) = n.camera() {
            let lens = match c.projection() {
                gltf::camera::Projection::Perspective(p) => Lens::Perspective {
                    fov: p.yfov(),
                    near: p.znear(),
                },
                gltf::camera::Projection::Orthographic(o) => Lens::Parallel {
                    height: o.ymag() * 2.0,
                    near: o.znear(),
                    far: o.zfar(),
                },
            };
            let name = n.name().or(c.name()).unwrap_or("Camera").to_owned();
            let name = unique(&mut names, name);
            cameras.push(NamedCamera {
                name,
                node: *i,
                lens,
            });
        }
        if let Some(l) = n.light() {
            use gltf::khr_lights_punctual::Kind;
            lights.push(Light {
                node: *i,
                kind: match l.kind() {
                    Kind::Directional => LightKind::Sun,
                    Kind::Point => LightKind::Point,
                    Kind::Spot {
                        inner_cone_angle: inner,
                        outer_cone_angle: outer,
                    } => LightKind::Spot { inner, outer },
                },
                color: Vec3::from(l.color()) * l.intensity(),
                range: l.range().unwrap_or(0.0),
            });
        }
    }
    if objects.is_empty() {
        return Err(fail("the scene has nothing to show".into()));
    }

    let skins = document
        .skins()
        .map(|s| {
            let joints: Vec<usize> = s.joints().map(|j| j.index()).collect();
            let reader = s.reader(|b| Some(&buffers[b.index()]));
            let mut inverse: Vec<Mat4> = reader
                .read_inverse_bind_matrices()
                .map(|m| m.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_default();
            inverse.resize(joints.len(), Mat4::IDENTITY);
            Skin { joints, inverse }
        })
        .collect::<Vec<_>>();
    for o in &objects {
        let joints = o.skin.map_or(0, |s| skins[s].joints.len());
        let used = meshes[o.mesh].iter().flat_map(|p| &p.vertices);
        let last = used.flat_map(|v| v.joints).max().unwrap_or(0);
        if o.skin.is_some() && last as usize >= joints {
            return Err(fail(format!("{} follows a joint that is missing", o.name)));
        }
    }
    let animations = document
        .animations()
        .enumerate()
        .map(|(i, a)| {
            let channels: Vec<Channel> =
                a.channels().filter_map(|c| channel(&c, &buffers)).collect();
            let ends = channels.iter().filter_map(|c| c.times.last().copied());
            Animation {
                name: a
                    .name()
                    .map_or_else(|| format!("Animation {}", i + 1), str::to_owned),
                seconds: ends.fold(0.0, f32::max),
                channels,
            }
        })
        .collect();

    let mut scene = Scene {
        path: path.to_owned(),
        objects,
        cameras,
        animations,
        lights,
        nodes,
        order,
        meshes,
        skins,
        materials,
        textures,
        bounds: (Vec3::ZERO, 1.0),
    };
    scene.bounds = scene.measure();
    if !scene.bounds.0.is_finite() || !scene.bounds.1.is_finite() {
        return Err(fail("the scene has positions that are not numbers".into()));
    }
    Ok(scene)
}

/// Names the feature that is missing, which the library's own message does not.
fn explain(bytes: &[u8], e: &gltf::Error) -> String {
    let json = match gltf::binary::Glb::from_slice(bytes) {
        Ok(glb) => glb.json.into_owned(),
        Err(_) => bytes.to_vec(),
    };
    if e.to_string().contains("missing field `nodes`") {
        return "there is nothing in it to see".into();
    }
    let needed = serde_json::from_slice::<serde_json::Value>(&json)
        .ok()
        .and_then(|v| v.get("extensionsRequired")?.as_array().cloned())
        .unwrap_or_default();
    let known = gltf::json::extensions::ENABLED_EXTENSIONS;
    let missing: Vec<_> = needed
        .iter()
        .filter_map(|v| v.as_str())
        .filter(|n| !known.contains(n))
        .collect();
    if missing.is_empty() {
        e.to_string()
    } else {
        format!(
            "it needs {}, which is not supported; export it without compression",
            missing.join(", ")
        )
    }
}

fn unique(taken: &mut HashSet<String>, name: String) -> String {
    let mut candidate = name.clone();
    let mut n = 2;
    while !taken.insert(candidate.clone()) {
        candidate = format!("{name} {n}");
        n += 1;
    }
    candidate
}

fn texture(i: &gltf::image::Image, d: gltf::image::Data) -> Option<Texture> {
    let name = i
        .name()
        .map(str::to_owned)
        .unwrap_or_else(|| match i.source() {
            gltf::image::Source::Uri { uri, .. } if !uri.starts_with("data:") => Path::new(uri)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            _ => String::new(),
        });
    let wide = |p: &[u8], n: usize| -> Vec<[u16; 4]> {
        p.chunks(n * 2)
            .map(|p| {
                let at = |c: usize| u16::from_ne_bytes([p[c * 2], p[c * 2 + 1]]);
                widen(n, at, u16::MAX)
            })
            .collect()
    };
    let narrow = |p: &[u8], n: usize| -> Vec<[u8; 4]> {
        p.chunks(n).map(|p| widen(n, |c| p[c], u8::MAX)).collect()
    };
    let p = &d.pixels;
    let texels = match d.format {
        Format::R8 => Texels::U8(narrow(p, 1)),
        Format::R8G8 => Texels::U8(narrow(p, 2)),
        Format::R8G8B8 => Texels::U8(narrow(p, 3)),
        Format::R8G8B8A8 => Texels::U8(narrow(p, 4)),
        Format::R16 => Texels::U16(wide(p, 1)),
        Format::R16G16 => Texels::U16(wide(p, 2)),
        Format::R16G16B16 => Texels::U16(wide(p, 3)),
        Format::R16G16B16A16 => Texels::U16(wide(p, 4)),
        Format::R32G32B32FLOAT | Format::R32G32B32A32FLOAT => return None,
    };
    let count = match &texels {
        Texels::U8(t) => t.len(),
        Texels::U16(t) => t.len(),
    };
    (count > 0 && count == d.width as usize * d.height as usize).then_some(Texture {
        name,
        size: [d.width, d.height],
        texels,
    })
}

/// Grey, grey with alpha, color or color with alpha as four values.
fn widen<T: Copy>(channels: usize, at: impl Fn(usize) -> T, full: T) -> [T; 4] {
    match channels {
        1 => [at(0), at(0), at(0), full],
        2 => [at(0), at(0), at(0), at(1)],
        3 => [at(0), at(1), at(2), full],
        _ => [at(0), at(1), at(2), at(3)],
    }
}

fn plain_material() -> Material {
    Material {
        name: "Plain".into(),
        base: Vec4::ONE,
        metallic: 0.0,
        roughness: 1.0,
        emission: Vec3::ZERO,
        emission_strength: 1.0,
        normal_scale: 1.0,
        occlusion: 1.0,
        alpha: Alpha::Opaque,
        two_sided: true,
        unlit: false,
        base_map: None,
        emission_map: None,
        rough_map: None,
        normal_map: None,
        occlusion_map: None,
    }
}

/// How a texture is placed on the surface.
#[derive(Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Moved {
    offset: [f32; 2],
    rotation: f32,
    scale: [f32; 2],
    tex_coord: Option<u32>,
}

impl Default for Moved {
    fn default() -> Self {
        Self {
            offset: [0.0; 2],
            rotation: 0.0,
            scale: [1.0; 2],
            tex_coord: None,
        }
    }
}

const MOVED: &str = "KHR_texture_transform";

/// The library reads this only for some of the maps.
fn moved(v: Option<&serde_json::Value>) -> Option<Moved> {
    serde_json::from_value(v?.clone()).ok()
}

fn map_use(t: &gltf::Texture, uv: u32, moved: Option<Moved>) -> MapUse {
    use gltf::texture::{MagFilter, WrappingMode};
    let wrap = |w| match w {
        WrappingMode::Repeat => Wrap::Repeat,
        WrappingMode::MirroredRepeat => Wrap::Mirror,
        WrappingMode::ClampToEdge => Wrap::Clamp,
    };
    let s = t.sampler();
    let (mut place, mut set) = ([Vec3::X, Vec3::Y], uv);
    if let Some(m) = moved {
        let ([x, y], (sin, cos), [w, h]) = (m.offset, m.rotation.sin_cos(), m.scale);
        place = [
            Vec3::new(cos * w, sin * h, x),
            Vec3::new(-sin * w, cos * h, y),
        ];
        set = m.tex_coord.unwrap_or(uv);
    }
    MapUse {
        texture: t.source().index(),
        uv: set.min(1),
        place,
        wrap: [wrap(s.wrap_s()), wrap(s.wrap_t())],
        smooth: s.mag_filter() != Some(MagFilter::Nearest),
    }
}

fn material(m: &gltf::Material) -> Material {
    let p = m.pbr_metallic_roughness();
    let info = |t: gltf::texture::Info| {
        let place = t.texture_transform().map(|m| Moved {
            offset: m.offset(),
            rotation: m.rotation(),
            scale: m.scale(),
            tex_coord: m.tex_coord(),
        });
        map_use(&t.texture(), t.tex_coord(), place)
    };
    let index = m.index().unwrap_or(0);
    Material {
        name: m
            .name()
            .map_or_else(|| format!("Material {}", index + 1), str::to_owned),
        base: p.base_color_factor().into(),
        metallic: p.metallic_factor(),
        roughness: p.roughness_factor(),
        emission: m.emissive_factor().into(),
        emission_strength: m.emissive_strength().unwrap_or(1.0),
        normal_scale: m.normal_texture().map_or(1.0, |n| n.scale()),
        occlusion: m.occlusion_texture().map_or(1.0, |o| o.strength()),
        alpha: match m.alpha_mode() {
            gltf::material::AlphaMode::Opaque => Alpha::Opaque,
            gltf::material::AlphaMode::Mask => Alpha::Cut(m.alpha_cutoff().unwrap_or(0.5)),
            gltf::material::AlphaMode::Blend => Alpha::Blend,
        },
        two_sided: m.double_sided(),
        unlit: m.unlit(),
        base_map: p.base_color_texture().map(info),
        emission_map: m.emissive_texture().map(info),
        rough_map: p.metallic_roughness_texture().map(info),
        normal_map: m
            .normal_texture()
            .map(|n| map_use(&n.texture(), n.tex_coord(), moved(n.extension_value(MOVED)))),
        occlusion_map: m
            .occlusion_texture()
            .map(|o| map_use(&o.texture(), o.tex_coord(), moved(o.extension_value(MOVED)))),
    }
}

/// `None` for points and lines, which have no surface to light.
fn part(
    p: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    plain: usize,
) -> Result<Option<Part>, String> {
    use gltf::mesh::Mode;
    let r = p.reader(|b| Some(&buffers[b.index()]));
    let Some(positions) = r.read_positions() else {
        return Ok(None);
    };
    let mut vertices: Vec<Vertex> = positions
        .map(|at| Vertex {
            at: at.into(),
            color: [1.0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        })
        .collect();
    let mut has_normals = false;
    if let Some(normals) = r.read_normals() {
        has_normals = true;
        vertices
            .iter_mut()
            .zip(normals)
            .for_each(|(v, n)| v.normal = n.into());
    }
    if let Some(tangents) = r.read_tangents() {
        vertices
            .iter_mut()
            .zip(tangents)
            .for_each(|(v, t)| v.tangent = t);
    }
    for set in 0..2 {
        if let Some(uv) = r.read_tex_coords(set) {
            let uv = uv.into_f32();
            vertices
                .iter_mut()
                .zip(uv)
                .for_each(|(v, uv)| v.uv[set as usize] = Vec2::from(uv));
        }
    }
    if let Some(colors) = r.read_colors(0) {
        let colors = colors.into_rgba_f32();
        vertices
            .iter_mut()
            .zip(colors)
            .for_each(|(v, c)| v.color = c);
    }
    if let (Some(joints), Some(weights)) = (r.read_joints(0), r.read_weights(0)) {
        let pairs = joints.into_u16().zip(weights.into_f32());
        for (v, (j, w)) in vertices.iter_mut().zip(pairs) {
            let w = Vec4::from(w);
            // Joints that do not pull are often left undefined.
            v.joints = std::array::from_fn(|i| if w[i] > 0.0 { j[i] } else { 0 });
            v.weights = (w / w.element_sum().max(1e-6)).to_array();
        }
    }
    let count = vertices.len();
    let mut indices: Vec<u32> = match r.read_indices() {
        Some(i) => i.into_u32().collect(),
        None => (0..count as u32).collect(),
    };
    if indices.iter().any(|i| *i as usize >= count) {
        return Err("it uses points that do not exist".into());
    }
    indices = match p.mode() {
        Mode::Triangles => {
            indices.truncate(indices.len() / 3 * 3);
            indices
        }
        Mode::TriangleStrip => (2..indices.len())
            .flat_map(|i| [indices[i - 2 + i % 2], indices[i - 1 - i % 2], indices[i]])
            .collect(),
        Mode::TriangleFan => (2..indices.len())
            .flat_map(|i| [indices[i - 1], indices[i], indices[0]])
            .collect(),
        _ => return Ok(None),
    };
    if indices.is_empty() {
        return Ok(None);
    }
    let mut shapes: Vec<Vec<[Vec3; 2]>> = r
        .read_morph_targets()
        .map(|(at, normal, _)| {
            let mut s = vec![[Vec3::ZERO; 2]; count];
            for (part, offsets) in [at, normal].into_iter().enumerate() {
                for (s, v) in s.iter_mut().zip(offsets.into_iter().flatten()) {
                    s[part] = v.into();
                }
            }
            s
        })
        .collect();
    if !has_normals {
        // Without normals the faces are flat, so they cannot share points.
        vertices = indices.iter().map(|i| vertices[*i as usize]).collect();
        for s in &mut shapes {
            *s = indices.iter().map(|i| s[*i as usize]).collect();
        }
        for t in vertices.as_chunks_mut::<3>().0 {
            let n = (t[1].at - t[0].at)
                .cross(t[2].at - t[0].at)
                .normalize_or(Vec3::Y);
            t.iter_mut().for_each(|v| v.normal = n);
        }
        indices = (0..vertices.len() as u32).collect();
    }
    Ok(Some(Part {
        vertices,
        indices,
        material: p.material().index().unwrap_or(plain),
        shapes,
    }))
}

fn channel(c: &gltf::animation::Channel, buffers: &[gltf::buffer::Data]) -> Option<Channel> {
    use gltf::animation::Interpolation;
    let r = c.reader(|b| Some(&buffers[b.index()]));
    let times: Vec<f32> = r.read_inputs()?.collect();
    let steps = match c.sampler().interpolation() {
        Interpolation::Step => Steps::Hold,
        Interpolation::Linear => Steps::Linear,
        Interpolation::CubicSpline => Steps::Cubic,
    };
    let (values, count) = match r.read_outputs()? {
        ReadOutputs::Translations(v) => {
            let v: Vec<Vec3> = v.map(Vec3::from).collect();
            let n = v.len();
            (Values::Move(v), n)
        }
        ReadOutputs::Scales(v) => {
            let v: Vec<Vec3> = v.map(Vec3::from).collect();
            let n = v.len();
            (Values::Scale(v), n)
        }
        ReadOutputs::Rotations(v) => {
            let v: Vec<Quat> = v.into_f32().map(Quat::from_array).collect();
            let n = v.len();
            (Values::Turn(v), n)
        }
        ReadOutputs::MorphTargetWeights(v) => {
            let v: Vec<f32> = v.into_f32().collect();
            let n = v.len();
            (Values::Shapes(v), n)
        }
    };
    let each = if steps == Steps::Cubic { 3 } else { 1 };
    let whole = match values {
        Values::Shapes(_) => {
            count >= times.len() * each && count % (times.len().max(1) * each) == 0
        }
        _ => count == times.len() * each,
    };
    let rising = times.is_sorted() && times.iter().all(|t| t.is_finite());
    (!times.is_empty() && whole && rising).then_some(Channel {
        node: c.target().node().index(),
        times,
        steps,
        values,
    })
}
