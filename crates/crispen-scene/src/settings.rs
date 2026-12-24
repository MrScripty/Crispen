use std::path::PathBuf;

use glam::{Mat4, Quat, Vec2, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    Lens, LightKind, Object, Scene, SceneError,
    pose::{Pose, placed},
};

/// A camera that circles a point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Orbit {
    pub target: [f32; 3],
    pub distance: f32,
    /// Degrees around the target; 0 looks along −Z, the front of glTF models.
    pub yaw: f32,
    /// Degrees above the horizon.
    pub pitch: f32,
    /// Vertical angle of view in degrees.
    pub fov: f32,
}

impl Default for Orbit {
    fn default() -> Self {
        Self {
            target: [0.0; 3],
            distance: 3.0,
            yaw: 0.0,
            pitch: 0.0,
            fov: 35.0,
        }
    }
}

impl Orbit {
    fn turn(&self) -> Quat {
        Quat::from_rotation_y(self.yaw.to_radians())
            * Quat::from_rotation_x(-self.pitch.to_radians())
    }

    /// Turn around the target, by degrees.
    pub fn turned(mut self, yaw: f32, pitch: f32) -> Self {
        self.yaw = (self.yaw + yaw + 180.0).rem_euclid(360.0) - 180.0;
        self.pitch = (self.pitch + pitch).clamp(-89.0, 89.0);
        self
    }

    /// Move sideways and up, in heights of the picture at the target.
    pub fn panned(mut self, right: f32, up: f32) -> Self {
        let height = 2.0 * self.distance * (self.fov.to_radians() * 0.5).tan();
        let by = self.turn() * Vec3::new(right, up, 0.0) * height;
        self.target = (Vec3::from(self.target) + by).to_array();
        self
    }

    /// Move closer by a factor below 1, or away.
    pub fn moved(mut self, factor: f32) -> Self {
        self.distance = (self.distance * factor).clamp(1e-4, 1e6);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub enum SceneCamera {
    /// One of the file's own, by its place in the list. It moves if the file
    /// animates it.
    File(usize),
    Orbit(Orbit),
}

/// Light that arrives from all around.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Environment {
    /// An equirectangular picture; a neutral studio if not set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    pub intensity: f32,
    /// Degrees around the vertical.
    pub rotation: f32,
    /// Show it behind the scene instead of the background color.
    pub visible: bool,
}

impl Default for Environment {
    fn default() -> Self {
        Self {
            path: None,
            intensity: 1.0,
            rotation: 0.0,
            visible: false,
        }
    }
}

/// How a scene becomes a clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SceneSettings {
    pub camera: SceneCamera,
    pub size: [u32; 2],
    pub fps: f64,
    /// Length of the clip; the length of the animation if not set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    /// Which of the file's animations plays, by its place in the list.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub animation: Option<usize>,
    /// In stops.
    pub exposure: f32,
    pub environment: Environment,
    /// Strength of a sun from the upper left, for scenes without lights.
    pub key_light: f32,
    /// In linear light, before the exposure.
    pub background: [f32; 3],
}

impl Default for SceneSettings {
    fn default() -> Self {
        Self {
            camera: SceneCamera::Orbit(Orbit::default()),
            size: [1920, 1080],
            fps: 24.0,
            seconds: None,
            animation: None,
            exposure: 0.0,
            environment: Environment::default(),
            key_light: 2.0,
            background: [0.03; 3],
        }
    }
}

/// Light that a scene would have to receive to need no exposure.
const PLEASANT: f32 = 3.0;

impl SceneSettings {
    /// A sensible start: the first camera, or one that sees everything, and
    /// lights only where the file has none.
    pub fn suited(scene: &Scene) -> Self {
        let mut s = Self {
            animation: (!scene.animations.is_empty()).then_some(0),
            ..Self::default()
        };
        s.camera = if scene.cameras.is_empty() {
            SceneCamera::Orbit(s.framing(scene))
        } else {
            SceneCamera::File(0)
        };
        if scene.has_lights() {
            s.key_light = 0.0;
            s.environment.intensity = 0.25;
            // Lights in physical units can be thousands of times too bright.
            let light = scene.light_at_center();
            if light > PLEASANT * 4.0 {
                s.exposure = -((light / PLEASANT).log2() * 10.0).round() / 10.0;
                s.environment.intensity *= light / PLEASANT;
            }
        }
        s
    }

    /// An orbit that shows the whole scene.
    pub fn framing(&self, scene: &Scene) -> Orbit {
        let from = Orbit {
            yaw: 30.0,
            pitch: 15.0,
            ..Orbit::default()
        };
        self.around(from, scene.bounds)
    }

    /// An orbit that shows one object as it is at a frame, or the whole scene,
    /// from where the present one looks.
    pub fn looking_at(&self, scene: &Scene, object: Option<&Object>, frame: u32) -> Orbit {
        let bounds = match object {
            None => scene.bounds,
            Some(o) => {
                let pose = scene.pose(self.animation, self.time(frame) as f32);
                scene.extent(std::slice::from_ref(o), &pose)
            }
        };
        match self.camera {
            SceneCamera::Orbit(o) => self.around(o, bounds),
            SceneCamera::File(_) => self.around(self.framing(scene), bounds),
        }
    }

    /// The part of the picture an object lies in: left, top, right and bottom in
    /// fractions. Nothing if it is out of sight, but not if others hide it.
    pub fn outline(&self, scene: &Scene, object: &Object, frame: u32) -> Option<[f32; 4]> {
        let pose = scene.pose(self.animation, self.time(frame) as f32);
        let (eye, lens) = self.eye(scene, &pose);
        let project = lens * eye.inverse();
        let own = scene.matrices(object, &pose);
        let empty = || (Vec2::INFINITY, Vec2::NEG_INFINITY);
        let (low, high) = scene.meshes[object.mesh]
            .par_iter()
            .flat_map(|p| &p.vertices)
            .filter_map(|v| {
                let p = project * placed(v, &own).extend(1.0);
                (p.w > 0.0).then(|| Vec2::new(p.x, -p.y) / p.w * 0.5 + 0.5)
            })
            .fold(empty, |b, p| (b.0.min(p), b.1.max(p)))
            .reduce(empty, |a, b| (a.0.min(b.0), a.1.max(b.1)));
        let (low, high) = (low.max(Vec2::ZERO), high.min(Vec2::ONE));
        low.cmplt(high)
            .all()
            .then_some([low.x, low.y, high.x, high.y])
    }

    /// Seconds into the animation at a frame.
    pub fn time(&self, frame: u32) -> f64 {
        self.animation.map_or(0.0, |_| f64::from(frame) / self.fps)
    }

    fn around(&self, from: Orbit, (center, radius): (Vec3, f32)) -> Orbit {
        let fov = from.fov;
        let aspect = self.size[0] as f32 / self.size[1].max(1) as f32;
        let half = (fov.to_radians() * 0.5).tan() * aspect.min(1.0);
        Orbit {
            target: center.to_array(),
            distance: radius / half.atan().sin(),
            ..from
        }
    }

    pub fn check(&self, scene: &Scene) -> Result<(), SceneError> {
        let fail = |e: String| Err(SceneError::Settings(format!("scene: {e}")));
        if self.size.iter().any(|s| !(16..=16384).contains(s)) {
            return fail("`size` must lie within 16 to 16384 pixels a side".into());
        }
        let mut limits = vec![
            ("fps", self.fps as f32, 1.0, 1000.0),
            (
                "seconds",
                self.seconds.unwrap_or(1.0) as f32,
                0.001,
                86_400.0,
            ),
            ("exposure", self.exposure, -40.0, 40.0),
            ("key_light", self.key_light, 0.0, 1e6),
            (
                "environment.intensity",
                self.environment.intensity,
                0.0,
                1e6,
            ),
            (
                "environment.rotation",
                self.environment.rotation,
                -360.0,
                360.0,
            ),
        ];
        limits.extend(self.background.map(|v| ("background", v, 0.0, 1e6)));
        if let SceneCamera::Orbit(o) = &self.camera {
            limits.extend(o.target.map(|v| ("camera.orbit.target", v, -1e9, 1e9)));
            limits.extend([
                ("camera.orbit.distance", o.distance, 1e-4, 1e6),
                ("camera.orbit.yaw", o.yaw, -360.0, 360.0),
                ("camera.orbit.pitch", o.pitch, -89.0, 89.0),
                ("camera.orbit.fov", o.fov, 1.0, 170.0),
            ]);
        }
        for (name, v, low, high) in limits {
            if !(low..=high).contains(&v) {
                return fail(format!("`{name}` must lie within {low} to {high}"));
            }
        }
        if let SceneCamera::File(i) = self.camera
            && i >= scene.cameras.len()
        {
            return fail(format!("the file has {} cameras", scene.cameras.len()));
        }
        if let Some(i) = self.animation
            && i >= scene.animations.len()
        {
            return fail(format!(
                "the file has {} animations",
                scene.animations.len()
            ));
        }
        Ok(())
    }

    /// Frames of the clip.
    pub fn frames(&self, scene: &Scene) -> u32 {
        let playing = self.animation.and_then(|i| scene.animations.get(i));
        let seconds = self
            .seconds
            .unwrap_or_else(|| playing.map_or(0.0, |a| f64::from(a.seconds)));
        ((seconds * self.fps).round() as u32).max(1)
    }

    /// Where the camera is, and its projection with near at 1 and far at 0.
    pub(crate) fn eye(&self, scene: &Scene, pose: &Pose) -> (Mat4, Mat4) {
        let aspect = self.size[0] as f32 / self.size[1].max(1) as f32;
        let (place, lens) = match &self.camera {
            SceneCamera::Orbit(o) => {
                let turn = o.turn();
                let at = Vec3::from(o.target) + turn * Vec3::Z * o.distance;
                let near = (o.distance * 0.01).min(scene.bounds.1 * 0.01).max(1e-5);
                let fov = o.fov.to_radians();
                (
                    Mat4::from_rotation_translation(turn, at),
                    Lens::Perspective { fov, near },
                )
            }
            SceneCamera::File(i) => {
                let c = &scene.cameras[*i];
                // The scale of a camera has no meaning.
                let (_, turn, at) = pose.world[c.node].to_scale_rotation_translation();
                (Mat4::from_rotation_translation(turn, at), c.lens)
            }
        };
        let projection = match lens {
            Lens::Perspective { fov, near } => {
                Mat4::perspective_infinite_reverse_rh(fov, aspect, near.max(1e-6))
            }
            Lens::Parallel { height, near, far } => {
                let (h, w) = (height * 0.5, height * 0.5 * aspect);
                Mat4::orthographic_rh(-w, w, -h, h, far.max(near + 1e-3), near)
            }
        };
        (place, projection)
    }
}

impl Scene {
    /// Roughly how much light reaches the middle of the scene.
    fn light_at_center(&self) -> f32 {
        let pose = self.pose(None, 0.0);
        let (center, radius) = self.bounds;
        self.lights
            .iter()
            .map(|l| {
                let strength = l.color.max_element();
                if l.kind == LightKind::Sun {
                    return strength;
                }
                let at = pose.world[l.node].w_axis.truncate();
                strength / at.distance_squared(center).max(radius * radius * 0.05)
            })
            .sum()
    }
}
