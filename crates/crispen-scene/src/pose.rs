//! Where everything is at a moment.

use std::ops::{Add, Mul};

use glam::{Mat4, Quat, Vec3};
use rayon::prelude::*;

use crate::{Channel, Object, Scene, Steps, Values, Vertex};

pub(crate) struct Pose {
    /// By node, from its own space to the scene's.
    pub world: Vec<Mat4>,
    /// By node, how much of each shape its mesh takes on.
    #[cfg_attr(not(feature = "gpu"), expect(dead_code))]
    pub shapes: Vec<Vec<f32>>,
}

/// Two neighbouring keys and the position between them.
fn between(times: &[f32], t: f32) -> (usize, usize, f32) {
    let after = times.partition_point(|k| *k <= t);
    if after == 0 {
        return (0, 0, 0.0);
    }
    if after == times.len() {
        return (after - 1, after - 1, 0.0);
    }
    let (a, b) = (times[after - 1], times[after]);
    (after - 1, after, (t - a) / (b - a).max(1e-9))
}

trait Blend: Copy + Add<Output = Self> + Mul<f32, Output = Self> {
    fn mix(self, other: Self, t: f32) -> Self {
        self * (1.0 - t) + other * t
    }
}

impl Blend for f32 {}
impl Blend for Vec3 {}
impl Blend for Quat {
    fn mix(self, other: Self, t: f32) -> Self {
        self.normalize().slerp(other.normalize(), t)
    }
}

/// The value at a moment. `width` values belong to a key, and `i` is one of them.
fn sample<T: Blend>(c: &Channel, values: &[T], width: usize, i: usize, t: f32) -> T {
    let (a, b, part) = between(&c.times, t);
    match c.steps {
        Steps::Hold => values[a * width + i],
        Steps::Linear => values[a * width + i].mix(values[b * width + i], part),
        Steps::Cubic => {
            let at = |key: usize, what: usize| values[(key * 3 + what) * width + i];
            // Tangents are per second.
            let span = c.times[b] - c.times[a];
            let (t2, t3) = (part * part, part * part * part);
            at(a, 1) * (2.0 * t3 - 3.0 * t2 + 1.0)
                + at(a, 2) * ((t3 - 2.0 * t2 + part) * span)
                + at(b, 1) * (3.0 * t2 - 2.0 * t3)
                + at(b, 0) * ((t3 - t2) * span)
        }
    }
}

impl Scene {
    pub(crate) fn pose(&self, animation: Option<usize>, seconds: f32) -> Pose {
        let mut places: Vec<_> = self.nodes.iter().map(|n| n.place).collect();
        let mut shapes: Vec<_> = self.nodes.iter().map(|n| n.shapes.clone()).collect();
        let playing = animation.and_then(|i| self.animations.get(i));
        for c in playing.iter().flat_map(|a| &a.channels) {
            let p = &mut places[c.node];
            match &c.values {
                Values::Move(v) => p.at = sample(c, v, 1, 0, seconds),
                Values::Scale(v) => p.scale = sample(c, v, 1, 0, seconds),
                Values::Turn(v) => p.turn = sample(c, v, 1, 0, seconds).normalize(),
                Values::Shapes(v) => {
                    let each = if c.steps == Steps::Cubic { 3 } else { 1 };
                    let width = v.len() / (c.times.len() * each);
                    shapes[c.node] = (0..width)
                        .map(|i| sample(c, v, width, i, seconds))
                        .collect();
                }
            }
        }
        let mut world = vec![Mat4::IDENTITY; self.nodes.len()];
        for i in &self.order {
            let own = places[*i].matrix();
            world[*i] = self.nodes[*i].parent.map_or(own, |p| world[p] * own);
        }
        Pose { world, shapes }
    }

    /// The matrices that move an object's points into the scene: one for each
    /// joint, or a single one.
    pub(crate) fn matrices(&self, o: &Object, pose: &Pose) -> Vec<Mat4> {
        match o.skin {
            Some(s) => {
                let s = &self.skins[s];
                let pairs = s.joints.iter().zip(&s.inverse);
                pairs
                    .map(|(j, inverse)| pose.world[*j] * *inverse)
                    .collect()
            }
            None => vec![pose.world[o.node]],
        }
    }

    /// A sphere around everything at rest.
    pub(crate) fn measure(&self) -> (Vec3, f32) {
        let pose = self.pose((!self.animations.is_empty()).then_some(0), 0.0);
        self.extent(&self.objects, &pose)
    }

    /// A sphere around objects.
    pub(crate) fn extent(&self, objects: &[Object], pose: &Pose) -> (Vec3, f32) {
        let empty = || (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let join = |a: (Vec3, Vec3), b: (Vec3, Vec3)| (a.0.min(b.0), a.1.max(b.1));
        let (low, high) = objects
            .par_iter()
            .map(|o| {
                let m = self.matrices(o, pose);
                let points = self.meshes[o.mesh].iter().flat_map(|p| &p.vertices);
                points.fold(empty(), |b, v| {
                    let at = placed(v, &m);
                    (b.0.min(at), b.1.max(at))
                })
            })
            .reduce(empty, join);
        ((low + high) * 0.5, ((high - low).length() * 0.5).max(1e-4))
    }
}

pub(crate) fn placed(v: &Vertex, matrices: &[Mat4]) -> Vec3 {
    if matrices.len() == 1 {
        return matrices[0].transform_point3(v.at);
    }
    let pulls = v.joints.iter().zip(v.weights);
    pulls
        .map(|(j, w)| matrices[*j as usize].transform_point3(v.at) * w)
        .sum()
}
