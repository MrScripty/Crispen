//! Runs YuNet, which finds faces, and draws parts of them.

use std::path::Path;

use serde::{Deserialize, Serialize};
use tract_onnx::prelude::*;

use crate::model::{Runnable, load, read};
use crate::{GRID, SegmentError};

const FILE: (&str, &str) = (
    "face_detection_yunet_2023mar.onnx",
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
);

/// Rows and columns of the pictures the model looks at.
pub const FACE_SIDE: usize = 640;
/// Cell sizes of its three grids.
const STEPS: [usize; 3] = [8, 16, 32];
/// Less sure ones are not reported.
const SURE: f32 = 0.35;
/// Faces that cover each other by more than this are one.
const SAME: f32 = 0.3;

/// A face. Places are in any unit that is the same across and down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Face {
    /// How sure it is that this is one, 0 to 1.
    pub score: f32,
    /// Left, top, right and bottom.
    pub area: [f32; 4],
    /// Both eyes, the nose, and both corners of the mouth.
    pub marks: [[f32; 2]; 5],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FacePart {
    /// Everything from the hairline to the chin.
    Face,
    /// The face without eyes, brows, lips and what has another color.
    Skin,
    Eyes,
    Lips,
    Forehead,
    /// Where blush goes.
    Cheeks,
    Chin,
    /// Between the eyes and the brows.
    Eyelids,
    UnderEyes,
    /// What is bright and has little color between the lips.
    Teeth,
}

impl FacePart {
    pub const ALL: [Self; 10] = [
        Self::Face,
        Self::Skin,
        Self::Eyes,
        Self::Lips,
        Self::Forehead,
        Self::Cheeks,
        Self::Chin,
        Self::Eyelids,
        Self::UnderEyes,
        Self::Teeth,
    ];
}

/// Something that finds faces, like [`FaceModel`].
pub trait FindFaces: Send + Sync {
    /// The faces in a picture, given as a function of column and row (up to
    /// [`FACE_SIDE`]) that returns display code values. Places are in pixels.
    fn faces(&self, pixel: &dyn Fn(usize, usize) -> [f32; 3]) -> Result<Vec<Face>, SegmentError>;
}

pub struct FaceModel {
    model: Runnable,
    /// Where each output is: likeness of a face, of any object, area and marks,
    /// for each of [`STEPS`].
    outputs: [[usize; 3]; 4],
}

impl FaceModel {
    pub fn open(folder: &Path) -> Result<Self, SegmentError> {
        let input = f32::fact([1, 3, FACE_SIDE, FACE_SIDE]).into();
        let model = load(read(folder, FILE)?, vec![input])?;
        // Told apart by their shape. The first two are only multiplied, so either
        // may come first.
        let mut outputs = [[usize::MAX; 3]; 4];
        for i in 0..model.model().outputs.len() {
            let fact = model.model().output_fact(i)?;
            let shape = fact.shape.as_concrete().unwrap_or_default();
            let cells = |s: &usize| (FACE_SIDE / s).pow(2);
            let step = STEPS.iter().position(|s| shape.get(1) == Some(&cells(s)));
            let kind = match (shape.get(2), step) {
                (Some(1), Some(s)) if outputs[0][s] == usize::MAX => Some(0),
                (Some(1), _) => Some(1),
                (Some(4), _) => Some(2),
                (Some(10), _) => Some(3),
                _ => None,
            };
            if let (Some(k), Some(s)) = (kind, step) {
                outputs[k][s] = i;
            }
        }
        if outputs.as_flattened().contains(&usize::MAX) {
            return Err(SegmentError::Model("unexpected outputs".into()));
        }
        Ok(Self { model, outputs })
    }
}

impl FindFaces for FaceModel {
    fn faces(&self, pixel: &dyn Fn(usize, usize) -> [f32; 3]) -> Result<Vec<Face>, SegmentError> {
        const N: usize = FACE_SIDE;
        let mut planes = vec![0.0f32; N * N * 3];
        for i in 0..N * N {
            let c = pixel(i % N, i / N);
            for k in 0..3 {
                // Blue comes first.
                planes[k * N * N + i] = c[2 - k].clamp(0.0, 1.0) * 255.0;
            }
        }
        let input = Tensor::from_shape(&[1, 3, N, N], &planes)?;
        // So small that more threads only get in each other's way.
        let out = self.model.run(tvec!(input.into_tvalue()))?;
        let mut found = Vec::new();
        for (s, step) in STEPS.into_iter().enumerate() {
            let read = |kind: usize| -> TractResult<Vec<f32>> {
                let values = out[self.outputs[kind][s]].to_plain_array_view::<f32>()?;
                Ok(values.iter().copied().collect())
            };
            let [face, thing, area, marks] = [read(0)?, read(1)?, read(2)?, read(3)?];
            let (across, step) = (N / step, step as f32);
            for (i, (a, b)) in face.iter().zip(&thing).enumerate() {
                let score = (a.clamp(0.0, 1.0) * b.clamp(0.0, 1.0)).sqrt();
                if score.is_nan() || score < SURE {
                    continue;
                }
                let cell = [(i % across) as f32, (i / across) as f32];
                let at = |x: f32, y: f32| [(cell[0] + x) * step, (cell[1] + y) * step];
                let [x, y] = at(area[i * 4], area[i * 4 + 1]);
                let [w, h] = [2, 3].map(|k| area[i * 4 + k].min(6.0).exp() * step * 0.5);
                found.push(Face {
                    score,
                    area: [x - w, y - h, x + w, y + h],
                    marks: std::array::from_fn(|m| {
                        at(marks[i * 10 + m * 2], marks[i * 10 + m * 2 + 1])
                    }),
                });
            }
        }
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut kept: Vec<Face> = Vec::new();
        for f in found {
            if kept.iter().all(|k| k.shared(&f) < SAME) {
                kept.push(f);
            }
        }
        Ok(kept)
    }
}

impl Face {
    pub fn center(&self) -> [f32; 2] {
        let [l, t, r, b] = self.area;
        [(l + r) * 0.5, (t + b) * 0.5]
    }

    pub fn size(&self) -> f32 {
        let [l, t, r, b] = self.area;
        (r - l).max(b - t)
    }

    /// How much of the two areas is common to both, 0 to 1.
    pub fn shared(&self, other: &Self) -> f32 {
        let (a, b) = (self.area, other.area);
        let size = |a: [f32; 4]| (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
        let both = size([
            a[0].max(b[0]),
            a[1].max(b[1]),
            a[2].min(b[2]),
            a[3].min(b[3]),
        ]);
        both / (size(a) + size(b) - both).max(1e-9)
    }

    /// Between this face, at 0, and another, at 1.
    pub fn towards(&self, other: &Self, part: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * part;
        Self {
            score: mix(self.score, other.score),
            area: std::array::from_fn(|i| mix(self.area[i], other.area[i])),
            marks: std::array::from_fn(|i| {
                std::array::from_fn(|k| mix(self.marks[i][k], other.marks[i][k]))
            }),
        }
    }

    pub fn moved(&self, f: impl Fn([f32; 2]) -> [f32; 2]) -> Self {
        let [l, t, r, b] = self.area;
        let ([l, t], [r, b]) = (f([l, t]), f([r, b]));
        Self {
            area: [l, t, r, b],
            marks: self.marks.map(f),
            ..*self
        }
    }

    /// A part of the face as an outline of [`GRID`]² strengths. The face is in
    /// picture heights, `aspect` the picture's width in them. `color` reads the
    /// picture, in the same places, as display code values.
    pub fn outline(
        &self,
        part: FacePart,
        aspect: f32,
        color: &dyn Fn([f32; 2]) -> [f32; 3],
    ) -> Vec<f32> {
        let [eye_a, eye_b, nose, mouth_a, mouth_b] = self.marks;
        let mid = |a: [f32; 2], b: [f32; 2]| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        let (eyes, mouth) = (mid(eye_a, eye_b), mid(mouth_a, mouth_b));
        // Everything is measured in the distance from the eyes to the mouth, which
        // changes least when the head turns.
        let down = [mouth[0] - eyes[0], mouth[1] - eyes[1]];
        let unit = down[0].hypot(down[1]).max(self.size() * 0.1).max(1e-6);
        let down = down.map(|v| v / unit);
        // Place relative to a point: across and down the face.
        let local = |p: [f32; 2], c: [f32; 2]| {
            let [x, y] = [(p[0] - c[0]) / unit, (p[1] - c[1]) / unit];
            [x * down[1] - y * down[0], x * down[0] + y * down[1]]
        };
        let cell = 1.0 / (GRID as f32 * unit) * aspect.max(1.0);
        // 1 inside, 0 outside, with an edge of about two cells.
        let oval = |p, c, [w, h]: [f32; 2]| {
            let [x, y]: [f32; 2] = local(p, c);
            let r = (x / w).hypot(y / h);
            let edge = (cell / w.min(h)).max(0.08);
            ((1.0 - r) / edge * 0.5 + 0.5).clamp(0.0, 1.0)
        };
        // A turned head shows more on one side of the features.
        let half = (self.area[2] - self.area[0]) * 0.5 / unit;
        let side = local(self.center(), eyes)[0].clamp(-0.5, 0.5);
        let at = |x: f32, y: f32| {
            let [x, y] = [x * unit, y * unit];
            [
                eyes[0] + x * down[1] + y * down[0],
                eyes[1] - x * down[0] + y * down[1],
            ]
        };
        let middle = at(side, 0.3);
        let whole = |p| oval(p, middle, [half.clamp(0.7, 1.25), 1.35]);
        let eye = |p, more: f32| {
            let one = |c| oval(p, c, [0.3 + more, 0.16 + more]);
            one(eye_a).max(one(eye_b))
        };
        let width = (mouth_b[0] - mouth_a[0]).hypot(mouth_b[1] - mouth_a[1]) / unit;
        let lips = |p, more: f32| {
            let w = (width * 0.55).clamp(0.2, 0.7);
            oval(p, mouth, [w + more, 0.2 + more])
        };
        let brow = |p| {
            let one = |e: [f32; 2]| {
                let [x, y] = local(e, eyes);
                oval(p, at(x * 1.05, y - 0.38), [0.42, 0.13])
            };
            one(eye_a).max(one(eye_b))
        };

        // What skin looks like, from some places that show it. Lights of two colors
        // give a face two, and any mixture of them.
        let cheek = |e, m| mid(mid(e, m), mid(e, nose));
        let places = [
            nose,
            mid(eyes, nose),
            cheek(eye_a, mouth_a),
            cheek(eye_b, mouth_b),
            at(0.0, -0.6),
        ];
        let tone = |c: [f32; 3]| {
            let y = c[0] * 0.3 + c[1] * 0.6 + c[2] * 0.1;
            [y, (c[0] - y) / y.max(0.02), (c[2] - y) / y.max(0.02)]
        };
        let mut skins = places.map(|p| tone(color(p)));
        skins.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
        // Much darker ones are hair or something else in front of the face.
        let dark = skins[2][0] * 0.4;
        let skins: Vec<_> = skins.into_iter().filter(|s| s[0] >= dark).collect();
        let like_skin = |p| {
            let [y, r, b] = tone(color(p));
            let mixtures = skins.iter().enumerate().flat_map(|(i, one)| {
                skins[i..].iter().map(move |two| {
                    let way = [two[1] - one[1], two[2] - one[2]];
                    let long = (way[0] * way[0] + way[1] * way[1]).max(1e-6);
                    let t = ((r - one[1]) * way[0] + (b - one[2]) * way[1]) / long;
                    let t = t.clamp(0.0, 1.0);
                    let hue = (r - one[1] - t * way[0]).hypot(b - one[2] - t * way[1]);
                    let light = y / (one[0] + t * (two[0] - one[0])).max(0.02);
                    let same = 1.0 - ((hue - 0.18) / 0.2).clamp(0.0, 1.0);
                    same * ((light - 0.3) / 0.25).clamp(0.0, 1.0)
                })
            });
            mixtures.fold(0.0, f32::max)
        };

        // Strongest in the middle and gone at the rim, as makeup is put on.
        let soft = |p, c, [w, h]: [f32; 2]| {
            let [x, y]: [f32; 2] = local(p, c);
            let inside = 1.0 - ((x / w).hypot(y / h) - 0.25) / 0.75;
            let t = inside.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let both = |f: &dyn Fn([f32; 2], [f32; 2]) -> f32| f(eye_a, mouth_a).max(f(eye_b, mouth_b));
        // Near an eye, `y` further down the face.
        let by_eye = |p, y: f32, size| {
            both(&|e, _| {
                let [x, own] = local(e, eyes);
                soft(p, at(x, own + y), size)
            })
        };
        let cheeks = |p| {
            both(&|e, m| {
                let middle = mid(e, m);
                // The cheek that is turned away looks narrower.
                let out = local(middle, nose);
                let width = (out[0].hypot(out[1]) * 0.95).clamp(0.12, 0.5);
                let [x, y] = local(middle, eyes);
                soft(p, at(x + out[0] * 0.3, y + 0.02), [width, 0.42])
            })
        };
        let usual = tone(color(places[2]))[1].max(tone(color(places[3]))[1]);
        let usual = [usual.max(0.05), skins[skins.len() / 2][0]];
        let like_teeth = |p| {
            let [y, r, _] = tone(color(p));
            let pale = ((0.75 - r / usual[0]) / 0.3).clamp(0.0, 1.0);
            pale * ((y / usual[1] - 0.45) / 0.25).clamp(0.0, 1.0)
        };

        let value = |i: usize| {
            let [x, y] = [i % GRID, i / GRID].map(|v| (v as f32 + 0.5) / GRID as f32);
            let p = [x * aspect, y];
            let on_skin = |v: f32| match v * whole(p) {
                0.0 => 0.0,
                v => v * like_skin(p),
            };
            match part {
                FacePart::Forehead => {
                    // Hair that falls into it is often a darker shade of skin.
                    let light = tone(color(p))[0] / skins[skins.len() / 2][0].max(0.02);
                    let bare = ((light - 0.6) / 0.2).clamp(0.0, 1.0);
                    on_skin(soft(p, at(side, -0.62), [1.0, 0.5]) * bare)
                }
                FacePart::Cheeks => on_skin(cheeks(p) * (1.0 - eye(p, 0.05))),
                FacePart::Chin => {
                    on_skin(soft(p, at(side * 0.5, 1.42), [0.6, 0.4]) * (1.0 - lips(p, 0.05)))
                }
                // Makeup may already have another color than skin.
                FacePart::Eyelids => {
                    by_eye(p, -0.16, [0.44, 0.24]) * (1.0 - by_eye(p, 0.03, [0.3, 0.14]))
                }
                FacePart::UnderEyes => {
                    on_skin(by_eye(p, 0.24, [0.42, 0.2]) * (1.0 - by_eye(p, 0.0, [0.3, 0.14])))
                }
                FacePart::Teeth => match lips(p, -0.02) {
                    0.0 => 0.0,
                    v => v * like_teeth(p),
                },
                FacePart::Face => whole(p),
                FacePart::Eyes => eye(p, 0.0),
                FacePart::Lips => lips(p, 0.0),
                FacePart::Skin => {
                    let holes = eye(p, 0.05).max(lips(p, 0.05)).max(brow(p));
                    match whole(p) * (1.0 - holes) {
                        0.0 => 0.0,
                        v => v * like_skin(p),
                    }
                }
            }
        };
        (0..GRID * GRID).map(value).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_lie_where_they_should() {
        // Upright, eyes and mouth 0.1 of the height apart, in a wide picture.
        let face = Face {
            score: 1.0,
            area: [0.9, 0.35, 1.1, 0.65],
            marks: [
                [0.95, 0.45],
                [1.05, 0.45],
                [1.0, 0.5],
                [0.96, 0.55],
                [1.04, 0.55],
            ],
        };
        let aspect = 1.6;
        let skin = |_: [f32; 2]| [0.7, 0.5, 0.4];
        let at = |v: &[f32], x: f32, y: f32| {
            v[(y * GRID as f32) as usize * GRID + (x / aspect * GRID as f32) as usize]
        };
        // The same head lying on its side must give the same answer.
        let lying = face.moved(|[x, y]| [1.0 - (y - 0.5), 0.5 + (x - 1.0)]);
        for (f, turn) in [(face, false), (lying, true)] {
            let look = |v: &[f32], x: f32, y: f32| match turn {
                false => at(v, x, y),
                true => at(v, 1.0 - (y - 0.5), 0.5 + (x - 1.0)),
            };
            let [all, bare, eyes, lips] = [
                FacePart::Face,
                FacePart::Skin,
                FacePart::Eyes,
                FacePart::Lips,
            ]
            .map(|p| f.outline(p, aspect, &skin));
            for (x, y, want) in [
                (1.0, 0.5, [1.0, 1.0, 0.0, 0.0]),
                (0.95, 0.45, [1.0, 0.0, 1.0, 0.0]),
                (1.0, 0.55, [1.0, 0.0, 0.0, 1.0]),
                (0.8, 0.5, [0.0, 0.0, 0.0, 0.0]),
            ] {
                let got = [&all, &bare, &eyes, &lips].map(|v| look(v, x, y));
                assert_eq!(got, want, "{x} {y} {turn}");
            }
        }
        // The smaller parts, upright and lying. A mouth that shows its teeth.
        let smile = |p: [f32; 2]| match p {
            [x, y] if (x - 1.0).abs() < 0.03 && (y - 0.55).abs() < 0.006 => [0.8, 0.79, 0.72],
            [x, y] if (x - 1.0).abs() < 0.05 && (y - 0.55).abs() < 0.015 => [0.6, 0.25, 0.25],
            _ => skin(p),
        };
        let lying_smile = |p: [f32; 2]| smile([1.0 + (p[1] - 0.5), 0.5 - (p[0] - 1.0)]);
        for (part, inside, outside) in [
            (FacePart::Forehead, [1.0, 0.385], [1.0, 0.45]),
            (FacePart::Cheeks, [0.935, 0.5], [1.0, 0.5]),
            (FacePart::Cheeks, [1.065, 0.5], [1.0, 0.63]),
            (FacePart::Chin, [1.0, 0.588], [1.0, 0.55]),
            (FacePart::Eyelids, [0.95, 0.43], [0.95, 0.455]),
            (FacePart::UnderEyes, [1.05, 0.475], [1.05, 0.45]),
            (FacePart::Teeth, [1.0, 0.55], [1.0, 0.562]),
            (FacePart::Teeth, [1.0, 0.55], [1.0, 0.5]),
        ] {
            let upright = face.outline(part, aspect, &smile);
            let turned = lying.outline(part, aspect, &lying_smile);
            let turn = |[x, y]: [f32; 2]| at(&turned, 1.0 - (y - 0.5), 0.5 + (x - 1.0));
            for (v, [x, y]) in [(&upright, inside), (&upright, outside)] {
                let want = [x, y] == inside;
                let found = [at(v, x, y), turn([x, y])];
                let right = found
                    .iter()
                    .all(|v| if want { *v > 0.7 } else { *v < 0.05 });
                assert!(right, "{part:?} at {x} {y}: {found:?}");
            }
        }
        // Hair over the face is no skin.
        let hair = |p: [f32; 2]| {
            if p[0] > 1.05 {
                [0.1, 0.07, 0.05]
            } else {
                skin(p)
            }
        };
        let bare = face.outline(FacePart::Skin, aspect, &hair);
        assert_eq!((at(&bare, 1.07, 0.5), at(&bare, 0.93, 0.5)), (0.0, 1.0));
        // Two lights of different colors, and something else in front of the face.
        let stage = |p: [f32; 2]| match p {
            [x, y] if (x - 1.0).abs() < 0.03 && y > 0.51 => [0.2, 0.2, 0.9],
            [x, _] if x > 1.02 => [0.1, 0.6, 0.45],
            _ => skin(p),
        };
        let bare = face.outline(FacePart::Skin, aspect, &stage);
        let seen = [0.93, 1.07].map(|x| at(&bare, x, 0.5));
        assert_eq!((seen, at(&bare, 1.0, 0.63)), ([1.0, 1.0], 0.0));
    }
}
