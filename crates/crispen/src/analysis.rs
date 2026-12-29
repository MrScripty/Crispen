use crispen_core::color::Transfer;
use crispen_core::color::perceptual::{describe, describe_key};
use crispen_core::grade::*;
use crispen_core::track::{Motion, Pyramid, estimate};
use crispen_core::{ColorSpace, Image};
use crispen_core::{analyze, chart, matching};
use serde::Serialize;
use std::sync::Arc;

use crate::engine::{FrameOptions, FrameView};
use crate::project::{ClipId, Target};
use crate::{Error, Result, Session, not_found};

/// Analysis works on reduced pictures; detail beyond this does not change it.
const ANALYSIS: u32 = 640;
const PICK: u32 = 1280;
const TRACK: u32 = 960;

/// A color read from the picture, at every stage that matters.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sample {
    /// Entering the node, in the node's working space.
    pub input: [f32; 3],
    /// The same color as the qualifier counts it: hue (turns), saturation, luminance.
    pub key: [f32; 3],
    /// The same color as the hue curves count it: hue (turns), saturation and luma.
    pub hue: f32,
    pub saturation: f32,
    pub luma: f32,
    /// Leaving the whole grade, as display code values.
    pub display: [f32; 3],
}

/// An end of the tonal range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Black,
    White,
}

/// How well a color chart was matched: mean CIE76 differences from the
/// chart's published colors, with only exposure matched and with the result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ChartMatch {
    /// The node that holds the correction.
    pub node: NodeId,
    pub before: f32,
    pub after: f32,
}

fn average(image: &Image, [x, y]: [f32; 2]) -> [f32; 3] {
    let (px, py) = (
        (x * image.width as f32) as i32,
        (y * image.height as f32) as i32,
    );
    let mut sum = [0.0; 3];
    for j in -1..=1 {
        for i in -1..=1 {
            let p = image.clamped(px + i, py + j);
            (0..3).for_each(|c| sum[c] += p[c] / 9.0);
        }
    }
    sum
}

fn inside_frame(p: [f32; 2]) -> Result<()> {
    if p.iter().all(|v| (0.0..=1.0).contains(v)) {
        Ok(())
    } else {
        Err(Error::Invalid(
            "positions are fractions of the picture, 0 to 1".into(),
        ))
    }
}

impl Session {
    /// The picture a node receives, in the timeline's space.
    fn node_input(&mut self, t: Target, node: NodeId, frame: u32, size: u32) -> Result<Arc<Image>> {
        let n = self.project().grade(t)?.graph.node(node)?;
        let from = *n.inputs.first().ok_or(GraphError::NoInput(node))?;
        let mut o = FrameOptions::fit(size, size).view(FrameView::Node {
            scope: t.scope,
            node: from,
        });
        o.timeline_signal = true;
        let f = self.render(t.clip, frame, &o)?;
        self.read(&f)
    }

    fn node_space(&self, t: Target, node: NodeId) -> Result<ColorSpace> {
        let c = self.project().grade(t)?.graph.corrector(node)?;
        Ok(c.color_space.unwrap_or(self.project().color.timeline))
    }

    /// Convert a timeline-space picture for a node that grades elsewhere.
    fn converted(&self, image: &Arc<Image>, to: ColorSpace) -> Arc<Image> {
        let from = self.project().color.timeline;
        if from == to {
            return image.clone();
        }
        let m = crispen_core::math::to_f32(&from.gamut.convert_to(to.gamut));
        let (a, b) = (from.transfer.params(), to.transfer.params());
        use crispen_core::color::transfer::{decode_rgb, encode_rgb};
        let mut out = (**image).clone();
        for p in &mut out.pixels {
            let lin = crispen_core::math::apply(&m, decode_rgb(&a, [p[0], p[1], p[2]]));
            [p[0], p[1], p[2]] = encode_rgb(&b, lin);
        }
        Arc::new(out)
    }

    /// Read the color at a position given as fractions of the picture.
    pub fn sample(&mut self, t: Target, node: NodeId, frame: u32, at: [f32; 2]) -> Result<Sample> {
        inside_frame(at)?;
        let space = self.node_space(t, node)?;
        let image = self.node_input(t, node, frame, PICK)?;
        let input = average(&self.converted(&image, space), at);
        let out = self.render(t.clip, frame, &FrameOptions::fit(PICK, PICK))?;
        let display = average(&*self.read(&out)?, at);
        let [hue, saturation, luma] = describe(space, input);
        Ok(Sample {
            input,
            key: describe_key(input),
            hue,
            saturation,
            luma,
            display,
        })
    }

    /// Set temperature and tint so the picked area becomes neutral.
    pub fn pick_white(&mut self, t: Target, node: NodeId, frame: u32, at: [f32; 2]) -> Result<()> {
        let s = self.sample(t, node, frame, at)?;
        let space = self.node_space(t, node)?;
        let mut p = self
            .project()
            .grade(t)?
            .graph
            .corrector(node)?
            .primaries
            .clone();
        if !analyze::balance_from_sample(s.input, space, &mut p) {
            return Err(Error::Invalid(
                "the picked area is too dark to balance".into(),
            ));
        }
        self.edit_node(t, node, None, |c| c.primaries = p)
    }

    /// Set lift, or gain, so that the picked area becomes neutral black, or
    /// white.
    pub fn pick_level(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        at: [f32; 2],
        level: Level,
    ) -> Result<()> {
        let input = self.sample(t, node, frame, at)?.input;
        let space = self.node_space(t, node)?;
        let mut p = self
            .project()
            .grade(t)?
            .graph
            .corrector(node)?
            .primaries
            .clone();
        if !analyze::level_from_sample(input, space, level == Level::White, &mut p) {
            return Err(Error::Invalid(
                match level {
                    Level::Black => "the picked area is too bright to become black",
                    Level::White => "the picked area is too dark to become white",
                }
                .into(),
            ));
        }
        self.edit_node(t, node, None, |c| c.primaries = p)
    }

    /// Take the picked area for haze that hides everything behind it, and give the
    /// node's dehazing its color.
    pub fn pick_haze(&mut self, t: Target, node: NodeId, frame: u32, at: [f32; 2]) -> Result<()> {
        let input = self.sample(t, node, frame, at)?.input;
        let transfer = self.node_space(t, node)?.transfer.params();
        let color = crispen_core::color::transfer::decode_rgb(&transfer, input);
        if color.iter().any(|v| *v < 0.001) {
            return Err(Error::Invalid(
                "the picked area is too dark, or too strong a color, to be haze".into(),
            ));
        }
        self.edit_node(t, node, None, |c| {
            c.dehaze.color = color.map(|v| v.min(16.0));
            if c.dehaze.amount == 0.0 {
                c.dehaze.amount = 0.8;
            }
        })
    }

    fn analyze(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        f: impl FnOnce(&Image, ColorSpace, &mut Primaries),
    ) -> Result<()> {
        let space = self.node_space(t, node)?;
        let image = self.node_input(t, node, frame, ANALYSIS)?;
        let image = self.converted(&image, space);
        self.edit_node(t, node, None, |c| f(&image, space, &mut c.primaries))
    }

    /// Remove an overall color cast with temperature and tint.
    pub fn auto_balance(&mut self, t: Target, node: NodeId, frame: u32) -> Result<()> {
        self.analyze(t, node, frame, analyze::auto_balance)
    }

    /// Set black, white and channel balance from the picture's levels.
    pub fn auto_color(&mut self, t: Target, node: NodeId, frame: u32) -> Result<()> {
        self.analyze(t, node, frame, analyze::auto_color)
    }

    /// Adjust a node so its picture resembles the graded reference frame.
    pub fn match_shot(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        reference: ClipId,
        reference_frame: u32,
    ) -> Result<()> {
        let space = self.node_space(t, node)?;
        let o = FrameOptions {
            timeline_signal: true,
            ..FrameOptions::fit(ANALYSIS, ANALYSIS)
        };
        let r = self.render(reference, reference_frame, &o)?;
        let r = self.read(&r)?;
        let r = self.converted(&r, space);
        self.analyze(t, node, frame, |image, _, p| {
            matching::match_reference(image, &r, p)
        })
    }

    /// Correct colors so that a 24-patch chart in the picture takes on its
    /// published colors. `corners` are the outer corners of the patches as
    /// fractions of the picture, clockwise from the dark skin patch.
    ///
    /// The correction is a matrix on linear light. It goes into `node` if that
    /// has no adjustments yet, otherwise into a new node before it.
    pub fn match_chart(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        corners: [[f32; 2]; 4],
    ) -> Result<ChartMatch> {
        corners.iter().try_for_each(|p| inside_frame(*p))?;
        if !chart::is_convex(&corners) {
            return Err(Error::Invalid(
                "give the corners in order around the chart".into(),
            ));
        }
        let unused = *self.project().grade(t)?.graph.corrector(node)? == Corrector::default();
        let linear = ColorSpace {
            transfer: Transfer::Linear,
            ..self.project().color.timeline
        };
        let image = self.node_input(t, node, frame, PICK)?;
        let seen = chart::read(&self.converted(&image, linear), &corners);
        let m = chart::solve(linear.gamut, &seen)
            .filter(|m| m.after < 12.0)
            .ok_or_else(|| {
                Error::Invalid(
                    "that area does not look like a 24-patch chart; check the corners and \
                     their order, starting at the dark skin patch"
                        .into(),
                )
            })?;
        let [r, g, b] = [0, 3, 6].map(|i| [m.matrix[i], m.matrix[i + 1], m.matrix[i + 2]]);
        let correction = Corrector {
            color_space: Some(linear),
            mixer: RgbMixer {
                red: r,
                green: g,
                blue: b,
                preserve_luminance: false,
                ..RgbMixer::default()
            },
            ..Corrector::default()
        };
        let node = self.edit(None, |p| {
            let graph = &mut p.grade_mut(t)?.graph;
            let node = if unused {
                *graph.corrector_mut(node)? = correction;
                node
            } else {
                graph.insert_before(node, correction)?
            };
            graph.node_mut(node)?.label = "Chart match".into();
            Ok(node)
        })?;
        Ok(ChartMatch {
            node,
            before: m.before as f32,
            after: m.after as f32,
        })
    }

    /// Set the qualifier so it selects the colors at the given positions. A 3D key can
    /// also be extended or reduced by them.
    pub fn pick_qualifier(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        points: &[[f32; 2]],
        mode: QualifierMode,
        how: StrokeUse,
    ) -> Result<()> {
        if mode != QualifierMode::ThreeD && how != StrokeUse::Replace {
            return Err(Error::Invalid(
                "only a 3D key has strokes that add or subtract".into(),
            ));
        }
        if points.is_empty() || points.len() > MAX_SAMPLES {
            return Err(Error::Invalid(format!(
                "pick between 1 and {MAX_SAMPLES} positions"
            )));
        }
        points.iter().try_for_each(|p| inside_frame(*p))?;
        let space = self.node_space(t, node)?;
        let image = self.node_input(t, node, frame, PICK)?;
        let image = self.converted(&image, space);
        let codes: Vec<[f32; 3]> = points.iter().map(|p| average(&image, *p)).collect();
        let hsl: Vec<[f32; 3]> = codes.iter().map(|c| describe_key(*c)).collect();
        let range = |v: &mut dyn Iterator<Item = f32>, margin: f32| {
            let (lo, hi) = v.fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
            Band {
                low: (lo - margin).max(0.0),
                high: (hi + margin).min(1.0),
                low_soft: margin * 0.5,
                high_soft: margin * 0.5,
            }
        };
        self.edit_node(t, node, None, |c| {
            let q = &mut c.qualifier;
            (q.enabled, q.mode) = (true, mode);
            match mode {
                QualifierMode::Hsl => {
                    // Average on the circle, so reds on both sides of 0 agree.
                    let (x, y) = hsl.iter().fold((0.0, 0.0), |(x, y), s| {
                        let a = s[0] * std::f32::consts::TAU;
                        (x + a.cos(), y + a.sin())
                    });
                    q.hue_center = (y.atan2(x) / std::f32::consts::TAU).rem_euclid(1.0);
                    let away = |h: f32| ((h - q.hue_center + 1.5).fract() - 0.5).abs();
                    let reach = hsl.iter().map(|s| away(s[0])).fold(0.0, f32::max);
                    q.hue_width = ((reach + 0.03) * 2.0).min(1.0);
                    q.hue_soft = 0.02;
                    q.saturation = range(&mut hsl.iter().map(|s| s[1]), 0.12);
                    q.luminance = range(&mut hsl.iter().map(|s| s[2]), 0.12);
                }
                QualifierMode::Luma => q.luminance = range(&mut hsl.iter().map(|s| s[2]), 0.08),
                QualifierMode::Rgb => {
                    q.red = range(&mut codes.iter().map(|c| c[0]), 0.06);
                    q.green = range(&mut codes.iter().map(|c| c[1]), 0.06);
                    q.blue = range(&mut codes.iter().map(|c| c[2]), 0.06);
                }
                QualifierMode::ThreeD => {
                    let samples = hsl
                        .iter()
                        .map(|[h, s, l]| {
                            let (sn, cs) = (h * std::f32::consts::TAU).sin_cos();
                            [*l, s * cs, s * sn]
                        })
                        .collect();
                    q.add_stroke(samples, how);
                }
            }
        })
    }

    /// Follow a window's content to an adjacent frame and record the movement.
    /// `None` means the content could not be found and nothing was recorded.
    pub fn track_step(
        &mut self,
        t: Target,
        node: NodeId,
        window: usize,
        from: u32,
        to: u32,
        merge: Option<&str>,
    ) -> Result<Option<Motion>> {
        let find = |c: &Corrector| {
            c.windows
                .get(window)
                .cloned()
                .ok_or_else(|| not_found("window", window))
        };
        let w = find(self.project().grade(t)?.graph.corrector(node)?)?;
        let mut o = FrameOptions::fit(TRACK, TRACK).view(FrameView::Ungraded);
        o.timeline_signal = true;
        let mut picture = |frame| {
            let f = self.render(t.clip, frame, &o)?;
            self.read(&f)
        };
        let (a, b) = (picture(from)?, picture(to)?);
        let (width, height) = (a.width as f32, a.height as f32);
        let (center, size, rotation) = w.placed(from);
        let at = [center[0] * width, center[1] * height];
        let (sn, cs) = rotation.to_radians().sin_cos();
        let round = matches!(w.shape, WindowShape::Circle { .. });
        let inside = |x: f32, y: f32| {
            let (dx, dy) = ((x - at[0]) / height, (y - at[1]) / height);
            let (u, v) = ((dx * cs + dy * sn) / size[0], (dy * cs - dx * sn) / size[1]);
            if round {
                u * u + v * v < 1.0
            } else {
                u.abs() < 1.0 && v.abs() < 1.0
            }
        };
        let Some(m) = estimate(&Pyramid::new(&a), &Pyramid::new(&b), at, inside)
            .filter(|m| m.confidence > 0.3)
        else {
            return Ok(None);
        };
        let scale = size[0] / w.size[0];
        let sample = |frame, m: Option<Motion>| TrackSample {
            frame,
            dx: center[0] - w.center[0] + m.map_or(0.0, |m| m.dx / width),
            dy: center[1] - w.center[1] + m.map_or(0.0, |m| m.dy / height),
            scale: scale * m.map_or(1.0, |m| m.scale),
            rotation: rotation - w.rotation + m.map_or(0.0, |m| m.rotation),
        };
        self.edit_node(t, node, merge, |c| {
            let track = &mut c.windows[window].track;
            track.retain(|s| s.frame != from && s.frame != to);
            track.extend([sample(from, None), sample(to, Some(m))]);
        })?;
        Ok(Some(m))
    }

    /// Track from one frame to another, in either direction, as one undo step.
    /// Returns the last frame that was reached.
    pub fn track_window(
        &mut self,
        t: Target,
        node: NodeId,
        window: usize,
        from: u32,
        to: u32,
    ) -> Result<u32> {
        let key = format!("track {t:?} {node} {window} {from} {}", self.revision());
        let mut at = from;
        while at != to {
            let next = if to > at { at + 1 } else { at - 1 };
            if self
                .track_step(t, node, window, at, next, Some(&key))?
                .is_none()
            {
                break;
            }
            at = next;
        }
        Ok(at)
    }
}
