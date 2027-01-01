use crispen_core::color::Transfer;
use crispen_core::color::perceptual::{describe, describe_key};
use crispen_core::grade::animate::at_frame;
use crispen_core::grade::*;
use crispen_core::math::mul;
use crispen_core::track::Follower;
use crispen_core::{ColorSpace, Image};
use crispen_core::{analyze, chart, matching};
use rayon::prelude::*;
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
    pub(crate) fn node_input(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        size: u32,
    ) -> Result<Arc<Image>> {
        self.node_picture(t, node, frame, FrameOptions::fit(size, size))
    }

    fn node_picture(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        o: FrameOptions,
    ) -> Result<Arc<Image>> {
        let n = self.project().grade(t)?.graph.node(node)?;
        let from = *n.inputs.first().ok_or(GraphError::NoInput(node))?;
        let mut o = o.view(FrameView::Node {
            scope: t.scope,
            node: from,
        });
        o.timeline_signal = true;
        let f = self.render(t.clip, frame, &o)?;
        self.read(&f)
    }

    pub(crate) fn node_space(&self, t: Target, node: NodeId) -> Result<ColorSpace> {
        let c = self.project().grade(t)?.graph.corrector(node)?;
        Ok(c.color_space.unwrap_or(self.project().color.timeline))
    }

    /// Convert a timeline-space picture for a node that grades elsewhere.
    pub(crate) fn converted(&self, image: &Arc<Image>, to: ColorSpace) -> Arc<Image> {
        self.converted_from(image, self.project().color.timeline, to)
    }

    pub(crate) fn converted_from(
        &self,
        image: &Arc<Image>,
        from: ColorSpace,
        to: ColorSpace,
    ) -> Arc<Image> {
        if from == to {
            return image.clone();
        }
        let m = crispen_core::math::to_f32(&from.gamut.convert_to(to.gamut));
        let (a, b) = (from.transfer.params(), to.transfer.params());
        use crispen_core::color::transfer::{decode_rgb, encode_rgb};
        let mut out = (**image).clone();
        out.pixels.par_iter_mut().for_each(|p| {
            let lin = crispen_core::math::apply(&m, decode_rgb(&a, [p[0], p[1], p[2]]));
            [p[0], p[1], p[2]] = encode_rgb(&b, lin);
        });
        Arc::new(out)
    }

    /// A color of [`Self::converted`] in the light that the node's white balance gets it.
    fn lit(
        &self,
        t: Target,
        node: NodeId,
        frame: u32,
    ) -> Result<impl Fn([f32; 3]) -> [f32; 3] + use<>> {
        use crispen_core::color::transfer::{decode_rgb, encode_rgb};
        use crispen_core::math::{apply, to_f32};
        let space = self.node_space(t, node)?;
        let c = self.project().grade(t)?.graph.corrector(node)?;
        let m = c.light(space.gamut, frame).map(|m| to_f32(&m));
        let tf = space.transfer.params();
        Ok(move |v| m.map_or(v, |m| encode_rgb(&tf, apply(&m, decode_rgb(&tf, v)))))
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
        let input = self.lit(t, node, frame)?(s.input);
        if !analyze::balance_from_sample(input, space, &mut p) {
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
        let input = self.lit(t, node, frame)?(input);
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

    /// Set the strength of the neural noise reduction to what the noise of a frame needs,
    /// which the frames next to it tell.
    pub fn measure_noise(&mut self, t: Target, node: NodeId, frame: u32) -> Result<()> {
        let space = self.node_space(t, node)?;
        let frames = self.media_info(t.clip)?.frames;
        let over_time = self
            .project()
            .grade(t)?
            .graph
            .corrector(node)?
            .noise_reduction
            .ai_fast;
        let near = [frame.checked_sub(1), frame.checked_add(1)];
        let near = near.into_iter().flatten().filter(|f| *f < frames);
        let pictures = std::iter::once(frame).chain(near).map(|f| {
            let image = self.node_picture(t, node, f, FrameOptions::default())?;
            Ok(self.converted(&image, space))
        });
        let pictures = pictures.collect::<Result<Vec<_>>>()?;
        let others: Vec<&Image> = pictures[1..].iter().map(|p| &**p).collect();
        let strength = analyze::noise_strength(&pictures[0], &others, over_time && frames > 2);
        let Some(strength) = strength else {
            return Err(Error::Invalid("there is no noise in this frame".into()));
        };
        self.edit_node(t, node, None, |c| {
            c.noise_reduction.ai = (strength * 1000.0).round() / 1000.0;
        })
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

    /// Pull the colors of a node toward the one at a position. Without amounts yet, hue
    /// and saturation come halfway.
    pub fn pick_even_out(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        at: [f32; 2],
    ) -> Result<()> {
        let input = self.sample(t, node, frame, at)?.input;
        let transfer = self.node_space(t, node)?.transfer.params();
        let color = crispen_core::color::transfer::decode_rgb(&transfer, input);
        if color.iter().all(|v| *v < 0.001) {
            return Err(Error::Invalid(
                "the picked area is too dark to tell its color".into(),
            ));
        }
        self.edit_node(t, node, None, |c| {
            let e = &mut c.even_out;
            e.color = color.map(|v| v.clamp(0.0, 16.0));
            if !e.is_active() {
                (e.hue, e.saturation) = (0.5, 0.5);
            }
        })
    }

    /// Cover what a node's key selects, with another place of the picture that looks like
    /// what is around it.
    pub fn find_patch(&mut self, t: Target, node: NodeId, frame: u32) -> Result<()> {
        let size = analyze::PATCH_SEARCH;
        let image = self.node_input(t, node, frame, size)?;
        let scope = t.scope;
        let o = FrameOptions::fit(size, size).view(FrameView::Matte { scope, node });
        let key = self.render(t.clip, frame, &o)?;
        let key: Vec<f32> = self.read(&key)?.pixels.iter().map(|p| p[1]).collect();
        let Some(source) = analyze::patch_source(&image, &key) else {
            return Err(Error::Invalid(
                "limit the node to the thing to cover first, with a window, an object or a \
                 key that leaves room beside it in the picture"
                    .into(),
            ));
        };
        self.edit_node(t, node, None, |c| {
            (c.patch.enabled, c.patch.source) = (true, source);
            if c.patch.fill == PatchFill::Smooth {
                c.patch.fill = PatchFill::Blend;
            }
        })
    }

    /// Limit a node to what stands in front of a colored screen and take the screen's
    /// light from its picture. The screen has the average color of the given positions,
    /// or without any the node finds it itself. `cut_out` also makes the finished picture
    /// transparent where the screen was.
    pub fn key_screen(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        points: &[[f32; 2]],
        cut_out: bool,
    ) -> Result<()> {
        let mut color = [0.0f32; 3];
        for at in points {
            let input = self.sample(t, node, frame, *at)?.input;
            let transfer = self.node_space(t, node)?.transfer.params();
            let light = crispen_core::color::transfer::decode_rgb(&transfer, input);
            color = std::array::from_fn(|c| color[c] + light[c].max(0.0) / points.len() as f32);
        }
        let [r, g, b] = color;
        let mut order = [r, g, b];
        order.sort_by(f32::total_cmp);
        if !points.is_empty() && (order[2] < 0.002 || order[2] < 1.3 * order[1]) {
            return Err(Error::Invalid(
                "the picked color is too dark or too grey for a screen; pick evenly lit green or blue"
                    .into(),
            ));
        }
        self.edit_graph(t, |g| {
            let screen = &mut g.corrector_mut(node)?.screen;
            (screen.enabled, screen.color) = (true, color.map(|v| v.min(16.0)));
            if cut_out {
                g.connect_alpha(Some(node))?;
            }
            Ok(())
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
        let mut image = Arc::unwrap_or_clone(self.converted(&image, space));
        let lit = self.lit(t, node, frame)?;
        for p in &mut image.pixels {
            [p[0], p[1], p[2]] = lit([p[0], p[1], p[2]]);
        }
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
        self.analyze(t, node, frame, |image, space, p| {
            matching::match_reference(image, &r, space, p)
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

    /// Get ready to follow a window's content from `frame` on.
    pub fn start_tracking(
        &mut self,
        target: Target,
        node: NodeId,
        window: usize,
        frame: u32,
        motions: TrackMotions,
    ) -> Result<WindowTracker> {
        // As it stands at that frame, which its keyframes decide.
        let g = self.project().grade(target)?;
        let shown = at_frame(&g.graph, &g.animation, frame);
        let w = shown.corrector(node)?.windows.get(window);
        let w = w.cloned().ok_or_else(|| not_found("window", window))?;
        let picture = self.tracking_picture(target.clip, frame)?;
        let [width, height] = [picture.width, picture.height].map(|v| v as f32);
        let at = w.placed(frame);
        let round = matches!(w.shape, WindowShape::Circle { .. });
        let inside = move |x: f32, y: f32| {
            let offset = [
                (x + 0.5 - at.center[0] * width) / height,
                (y + 0.5 - at.center[1] * height) / height,
            ];
            at.inward(offset).is_some_and(|[u, v]| {
                if round {
                    u * u + v * v < 1.0
                } else {
                    u.abs() < 1.0 && v.abs() < 1.0
                }
            })
        };
        let start = w.track_at(frame).unwrap_or(TrackSample::still(frame));
        Ok(WindowTracker {
            target,
            node,
            window,
            center: w.center,
            start: TrackSample { frame, ..start },
            last: start.rotation,
            size: [width, height],
            follower: Follower::new(&picture, inside, motions.perspective),
            motions,
        })
    }

    /// The picture that windows are tracked in: the shot as it came.
    fn tracking_picture(&mut self, clip: ClipId, frame: u32) -> Result<Arc<Image>> {
        let mut o = FrameOptions::fit(TRACK, TRACK).view(FrameView::Ungraded);
        o.timeline_signal = true;
        let f = self.render(clip, frame, &o)?;
        self.read(&f)
    }

    /// Follow the window's content to the next frame and record the movement. `false`
    /// means the content could not be found and nothing was recorded.
    pub fn track_step(
        &mut self,
        tracker: &mut WindowTracker,
        to: u32,
        merge: Option<&str>,
    ) -> Result<bool> {
        let picture = self.tracking_picture(tracker.target.clip, to)?;
        let Some(sample) = tracker.follow(&picture, to) else {
            return Ok(false);
        };
        let (start, window) = (tracker.start, tracker.window);
        self.edit_node(tracker.target, tracker.node, merge, |c| {
            let Some(w) = c.windows.get_mut(window) else {
                return;
            };
            w.track.retain(|s| s.frame != start.frame && s.frame != to);
            w.track.extend([start, sample]);
        })?;
        Ok(true)
    }

    /// Track from one frame to another, in either direction, as one undo step.
    /// Returns the last frame that was reached.
    pub fn track_window(
        &mut self,
        t: Target,
        node: NodeId,
        window: usize,
        [from, to]: [u32; 2],
        motions: TrackMotions,
    ) -> Result<u32> {
        let key = format!("track {t:?} {node} {window} {from} {}", self.revision());
        let mut tracker = self.start_tracking(t, node, window, from, motions)?;
        let mut at = from;
        while at != to {
            let next = if to > at { at + 1 } else { at - 1 };
            if !self.track_step(&mut tracker, next, Some(&key))? {
                break;
            }
            at = next;
        }
        Ok(at)
    }
}

/// Which movements a window follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackMotions {
    pub pan: bool,
    pub tilt: bool,
    pub zoom: bool,
    pub rotate: bool,
    /// Turning in space, for signs, screens, walls and faces.
    pub perspective: bool,
}

impl Default for TrackMotions {
    fn default() -> Self {
        Self {
            pan: true,
            tilt: true,
            zoom: true,
            rotate: true,
            perspective: true,
        }
    }
}

/// Follows a window through a shot, frame by frame.
pub struct WindowTracker {
    target: Target,
    node: NodeId,
    window: usize,
    motions: TrackMotions,
    follower: Follower,
    /// Of the picture that is followed.
    size: [f32; 2],
    /// Center of the window without its track.
    center: [f32; 2],
    start: TrackSample,
    /// The last rotation, to go on counting beyond half a turn.
    last: f32,
}

impl WindowTracker {
    fn follow(&mut self, picture: &Image, frame: u32) -> Option<TrackSample> {
        let found = self.follower.follow(picture)?;
        let [width, height] = self.size.map(f64::from);
        // Positions here count from the picture's corner, there from the middle of its
        // first pixel.
        let place = |x: f64, y: f64| [[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]];
        let plane = mul(&place(0.5, 0.5), &mul(&found.plane, &place(-0.5, -0.5)));
        let s = self.start;
        let own = [
            self.center[0] as f64 * width,
            self.center[1] as f64 * height,
        ];
        let from = place(own[0] + s.dx as f64 * width, own[1] + s.dy as f64 * height);
        let heights = [[height, 0.0, 0.0], [0.0, height, 0.0], [0.0, 0.0, 1.0]];
        let m = mul(&plane, &mul(&from, &mul(&heights, &s.plane())));
        if m[2][2] <= 0.0 {
            return None;
        }
        let m = m.map(|r| r.map(|v| v / m[2][2]));
        let (x, y) = (m[0][2], m[1][2]);
        let moved = [(x - own[0]) / width, (y - own[1]) / height].map(|v| v as f32);
        let row = |r: usize, at: f64| [0, 1].map(|k| (m[r][k] - at * m[2][k]) / height);
        let ([a, b], [c, d]) = (row(0, x), row(1, y));
        let centered = [[a, b, 0.0], [c, d, 0.0], [m[2][0], m[2][1], 1.0]];
        let mut t = TrackSample::from_plane(frame, moved, &centered)?;
        t.rotation += ((self.last - t.rotation) / 360.0).round() * 360.0;
        self.last = t.rotation;
        let on = &self.motions;
        let keep = |on: bool, new: f32, old: f32| if on { new } else { old };
        Some(TrackSample {
            frame,
            dx: keep(on.pan, t.dx, s.dx),
            dy: keep(on.tilt, t.dy, s.dy),
            scale: keep(on.zoom, t.scale, s.scale),
            rotation: keep(on.rotate, t.rotation, s.rotation),
            stretch: if on.perspective { t.stretch } else { s.stretch },
            tilt: if on.perspective { t.tilt } else { s.tilt },
        })
    }
}
