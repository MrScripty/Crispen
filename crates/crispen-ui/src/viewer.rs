//! The picture, its overlays and the tools that point at it.

use std::sync::Arc;
use std::time::Duration;

use crispen::core::bands::FalseColor;
use crispen::core::engine::distort::{between, pulled, sheet};
use crispen::core::engine::point::segment_distance;
#[cfg(feature = "objects")]
use crispen::core::grade::ObjectPoint;
use crispen::core::grade::{
    Corrector, Curve, Distort, DistortKind, DistortPin, PatchFill, Placed, QualifierMode,
    StrokeUse, Window, WindowShape, curve_lines,
};
use crispen::core::{Image, edl};
use crispen::gpu::wgpu;
use crispen::io::MediaInfo;
use crispen::{
    ClipId, Eyes, Film, FrameOptions, FrameView, Level, Marker, NodePlacement, Project, Rendered,
    Scope, Session, StillId,
};

use crate::app::{App, End, span, substitute_display};
use crate::gfx::{Align, Rect, rect};
use crate::theme::*;
use crate::ui::{Cursor, Key, Ui, id};

/// What a click on the picture does.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) enum Picker {
    #[default]
    None,
    White,
    /// Make the clicked color neutral black or white.
    Level(Level),
    /// Cover a dead pixel, or show it again.
    DeadPixel,
    /// Give dehazing the clicked color.
    Haze,
    /// The color that others come closer to.
    EvenOut,
    /// Key the screen of the clicked color.
    Screen,
    /// Collect positions for the qualifier.
    Key(Vec<[f32; 2]>),
    /// Add points around the clicked hue to the open hue curve.
    HueCurve,
    /// Pin the clicked color in the warper.
    Pin,
    /// Mark the corners of a color chart.
    Chart(Vec<[f32; 2]>),
    /// Mark an object, or something that is not part of it.
    #[cfg(feature = "objects")]
    Object {
        exclude: bool,
    },
    /// Limit the node to an object that the renderer told apart.
    Rendered,
    /// Outline a new window; with smooth corners or straight ones.
    Pen {
        smooth: bool,
        points: Vec<[f32; 2]>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
enum Look {
    #[default]
    Final,
    Highlight,
    Matte,
    Node,
}

#[derive(Debug, Clone, PartialEq)]
struct Request {
    revision: u64,
    clip: ClipId,
    frame: u32,
    /// The place in the edit, where that shows more than the clip's frame.
    edit: Option<u32>,
    size: [u32; 2],
    view: FrameView,
    reference: Option<Option<StillId>>,
    eyes: Eyes,
    hdr: bool,
    scene_light: bool,
}

#[derive(Default)]
pub(crate) struct Viewer {
    pub bypass: bool,
    pub picker: Picker,
    /// The qualifier's colors are picked for a 3D key, stroke by stroke.
    pub strokes: bool,
    stroke: StrokeUse,
    look: Look,
    /// What to show of stereoscopic shots.
    pub eyes: Eyes,
    /// Shader display mode: false color, clipping, single channels.
    mode: usize,
    /// `Some(None)` compares with the ungraded picture.
    compare: Option<Option<StillId>>,
    wipe: f32,
    /// Screen pixels per picture pixel; 0 fits the panel.
    zoom: f32,
    pan: [f32; 2],
    drawn: Option<Request>,
    image: Option<Rendered>,
    other: Option<Rendered>,
    pixels: Option<Arc<Image>>,
    error: Option<String>,
    /// When to try again after an error of the graphics card, which may pass.
    pub again: Option<f64>,
    /// The picture lacks effects that are still being worked out.
    pub unfinished: bool,
}

const MODES: [&str; 8] = [
    "Color",
    "False color",
    "Exposure",
    "Clipping",
    "Red",
    "Green",
    "Blue",
    "Luma",
];

/// What the shader calls them.
const SHADER_MODES: [u32; 8] = [0, 1, 7, 2, 3, 4, 5, 6];

/// Shader display mode for colors that are not in the project's output space.
const PLAIN: u32 = 8;

fn texture(r: &Option<Rendered>) -> Option<&wgpu::TextureView> {
    match r {
        Some(Rendered::Gpu(f)) => Some(f.view()),
        _ => None,
    }
}

impl Viewer {
    pub fn view(&self) -> Option<&wgpu::TextureView> {
        texture(&self.image)
    }
    pub fn reference(&self) -> Option<&wgpu::TextureView> {
        texture(&self.other)
    }
    fn is_aid(&self) -> bool {
        !self.bypass && matches!(self.look, Look::Highlight | Look::Matte)
    }
    pub fn fit(&mut self) {
        (self.zoom, self.pan) = (0.0, [0.0; 2]);
    }
    pub fn toggle_highlight(&mut self) {
        self.look = if self.look == Look::Highlight {
            Look::Final
        } else {
            Look::Highlight
        };
    }
    pub fn show_matte(&mut self, on: bool) {
        self.look = if on { Look::Matte } else { Look::Final };
    }
    pub fn matte_shown(&self) -> bool {
        self.look == Look::Matte
    }
    /// The scale of false colors. Mattes and highlights have levels, but no exposure.
    fn false_color(&self) -> Option<FalseColor> {
        match self.mode {
            1 => Some(FalseColor::Levels),
            2 if !self.is_aid() => Some(FalseColor::Exposure),
            _ => None,
        }
    }
    /// The shown picture, if it is the finished frame as it will be exported.
    pub fn finished(&self) -> Option<&Rendered> {
        self.image
            .as_ref()
            .filter(|_| !self.unfinished && self.false_color() != Some(FalseColor::Exposure))
            .filter(|_| {
                self.drawn
                    .as_ref()
                    .is_some_and(|d| d.view == FrameView::Final)
            })
    }
}

/// From window space to the screen.
struct Placement {
    at: Placed,
    center: [f32; 2],
    height: f32,
}

impl Placement {
    fn new(w: &Window, frame: u32, image: Rect) -> Self {
        let at = w.placed(frame);
        let c = at.center;
        Self {
            at,
            center: [image.x + c[0] * image.w, image.y + c[1] * image.h],
            height: image.h,
        }
    }
    fn screen(&self, p: [f32; 2]) -> [f32; 2] {
        let d = self.at.outward(p);
        [0, 1].map(|k| self.center[k] + d[k] * self.height)
    }
    /// How far a point of the window goes in window units when it is dragged on screen.
    fn moved(&self, p: [f32; 2], drag: [f32; 2]) -> [f32; 2] {
        let s = self.screen(p);
        let to = [0, 1].map(|k| (s[k] + drag[k] - self.center[k]) / self.height);
        let to = self.at.inward(to).unwrap_or(p);
        [to[0] - p[0], to[1] - p[1]]
    }
}

/// A window whose outline passes through positions on the picture.
pub(crate) fn outlined(points: &[[f32; 2]], smooth: bool, aspect: f32) -> Window {
    let bounds = |i: usize| {
        let v = points.iter().map(|p| p[i]);
        (
            v.clone().fold(f32::MAX, f32::min),
            v.fold(f32::MIN, f32::max),
        )
    };
    let ((x0, x1), (y0, y1)) = (bounds(0), bounds(1));
    let center = [(x0 + x1) * 0.5, (y0 + y1) * 0.5];
    let size = [
        ((x1 - x0) * 0.5 * aspect).max(0.005),
        ((y1 - y0) * 0.5).max(0.005),
    ];
    let unit: Vec<[f32; 2]> = points
        .iter()
        .map(|p| {
            [
                (p[0] - center[0]) * aspect / size[0],
                (p[1] - center[1]) / size[1],
            ]
        })
        .collect();
    let shape = if smooth {
        let n = unit.len();
        let points = (0..n).map(|i| {
            let (a, p, b) = (unit[(i + n - 1) % n], unit[i], unit[(i + 1) % n]);
            let t = [(b[0] - a[0]) / 6.0, (b[1] - a[1]) / 6.0];
            [p[0], p[1], -t[0], -t[1], t[0], t[1]]
        });
        WindowShape::Curve {
            points: points.collect(),
            softness: 0.03,
            inside: 0.03,
        }
    } else {
        WindowShape::Polygon {
            points: unit,
            softness: 0.03,
            inside: 0.03,
        }
    };
    Window {
        shape,
        center,
        size,
        ..Window::default()
    }
}

/// What false colors mean, dark below.
fn legend(ui: &mut Ui, r: Rect, scale: FalseColor) {
    const ROW: f32 = 17.0;
    let bands = scale.bands();
    let height = ROW * (bands.len() + 1) as f32 + 12.0;
    if r.h < height + 50.0 {
        return;
    }
    let mut b = rect(r.x + 8.0, r.center()[1] - height * 0.5, 92.0, height);
    ui.d.fill(b, 4.0, [0.0, 0.0, 0.0, 0.7]);
    b = b.inset(6.0);
    let title = match scale {
        FalseColor::Levels => "Percent",
        FalseColor::Exposure => "Stops",
    };
    ui.d.text(b.take_top(ROW), title, SMALL, BRIGHT, Align::Left);
    for (i, band) in bands.iter().enumerate().rev() {
        let mut row = b.take_top(ROW);
        let swatch = row.take_left(16.0);
        let [red, green, blue] = band.color.unwrap_or([0.0; 3]);
        if band.color.is_some() {
            ui.d.fill(swatch, 0.0, [red, green, blue, 1.0]);
        }
        row.take_left(8.0);
        let start = i.checked_sub(1).map(|i| bands[i].end);
        let text = match (scale, start) {
            (FalseColor::Levels, None) => format!("below {}", band.end),
            (FalseColor::Levels, Some(s)) if band.end == f32::INFINITY => format!("from {s}"),
            (FalseColor::Levels, Some(s)) => format!("{s} – {}", band.end),
            (FalseColor::Exposure, None) => "black".into(),
            (FalseColor::Exposure, Some(s)) => match s + 0.5 {
                0.0 => "0  grey".into(),
                n if band.end == f32::INFINITY => format!("+{n} and up"),
                n => format!("{n:+}"),
            },
        };
        ui.d.text(row, &text, SMALL, TEXT, Align::Left);
    }
}

impl App {
    pub(crate) fn viewer_panel(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let p = s.snapshot();
        let mut r = r;
        let head = r.take_top(28.0);
        let foot = r.take_bottom(32.0);
        ui.d.fill(head, 0.0, HEADER);
        ui.d.fill(foot, 0.0, PANEL);
        ui.d.fill(r, 0.0, VIEWER);
        let Some(clip) = self.clip else {
            ui.note(
                r,
                "Drop images, video or 3D scenes here, or press Ctrl+I to import.",
                Align::Center,
            );
            return;
        };
        let info = match s.media_info(clip) {
            Ok(i) => i,
            Err(e) => {
                ui.d.text(r.inset(20.0), &e.to_string(), NORMAL, WARN, Align::Center);
                return;
            }
        };
        self.viewer_header(ui, s, &p, head, [info.width, info.height]);
        let p = s.snapshot();
        let markers = p.clip(clip).map_or(&[][..], |c| &c.markers);
        let edit = self.has_edit(s);
        self.transport(ui, foot, span(s, clip), &info, markers, edit);

        // Placement on the panel.
        let edit = self.edit_shown();
        let size = match &edit {
            Some((film, _)) => film.size(),
            None => [info.width, info.height],
        };
        let source = size.map(|v| v as f32);
        let scale = ui.d.scale;
        let room = r.inset(8.0);
        let fit = (room.w / source[0]).min(room.h / source[1]);
        let factor = |z: f32| if z == 0.0 { fit } else { z / scale };
        let mut k = factor(self.viewer.zoom);
        let moves = self.moves_in_scene(&p);
        if ui.hovering(r) && ui.i.wheel != 0.0 && (!moves || ui.i.mods.alt) {
            let c = r.center();
            let next = (k * 1.2f32.powf(ui.i.wheel)).clamp(fit * 0.25, 32.0 / scale);
            for i in 0..2 {
                let m = ui.i.mouse[i] - c[i];
                self.viewer.pan[i] = m - (m - self.viewer.pan[i]) * next / k;
            }
            k = next;
            self.viewer.zoom = k * scale;
        }
        let pan = ui.interact(
            id("viewer pan"),
            if ui.i.mods.alt { r } else { Rect::default() },
        );
        if pan.held {
            self.viewer.pan = [
                self.viewer.pan[0] + pan.drag[0],
                self.viewer.pan[1] + pan.drag[1],
            ];
            ui.s.cursor = Cursor::Move;
        }
        if self.viewer.zoom == 0.0 {
            self.viewer.pan = [0.0; 2];
        }
        let (w, h) = (source[0] * k, source[1] * k);
        let c = r.center();
        let snap = |v: f32| (v * scale).round() / scale;
        let image = rect(
            snap(c[0] - w * 0.5 + self.viewer.pan[0]),
            snap(c[1] - h * 0.5 + self.viewer.pan[1]),
            w,
            h,
        );

        // Render only the detail that can be seen.
        let need = [0, 1].map(|i| ((source[i] * k * scale).ceil() as u32).clamp(1, size[i]));
        self.render(s, &p, clip, need, edit.as_ref());
        if let Some(e) = &self.viewer.error {
            ui.d.text(r.inset(20.0), e, NORMAL, WARN, Align::Center);
            return;
        }
        ui.d.push_clip(r);
        let wipe = if self.viewer.compare.is_some() {
            self.viewer.wipe
        } else {
            0.0
        };
        let mode = match self.viewer.mode {
            0 if self.viewer.is_aid() => PLAIN,
            m => SHADER_MODES[m],
        };
        let clear = self.clip.and_then(|c| p.clip(c).ok()).is_some_and(|c| {
            let group = c.group.as_ref().and_then(|g| p.groups.get(g));
            let graphs = [&c.grade().graph, &p.timeline.graph].into_iter();
            graphs
                .chain(
                    group
                        .into_iter()
                        .flat_map(|g| [&g.pre.graph, &g.post.graph]),
                )
                .any(|g| g.alpha.is_some())
        });
        ui.d.picture(r, image, mode, wipe, clear);
        // What belongs to the clip has no place on a picture of another shape.
        let own = size == [info.width, info.height];
        if own {
            self.overlays(ui, s, &p, image);
            self.point_at_picture(ui, s, image);
        }
        if own && self.viewer.picker == Picker::None && !ui.i.mods.alt {
            self.move_in_scene(ui, s, &p, r, image, &info);
        }
        if let Some(scale) = self.viewer.false_color() {
            legend(ui, r, scale);
        }
        self.show_burn_in(ui, &p, image, &info);
        self.hint(ui, foot);
        if self.viewer.unfinished {
            let text = "Working on an effect";
            let w = ui.d.text_width(text, NORMAL) + 20.0;
            let b = rect(r.right() - w - 10.0, r.y + 10.0, w, 24.0);
            ui.d.fill(b, 5.0, HOVER);
            ui.d.text(b, text, NORMAL, BRIGHT, Align::Center);
        }
        ui.d.pop_clip();
    }

    /// The edit at this moment, where it shows more than the clip's own frame or keeps running.
    fn edit_shown(&self) -> Option<(Arc<Film>, u32)> {
        let (film, at) = (self.reel.film()?, self.reel.at);
        let v = &self.viewer;
        let plain = v.look == Look::Final && !v.bypass && v.compare.is_none();
        let plain = plain && !matches!(self.scope, Scope::Textures(_));
        let more = self.playing.is_some() || !film.is_plain(at);
        (plain && more).then(|| (film.clone(), at))
    }

    fn render(
        &mut self,
        s: &mut Session,
        p: &Project,
        clip: ClipId,
        size: [u32; 2],
        edit: Option<&(Arc<Film>, u32)>,
    ) {
        let (scope, node, place) = (self.scope, self.node, self.here());
        // Mattes and highlights are aids, not pictures with a brightness.
        let stand_in = if self.viewer.is_aid() {
            substitute_display(&p.color.output)
        } else {
            self.stand_in(&p.color.output)
        };
        let scene_light = self.viewer.false_color().and_then(FalseColor::output);
        let v = &mut self.viewer;
        let view = match v.look {
            _ if v.bypass => FrameView::Ungraded,
            // What a texture grade does is seen on the object.
            _ if matches!(scope, Scope::Textures(_)) => FrameView::Final,
            Look::Final => FrameView::Final,
            Look::Highlight => FrameView::Highlight { scope, node },
            Look::Matte => FrameView::Matte { scope, node },
            Look::Node => FrameView::Node { scope, node },
        };
        let request = Request {
            revision: s.revision(),
            clip,
            frame: self.frame,
            edit: edit.map(|(_, t)| *t),
            size,
            view,
            reference: v.compare,
            eyes: v.eyes,
            hdr: self.hdr.on,
            scene_light: scene_light.is_some(),
        };
        let mut due = v.again.is_some_and(|t| t <= self.now);
        due &= !(v.unfinished && s.engine().working());
        if v.drawn.as_ref() == Some(&request) && !due {
            return;
        }
        let had_trouble = v.again.take().is_some() && !v.unfinished;
        let mut o = FrameOptions::fit(size[0], size[1]);
        o.quick = true;
        o.output = scene_light.or(stand_in);
        o.eyes = v.eyes;
        v.pixels = None;
        let mut failed = Vec::new();
        let image = match edit {
            Some((film, t)) => s.render_film(film, *t, &o),
            None => s.render(clip, self.frame, &o.clone().view(view)),
        };
        match image {
            Ok(f) => v.image = Some(f),
            Err(e) => {
                v.image = None;
                failed.push(e);
            }
        }
        v.unfinished = s.engine().unfinished();
        let other = match v.compare {
            None => Ok(None),
            Some(None) => s
                .render(clip, self.frame, &o.view(FrameView::Ungraded))
                .map(Some),
            Some(Some(still)) => s.render_still(still, &o).map(Some),
        };
        match other {
            Ok(f) => v.other = f,
            Err(e) => failed.push(e),
        }
        v.unfinished |= s.engine().unfinished();
        v.drawn = Some(request);
        v.error = failed.last().map(ToString::to_string);
        if failed.iter().any(|e| matches!(e, crispen::Error::Gpu(_))) {
            v.again = Some(self.now + 2.0);
        } else if v.unfinished {
            v.again = Some(self.now + 0.05);
            // Playback goes on when this frame is complete.
            if let Some(from) = &mut self.playing {
                *from = (self.now, place);
            }
        } else if had_trouble {
            // These had no memory either.
            self.thumbs.clear();
            self.scopes.measured = None;
        }
    }

    fn viewer_header(
        &mut self,
        ui: &mut Ui,
        s: &mut Session,
        p: &Project,
        r: Rect,
        size: [u32; 2],
    ) {
        let mut r = rect(r.x + 6.0, r.y + 3.0, r.w - 12.0, r.h - 6.0);
        let looks = ["Final", "Highlight", "Matte", "Node output"];
        let v = &mut self.viewer;
        let now = v.look as usize;
        if let Some(i) = ui.dropdown(
            r.take_left(104.0),
            "look",
            looks[now],
            || looks.map(str::to_owned).to_vec(),
            Some(now),
        ) {
            v.look = [Look::Final, Look::Highlight, Look::Matte, Look::Node][i];
        }
        r.take_left(5.0);
        if let Some(i) = ui.dropdown(
            r.take_left(100.0),
            "mode",
            MODES[v.mode],
            || MODES.map(str::to_owned).to_vec(),
            Some(v.mode),
        ) {
            v.mode = i;
        }
        r.take_left(5.0);
        let compare = ["No wipe", "Wipe: ungraded", "Wipe: still"];
        let now = v.compare.map_or(0, |c| if c.is_some() { 2 } else { 1 });
        if let Some(i) = ui.dropdown(
            r.take_left(126.0),
            "wipe",
            compare[now],
            || compare.map(str::to_owned).to_vec(),
            Some(now),
        ) {
            if i == 2 && self.still.is_none() {
                self.say("Select a still first");
            } else {
                let v = &mut self.viewer;
                v.compare = [None, Some(None), Some(self.still)][i];
                v.wipe = 0.5;
            }
        }
        let v = &mut self.viewer;
        let zooms = ["Fit", "50 %", "100 %", "200 %", "400 %"];
        let shown = if v.zoom == 0.0 {
            "Fit".to_owned()
        } else {
            format!("{:.0} %", v.zoom * 100.0)
        };
        if let Some(i) = ui.dropdown(
            r.take_right(76.0),
            "zoom",
            &shown,
            || zooms.map(str::to_owned).to_vec(),
            None,
        ) {
            v.zoom = [0.0, 0.5, 1.0, 2.0, 4.0][i];
            v.pan = [0.0; 2];
        }
        r.take_right(5.0);
        let Some(c) = self.clip.and_then(|c| p.clip(c).ok()) else {
            return;
        };
        let names = || {
            let have = c.versions.iter().map(|v| v.name.clone());
            have.chain([
                "Copy as new version".to_owned(),
                "New empty version".to_owned(),
            ])
            .collect()
        };
        let clip = c.id;
        if let Some(i) = ui.dropdown(
            r.take_right(124.0),
            "version",
            &c.versions[c.active_version].name,
            names,
            Some(c.active_version),
        ) {
            let n = c.versions.len();
            let done = if i < n {
                s.select_version(clip, i)
            } else {
                s.add_version(clip, None, i == n + 1).map(drop)
            };
            if let Err(e) = done {
                self.say(e);
            }
        }
        r.take_right(8.0);
        r.take_left(10.0);
        ui.note(r, &format!("{} × {}", size[0], size[1]), Align::Left);
    }

    fn transport(
        &mut self,
        ui: &mut Ui,
        r: Rect,
        used: [u32; 2],
        info: &MediaInfo,
        markers: &[Marker],
        edit: bool,
    ) {
        let mut r = rect(r.x + 6.0, r.y + 4.0, r.w - 12.0, r.h - 8.0);
        if info.frames > 1 || edit {
            let label = if self.playing.is_some() {
                "Pause"
            } else {
                "Play"
            };
            if ui.button(r.take_left(62.0), label) {
                self.toggle_play(used);
            }
            if edit {
                r.take_left(4.0);
                if ui.toggle(r.take_left(40.0), "Edit", self.reel.on) {
                    self.reel.on ^= true;
                    self.playing = None;
                }
            }
            r.take_left(10.0);
            let film = self.reel.film().cloned();
            let ([first, last], [from, to]) = (used, self.played(used));
            let start = info.timecode.as_deref().unwrap_or("00:00:00:00");
            let time = edl::frames_at(start, info.fps)
                .and_then(|n| edl::timecode(n + self.frame, info.fps, start.contains(';')))
                .unwrap_or_default();
            ui.d.text(r.take_right(74.0), &time, SMALL, DIM, Align::Right);
            ui.d.text(
                r.take_right(96.0),
                &format!("{} / {}", self.here() - from + 1, to - from + 1),
                SMALL,
                TEXT,
                Align::Right,
            );
            r.take_right(10.0);
            let trimmed = last - first + 1 < info.frames;
            if ui.toggle(r.take_right(34.0), "Out", trimmed && last + 1 < info.frames) {
                self.trim(Some(End::Out));
            }
            r.take_right(4.0);
            if ui.toggle(r.take_right(34.0), "In", trimmed && first > 0) {
                self.trim(Some(End::In));
            }
            r.take_right(12.0);
            let res = ui.interact(id("scrub"), r);
            if res.held {
                let at = ((ui.i.mouse[0] - r.x) / r.w).clamp(0.0, 1.0);
                self.go_to(from + (at * (to - from) as f32).round() as u32);
            }
            let y = r.center()[1];
            let along = |f: u32| r.x + (f - from) as f32 / (to - from).max(1) as f32 * r.w;
            let x = along(self.here());
            ui.d.fill(rect(r.x, y - 1.5, r.w, 3.0), 1.5, FIELD);
            ui.d.fill(rect(r.x, y - 1.5, x - r.x, 3.0), 1.5, DIM);
            for cut in film.iter().flat_map(|f| f.cuts()).filter(|c| *c <= to) {
                ui.d.fill(rect(along(cut) - 0.5, y - 5.0, 1.0, 10.0), 0.0, DIM);
            }
            for m in markers.iter().filter(|m| (first..=last).contains(&m.frame)) {
                let place = match (&film, self.clip) {
                    (Some(f), Some(c)) => f.when(c, m.frame),
                    _ => Some(m.frame),
                };
                let Some(x) = place.map(along) else { continue };
                ui.d.fill(rect(x - 1.5, y - 9.0, 3.0, 6.0), 1.0, mark(m.color));
            }
            ui.d.disc(
                [x, y],
                if res.hover || res.held { 6.5 } else { 5.0 },
                BRIGHT,
            );
        } else {
            ui.note(r, "Still image", Align::Left);
        }
    }

    /// What a click on the picture will do, over its lower edge.
    fn hint(&self, ui: &mut Ui, foot: Rect) {
        let hint = match &self.viewer.picker {
            Picker::None => return,
            Picker::White => "Click something that should be neutral.",
            Picker::Level(Level::Black) => "Click the darkest thing that should be black.",
            Picker::Level(Level::White) => "Click the brightest thing that should be white.",
            Picker::DeadPixel => "Click a dead pixel to cover it, or a circle to remove it.",
            Picker::Haze => "Click the haziest, farthest place.",
            Picker::EvenOut => "Click the color that the others should come closer to.",
            Picker::Screen => "Click the bare screen where it is lit evenly.",
            Picker::Key(_) if self.viewer.strokes => {
                "Drag over the colors to select. Shift adds more, Ctrl takes away."
            }
            Picker::Key(_) => "Click or drag over the colors to select.",
            Picker::HueCurve => "Click a color to add it to the curve.",
            Picker::Pin => "Click a color to pin it in the warper.",
            Picker::Chart(points) => [
                "Click the corner of the chart at the dark skin patch.",
                "Click the corner at the bluish green patch.",
                "Click the corner at the black patch.",
                "Click the corner at the white patch.",
            ][points.len().min(3)],
            #[cfg(feature = "objects")]
            Picker::Object { exclude: false } => "Click the person or thing to grade.",
            #[cfg(feature = "objects")]
            Picker::Object { exclude: true } => "Click a part to leave out.",
            Picker::Rendered => "Click the object to grade.",
            Picker::Pen { .. } => {
                "Click to place points. Click the first point or press Enter to close."
            }
        };
        let b = rect(foot.center()[0] - 210.0, foot.y - 40.0, 420.0, 26.0);
        ui.d.fill(b, 5.0, ACCENT_DARK);
        ui.d.text(b, hint, NORMAL, BRIGHT, Align::Center);
    }

    fn overlays(&mut self, ui: &mut Ui, s: &mut Session, p: &Project, image: Rect) {
        if self.viewer.compare.is_some() {
            let x = image.x + self.viewer.wipe * image.w;
            let res = ui.interact(id("wipe"), rect(x - 6.0, image.y, 12.0, image.h));
            if res.held {
                self.viewer.wipe = ((ui.i.mouse[0] - image.x) / image.w).clamp(0.0, 1.0);
            }
            if res.hover || res.held {
                ui.s.cursor = Cursor::Drag;
            }
            ui.d.fill(
                rect(x - 0.5, image.y, 1.0, image.h),
                0.0,
                [1.0, 1.0, 1.0, 0.8],
            );
        }
        if self.secondary == crate::palettes::OBJECT {
            self.object_points(ui, s, p, image);
        }
        if self.viewer.picker == Picker::None {
            self.suns(ui, s, p, image);
            self.distort_pins(ui, s, p, image);
        }
        if self.secondary == crate::palettes::KEY && self.viewer.picker == Picker::None {
            self.patch_place(ui, s, p, image);
        }
        if self.secondary != crate::palettes::WINDOWS || self.viewer.picker != Picker::None {
            return;
        }
        let Some(shown) = self.shown(p) else { return };
        let mut next = shown.clone();
        for (i, w) in shown.windows.iter().enumerate().filter(|w| w.1.enabled) {
            let on = i == self.window;
            draw_window(ui, w, self.frame, image, on);
        }
        if let Some(w) = next.windows.get_mut(self.window).filter(|w| w.enabled) {
            edit_window(ui, w, self.frame, image);
        }
        if next != shown {
            let merge = App::merge_key(ui);
            self.commit(s, &shown, next, merge);
        }
    }

    /// The node's light and the origin of its rays, which can be dragged.
    fn suns(&mut self, ui: &mut Ui, s: &mut Session, p: &Project, image: Rect) {
        let Some(shown) = self.shown(p) else { return };
        let mut next = shown.clone();
        if self.secondary == crate::palettes::DEPTH && shown.relight.enabled {
            drag_sun(ui, "light", image, &mut next.relight.position, [0.0, 1.0]);
        }
        let (r, f) = (&shown.rays, &shown.flare);
        let (rays, flare) = (
            self.light_tool == 0,
            self.light_tool == crate::palettes::FLARE,
        );
        let rays = rays && r.amount > 0.0 && !r.parallel && !r.follow_window;
        let flare = flare && f.amount > 0.0 && !f.follow_window;
        if self.primary == crate::palettes::LIGHT && (rays || flare) {
            let next = &mut next;
            let place = match rays {
                true => &mut next.rays.position,
                false => &mut next.flare.position,
            };
            drag_sun(ui, "rays", image, place, [-4.0, 5.0]);
        }
        if next != shown {
            let merge = App::merge_key(ui);
            self.commit(s, &shown, next, merge);
        }
    }

    /// The middle and the pins of the node's distortion. A drag from anywhere else adds a
    /// pin there and pulls it.
    fn distort_pins(&mut self, ui: &mut Ui, s: &mut Session, p: &Project, image: Rect) {
        let open = self.secondary == crate::palettes::SIZING && self.framing == 5;
        let Some(shown) = self.shown(p).filter(|_| open) else {
            return;
        };
        let mut next = shown.clone();
        let d = &mut next.distort;
        let round = !matches!(d.kind, DistortKind::None | DistortKind::Waves);
        if round && !d.follow_window {
            drag_sun(ui, "distort", image, &mut d.center, [-1.0, 2.0]);
        }
        let screen = |q: [f32; 2]| [image.x + q[0] * image.w, image.y + q[1] * image.h];
        for i in (1..d.pins.len()).filter(|&i| d.pins[i].joined) {
            let mut part = between(&d.pins, i, d.round, 16);
            part.insert(0, d.pins[i - 1].clone());
            part.push(d.pins[i].clone());
            let places = |of: fn(&DistortPin) -> [f32; 2]| -> Vec<_> {
                part.iter().map(|p| screen(of(p))).collect()
            };
            let (from, to) = (places(|p| p.from), places(|p| p.to));
            ui.d.polyline(&from, 1.0, [ACCENT[0], ACCENT[1], ACCENT[2], 0.5]);
            ui.d.polyline(&to, 3.0, [0.0, 0.0, 0.0, 0.35]);
            ui.d.polyline(&to, 1.6, ACCENT);
        }
        let mut remove = None;
        for (i, pin) in d.pins.iter_mut().enumerate() {
            let (from, to) = (screen(pin.from), screen(pin.to));
            let hit = rect(to[0] - 9.0, to[1] - 9.0, 18.0, 18.0);
            let res = ui.interact(id(("distort pin", i)), hit);
            if res.held && res.drag != [0.0; 2] {
                pin.to = [
                    (pin.to[0] + res.drag[0] / image.w).clamp(-1.0, 2.0),
                    (pin.to[1] + res.drag[1] / image.h).clamp(-1.0, 2.0),
                ];
            }
            if res.hover || res.held {
                ui.s.cursor = Cursor::Move;
            }
            remove = remove.or(res.right.then_some(i));
            ui.d.line(from, to, 3.0, [0.0, 0.0, 0.0, 0.35]);
            ui.d.line(from, to, 1.4, ACCENT);
            ui.d.circle(from, 4.0, 1.2, ACCENT);
            ui.dot(to, ACCENT, res.hover || res.held);
        }
        if let Some(i) = remove {
            let gone = d.pins.remove(i);
            // What followed the first pin of a line begins it now.
            if let Some(next) = d.pins.get_mut(i).filter(|_| !gone.joined) {
                next.joined = false;
            }
        } else if d.pins.len() < Distort::MAX_PINS && !ui.i.mods.alt {
            // The new pin is the one that the rest of this drag moves.
            let new = id(("distort pin", d.pins.len()));
            let m = ui.i.mouse;
            let res = ui.interact(new, image);
            if res.pressed {
                let to = [(m[0] - image.x) / image.w, (m[1] - image.y) / image.h];
                // It takes hold of what is there now, which other pins may have moved.
                let wide = image.w / image.h;
                let [x, y] = pulled(&sheet(d, wide), [to[0] * wide, to[1]]);
                let from = [x / wide, y].map(|v| v.clamp(-1.0, 2.0));
                let joined = ui.i.mods.shift && !d.pins.is_empty();
                d.pins.push(DistortPin { from, to, joined });
            }
        }
        if next != shown {
            let merge = App::merge_key(ui);
            self.commit(s, &shown, next, merge);
        }
    }

    /// Where the node's patch comes from, which can be dragged.
    fn patch_place(&mut self, ui: &mut Ui, s: &mut Session, p: &Project, image: Rect) {
        let Some(shown) = self.shown(p) else { return };
        if !shown.patch.enabled || shown.patch.fill == PatchFill::Smooth {
            return;
        }
        let mut next = shown.clone();
        let [dx, dy] = shown.patch.source;
        let there = rect(
            image.x + dx * image.w,
            image.y + dy * image.h,
            image.w,
            image.h,
        );
        let mut windows = shown.windows.iter().filter(|w| w.enabled).peekable();
        let of = windows
            .peek()
            .map(|w| w.placed(self.frame).center)
            .or(shown.object.points.first().map(|q| [q.x, q.y]))
            .unwrap_or([0.5; 2]);
        for w in windows {
            draw_window(ui, w, self.frame, image, false);
            draw_window(ui, w, self.frame, there, true);
        }
        let on = |r: Rect| [r.x + of[0] * r.w, r.y + of[1] * r.h];
        let (from, to) = (on(there), on(image));
        let hit = rect(from[0] - 10.0, from[1] - 10.0, 20.0, 20.0);
        let res = ui.interact(id("patch"), hit);
        if res.held {
            next.patch.source = [dx + res.drag[0] / image.w, dy + res.drag[1] / image.h]
                .map(|v| v.clamp(-1.0, 1.0));
        }
        if res.hover || res.held {
            ui.s.cursor = Cursor::Drag;
        }
        ui.d.line(from, to, 3.0, [0.0, 0.0, 0.0, 0.35]);
        ui.d.line(from, to, 1.4, ACCENT);
        let back = (from[1] - to[1]).atan2(from[0] - to[0]);
        for side in [-0.5, 0.5] {
            let (sn, cs) = (back + side).sin_cos();
            ui.d.line(to, [to[0] + cs * 10.0, to[1] + sn * 10.0], 1.4, ACCENT);
        }
        ui.dot(from, ACCENT, res.hover || res.held);
        if next != shown {
            let merge = App::merge_key(ui);
            self.commit(s, &shown, next, merge);
        }
    }

    /// Where the node's object was clicked, on the frame it was clicked on.
    fn object_points(&self, ui: &mut Ui, s: &mut Session, p: &Project, image: Rect) {
        let (Some(t), Some(shown)) = (self.target(), self.shown(p)) else {
            return;
        };
        let (Ok(clip), Ok(media)) = (p.clip(t.clip), s.media_info(t.clip)) else {
            return;
        };
        let o = &shown.object;
        if o.is_active() && o.frame == self.frame {
            for q in &o.points {
                let size = [media.width, media.height];
                let framing = clip.framing(self.frame, size);
                let [x, y] = framing.from_source(size, [q.x, q.y]);
                let color = if q.exclude { RED } else { ACCENT };
                ui.dot([image.x + x * image.w, image.y + y * image.h], color, false);
            }
        }
    }

    fn point_at_picture(&mut self, ui: &mut Ui, s: &mut Session, image: Rect) {
        let m = ui.i.mouse;
        let at = [(m[0] - image.x) / image.w, (m[1] - image.y) / image.h];
        let over = ui.hovering(image);
        let (target, node, frame) = (self.target(), self.node, self.frame);
        let Some(t) = target else { return };
        if self.viewer.picker == Picker::None {
            if over && !ui.dragging() && self.playing.is_none() {
                self.readout(ui, s, image, at);
            }
            return;
        }
        if over {
            ui.s.cursor = Cursor::Cross;
        }
        let res = ui.interact(id("picture"), image);
        let screen = |q: &[f32; 2]| [image.x + q[0] * image.w, image.y + q[1] * image.h];
        match std::mem::take(&mut self.viewer.picker) {
            Picker::White if res.clicked => self.act(move |_, s| s.pick_white(t, node, frame, at)),
            Picker::DeadPixel => {
                if res.clicked {
                    self.act(move |_, s| s.mark_dead_pixel(t.clip, frame, at).map(drop));
                }
                self.viewer.picker = Picker::DeadPixel;
                let c = s.project().clip(t.clip).ok().cloned();
                let Some((c, info)) = c.zip(s.media_info(t.clip).ok()) else {
                    return;
                };
                let size = [info.width, info.height];
                let framing = c.framing(frame, size);
                for p in &c.dead_pixels {
                    let at = [0, 1].map(|k| (p.at[k] as f32 + 0.5) / size[k] as f32);
                    let at = framing.from_source(size, c.lens.from_source(size, at));
                    if at.iter().all(|v| (0.0..=1.0).contains(v)) {
                        ui.d.circle(screen(&at), 7.0, 1.5, ACCENT);
                    }
                }
            }
            Picker::Haze if res.clicked => self.act(move |_, s| s.pick_haze(t, node, frame, at)),
            Picker::EvenOut if res.clicked => {
                self.act(move |_, s| s.pick_even_out(t, node, frame, at))
            }
            Picker::Screen if res.clicked => {
                self.act(move |_, s| s.key_screen(t, node, frame, &[at], false));
            }
            Picker::Level(level) if res.clicked => {
                self.act(move |_, s| s.pick_level(t, node, frame, at, level));
            }
            Picker::Rendered if res.clicked => {
                let c = s.project().clip(t.clip).ok().cloned();
                let Some((c, info)) = c.zip(s.media_info(t.clip).ok()) else {
                    return;
                };
                let size = [info.width, info.height];
                let at = c.framing(frame, size).to_source(size, at);
                self.act(move |a, s| {
                    let found = s.rendered_objects(t.clip, frame, at)?;
                    let Some(layer) = found.into_iter().next() else {
                        a.say("The file does not say what is there");
                        return Ok(());
                    };
                    s.edit_node(t, node, None, |n| {
                        n.matte.path = c.path.to_string_lossy().into_owned();
                        (n.matte.layer, n.matte.enabled) = (layer, true);
                    })
                });
            }
            Picker::Pin if res.clicked => {
                self.act(move |a, s| {
                    let c = s.sample(t, node, frame, at)?;
                    let (sn, cs) = (c.hue * std::f32::consts::TAU).sin_cos();
                    let place = [c.saturation * cs, c.saturation * sn];
                    s.edit_node(t, node, None, |c| {
                        if let Some(i) = crate::curves::add_pin(&mut c.warper, place) {
                            a.pin = i;
                        }
                    })
                });
            }
            Picker::HueCurve if res.clicked => {
                let curve = self.hue_curve;
                self.act(move |_, s| {
                    let hue = s.sample(t, node, frame, at)?.hue;
                    s.edit_node(t, node, None, |c| {
                        crate::palettes::isolate_hue(c, curve, hue)
                    })
                });
            }
            Picker::Key(mut points) => {
                let (shift, ctrl) = (ui.i.mods.shift, ui.i.mods.ctrl);
                if res.pressed {
                    self.viewer.stroke = match (self.viewer.strokes, shift, ctrl) {
                        (true, _, true) => StrokeUse::Subtract,
                        (true, true, _) => StrokeUse::Add,
                        _ => StrokeUse::Replace,
                    };
                    if self.viewer.strokes || !shift {
                        points.clear();
                    }
                }
                let far = points
                    .last()
                    .is_none_or(|q| (q[0] - at[0]).hypot(q[1] - at[1]) > 0.004);
                if res.held && over && far && points.len() < 48 {
                    points.push(at);
                }
                for q in &points {
                    ui.dot(
                        [image.x + q[0] * image.w, image.y + q[1] * image.h],
                        match self.viewer.stroke {
                            StrokeUse::Subtract => RED,
                            _ => ACCENT,
                        },
                        false,
                    );
                }
                if ui.i.released[0] && !points.is_empty() {
                    let picked = points.clone();
                    let how = self.viewer.stroke;
                    self.act(move |a, s| {
                        let mode = s.project().grade(t)?.graph.corrector(node)?.qualifier.mode;
                        a.viewer.picker = Picker::Key(picked.clone());
                        s.pick_qualifier(t, node, frame, &picked, mode, how)
                    });
                }
                self.viewer.picker = Picker::Key(points);
            }
            Picker::Chart(mut points) => {
                let line: Vec<_> = points.iter().map(screen).chain(over.then_some(m)).collect();
                ui.d.polyline(&line, 1.5, ACCENT);
                if res.clicked {
                    points.push(at);
                }
                match <[[f32; 2]; 4]>::try_from(points) {
                    Ok(corners) => self.act(move |a, s| {
                        let m = s.match_chart(t, node, frame, corners)?;
                        a.reveal(s, t, m.node);
                        a.say(format!(
                            "Chart matched: mean color difference {:.1}, was {:.1}",
                            m.after, m.before
                        ));
                        Ok(())
                    }),
                    Err(points) => self.viewer.picker = Picker::Chart(points),
                }
            }
            #[cfg(feature = "objects")]
            Picker::Object { exclude } => {
                if res.clicked {
                    let point = ObjectPoint {
                        x: at[0],
                        y: at[1],
                        exclude,
                    };
                    self.act(move |_, s| s.select_object(t, node, frame, &[point], true).map(drop));
                }
                self.viewer.picker = Picker::Object { exclude };
            }
            Picker::Pen { smooth, mut points } => {
                let line: Vec<_> = points.iter().map(screen).chain(over.then_some(m)).collect();
                ui.d.polyline(&line, 1.5, ACCENT);
                for q in &points {
                    ui.dot(screen(q), BRIGHT, false);
                }
                let first = points.first().map(screen);
                let closing = first.is_some_and(|f| (f[0] - m[0]).hypot(f[1] - m[1]) < 10.0);
                let done = (res.clicked && closing) || ui.i.hit(Key::Enter);
                if done && points.len() > 2 {
                    let w = outlined(&points, smooth, image.w / image.h);
                    self.add_window(w);
                    return;
                }
                if res.clicked && !done {
                    points.push(at);
                }
                self.viewer.picker = Picker::Pen { smooth, points };
            }
            unfinished => {
                self.viewer.picker = if res.clicked {
                    Picker::None
                } else {
                    unfinished
                }
            }
        }
    }

    pub(crate) fn add_window(&mut self, w: Window) {
        self.act(move |a, s| {
            let Some(t) = a.target() else { return Ok(()) };
            s.edit_node(t, a.single(s)?, None, |c| c.windows.push(w))?;
            a.window = s.project().grade(t)?.graph.corrector(a.node)?.windows.len() - 1;
            Ok(())
        });
    }

    /// Code values under the mouse.
    fn readout(&mut self, ui: &mut Ui, s: &mut Session, image: Rect, at: [f32; 2]) {
        let v = &mut self.viewer;
        if v.pixels.is_none() {
            v.pixels = v.image.as_ref().and_then(|f| s.read(f).ok());
        }
        let Some(px) = &v.pixels else { return };
        let (x, y) = (
            (at[0] * px.width as f32) as u32,
            (at[1] * px.height as f32) as u32,
        );
        if x >= px.width || y >= px.height {
            return;
        }
        let c = px.at(x, y);
        let stops = (v.false_color() == Some(FalseColor::Exposure))
            .then(|| FalseColor::Exposure.measure([c[0], c[1], c[2]]));
        let b = rect(
            image.x.max(ui.d.clip_rect().x) + 8.0,
            image.y.max(ui.d.clip_rect().y) + 8.0,
            172.0,
            22.0,
        );
        ui.d.fill(b, 4.0, [0.0, 0.0, 0.0, 0.6]);
        let [red, green, blue] = match stops {
            Some(_) => FalseColor::Exposure.show([c[0], c[1], c[2]]).0,
            None => [c[0], c[1], c[2]].map(|v| v.clamp(0.0, 1.0)),
        };
        ui.d.fill(
            rect(b.x + 5.0, b.y + 5.0, 12.0, 12.0),
            2.0,
            [red, green, blue, 1.0],
        );
        if let Some(stops) = stops {
            let text = format!("{stops:+.1} stops");
            let room = rect(b.x + 24.0, b.y, b.w - 28.0, b.h);
            ui.d.text(room, &text, SMALL, BRIGHT, Align::Left);
            return;
        }
        for (i, color) in [RED, GREEN, BLUE].into_iter().enumerate() {
            let text = format!("{:.0}", c[i] * 1023.0);
            ui.d.text(
                rect(b.x + 24.0 + i as f32 * 48.0, b.y, 44.0, b.h),
                &text,
                SMALL,
                color,
                Align::Right,
            );
        }
    }

    /// Advance a running window track by one frame.
    pub(crate) fn track(&mut self, s: &mut Session) {
        let Some(t) = &mut self.tracking else { return };
        let [first, last] = span(s, t.target.clip);
        let from = self.frame;
        let to = if t.forward {
            from.checked_add(1).filter(|n| *n <= last)
        } else {
            from.checked_sub(1).filter(|n| *n >= first)
        };
        let Some(to) = to else {
            self.tracking = None;
            return;
        };
        // A window that started from another frame, or was moved by hand, starts anew.
        let mut step = || {
            let mut tracker = match t.tracker.take() {
                Some(tracker) => tracker,
                None => s.start_tracking(t.target, t.node, t.window, from, self.follows)?,
            };
            let found = s.track_step(&mut tracker, to, Some(&t.key))?;
            t.tracker = Some(tracker);
            Ok::<_, crispen::Error>(found)
        };
        match step() {
            Ok(true) => self.frame = to,
            Ok(false) => {
                self.tracking = None;
                self.say(format!("Tracking lost the content at frame {}", to + 1));
            }
            Err(e) => {
                self.tracking = None;
                self.say(e);
            }
        }
    }

    /// Measure some more of how a node's light drifts.
    fn meter(&mut self, s: &mut Session) {
        let Some(mut m) = self.metering.take() else {
            return;
        };
        let (limit, key) = (Duration::from_millis(30), Some(m.key.as_str()));
        match s.measure_light(m.target, m.node, m.like, &mut m.meter, limit, key) {
            Ok(a) if a.is_complete() => {
                self.say(format!("All frames have the light of frame {}", m.like + 1))
            }
            Ok(_) => self.metering = Some(m),
            Err(e) => self.say(e),
        }
    }

    /// Look at one more frame for dead pixels.
    fn search_dead_pixels(&mut self, s: &mut Session) {
        let Some(mut search) = self.searching.take() else {
            return;
        };
        let done = s.look_for_dead_pixels(&mut search);
        if done.is_ok() && !search.is_complete() {
            self.searching = Some(search);
            return;
        }
        match done.and_then(|_| s.cover_dead_pixels(&search)) {
            Ok(0) => self.say("No new dead pixels found"),
            Ok(1) => self.say("One dead pixel found and covered"),
            Ok(n) => self.say(format!("{n} dead pixels found and covered")),
            Err(e) => self.say(e),
        }
    }

    /// Measure some more of a clip's movement, or its light.
    pub(crate) fn steady(&mut self, s: &mut Session) {
        self.meter(s);
        self.search_dead_pixels(s);
        let Some((clip, key)) = self.steadying.clone() else {
            return;
        };
        // Short enough that the window keeps up.
        match s.analyze_movement(clip, Duration::from_millis(30), Some(&key)) {
            Ok(a) if a.is_complete() => self.steadying = None,
            Ok(_) => {}
            Err(e) => {
                self.steadying = None;
                self.say(e);
            }
        }
    }

    pub(crate) fn placement_hint() -> [(&'static str, NodePlacement); 6] {
        [
            ("Add serial node (Alt+S)", NodePlacement::After),
            ("Add node before", NodePlacement::Before),
            ("Add parallel node (Alt+P)", NodePlacement::Parallel),
            ("Add layer node (Alt+L)", NodePlacement::Layer),
            ("Add outside node (Alt+O)", NodePlacement::Outside),
            ("Add RGB splitter", NodePlacement::SplitterCombiner),
        ]
    }

    pub(crate) fn start_picking(&mut self, c: &Corrector) {
        self.viewer.picker = match self.viewer.picker {
            Picker::Key(_) => Picker::None,
            _ => Picker::Key(Vec::new()),
        };
        self.viewer.strokes = c.qualifier.mode == QualifierMode::ThreeD;
    }
}

/// `height`: of the picture on the screen.
fn outline(w: &Window, height: f32) -> Vec<[f32; 2]> {
    match &w.shape {
        WindowShape::Circle { .. } => (0..64)
            .map(|i| (i as f32 / 64.0 * std::f32::consts::TAU).sin_cos())
            .map(|(s, c)| [c, s])
            .collect(),
        WindowShape::Linear { .. } => vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        WindowShape::Polygon { points, .. } => points.clone(),
        WindowShape::Curve { points, .. } => curve_lines(points, w.size.map(|s| s * height)),
        WindowShape::Gradient { .. } => vec![[-3.0, 0.0], [3.0, 0.0]],
    }
}

/// Lines at a distance from a closed outline, outside where `away` is positive. Where
/// the outline is narrower than that, they come in several parts.
fn beside(outline: &[[f32; 2]], away: f32) -> Vec<Vec<[f32; 2]>> {
    const SPARE: f32 = 0.995;
    let n = outline.len();
    let sides = || (0..n).map(|i| (outline[i], outline[(i + 1) % n]));
    let area: f32 = sides().map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum();
    let out = away * area.signum();
    let step = away.abs() * 0.25;
    if n < 3 || step < 1e-4 {
        return Vec::new();
    }
    let normal = |(a, b): ([f32; 2], [f32; 2])| {
        let d = [b[0] - a[0], b[1] - a[1]];
        let long = d[0].hypot(d[1]);
        (long > 1e-6).then(|| (long, [d[1] / long, -d[0] / long]))
    };
    let mut line = Vec::new();
    let mut before = sides()
        .filter_map(normal)
        .next_back()
        .map_or([0.0; 2], |s| s.1);
    for (a, b) in sides() {
        let Some((long, across)) = normal((a, b)) else {
            continue;
        };
        // An arc around the corner, then along the side.
        let turn = (before[0] * across[1] - before[1] * across[0])
            .atan2(before[0] * across[0] + before[1] * across[1]);
        let parts = (turn.abs() / 0.2).ceil() as usize;
        for i in 0..parts {
            let (sn, cs) = (turn * i as f32 / parts as f32).sin_cos();
            let to = [
                before[0] * cs - before[1] * sn,
                before[0] * sn + before[1] * cs,
            ];
            line.push([a[0] + to[0] * out, a[1] + to[1] * out]);
        }
        let parts = (long / step).ceil().clamp(1.0, 64.0) as usize;
        for i in 0..=parts {
            let t = i as f32 / parts as f32;
            line.push([0, 1].map(|k| a[k] + (b[k] - a[k]) * t + across[k] * out));
        }
        before = across;
    }
    // Points that another side is nearer to lie in loops behind a corner.
    let free =
        |p: &[f32; 2]| sides().all(|(a, b)| segment_distance(*p, a, b) >= away.abs() * SPARE);
    let mut parts: Vec<Vec<[f32; 2]>> = Vec::new();
    for p in line.into_iter().filter(free) {
        let near = |q: &[f32; 2]| (p[0] - q[0]).hypot(p[1] - q[1]) < away.abs() * 1.5 + step;
        match parts.last_mut() {
            Some(part) if part.last().is_some_and(near) => part.push(p),
            _ => parts.push(vec![p]),
        }
    }
    // The first part goes on where the last one ends.
    if let (Some(first), Some(last)) = (parts.first().map(|p| p[0]), parts.last_mut()) {
        let end = last[last.len() - 1];
        if (first[0] - end[0]).hypot(first[1] - end[1]) < away.abs() * 1.5 + step {
            last.push(first);
        }
    }
    parts
}

/// A small sun at a place in the picture.
fn drag_sun(ui: &mut Ui, name: &str, image: Rect, place: &mut [f32; 2], range: [f32; 2]) {
    let at = [image.x + place[0] * image.w, image.y + place[1] * image.h];
    let hit = rect(at[0] - 10.0, at[1] - 10.0, 20.0, 20.0);
    let res = ui.interact(id(name), hit);
    if res.held {
        place[0] = (place[0] + res.drag[0] / image.w).clamp(range[0], range[1]);
        place[1] = (place[1] + res.drag[1] / image.h).clamp(range[0], range[1]);
    }
    if res.hover || res.held {
        ui.s.cursor = Cursor::Drag;
    }
    for i in 0..8 {
        let (sn, cs) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
        let ray = |r: f32| [at[0] + cs * r, at[1] + sn * r];
        ui.d.line(ray(9.0), ray(13.0), 1.5, WARN);
    }
    ui.dot(at, WARN, res.hover || res.held);
}

fn draw_window(ui: &mut Ui, w: &Window, frame: u32, image: Rect, on: bool) {
    let at = Placement::new(w, frame, image);
    if let WindowShape::Polygon {
        softness, inside, ..
    }
    | WindowShape::Curve {
        softness, inside, ..
    } = &w.shape
        && on
    {
        let line: Vec<_> = outline(w, image.h)
            .iter()
            .map(|p| [p[0] * w.size[0], p[1] * w.size[1]])
            .collect();
        for part in [softness * 0.5, -inside * 0.5]
            .into_iter()
            .flat_map(|away| beside(&line, away))
        {
            let part: Vec<_> = part
                .iter()
                .map(|p| at.screen([p[0] / w.size[0], p[1] / w.size[1]]))
                .collect();
            ui.d.polyline(&part, 3.0, [0.0, 0.0, 0.0, 0.35]);
            ui.d.polyline(&part, 1.4, alpha(BRIGHT, 0.4));
        }
    }
    let mut draw = |points: Vec<[f32; 2]>, color| {
        let mut line: Vec<_> = points.iter().map(|p| at.screen(*p)).collect();
        line.extend(line.first().copied());
        ui.d.polyline(&line, 3.0, [0.0, 0.0, 0.0, 0.35]);
        ui.d.polyline(&line, 1.4, color);
    };
    let color = if on { BRIGHT } else { DIM };
    let faint = alpha(color, 0.4);
    let grown = |edges: [f32; 4], sign: f32| {
        let [l, r, t, b] = edges;
        let x = |v: f32| sign * v * 0.5 / w.size[0];
        let y = |v: f32| sign * v * 0.5 / w.size[1];
        vec![
            [-1.0 - x(l), -1.0 - y(t)],
            [1.0 + x(r), -1.0 - y(t)],
            [1.0 + x(r), 1.0 + y(b)],
            [-1.0 - x(l), 1.0 + y(b)],
        ]
    };
    match &w.shape {
        WindowShape::Circle { softness } => {
            let k = softness * 0.5 / w.size[0].min(w.size[1]);
            for f in [1.0 + k, (1.0 - k).max(0.0)] {
                draw(
                    outline(w, image.h)
                        .iter()
                        .map(|p| [p[0] * f, p[1] * f])
                        .collect(),
                    faint,
                );
            }
        }
        WindowShape::Linear { softness } => [1.0, -1.0]
            .into_iter()
            .for_each(|s| draw(grown(*softness, s), faint)),
        WindowShape::Gradient { softness } => {
            let k = softness * 0.5 / w.size[1];
            [k, -k]
                .into_iter()
                .for_each(|v| draw(vec![[-3.0, v], [3.0, v]], faint));
        }
        _ => {}
    }
    draw(outline(w, image.h), color);
}

fn edit_window(ui: &mut Ui, w: &mut Window, frame: u32, image: Rect) {
    let at = Placement::new(w, frame, image);
    let mut handle = |name: &str, i: usize, p: [f32; 2], color| {
        let res = ui.interact(
            id(("window handle", name, i)),
            rect(p[0] - 8.0, p[1] - 8.0, 16.0, 16.0),
        );
        if res.hover || res.held {
            ui.s.cursor = Cursor::Move;
        }
        ui.dot(p, color, res.hover || res.held);
        let moved = (res.held && res.drag != [0.0; 2]).then_some(res.drag);
        (moved, res.right)
    };
    let mut remove = None;
    match &mut w.shape {
        WindowShape::Polygon { points, .. } => {
            for (i, p) in points.iter_mut().enumerate() {
                let (moved, right) = handle("point", i, at.screen(*p), BRIGHT);
                if let Some(d) = moved.map(|d| at.moved(*p, d)) {
                    *p = [p[0] + d[0], p[1] + d[1]];
                }
                remove = remove.or(right.then_some(i));
            }
        }
        WindowShape::Curve { points, .. } => {
            for (i, p) in points.iter_mut().enumerate() {
                for k in [2, 4] {
                    let tip = [p[0] + p[k], p[1] + p[k + 1]];
                    if let (Some(d), _) = handle("tangent", i * 2 + k / 4, at.screen(tip), DIM) {
                        let d = at.moved(tip, d);
                        // Both sides stay in line, so the outline stays smooth.
                        let other = 6 - k;
                        (p[k], p[k + 1]) = (p[k] + d[0], p[k + 1] + d[1]);
                        let ratio = p[other].hypot(p[other + 1]) / p[k].hypot(p[k + 1]).max(1e-4);
                        (p[other], p[other + 1]) = (-p[k] * ratio, -p[k + 1] * ratio);
                    }
                }
                let (moved, right) = handle("point", i, at.screen([p[0], p[1]]), BRIGHT);
                if let Some(d) = moved {
                    let d = at.moved([p[0], p[1]], d);
                    (p[0], p[1]) = (p[0] + d[0], p[1] + d[1]);
                }
                remove = remove.or(right.then_some(i));
            }
        }
        _ => {}
    }
    let gradient = matches!(w.shape, WindowShape::Gradient { .. });
    if !gradient {
        let drawn = matches!(
            w.shape,
            WindowShape::Polygon { .. } | WindowShape::Curve { .. }
        );
        let e = if drawn { 1.08 } else { 1.0 };
        for (i, (x, y)) in [(e, 0.0), (0.0, e), (e, e)].into_iter().enumerate() {
            if let (Some(d), _) = handle("size", i, at.screen([x, y]), ACCENT) {
                let d = at.moved([x, y], d);
                let grow = |v: f32| (1.0 + v).max(0.05);
                let (kx, ky) = match i {
                    0 => (grow(d[0]), 1.0),
                    1 => (1.0, grow(d[1])),
                    _ => (grow((d[0] + d[1]) * 0.5), grow((d[0] + d[1]) * 0.5)),
                };
                w.size = [
                    (w.size[0] * kx).clamp(0.002, 4.0),
                    (w.size[1] * ky).clamp(0.002, 4.0),
                ];
            }
        }
    }
    let top = at.screen([0.0, if gradient { 0.0 } else { -1.0 }]);
    let up = at.screen([0.0, -1.0]);
    let up = [up[0] - at.center[0], up[1] - at.center[1]];
    let turn = [0, 1].map(|k| top[k] + up[k] / up[0].hypot(up[1]).max(1e-3) * 26.0);
    ui.d.line(top, turn, 1.0, DIM);
    let mut handle = |name: &str, p: [f32; 2], color| {
        let res = ui.interact(
            id(("window handle", name)),
            rect(p[0] - 9.0, p[1] - 9.0, 18.0, 18.0),
        );
        ui.dot(p, color, res.hover || res.held);
        (res.held && res.drag != [0.0; 2]).then_some(res.drag)
    };
    if let Some(d) = handle("turn", turn, WARN) {
        let angle = |p: [f32; 2]| (p[1] - at.center[1]).atan2(p[0] - at.center[0]);
        let a = angle([turn[0] + d[0], turn[1] + d[1]]) - angle(turn);
        w.rotation = (w.rotation + a.to_degrees() + 540.0).rem_euclid(360.0) - 180.0;
    }
    if let Some(d) = handle("center", at.center, BRIGHT) {
        w.center = [w.center[0] + d[0] / image.w, w.center[1] + d[1] / image.h];
    }
    if let Some(i) = remove {
        w.remove_point(i);
        return;
    }
    // A click on a drawn line adds a point there.
    if let Some((i, t, p)) = on_line(&w.shape, &at, ui.i.mouse) {
        let res = ui.interact(id("add point"), rect(p[0] - 6.0, p[1] - 6.0, 12.0, 12.0));
        if res.hover {
            ui.dot(p, alpha(BRIGHT, 0.6), false);
        }
        if res.clicked {
            w.insert_point(i, t);
        }
    }
}

/// The place on a drawn outline that the mouse is on: after which point, how far to the
/// next, and where on the screen. Nothing close to a point, which can be dragged there.
fn on_line(shape: &WindowShape, at: &Placement, mouse: [f32; 2]) -> Option<(usize, f32, [f32; 2])> {
    const PARTS: usize = 48;
    let corners: Vec<[f32; 6]> = match shape {
        WindowShape::Polygon { points, .. } => {
            let flat = |p: &[f32; 2]| [p[0], p[1], 0.0, 0.0, 0.0, 0.0];
            points.iter().map(flat).collect()
        }
        WindowShape::Curve { points, .. } => points.clone(),
        _ => return None,
    };
    let gap = |p: [f32; 2]| (p[0] - mouse[0]).hypot(p[1] - mouse[1]);
    if corners.iter().any(|p| gap(at.screen([p[0], p[1]])) < 14.0) {
        return None;
    }
    let straight = matches!(shape, WindowShape::Polygon { .. });
    let mut best = (6.0, None);
    for (i, a) in corners.iter().enumerate() {
        let b = corners[(i + 1) % corners.len()];
        let place = |t: f32| {
            let u = 1.0 - t;
            let share = if straight {
                [u, 0.0, 0.0, t]
            } else {
                [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t]
            };
            at.screen([0, 1].map(|k| {
                share[0] * a[k]
                    + share[1] * (a[k] + a[k + 4])
                    + share[2] * (b[k] + b[k + 2])
                    + share[3] * b[k]
            }))
        };
        for s in 0..PARTS {
            let (t0, t1) = (s as f32 / PARTS as f32, (s + 1) as f32 / PARTS as f32);
            let (p, q) = (place(t0), place(t1));
            let d = [q[0] - p[0], q[1] - p[1]];
            let along = (mouse[0] - p[0]) * d[0] + (mouse[1] - p[1]) * d[1];
            let h = (along / (d[0] * d[0] + d[1] * d[1]).max(1e-6)).clamp(0.0, 1.0);
            let t = t0 + (t1 - t0) * h;
            let near = gap(place(t));
            if near < best.0 {
                best = (near, Some((i, t, place(t))));
            }
        }
    }
    best.1
}

/// Points that raise nothing yet but isolate a hue for dragging.
pub(crate) fn around(c: &mut Curve, hue: f32, neutral: f32) {
    for d in [-0.07, 0.0, 0.07] {
        let x = (hue + d).rem_euclid(1.0);
        c.points.retain(|p| (p[0] - x).abs() > 0.02);
        c.points.push([x, neutral]);
    }
    c.sort();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_lines_keep_their_distance_from_an_outline() {
        // An arrow head, whose notch and corners bend both ways, in either direction.
        let mut arrow = vec![[0.0, 0.0], [1.0, 0.8], [0.0, 1.6], [0.3, 0.8]];
        for _ in 0..2 {
            for away in [0.08, -0.08] {
                let parts = beside(&arrow, away);
                assert_eq!(parts.len(), 1);
                let line = &parts[0];
                let gap = |p: [f32; 2], q: [f32; 2]| (p[0] - q[0]).hypot(p[1] - q[1]);
                assert!(gap(line[0], line[line.len() - 1]) < 1e-6, "not closed");
                for p in line {
                    let near = (0..4)
                        .map(|i| segment_distance(*p, arrow[i], arrow[(i + 1) % 4]))
                        .fold(f32::MAX, f32::min);
                    assert!((near - 0.08).abs() < 1e-3, "{p:?}: {near}");
                }
                let wide = line.iter().fold(0.0f32, |m, p| m.max(p[0]));
                assert_eq!(wide > 1.0, away > 0.0);
            }
            arrow.reverse();
        }
        // Nothing is that far inside.
        assert!(beside(&arrow, -0.6).is_empty());
    }
}
