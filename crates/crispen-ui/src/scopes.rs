//! Scopes and keyframes.

use crispen::core::color::{ColorSpace, Transfer};
use crispen::core::grade::Interpolation;
use crispen::core::scopes::chroma;
use crispen::gpu::ScopeData;
use crispen::{FrameOptions, MarkColor, Marker, Session};

use crate::app::{App, MARKERS, SURFACE, span};
use crate::gfx::{Align, Rect, rect};
use crate::theme::*;
use crate::ui::{Ui, id, number};

pub(crate) struct Panel {
    kinds: [usize; 4],
    /// 1, 2 or 4 at once.
    count: usize,
    gain: f32,
    pub measured: Option<(u64, u32, u32, u32, u32)>,
    pub data: Option<(ScopeData, [u32; 2])>,
}

impl Default for Panel {
    fn default() -> Self {
        Self {
            kinds: [1, 3, 4, 0],
            count: 1,
            gain: 0.0,
            measured: None,
            data: None,
        }
    }
}

const NAMES: [&str; 6] = [
    "Waveform RGB",
    "Parade",
    "Waveform luma",
    "Vectorscope",
    "Histogram",
    "Chromaticity",
];

impl App {
    pub(crate) fn info_panel(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let mut r = r;
        ui.d.fill(r, 0.0, PANEL);
        let head = r.take_top(28.0);
        ui.d.fill(head, 0.0, HEADER);
        if let Some(t) = ui.tabs(
            head,
            &["Scopes", "Keyframes", "Markers", "Surface"],
            self.info,
        ) {
            self.info = t;
        }
        if self.info == 0 {
            // Beside the tabs if they fit there.
            let mut row = if head.w > 440.0 {
                head
            } else {
                r.take_top(26.0)
            };
            let gain = row.take_right(96.0);
            ui.field(
                rect(gain.x, gain.y + 2.0, 90.0, 24.0),
                "Gain",
                "scope gain",
                &mut self.scopes.gain,
                &number(-4.0, 4.0, 0.0).decimals(1).speed(0.02),
            );
            for (i, n) in [4, 2, 1].into_iter().enumerate() {
                let b = row.take_right(26.0);
                if ui.toggle(
                    rect(b.x, b.y + 4.0, 22.0, 20.0),
                    ["4", "2", "1"][i],
                    self.scopes.count == n,
                ) {
                    self.scopes.count = n;
                }
            }
        }
        if self.info == SURFACE {
            return self.surface_panel(ui, r.inset(8.0));
        }
        if self.clip.is_none() {
            return;
        }
        match self.info {
            0 => self.scope_views(ui, s, r.inset(4.0)),
            MARKERS => self.markers(ui, s, r.inset(8.0)),
            _ => self.keyframes(ui, s, r.inset(8.0)),
        }
    }

    fn measure(&mut self, s: &mut Session) {
        let Some(clip) = self.clip else { return };
        let space = s.project().color.output.space;
        let size = self.viewer.finished().map_or([0, 0], |f| f.size());
        let key = (s.revision(), clip, self.frame, size[0], size[1]);
        // Without its effects, the picture says little.
        if self.scopes.measured == Some(key) || self.viewer.unfinished {
            return;
        }
        // The picture on screen will do if it is the finished one.
        let direct = self.stand_in(&s.project().color.output).is_none();
        let frame = match self.viewer.finished().filter(|_| direct) {
            Some(f) => Ok(f.clone()),
            None => {
                let mut o = FrameOptions::fit(1920, 1080);
                o.quick = true;
                let f = s.render(clip, self.frame, &o);
                if s.engine().unfinished() {
                    return;
                }
                f
            }
        };
        self.scopes.data = frame
            .ok()
            .and_then(|f| Some((s.engine().measure_on_gpu(&f, space)?, f.size())));
        self.scopes.measured = Some(key);
    }

    fn scope_views(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        self.measure(s);
        let n = self.scopes.count;
        let (columns, rows) = (if n > 1 { 2 } else { 1 }, if n > 2 { 2 } else { 1 });
        let space = s.project().color.output.space;
        for i in 0..n {
            let h = (r.h - 4.0 * (rows - 1) as f32) / rows as f32;
            let row = rect(r.x, r.y + (i / columns) as f32 * (h + 4.0), r.w, h);
            let mut cell = row.column(i % columns, columns, 4.0);
            let kind = self.scopes.kinds[i];
            let head = cell.take_top(24.0);
            let menu = rect(head.x, head.y, head.w.min(132.0), 20.0);
            if let Some(k) = ui.dropdown(
                menu,
                ("scope", i),
                NAMES[kind],
                || NAMES.map(str::to_owned).to_vec(),
                Some(kind),
            ) {
                self.scopes.kinds[i] = k;
            }
            self.scope_view(ui, cell, kind, space);
        }
    }

    fn scope_view(&self, ui: &mut Ui, r: Rect, kind: usize, space: ColorSpace) {
        ui.d.fill(r, 2.0, VIEWER);
        let square = matches!(kind, 3 | 5);
        let area = if square {
            let e = r.w.min(r.h) - 6.0;
            rect(r.center()[0] - e * 0.5, r.center()[1] - e * 0.5, e, e)
        } else {
            rect(r.x + 30.0, r.y + 6.0, r.w - 36.0, r.h - 12.0)
        };
        if self.scopes.data.is_some() {
            ui.d.scope(area, kind as u32, self.scopes.gain.exp2());
        }
        match kind {
            0..=2 => {
                for i in 0..=4 {
                    let v = i as f32 / 4.0;
                    let y = area.bottom() - v * area.h;
                    ui.d.fill(rect(area.x, y.round(), area.w, 1.0), 0.0, alpha(GRID, 0.13));
                    // Light levels say more than code values on a PQ output.
                    let label = if space.transfer == Transfer::Pq {
                        format!("{:.0}", [0.0, 5.0, 92.0, 983.0, 10000.0][i])
                    } else {
                        format!("{:.0}", v * 1023.0)
                    };
                    ui.d.text(
                        rect(r.x, y - 7.0, 27.0, 14.0),
                        &label,
                        9.5,
                        DIM,
                        Align::Right,
                    );
                }
            }
            3 => {
                let c = area.center();
                let k = 1.12 * area.w;
                ui.d.circle(c, area.w * 0.5, 1.0, alpha(GRID, 0.16));
                ui.d.line([c[0], area.y], [c[0], area.bottom()], 1.0, GRID);
                ui.d.line([area.x, c[1]], [area.right(), c[1]], 1.0, GRID);
                // Skin tones of any complexion fall along this line.
                let a = 123.0f32.to_radians();
                let e = area.w * 0.48;
                ui.d.line(
                    c,
                    [c[0] + a.cos() * e, c[1] - a.sin() * e],
                    1.0,
                    alpha(TEXT, 0.35),
                );
                let targets = [
                    ("R", [1.0, 0.0, 0.0]),
                    ("Mg", [1.0, 0.0, 1.0]),
                    ("B", [0.0, 0.0, 1.0]),
                    ("Cy", [0.0, 1.0, 1.0]),
                    ("G", [0.0, 1.0, 0.0]),
                    ("Yl", [1.0, 1.0, 0.0]),
                ];
                for (name, rgb) in targets {
                    let [cb, cr] = chroma(space.gamut.luma(), rgb).map(|v| v * 0.75);
                    let at = [c[0] + cb * k, c[1] - cr * k];
                    ui.d.stroke(rect(at[0] - 5.0, at[1] - 5.0, 10.0, 10.0), 1.0, 1.0, DIM);
                    ui.d.text(
                        rect(at[0] + 7.0, at[1] - 7.0, 20.0, 14.0),
                        name,
                        9.5,
                        DIM,
                        Align::Left,
                    );
                }
            }
            5 => {
                let at =
                    |x: f32, y: f32| [area.x + x / 0.9 * area.w, area.bottom() - y / 0.9 * area.h];
                for (p, color) in [
                    ([(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)], TEXT),
                    ([(0.68, 0.32), (0.265, 0.69), (0.15, 0.06)], DIM),
                    ([(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)], DIM),
                ] {
                    let [a, b, c] = p.map(|(x, y)| at(x, y));
                    ui.d.polyline(&[a, b, c, a], 1.0, alpha(color, 0.6));
                }
                ui.d.circle(at(0.3127, 0.3290), 3.0, 1.0, TEXT);
            }
            _ => {}
        }
    }

    /// The notes on frames of this clip.
    fn markers(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let mut r = r;
        let p = s.snapshot();
        let Some(c) = self.clip.and_then(|c| p.clip(c).ok()) else {
            return;
        };
        let row = r.take_top(26.0);
        let here = c.marker(self.frame).is_some();
        if ui.button_if(row.column(0, 2, 8.0), "Mark this frame (M)", !here) {
            self.mark();
        }
        if ui.button_if(row.column(1, 2, 8.0), "Remove this marker", here) {
            let frame = self.frame;
            self.change_clip(None, move |c| c.unmark(frame));
        }
        r.take_top(6.0);
        if c.markers.is_empty() {
            let text = "Markers keep notes on single frames of a clip.";
            return ui.note(r.take_top(20.0), text, Align::Left);
        }
        let offset = ui.scroll("markers", r, c.markers.len() as f32 * 26.0);
        ui.d.push_clip(r);
        for (i, m) in c.markers.iter().enumerate() {
            let mut row = rect(r.x, r.y + i as f32 * 26.0 - offset, r.w - 8.0, 26.0);
            if row.bottom() < r.y || row.y > r.bottom() {
                continue;
            }
            if m.frame == self.frame {
                ui.d.fill(row, 3.0, ACCENT_DARK);
            }
            let dot = row.take_left(26.0);
            let res = ui.interact(id(("marker color", m.frame)), dot);
            let size = if res.hover { 6.5 } else { 5.0 };
            ui.d.disc(dot.center(), size, mark(m.color));
            let changed = |color, note| Marker {
                frame: m.frame,
                color,
                note,
            };
            if res.clicked {
                let at = MarkColor::ALL.iter().position(|x| *x == m.color);
                let next = MarkColor::ALL[(at.unwrap_or(0) + 1) % MarkColor::ALL.len()];
                let new = changed(next, m.note.clone());
                self.change_clip(None, move |c| c.mark(new));
            }
            let number = row.take_left(62.0).inset(2.0);
            if ui.button(number, &(m.frame + 1).to_string()) {
                self.go(m.frame);
            }
            let field = rect(row.x + 4.0, row.y + 2.0, row.w - 4.0, 22.0);
            if let Some(note) = ui.text_field(field, ("note", m.frame), &m.note, Align::Left) {
                let new = changed(m.color, note);
                self.change_clip(None, move |c| c.mark(new));
            }
        }
        ui.d.pop_clip();
    }

    fn keyframes(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let mut r = r;
        let p = s.snapshot();
        let Some(t) = self.target() else { return };
        let Ok(g) = p.grade(t) else { return };
        let [first, last] = span(s, t.clip);
        let tracks: Vec<_> = g.animation.iter().filter(|a| a.node == self.node).collect();
        let posed: Vec<_> = g.graph.corrector(self.node).map_or_else(
            |_| Vec::new(),
            |c| {
                let windows = c.windows.iter().enumerate();
                windows.filter(|w| !w.1.poses.is_empty()).collect()
            },
        );
        if tracks.is_empty() && posed.is_empty() {
            ui.note(
                r.take_top(20.0),
                "Right-click any number in a tool to keyframe it.",
                Align::Left,
            );
            return;
        }
        let names = 150.0f32.min(r.w * 0.4);
        let lane = rect(r.x + names, r.y, r.w - names - 8.0, r.h);
        let length = (last - first) as f32;
        let x = |f: u32| lane.x + (f as f32 - first as f32) / length.max(1.0) * lane.w;
        let frame_at =
            |x: f32| first + (((x - lane.x) / lane.w).clamp(0.0, 1.0) * length).round() as u32;
        let ruler = r.take_top(18.0);
        let scrub = ui.interact(id("key ruler"), rect(lane.x, ruler.y, lane.w, ruler.h));
        ui.d.fill(rect(lane.x, ruler.y + 5.0, lane.w, 8.0), 2.0, FIELD);
        if scrub.held {
            self.go(frame_at(ui.i.mouse[0]));
        }
        let offset = ui.scroll("keys", r, (tracks.len() + posed.len()) as f32 * 24.0);
        ui.d.push_clip(r);
        for (row, (i, w)) in posed.iter().enumerate() {
            let y = r.y + (tracks.len() + row) as f32 * 24.0 - offset;
            let name = rect(r.x, y, names - 8.0, 24.0);
            let label = format!("window {} shape", i + 1);
            ui.d.text(name, &label, SMALL, TEXT, Align::Left);
            ui.d.fill(rect(lane.x, y + 12.0, lane.w, 1.0), 0.0, LINE);
            let shown = |f: &u32| (first..=last).contains(f);
            for frame in w.poses.iter().map(|p| p.frame).filter(shown) {
                let c = [x(frame), y + 12.0];
                let res = ui.interact(
                    id(("pose", i, frame)),
                    rect(c[0] - 7.0, y + 4.0, 14.0, 16.0),
                );
                ui.dot(c, BRIGHT, res.hover || frame == self.frame);
                if res.clicked {
                    self.go(frame);
                }
                let menu = id(("pose menu", i, frame));
                if res.right {
                    ui.open_menu(menu, &["Remove"]);
                }
                if ui.chosen(menu).is_some() {
                    let (node, i) = (self.node, *i);
                    self.act(move |_, s| s.remove_window_pose(t, node, i, Some(frame)));
                }
            }
        }
        for (row, a) in tracks.iter().enumerate() {
            let y = r.y + row as f32 * 24.0 - offset;
            let label = a.path.replace(['.', '_'], " ");
            ui.d.text(
                rect(r.x, y, names - 8.0, 24.0),
                &label,
                SMALL,
                TEXT,
                Align::Left,
            );
            ui.d.fill(rect(lane.x, y + 12.0, lane.w, 1.0), 0.0, LINE);
            for key in a.keys.iter().filter(|k| (first..=last).contains(&k.frame)) {
                let c = [x(key.frame), y + 12.0];
                let res = ui.interact(
                    id(("key", &a.path, key.frame)),
                    rect(c[0] - 7.0, y + 4.0, 14.0, 16.0),
                );
                let color = match key.interpolation {
                    Interpolation::Smooth => WARN,
                    Interpolation::Linear => BRIGHT,
                    Interpolation::Hold => RED,
                };
                ui.dot(c, color, res.hover || key.frame == self.frame);
                if res.clicked {
                    self.go(key.frame);
                }
                let menu = id(("key menu", &a.path, key.frame));
                if res.right {
                    ui.open_menu(menu, &["Smooth", "Linear", "Hold", "Remove"]);
                }
                if let Some(i) = ui.chosen(menu) {
                    let (path, node, frame, value) =
                        (a.path.clone(), self.node, key.frame, key.value);
                    self.act(move |_, s| match i {
                        3 => s.remove_keyframe(t, node, &path, Some(frame)),
                        _ => {
                            let how = [
                                Interpolation::Smooth,
                                Interpolation::Linear,
                                Interpolation::Hold,
                            ][i];
                            s.set_keyframe(t, node, &path, frame, Some(value), how)
                        }
                    });
                }
            }
        }
        ui.d.pop_clip();
        ui.d.fill(
            rect(x(self.frame), ruler.y, 1.0, r.bottom() - ruler.y),
            0.0,
            ACCENT,
        );
    }
}
