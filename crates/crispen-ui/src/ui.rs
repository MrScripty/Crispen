//! A small immediate-mode toolkit: widgets are function calls that draw
//! themselves and report what the user did to them.

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::gfx::{Align, Color, Draw, Rect, rect};
use crate::theme::*;

pub type Id = u64;

pub fn id(key: impl Hash) -> Id {
    let mut h = DefaultHasher::new();
    key.hash(&mut h);
    h.finish()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Enter,
    Escape,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    Space,
    Tab,
    Char(char),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mods {
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
}

/// What happened since the last frame.
#[derive(Debug, Clone, Default)]
pub struct Input {
    pub mouse: [f32; 2],
    /// Left, right and middle button.
    pub down: [bool; 3],
    pub pressed: [bool; 3],
    pub released: [bool; 3],
    pub wheel: f32,
    /// Each with the modifiers held when it went down; by the time a frame is
    /// drawn they may have been let go.
    pub keys: Vec<(Key, Mods)>,
    pub text: String,
    pub mods: Mods,
    /// Seconds since start.
    pub time: f64,
}

impl Input {
    pub fn hit(&self, key: Key) -> bool {
        self.keys.iter().any(|(k, _)| *k == key)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cursor {
    #[default]
    Arrow,
    Hand,
    Drag,
    Text,
    Cross,
    Move,
}

struct Editing {
    id: Id,
    text: String,
    /// The next typed character replaces the text.
    fresh: bool,
    /// Its widget was drawn this frame.
    seen: bool,
}

struct Menu {
    id: Id,
    at: Rect,
    options: Vec<String>,
    current: Option<usize>,
    /// Opened this frame, so the click that opened it is not one elsewhere.
    fresh: bool,
}

/// Survives between frames.
#[derive(Default)]
pub struct State {
    active: Option<Id>,
    grab: [f32; 2],
    last_mouse: [f32; 2],
    pub(crate) moved: bool,
    /// Names the present mouse press, so edits made during it can be merged.
    pub press: u64,
    last_click: Option<(Id, f64)>,
    editing: Option<Editing>,
    menu: Option<Menu>,
    choice: Option<(Id, usize)>,
    scroll: HashMap<Id, f32>,
    /// How high the lists of [`Ui::list`] were when last drawn.
    lists: HashMap<Id, f32>,
    screen: [f32; 2],
    pub cursor: Cursor,
    /// Which part of a widget the mouse holds, such as a curve point.
    pub grabbed: usize,
    /// Parameters with keyframes, drawn in another color.
    pub animated: HashSet<String>,
    /// What was right-clicked.
    pub context: Option<Asked>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Response {
    pub hover: bool,
    pub pressed: bool,
    pub held: bool,
    pub clicked: bool,
    pub double: bool,
    pub right: bool,
    /// Mouse movement while held.
    pub drag: [f32; 2],
}

/// What was right-clicked.
#[derive(Debug, Clone)]
pub struct Asked {
    pub path: String,
    pub what: What,
}

#[derive(Debug, Clone, Copy)]
pub enum What {
    Number(Number),
    /// A color wheel, and how far it goes from its middle.
    Wheel(f32),
}

#[derive(Debug, Clone, Copy)]
pub struct Number {
    pub min: f32,
    pub max: f32,
    /// Change per pixel dragged.
    pub speed: f32,
    pub decimals: usize,
    pub neutral: f32,
}

pub const fn number(min: f32, max: f32, neutral: f32) -> Number {
    Number {
        min,
        max,
        speed: (max - min) / 600.0,
        decimals: 2,
        neutral,
    }
}

impl Number {
    pub const fn decimals(mut self, n: usize) -> Self {
        self.decimals = n;
        self
    }
    pub const fn speed(mut self, s: f32) -> Self {
        self.speed = s;
        self
    }
}

pub struct Ui<'a> {
    pub d: &'a mut Draw,
    pub i: &'a Input,
    pub s: &'a mut State,
}

impl Ui<'_> {
    /// The mouse belongs to an open menu.
    fn covered(&self) -> bool {
        self.s.menu.is_some() && !self.d.on_top
    }

    pub fn hovering(&self, r: Rect) -> bool {
        !self.covered() && r.contains(self.i.mouse) && self.d.clip_rect().contains(self.i.mouse)
    }

    /// Whether typed keys belong to a text field.
    pub fn typing(&self) -> bool {
        self.s.editing.is_some()
    }

    pub fn dragging(&self) -> bool {
        self.s.active.is_some()
    }

    pub fn interact(&mut self, id: Id, r: Rect) -> Response {
        let hover = self.hovering(r);
        let mut out = Response {
            hover,
            ..Default::default()
        };
        if hover && self.i.pressed[0] && self.s.active.is_none() {
            self.s.active = Some(id);
            self.s.moved = false;
            self.s.grab = self.i.mouse;
            out.pressed = true;
        }
        out.right = hover && self.i.pressed[1];
        if self.s.active == Some(id) {
            out.held = true;
            let [x, y] = self.i.mouse;
            out.drag = if out.pressed {
                [0.0; 2]
            } else {
                [x - self.s.last_mouse[0], y - self.s.last_mouse[1]]
            };
            if (x - self.s.grab[0]).hypot(y - self.s.grab[1]) > 3.0 {
                self.s.moved = true;
            }
            if self.i.released[0] {
                if hover && !self.s.moved {
                    out.clicked = true;
                    let again = self
                        .s
                        .last_click
                        .is_some_and(|(l, t)| l == id && self.i.time - t < 0.35);
                    out.double = again;
                    self.s.last_click = if again { None } else { Some((id, self.i.time)) };
                }
                self.s.active = None;
            }
        }
        out
    }

    pub fn begin(&mut self) {
        self.s.cursor = Cursor::Arrow;
        if self.i.pressed[0] {
            self.s.press += 1;
        }
    }

    /// Draw the open menu and settle state for the next frame.
    pub fn finish(&mut self) {
        self.s.choice = None;
        if let Some(m) = self.s.menu.take() {
            self.d.on_top = true;
            let wide = m
                .options
                .iter()
                .map(|o| self.d.text_width(o, NORMAL))
                .fold(m.at.w - 34.0, f32::max)
                + 34.0;
            let full = m.options.len() as f32 * ROW + 8.0;
            let [screen_w, screen_h] = self.s.screen;
            let below = screen_h - m.at.bottom() - 6.0;
            let above = m.at.y - 6.0;
            let height = full.min(below.max(above));
            let y = if full <= below || below >= above {
                m.at.bottom() + 2.0
            } else {
                m.at.y - height - 2.0
            };
            let x = m.at.x.min(screen_w - wide - 4.0).max(0.0);
            let r = rect(x, y, wide, height);
            self.d.fill(
                rect(r.x - 1.0, r.y - 1.0, r.w + 2.0, r.h + 4.0),
                6.0,
                [0.0, 0.0, 0.0, 0.45],
            );
            self.d.fill(r, 5.0, HEADER);
            self.d.stroke(r, 5.0, 1.0, LINE);
            let key = id(("menu scroll", m.id));
            let offset = {
                let limit = (full - height).max(0.0);
                let o = self.s.scroll.entry(key).or_insert(0.0);
                *o = (*o - self.i.wheel * 40.0).clamp(0.0, limit);
                *o
            };
            let mut keep = true;
            for (n, o) in m.options.iter().enumerate() {
                let row = rect(
                    r.x + 4.0,
                    r.y + 4.0 + n as f32 * ROW - offset,
                    r.w - 8.0,
                    ROW,
                );
                if row.y < r.y || row.bottom() > r.bottom() {
                    continue;
                }
                if row.contains(self.i.mouse) {
                    self.d.fill(row, 3.0, ACCENT_DARK);
                    if self.i.released[0] {
                        self.s.choice = Some((m.id, n));
                        keep = false;
                    }
                }
                if m.current == Some(n) {
                    self.d.disc([row.x + 9.0, row.center()[1]], 2.5, ACCENT);
                }
                self.d.text(
                    rect(row.x + 20.0, row.y, row.w - 20.0, row.h),
                    o,
                    NORMAL,
                    BRIGHT,
                    Align::Left,
                );
            }
            let away = !m.fresh && self.i.pressed.iter().any(|p| *p) && !r.contains(self.i.mouse);
            if keep && !away && !self.i.hit(Key::Escape) {
                self.s.menu = Some(Menu { fresh: false, ..m });
            } else {
                self.s.scroll.remove(&key);
            }
            self.d.on_top = false;
        }
        if !self.i.down[0] {
            self.s.active = None;
        }
        // A field that vanished, for example with its panel, stops editing.
        self.s.editing = self
            .s
            .editing
            .take()
            .filter(|e| e.seen)
            .map(|e| Editing { seen: false, ..e });
        self.s.last_mouse = self.i.mouse;
    }

    /// Menus stay inside this area.
    pub fn set_screen(&mut self, size: [f32; 2]) {
        self.s.screen = size;
    }

    // ── Widgets ─────────────────────────────────────────────────────────────

    pub fn label(&mut self, r: Rect, text: &str) {
        self.d.text(r, text, NORMAL, TEXT, Align::Left);
    }

    pub fn note(&mut self, r: Rect, text: &str, align: Align) {
        self.d.text(r, text, SMALL, DIM, align);
    }

    pub fn button(&mut self, r: Rect, text: &str) -> bool {
        self.button_if(r, text, true)
    }

    pub fn button_if(&mut self, r: Rect, text: &str, enabled: bool) -> bool {
        let res = self.interact(id(("button", text, r.x as i32, r.y as i32)), r);
        let fill = if enabled && res.held {
            ACCENT_DARK
        } else if enabled && res.hover {
            HOVER
        } else {
            FIELD
        };
        self.d.fill(r, 4.0, fill);
        self.d.text(
            r.inset(2.0),
            text,
            NORMAL,
            if enabled { TEXT } else { alpha(DIM, 0.6) },
            Align::Center,
        );
        enabled && res.clicked
    }

    /// A button that shows whether it is on.
    pub fn toggle(&mut self, r: Rect, text: &str, on: bool) -> bool {
        let res = self.interact(id(("toggle", text, r.x as i32, r.y as i32)), r);
        let fill = if on {
            ACCENT_DARK
        } else if res.hover {
            HOVER
        } else {
            FIELD
        };
        self.d.fill(r, 4.0, fill);
        self.d.text(
            r.inset(2.0),
            text,
            NORMAL,
            if on { BRIGHT } else { TEXT },
            Align::Center,
        );
        res.clicked
    }

    pub fn check(&mut self, r: Rect, text: &str, on: &mut bool) -> bool {
        let res = self.interact(id(("check", text, r.x as i32, r.y as i32)), r);
        let b = rect(r.x, r.y + (r.h - 14.0) * 0.5, 14.0, 14.0);
        self.d.fill(b, 3.0, if *on { ACCENT } else { FIELD });
        self.d
            .stroke(b, 3.0, 1.0, if res.hover { TEXT } else { LINE });
        if *on {
            self.d.polyline(
                &[
                    [b.x + 3.0, b.y + 7.5],
                    [b.x + 6.0, b.y + 10.5],
                    [b.x + 11.0, b.y + 4.0],
                ],
                1.8,
                BRIGHT,
            );
        }
        self.d.text(
            rect(r.x + 20.0, r.y, r.w - 20.0, r.h),
            text,
            NORMAL,
            TEXT,
            Align::Left,
        );
        if res.clicked {
            *on = !*on;
        }
        res.clicked
    }

    /// Tabs across the top of a panel. Returns a newly chosen tab.
    pub fn tabs(&mut self, r: Rect, names: &[&str], current: usize) -> Option<usize> {
        const MORE: f32 = 84.0;
        let wide: Vec<f32> = names
            .iter()
            .map(|name| self.d.text_width(name, NORMAL))
            .collect();
        // They move closer together before the last ones go into a menu.
        let text = wide.iter().sum::<f32>();
        let apart = ((r.w - text) / names.len().max(1) as f32).clamp(10.0, 20.0);
        let mut shown = names.len();
        if text + apart * names.len() as f32 > r.w + 0.5 {
            let mut right = MORE;
            let fits = |w: &&f32| {
                right += **w + apart;
                right <= r.w
            };
            shown = wide.iter().take_while(fits).count();
        }
        let mut x = r.x;
        let mut chosen = None;
        if shown < names.len() {
            let more = rect(r.right() - MORE, r.y + 2.0, MORE - 4.0, r.h - 4.0);
            let now = current.checked_sub(shown);
            let name = now.and_then(|i| names[shown..].get(i)).unwrap_or(&"More");
            let rest = || names[shown..].iter().map(|n| (*n).to_owned()).collect();
            let key = ("more tabs", r.x as i32, r.y as i32);
            chosen = self.dropdown(more, key, name, rest, now).map(|i| i + shown);
        }
        for (n, name) in names[..shown].iter().enumerate() {
            let w = wide[n] + apart;
            let t = rect(x, r.y, w, r.h);
            let res = self.interact(id(("tab", *name, r.x as i32, r.y as i32)), t);
            let color = if n == current {
                BRIGHT
            } else if res.hover {
                TEXT
            } else {
                DIM
            };
            self.d.text(t, name, NORMAL, color, Align::Center);
            if n == current {
                self.d.fill(
                    rect(t.x + 4.0, t.bottom() - 2.0, t.w - 8.0, 2.0),
                    1.0,
                    ACCENT,
                );
            }
            if res.clicked {
                chosen = Some(n);
            }
            x += w;
        }
        chosen
    }

    /// A field that opens a menu. Returns a newly chosen option.
    pub fn dropdown(
        &mut self,
        r: Rect,
        key: impl Hash,
        shown: &str,
        options: impl FnOnce() -> Vec<String>,
        current: Option<usize>,
    ) -> Option<usize> {
        let id = id(("dropdown", id(key)));
        let res = self.interact(id, r);
        self.d.fill(r, 4.0, if res.hover { HOVER } else { FIELD });
        self.d.text(
            rect(r.x + 8.0, r.y, r.w - 26.0, r.h),
            shown,
            NORMAL,
            TEXT,
            Align::Left,
        );
        let c = [r.right() - 12.0, r.center()[1]];
        self.d.polyline(
            &[
                [c[0] - 3.5, c[1] - 1.8],
                [c[0], c[1] + 1.8],
                [c[0] + 3.5, c[1] - 1.8],
            ],
            1.3,
            DIM,
        );
        if res.clicked {
            self.s.menu = Some(Menu {
                id,
                at: r,
                options: options(),
                current,
                fresh: true,
            });
        }
        self.s.choice.filter(|c| c.0 == id).map(|c| c.1)
    }

    /// Open a menu at the mouse; the choice arrives through [`Ui::chosen`].
    pub fn open_menu(&mut self, id: Id, options: &[&str]) {
        let [x, y] = self.i.mouse;
        let options = options.iter().map(|o| (*o).to_owned()).collect();
        self.s.menu = Some(Menu {
            id,
            at: rect(x, y, 150.0, 0.0),
            options,
            current: None,
            fresh: true,
        });
    }

    pub fn chosen(&self, id: Id) -> Option<usize> {
        self.s.choice.filter(|c| c.0 == id).map(|c| c.1)
    }

    /// Text entry. Returns the text once it is confirmed.
    pub fn text_field(
        &mut self,
        r: Rect,
        key: impl Hash,
        value: &str,
        align: Align,
    ) -> Option<String> {
        let id = id(("text", id(key)));
        let res = self.interact(id, r);
        if res.hover {
            self.s.cursor = Cursor::Text;
        }
        if res.clicked && self.s.editing.as_ref().is_none_or(|e| e.id != id) {
            self.s.editing = Some(Editing {
                id,
                text: value.to_owned(),
                fresh: true,
                seen: true,
            });
        }
        self.edit(id, r, res.hover, value, align)
    }

    fn edit(&mut self, id: Id, r: Rect, hover: bool, value: &str, align: Align) -> Option<String> {
        self.d.fill(r, 4.0, if hover { HOVER } else { FIELD });
        let inner = rect(r.x + 6.0, r.y, r.w - 12.0, r.h);
        let mine = self.s.editing.as_ref().is_some_and(|e| e.id == id);
        if !mine {
            self.d.text(inner, value, NORMAL, TEXT, align);
            return None;
        }
        let mut e = self.s.editing.take().expect("checked above");
        e.seen = true;
        let mut done = self.i.pressed[0] && !hover;
        let mut cancelled = false;
        for (k, _) in &self.i.keys {
            match k {
                Key::Backspace if e.fresh => e.text.clear(),
                Key::Backspace => {
                    e.text.pop();
                }
                Key::Delete => e.text.clear(),
                Key::Enter | Key::Tab => done = true,
                Key::Escape => cancelled = true,
                _ => continue,
            }
            e.fresh = false;
        }
        for c in self.i.text.chars().filter(|c| !c.is_control()) {
            if std::mem::take(&mut e.fresh) {
                e.text.clear();
            }
            e.text.push(c);
        }
        self.d.stroke(r, 4.0, 1.0, ACCENT);
        if e.fresh && !e.text.is_empty() {
            let w = self.d.text_width(&e.text, NORMAL).min(inner.w);
            self.d
                .fill(rect(inner.x, r.y + 3.0, w, r.h - 6.0), 2.0, ACCENT_DARK);
        }
        self.d.text(inner, &e.text, NORMAL, BRIGHT, Align::Left);
        let caret = (inner.x + self.d.text_width(&e.text, NORMAL) + 1.0).min(inner.right());
        self.d
            .fill(rect(caret, r.y + 4.0, 1.0, r.h - 8.0), 0.0, BRIGHT);
        if cancelled {
            return None;
        }
        if done {
            return Some(e.text);
        }
        self.s.editing = Some(e);
        None
    }

    /// A number: drag to change, click to type, double-click to reset. Shift
    /// makes dragging finer. `path` names the parameter for keyframing.
    pub fn value(&mut self, r: Rect, path: &str, v: &mut f32, n: &Number) -> bool {
        let id = id(("value", path));
        let before = *v;
        let shown = format!("{:.*}", n.decimals, *v);
        if self.s.editing.as_ref().is_some_and(|e| e.id == id) {
            let hover = self.hovering(r);
            if let Some(t) = self.edit(id, r, hover, &shown, Align::Center)
                && let Ok(x) = t.trim().replace(',', ".").parse::<f32>()
                && x.is_finite()
            {
                *v = x.clamp(n.min, n.max);
            }
            return *v != before;
        }
        let res = self.interact(id, r);
        if res.hover || res.held {
            self.s.cursor = Cursor::Drag;
        }
        if res.double {
            *v = n.neutral;
        } else if res.clicked {
            self.s.editing = Some(Editing {
                id,
                text: shown.clone(),
                fresh: true,
                seen: true,
            });
        } else if res.held && res.drag[0] != 0.0 {
            let fine = if self.i.mods.shift { 0.1 } else { 1.0 };
            *v = (*v + res.drag[0] * n.speed * fine).clamp(n.min, n.max);
        }
        if res.right {
            self.s.context = Some(Asked {
                path: path.to_owned(),
                what: What::Number(*n),
            });
        }
        self.d
            .fill(r, 4.0, if res.hover || res.held { HOVER } else { FIELD });
        let changed = (*v - n.neutral).abs() > 1e-6;
        let color = if self.s.animated.contains(path) {
            WARN
        } else if changed {
            BRIGHT
        } else {
            DIM
        };
        // Smaller and then shorter is better than a number with its end cut off.
        let room = r.inset(2.0);
        let mut text = format!("{:.*}", n.decimals, *v);
        let mut size = NORMAL;
        if self.d.text_width(&text, size) > room.w {
            size = SMALL;
            for digits in (0..n.decimals).rev() {
                if self.d.text_width(&text, size) <= room.w {
                    break;
                }
                text = format!("{:.*}", digits, *v);
            }
        }
        self.d.text(room, &text, size, color, Align::Center);
        *v != before
    }

    /// Label, number and a thin slider in one row.
    pub fn slider(&mut self, r: Rect, label: &str, path: &str, v: &mut f32, n: &Number) -> bool {
        let mut r = r;
        let field = r.take_right(58.0);
        let name = r.take_left((r.w * 0.42).min(110.0));
        self.d.text(name, label, NORMAL, TEXT, Align::Left);
        let mut changed = self.value(
            rect(field.x, field.y + 2.0, field.w, field.h - 4.0),
            path,
            v,
            n,
        );
        let track = rect(r.x + 6.0, r.y, r.w - 16.0, r.h);
        if track.w > 24.0 {
            changed |= self.track(track, path, v, n);
        }
        changed
    }

    /// Label and number without a slider.
    pub fn field(&mut self, r: Rect, label: &str, path: &str, v: &mut f32, n: &Number) -> bool {
        let mut r = r;
        // A narrow field keeps some room for its label.
        let value = r.take_right(54.0f32.min(r.w * 0.56));
        self.d.text(r, label, SMALL, TEXT, Align::Left);
        self.value(
            rect(value.x, value.y + 2.0, value.w, value.h - 4.0),
            path,
            v,
            n,
        )
    }

    /// A horizontal thumbwheel for relative changes.
    pub fn jog(&mut self, r: Rect, path: &str, v: &mut f32, n: &Number) -> bool {
        let before = *v;
        let res = self.interact(id(("jog", path)), r);
        if res.hover || res.held {
            self.s.cursor = Cursor::Drag;
        }
        if res.right {
            self.s.context = Some(Asked {
                path: path.to_owned(),
                what: What::Number(*n),
            });
        }
        if res.double {
            *v = n.neutral;
        } else if res.held {
            let fine = if self.i.mods.shift { 0.1 } else { 1.0 };
            *v = (*v + res.drag[0] * n.speed * fine).clamp(n.min, n.max);
        }
        self.d.gradient(r, 4.0, FIELD, PANEL);
        self.d.push_clip(r);
        let phase = ((*v - n.neutral) / n.speed).rem_euclid(9.0);
        let mut x = r.x + phase;
        while x < r.right() {
            // Ticks crowd toward the ends, as on a real wheel.
            let t = (x - r.x) / r.w * 2.0 - 1.0;
            let at = r.center()[0] + (t * 1.35).sin() / 1.35f32.sin() * r.w * 0.5;
            self.d.fill(
                rect(at, r.y + 3.0, 1.0, r.h - 6.0),
                0.0,
                alpha(TEXT, 0.55 * (1.0 - t * t) + 0.08),
            );
            x += 9.0;
        }
        self.d.pop_clip();
        if res.hover || res.held {
            self.d.stroke(r, 4.0, 1.0, LINE);
        }
        *v != before
    }

    /// A small circular arrow.
    pub fn reset(&mut self, c: [f32; 2], key: &str) -> bool {
        let r = rect(c[0] - 9.0, c[1] - 9.0, 18.0, 18.0);
        let res = self.interact(id(("reset", key)), r);
        let color = if res.hover { BRIGHT } else { DIM };
        let arc: Vec<[f32; 2]> = (0..=9)
            .map(|i| {
                let a = -0.6 - i as f32 / 9.0 * 4.9;
                [c[0] + a.cos() * 4.5, c[1] + a.sin() * 4.5]
            })
            .collect();
        self.d.polyline(&arc, 1.3, color);
        let tip = arc[0];
        self.d.polyline(
            &[
                [tip[0] - 4.2, tip[1] + 0.2],
                [tip[0] + 0.6, tip[1] + 0.2],
                [tip[0] + 0.6, tip[1] - 4.6],
            ],
            1.3,
            color,
        );
        res.clicked
    }

    fn track(&mut self, track: Rect, path: &str, v: &mut f32, n: &Number) -> bool {
        let before = *v;
        let res = self.interact(id(("track", path)), track);
        if res.double {
            *v = n.neutral;
        } else if res.held && (self.s.moved || res.pressed) {
            let at = ((self.i.mouse[0] - track.x) / track.w).clamp(0.0, 1.0);
            if self.s.moved {
                *v = n.min + at * (n.max - n.min);
            }
        }
        let place = |x: f32| track.x + ((x - n.min) / (n.max - n.min)).clamp(0.0, 1.0) * track.w;
        let y = track.center()[1];
        let (a, b) = (place(n.neutral), place(*v));
        self.d
            .fill(rect(track.x, y - 1.0, track.w, 2.0), 1.0, HOVER);
        self.d
            .fill(rect(a.min(b), y - 1.0, (a - b).abs(), 2.0), 1.0, TEXT);
        self.d.disc(
            [b, y],
            if res.hover || res.held { 6.0 } else { 5.0 },
            BRIGHT,
        );
        *v != before
    }

    /// Scroll `r` over content of the given height; returns the offset.
    pub fn scroll(&mut self, key: impl Hash, r: Rect, content: f32) -> f32 {
        let key = id(("scroll", id(key)));
        let limit = (content - r.h).max(0.0);
        let turn = if self.hovering(r) {
            self.i.wheel * 48.0
        } else {
            0.0
        };
        let o = self.s.scroll.entry(key).or_insert(0.0);
        *o = (*o - turn).clamp(0.0, limit);
        let o = *o;
        if limit > 0.0 {
            let h = (r.h * r.h / content).max(20.0);
            self.d.fill(
                rect(r.right() - 4.0, r.y + o / limit * (r.h - h), 3.0, h),
                1.5,
                HOVER,
            );
        }
        o
    }

    /// Room of at least a height for controls that do not adapt to less. What is beyond `r`
    /// is scrolled to. Take back the clip with `pop_clip` after them.
    pub fn room(&mut self, key: impl Hash, r: Rect, least: f32) -> Rect {
        if least <= r.h {
            self.d.push_clip(self.d.clip_rect());
            return r;
        }
        let offset = self.scroll(("room", id(key)), r, least);
        self.d.push_clip(r);
        rect(r.x, r.y - offset, r.w - 8.0, least)
    }

    /// A place without an end for controls below each other. What is beyond `r` is scrolled
    /// to. Call `end_list` with what they leave of it.
    pub fn list(&mut self, key: &str, r: Rect) -> Rect {
        const LONG: f32 = 1e5;
        let content = *self.s.lists.get(&id(("list", key))).unwrap_or(&0.0);
        let offset = self.scroll(("list", key), r, content);
        self.d.push_clip(r);
        let bar = if content > r.h { 8.0 } else { 0.0 };
        rect(r.x, r.y - offset, r.w - bar, LONG)
    }

    pub fn end_list(&mut self, key: &str, r: Rect, left: Rect) {
        self.d.pop_clip();
        let offset = self.s.scroll.get(&id(("scroll", id(("list", key)))));
        let content = left.y - r.y + offset.copied().unwrap_or(0.0);
        self.s.lists.insert(id(("list", key)), content);
    }

    /// Bring a part of what scrolls within `r` into view.
    pub fn scroll_to(&mut self, key: impl Hash, r: Rect, [start, end]: [f32; 2]) {
        let o = self.s.scroll.entry(id(("scroll", id(key)))).or_insert(0.0);
        *o = o.min(start).max(end - r.h);
    }

    pub fn panel(&mut self, r: Rect, title: &str) -> Rect {
        self.d.fill(r, 0.0, PANEL);
        let mut inner = r;
        let head = inner.take_top(28.0);
        self.d.fill(head, 0.0, HEADER);
        self.d.text(
            rect(head.x + 10.0, head.y, head.w - 20.0, head.h),
            title,
            NORMAL,
            TEXT,
            Align::Left,
        );
        inner
    }

    pub fn dot(&mut self, at: [f32; 2], color: Color, hot: bool) {
        self.d
            .disc(at, if hot { 6.0 } else { 4.5 }, [0.0, 0.0, 0.0, 0.7]);
        self.d.disc(at, if hot { 5.0 } else { 3.5 }, color);
    }
}
