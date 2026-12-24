//! Editors for curves, the color warper and qualifier bands.

use crispen::core::grade::curve::{Curve, Domain};
use crispen::core::grade::{
    AxisPoint, AxisWarp, Band, ColorWarper, MAX_PINS, Qualifier, WarpPin, WarpPoint,
};

use crate::gfx::{Color, Rect, rect};
use crate::theme::*;
use crate::ui::{Cursor, Number, Ui, id, number};

pub struct Axis {
    pub domain: Domain,
    pub low: f32,
    pub high: f32,
    /// Neutral output for input x.
    pub neutral: fn(f32) -> f32,
}

pub const IDENTITY: Axis = Axis {
    domain: Domain::Straight,
    low: 0.0,
    high: 1.0,
    neutral: |x| x,
};

/// Click to add or drag a point; right-click removes it.
pub fn curve(ui: &mut Ui, r: Rect, key: &str, c: &mut Curve, axis: &Axis, color: Color) {
    let Axis {
        domain,
        low,
        high,
        neutral,
    } = *axis;
    let to = |p: [f32; 2]| {
        [
            r.x + p[0] * r.w,
            r.bottom() - (p[1] - low) / (high - low) * r.h,
        ]
    };
    for i in 1..4 {
        let f = i as f32 / 4.0;
        ui.d.fill(rect(r.x + r.w * f, r.y, 1.0, r.h), 0.0, GRID);
        ui.d.fill(rect(r.x, r.y + r.h * f, r.w, 1.0), 0.0, GRID);
    }
    ui.d.stroke(r, 0.0, 1.0, LINE);
    let res = ui.interact(id(("curve", key)), r.inset(-6.0));
    let m = ui.i.mouse;
    let distance = |p: &[f32; 2]| (to(*p)[0] - m[0]).hypot(to(*p)[1] - m[1]);
    let near = c
        .points
        .iter()
        .map(distance)
        .enumerate()
        .filter(|d| d.1 < 11.0)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|d| d.0);
    let at = [
        ((m[0] - r.x) / r.w).clamp(0.0, 1.0),
        (low + (r.bottom() - m[1]) / r.h * (high - low)).clamp(low, high),
    ];
    if res.right {
        if let Some(i) = near {
            c.points.remove(i);
            if c.is_neutral(neutral) {
                c.points.clear();
            }
        }
    } else if res.pressed {
        ui.s.grabbed = near.unwrap_or_else(|| {
            if c.is_empty() {
                // Anchors keep the rest of the curve where it is.
                let anchors: &[f32] = match domain {
                    Domain::Open | Domain::Straight => &[0.0, 1.0],
                    Domain::Periodic => &[0.0, 1.0 / 6.0, 2.0 / 6.0, 0.5, 4.0 / 6.0, 5.0 / 6.0],
                };
                c.points = anchors.iter().map(|x| [*x, neutral(*x)]).collect();
            }
            let taken = c.points.iter().position(|p| (p[0] - at[0]).abs() < 0.012);
            taken.unwrap_or_else(|| {
                let i = c.points.partition_point(|p| p[0] < at[0]);
                c.points.insert(i, at);
                i
            })
        });
    } else if res.held && res.drag != [0.0; 2] && ui.s.grabbed < c.points.len() {
        let i = ui.s.grabbed;
        let left = if i == 0 {
            0.0
        } else {
            c.points[i - 1][0] + 0.004
        };
        let right = c.points.get(i + 1).map_or(1.0, |p| p[0] - 0.004);
        c.points[i] = [at[0].clamp(left, right.max(left)), at[1]];
    }
    if res.hover {
        ui.s.cursor = Cursor::Cross;
    }
    let n = (r.w / 2.0) as usize + 1;
    let y = if c.is_empty() {
        (0..n).map(|i| neutral(i as f32 / (n - 1) as f32)).collect()
    } else {
        c.sample(n, domain)
    };
    let line: Vec<_> = y
        .iter()
        .enumerate()
        .map(|(i, v)| to([i as f32 / (n - 1) as f32, v.clamp(low, high)]))
        .collect();
    ui.d.polyline(&line, 1.6, color);
    for (i, p) in c.points.iter().enumerate() {
        ui.dot(
            to(*p),
            BRIGHT,
            near == Some(i) || (res.held && ui.s.grabbed == i),
        );
    }
}

/// Drag the vertices of a hue/saturation mesh. Returns the last one touched.
pub fn warper(ui: &mut Ui, r: Rect, w: &mut ColorWarper, selected: &mut Option<(u32, u32)>) {
    let radius = r.w.min(r.h) * 0.5;
    let c = r.center();
    ui.d.warp_plane(rect(
        c[0] - radius,
        c[1] - radius,
        radius * 2.0,
        radius * 2.0,
    ));
    let (hs, ss) = (w.hue_steps, w.sat_steps);
    let place = |w: &ColorWarper, h: u32, s: u32| {
        let a = h as f32 / hs as f32 * std::f32::consts::TAU;
        let d = s as f32 / ss as f32;
        let p = w.points.iter().find(|p| p.hue == h % hs && p.sat == s);
        let (dx, dy) = p.map_or((0.0, 0.0), |p| (p.dx, p.dy));
        [
            c[0] + (a.cos() * d + dx) * radius,
            c[1] - (a.sin() * d + dy) * radius,
        ]
    };
    let mesh = [0.0, 0.0, 0.0, 0.38];
    for h in 0..hs {
        for s in 1..=ss {
            let p = place(w, h, s);
            ui.d.line(if s == 1 { c } else { place(w, h, s - 1) }, p, 1.0, mesh);
            ui.d.line(p, place(w, h + 1, s), 1.0, mesh);
        }
    }
    for h in 0..hs {
        for s in 1..=ss {
            let p = place(w, h, s);
            let res = ui.interact(id(("warp", h, s)), rect(p[0] - 7.0, p[1] - 7.0, 14.0, 14.0));
            if res.right {
                w.points.retain(|q| (q.hue, q.sat) != (h, s));
            }
            if res.pressed {
                *selected = Some((h, s));
            }
            if res.held && res.drag != [0.0; 2] {
                let q = warp_point(w, h, s);
                q.dx += res.drag[0] / radius;
                q.dy -= res.drag[1] / radius;
            }
            let moved = w.points.iter().any(|q| (q.hue, q.sat) == (h, s));
            let color = if *selected == Some((h, s)) {
                ACCENT
            } else if moved {
                WARN
            } else {
                [1.0, 1.0, 1.0, 0.8]
            };
            ui.d.disc(
                p,
                if res.hover || res.held {
                    5.0
                } else if moved {
                    4.0
                } else {
                    2.2
                },
                color,
            );
        }
    }
}

/// Pin a color of the plane, if there is room for another pin.
pub fn add_pin(w: &mut ColorWarper, [x, y]: [f32; 2]) -> Option<usize> {
    if w.pins.len() >= MAX_PINS {
        return None;
    }
    w.pins.push(WarpPin {
        x,
        y,
        ..WarpPin::default()
    });
    Some(w.pins.len() - 1)
}

/// Click to pin a color, drag it where it should go. Dragging the place it came
/// from moves the whole pin, a right click removes it.
pub fn pins(ui: &mut Ui, r: Rect, w: &mut ColorWarper, selected: &mut usize) {
    let radius = r.w.min(r.h) * 0.5;
    let c = r.center();
    let plane = rect(c[0] - radius, c[1] - radius, radius * 2.0, radius * 2.0);
    ui.d.warp_plane(plane);
    let to = |x: f32, y: f32| [c[0] + x * radius, c[1] - y * radius];
    let ends = |p: &WarpPin| [to(p.x + p.dx, p.y + p.dy), to(p.x, p.y)];
    let m = ui.i.mouse;
    let near = {
        let away = |p: [f32; 2]| (p[0] - m[0]).hypot(p[1] - m[1]);
        let all = w.pins.iter().enumerate();
        all.flat_map(|(i, p)| [0, 1].map(|end| (i * 2 + end, away(ends(p)[end]))))
            .filter(|(_, d)| *d < 9.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(handle, _)| handle)
    };
    let res = ui.interact(id("warper pins"), plane);
    if res.right
        && let Some(handle) = near
    {
        w.pins.remove(handle / 2);
        *selected = 0;
    }
    if res.pressed {
        let there = [(m[0] - c[0]) / radius, (c[1] - m[1]) / radius];
        let added = || add_pin(w, there).map(|i| i * 2);
        ui.s.grabbed = near.or_else(added).unwrap_or(usize::MAX);
        if ui.s.grabbed != usize::MAX {
            *selected = ui.s.grabbed / 2;
        }
    }
    if res.held
        && res.drag != [0.0; 2]
        && let Some(p) = w.pins.get_mut(ui.s.grabbed / 2)
    {
        let (x, y) = (res.drag[0] / radius, -res.drag[1] / radius);
        if ui.s.grabbed.is_multiple_of(2) {
            (p.dx, p.dy) = (p.dx + x, p.dy + y);
        } else {
            (p.x, p.y) = (p.x + x, p.y + y);
        }
    }
    for (i, p) in w.pins.iter().enumerate() {
        let [target, from] = ends(p);
        let color = if i == *selected { ACCENT } else { BRIGHT };
        if i == *selected {
            ui.d.circle(from, p.range * radius, 1.0, [1.0, 1.0, 1.0, 0.5]);
        }
        ui.d.line(from, target, 1.5, color);
        ui.d.circle(from, 4.0, 1.5, color);
        ui.d.disc(target, 4.5, color);
    }
}

/// Drag the vertices of a chroma/luma grid. Right-click puts one back.
pub fn axis_warper(ui: &mut Ui, r: Rect, w: &mut AxisWarp, which: usize) {
    let (columns, rows) = (AxisWarp::COLUMNS, AxisWarp::ROWS);
    // A hint of the colors; the picture shows the real ones.
    let (nx, ny) = (24, 14);
    let turn = w.axis.to_radians();
    for i in 0..nx {
        for j in 0..ny {
            let c = (i as f32 + 0.5) / nx as f32 * 2.0 - 1.0;
            let y = 1.0 - (j as f32 + 0.5) / ny as f32;
            let (a, b) = (c * turn.cos(), c * turn.sin());
            let k = 0.55 * (y * (1.0 - y)).sqrt();
            let color = [y + k * a, y - k * (0.5 * a + 0.1 * b), y - k * b];
            let cell = rect(
                r.x + i as f32 * r.w / nx as f32,
                r.y + j as f32 * r.h / ny as f32,
                r.w / nx as f32 + 0.5,
                r.h / ny as f32 + 0.5,
            );
            let [x, y, z] = color.map(|v| v.clamp(0.0, 1.0) * 0.8);
            ui.d.fill(cell, 0.0, [x, y, z, 1.0]);
        }
    }
    let place = |w: &AxisWarp, c: u32, l: u32| {
        let p = w.points.iter().find(|p| (p.chroma, p.luma) == (c, l));
        let (dx, dy) = p.map_or((0.0, 0.0), |p| (p.dx, p.dy));
        let x = c as f32 / (columns - 1) as f32 + dx * 0.5;
        let y = l as f32 / (rows - 1) as f32 + dy;
        [
            r.x + x.clamp(0.0, 1.0) * r.w,
            r.bottom() - y.clamp(0.0, 1.0) * r.h,
        ]
    };
    let mesh = [0.0, 0.0, 0.0, 0.38];
    for c in 0..columns {
        for l in 0..rows {
            let p = place(w, c, l);
            if c + 1 < columns {
                ui.d.line(p, place(w, c + 1, l), 1.0, mesh);
            }
            if l + 1 < rows {
                ui.d.line(p, place(w, c, l + 1), 1.0, mesh);
            }
        }
    }
    for c in 0..columns {
        for l in 0..rows {
            let p = place(w, c, l);
            let at = |q: &AxisPoint| (q.chroma, q.luma) == (c, l);
            let hit = rect(p[0] - 7.0, p[1] - 7.0, 14.0, 14.0);
            let res = ui.interact(id(("axis warp", which, c, l)), hit);
            if res.right {
                w.points.retain(|q| !at(q));
            }
            if res.held && res.drag != [0.0; 2] {
                let i = w.points.iter().position(at).unwrap_or_else(|| {
                    w.points.push(AxisPoint {
                        chroma: c,
                        luma: l,
                        dx: 0.0,
                        dy: 0.0,
                    });
                    w.points.len() - 1
                });
                w.points[i].dx += res.drag[0] / r.w * 2.0;
                w.points[i].dy -= res.drag[1] / r.h;
            }
            let moved = w.points.iter().any(at);
            let (size, color) = match (res.hover || res.held, moved) {
                (true, _) => (5.0, ACCENT),
                (_, true) => (4.0, WARN),
                _ => (2.2, [1.0, 1.0, 1.0, 0.8]),
            };
            ui.d.disc(p, size, color);
        }
    }
}

pub fn warp_point(w: &mut ColorWarper, hue: u32, sat: u32) -> &mut WarpPoint {
    let i = w
        .points
        .iter()
        .position(|q| (q.hue, q.sat) == (hue, sat))
        .unwrap_or_else(|| {
            w.points.push(WarpPoint {
                hue,
                sat,
                dx: 0.0,
                dy: 0.0,
                lum: 0.0,
            });
            w.points.len() - 1
        });
    &mut w.points[i]
}

const UNIT: Number = number(0.0, 1.0, 0.0).decimals(3).speed(0.002);
const UNIT_HIGH: Number = number(0.0, 1.0, 1.0).decimals(3).speed(0.002);

/// The selected part of a strip and its soft edges.
fn shade(ui: &mut Ui, r: Rect, b: &Band) {
    let x = |v: f32| r.x + v.clamp(0.0, 1.0) * r.w;
    let dark = [0.0, 0.0, 0.0, 0.72];
    // An open side has no edge.
    let low = if b.low > 0.0 { b.low_soft * 0.5 } else { 0.0 };
    let high = if b.high < 1.0 { b.high_soft * 0.5 } else { 0.0 };
    let (left, right) = (x(b.low - low), x(b.high + high));
    ui.d.fill(rect(r.x, r.y, left - r.x, r.h), 0.0, dark);
    ui.d.fill(rect(right, r.y, r.right() - right, r.h), 0.0, dark);
    let top = [x(b.low + low), x(b.high - high)];
    ui.d.line([left, r.bottom()], [top[0], r.y], 1.2, BRIGHT);
    ui.d.line([top[1], r.y], [right, r.bottom()], 1.2, BRIGHT);
    if top[1] > top[0] {
        ui.d.line([top[0], r.y + 0.5], [top[1], r.y + 0.5], 1.2, BRIGHT);
    }
}

pub fn band(ui: &mut Ui, r: Rect, label: &str, path: &str, b: &mut Band, color: Color) {
    let mut r = r;
    let name = r.take_top(18.0);
    ui.d.text(name, label, SMALL, TEXT, crate::gfx::Align::Left);
    if ui.reset([name.right() - 8.0, name.center()[1]], path) {
        *b = Band::default();
    }
    let strip = r.take_top(18.0);
    ui.d.ramp(strip, 2.0, color);
    let res = ui.interact(id(("band", path)), strip);
    if res.pressed {
        let at = (ui.i.mouse[0] - strip.x) / strip.w;
        ui.s.grabbed = usize::from((at - b.high).abs() < (at - b.low).abs());
    } else if res.held {
        let d = res.drag[0] / strip.w;
        if ui.s.grabbed == 0 {
            b.low = (b.low + d).clamp(0.0, b.high);
        } else {
            b.high = (b.high + d).clamp(b.low, 1.0);
        }
    }
    shade(ui, strip, b);
    let row = r.take_top(24.0);
    let mut cell = |i, label, name: &str, v: &mut f32, n| {
        ui.field(
            row.column(i, 4, 10.0),
            label,
            &format!("{path}.{name}"),
            v,
            n,
        );
    };
    cell(0, "Low", "low", &mut b.low, &UNIT);
    cell(1, "Soft", "low_soft", &mut b.low_soft, &UNIT);
    cell(2, "High", "high", &mut b.high, &UNIT_HIGH);
    cell(3, "Soft", "high_soft", &mut b.high_soft, &UNIT);
}

pub fn hue_band(ui: &mut Ui, r: Rect, q: &mut Qualifier) {
    let mut r = r;
    let name = r.take_top(18.0);
    ui.d.text(name, "Hue", SMALL, TEXT, crate::gfx::Align::Left);
    if ui.reset([name.right() - 8.0, name.center()[1]], "qualifier hue") {
        let d = Qualifier::default();
        (q.hue_center, q.hue_width) = (d.hue_center, d.hue_width);
        (q.hue_soft, q.hue_symmetry) = (d.hue_soft, d.hue_symmetry);
    }
    let strip = r.take_top(18.0);
    ui.d.key_hue_strip(strip, 2.0);
    let res = ui.interact(id("hue band"), strip);
    if res.held {
        q.hue_center = (q.hue_center + res.drag[0] / strip.w).rem_euclid(1.0);
    }
    if q.hue_width < 1.0 {
        // The band can straddle the ends, so it is drawn for each turn.
        ui.d.push_clip(strip);
        let x = |v: f32| strip.x + v * strip.w;
        let [low, high] = q
            .hue_edges()
            .map(|(at, soft)| [at - soft * 0.5, at + soft * 0.5]);
        let outside = 1.0 - low[1] - high[1];
        for turn in -1..=1 {
            let c = q.hue_center + turn as f32;
            if outside > 0.0 {
                ui.d.fill(
                    rect(x(c + high[1]), strip.y, outside * strip.w, strip.h),
                    0.0,
                    [0.0, 0.0, 0.0, 0.72],
                );
            }
            ui.d.line(
                [x(c - low[1]), strip.bottom()],
                [x(c - low[0]), strip.y],
                1.2,
                BRIGHT,
            );
            ui.d.line(
                [x(c + high[0]), strip.y],
                [x(c + high[1]), strip.bottom()],
                1.2,
                BRIGHT,
            );
        }
        ui.d.pop_clip();
    }
    let row = r.take_top(24.0);
    let middle = number(0.0, 1.0, 0.5).decimals(3).speed(0.002);
    for (i, (label, path, v, n)) in [
        ("Center", "qualifier.hue_center", &mut q.hue_center, &UNIT),
        ("Width", "qualifier.hue_width", &mut q.hue_width, &UNIT_HIGH),
        ("Soft", "qualifier.hue_soft", &mut q.hue_soft, &UNIT),
        (
            "Sym",
            "qualifier.hue_symmetry",
            &mut q.hue_symmetry,
            &middle,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        ui.field(row.column(i, 4, 10.0), label, path, v, n);
    }
}
