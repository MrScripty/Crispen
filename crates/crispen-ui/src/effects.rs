//! Nodes that run plug-ins or scripts, and a panel made from their parameters.

use crispen::Session;
use crispen::core::grade::{Effect, INPUT, ParamInfo, ParamKind};
use serde_json::{Value, json};

use crate::app::App;
use crate::gfx::{Align, Rect, rect};
use crate::theme::*;
use crate::ui::{Number, Ui, number};

const ROW: f32 = 28.0;

/// A slider's range, or for open-ended numbers how fast dragging changes them.
fn slider(p: &ParamInfo, neutral: f32) -> Number {
    let whole = p.kind == ParamKind::Integer;
    let [a, b] = p.range.map_or([-1e6, 1e6], |r| r.map(|v| v as f32));
    let n = number(a, b.max(a + 1e-6), neutral);
    let n = if p.range.is_some() {
        n.speed((b - a) / 300.0)
    } else {
        n.speed(0.1)
    };
    n.decimals(if whole || b - a > 500.0 { 0 } else { 2 })
}

fn numbers(v: &Value) -> Vec<f32> {
    let one = |v: &Value| v.as_f64().unwrap_or(0.0) as f32;
    v.as_array()
        .map_or_else(|| vec![one(v)], |a| a.iter().map(one).collect())
}

impl App {
    pub(crate) fn add_effect(&mut self, id: String) {
        self.act(move |a, s| {
            let Some(t) = a.target() else { return Ok(()) };
            let known = |n: u32| s.project().grade(t).is_ok_and(|g| g.graph.node(n).is_ok());
            if let Some(c) = a.compound(&s.project().grade(t)?.graph) {
                a.node = s.add_effect_behind_compound(t, c, &id)?;
                return Ok(());
            }
            let after = Some(a.node).filter(|n| *n != INPUT && known(*n));
            a.node = s.add_effect(t, after, &id)?;
            Ok(())
        });
    }

    pub(crate) fn effect_node(&mut self, ui: &mut Ui, s: &Session, r: Rect, effect: &Effect) {
        let mut r = r;
        let info = match s.effect_info(&effect.plugin) {
            Ok(i) => i,
            Err(e) => {
                ui.note(r.take_top(20.0), &e.to_string(), Align::Left);
                return;
            }
        };
        let (Some(t), node) = (self.target(), self.node) else {
            return;
        };
        let mut change: Option<(String, Value)> = None;
        let mut head = r.take_top(24.0);
        if ui.button(head.take_right(70.0), "Reset") {
            let all = info.params.iter().map(|p| (p.name.clone(), Value::Null));
            let patch = Value::Object(all.collect());
            self.act(move |_, s| s.set_params(t, node, &patch, None));
        }
        let script = effect.script().and_then(|n| Some((n, s.luts().script(n)?)));
        if let Some((name, script)) = script
            && script.sources.path.is_some()
        {
            head.take_right(6.0);
            if ui.button(head.take_right(70.0), "Reload") {
                let name = name.to_owned();
                self.act(move |a, s| {
                    s.reload_script(&name)?;
                    a.say(format!("Read {name} again"));
                    Ok(())
                });
            }
        }
        ui.d.text(head, &info.label, NORMAL, BRIGHT, Align::Left);
        r.take_top(6.0);

        let shown: Vec<_> = info
            .params
            .iter()
            .filter(|p| p.kind != ParamKind::Button)
            .collect();
        let half = shown.len().div_ceil(2);
        let offset = ui.scroll(("effect", node), r, half as f32 * ROW);
        ui.d.push_clip(r);
        for (i, p) in shown.iter().enumerate() {
            let column = r.column(i / half.max(1), 2, 24.0);
            let y = r.y + (i % half.max(1)) as f32 * ROW - offset;
            if y + ROW < r.y || y > r.bottom() {
                continue;
            }
            let mut row = rect(column.x, y, column.w - 6.0, ROW);
            let now = effect.params.get(&p.name).unwrap_or(&p.default);
            let path = p.name.clone();
            let mut set = |v: Value| change = Some((p.name.clone(), v));
            match p.kind {
                ParamKind::Group => {
                    ui.d.text(row, &p.label, NORMAL, DIM, Align::Left);
                    ui.d.fill(rect(row.x, row.bottom() - 4.0, row.w, 1.0), 0.0, LINE);
                }
                ParamKind::Boolean => {
                    let mut on = now.as_bool().unwrap_or(false);
                    if ui.check(row, &p.label, &mut on) {
                        set(on.into());
                    }
                }
                ParamKind::Integer | ParamKind::Number => {
                    let n = slider(p, numbers(&p.default)[0]);
                    let mut v = numbers(now)[0];
                    let moved = if p.range.is_some() {
                        ui.slider(row, &p.label, &path, &mut v, &n)
                    } else {
                        ui.field(row, &p.label, &path, &mut v, &n)
                    };
                    if moved && p.kind == ParamKind::Integer {
                        set(json!(v.round() as i64));
                    } else if moved {
                        set(json!(v));
                    }
                }
                ParamKind::Choice => {
                    ui.label(row.take_left(120.0), &p.label);
                    let current = match now {
                        Value::String(s) => p.options.iter().position(|o| o == s),
                        v => v.as_u64().map(|i| i as usize),
                    };
                    let name = current.and_then(|i| p.options.get(i));
                    let name = name.map_or("", |n| n.as_str());
                    let field = rect(row.x, row.y + 2.0, row.w, ROW - 4.0);
                    let options = || p.options.clone();
                    if let Some(i) = ui.dropdown(field, &path, name, options, current) {
                        set(json!(i));
                    }
                }
                ParamKind::Color | ParamKind::Vector => {
                    ui.label(row.take_left(120.0), &p.label);
                    let (mut v, d) = (numbers(now), numbers(&p.default));
                    let count = v.len();
                    let n = |i: usize| {
                        let n = number(-1e5, 1e5, d.get(i).copied().unwrap_or(0.0));
                        if p.kind == ParamKind::Color {
                            n.speed(0.005)
                        } else {
                            n.decimals(1)
                        }
                    };
                    let mut moved = false;
                    for (i, v) in v.iter_mut().enumerate() {
                        let c = row.column(i, count, 6.0);
                        let c = rect(c.x, c.y + 2.0, c.w, ROW - 4.0);
                        moved |= ui.value(c, &format!("{path}.{i}"), v, &n(i));
                    }
                    if moved {
                        set(json!(v));
                    }
                }
                ParamKind::Text => {
                    ui.label(row.take_left(120.0), &p.label);
                    let field = rect(row.x, row.y + 2.0, row.w, ROW - 4.0);
                    let text = now.as_str().unwrap_or("");
                    if let Some(t) = ui.text_field(field, (&path, node), text, Align::Left) {
                        set(t.into());
                    }
                }
                ParamKind::Button => {}
            }
        }
        ui.d.pop_clip();
        if let Some((name, value)) = change {
            let merge = App::merge_key(ui);
            let patch = json!({ name: value });
            self.act(move |a, s| s.set_params_at(t, node, &patch, a.frame, merge.as_deref()));
        }
    }
}
