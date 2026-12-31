//! The node graph.

use std::hash::{DefaultHasher, Hash, Hasher};

use crispen::Scope;
use crispen::core::grade::animate::at_frame;
use crispen::core::grade::{
    BlendMode, CompoundId, Corrector, GraphError, INPUT, Node, NodeGraph, NodeId, NodeKind, SCRIPT,
};
use crispen::{NodePlacement, Session, Target};

use crate::app::{App, Ask};
use crate::gfx::{Align, Rect, rect};
use crate::theme::*;
use crate::thumbs::Subject;
use crate::ui::{Key, Ui, id};

#[derive(Default)]
pub(crate) struct Canvas {
    pan: [f32; 2],
    /// Added to a scale of 1.
    zoom: f32,
    /// The output being dragged, and whether it is the key.
    link: Option<(NodeId, bool)>,
    /// Nodes picked to do something with all of them.
    picked: Vec<NodeId>,
    /// Compounds that show their nodes.
    open: Vec<(Target, CompoundId)>,
}

const SIZE: [f32; 2] = [104.0, 80.0];
const KEY_COLOR: [f32; 4] = BLUE;

/// The graph as it is drawn: each closed compound is one node, known by the node that
/// its image comes from.
fn folded(g: &NodeGraph, is_open: impl Fn(CompoundId) -> bool) -> NodeGraph {
    let mut out = g.clone();
    for c in g.compounds.iter().filter(|c| !is_open(c.id)) {
        let (Ok(end), Ok(inputs)) = (g.compound_end(c.id), g.compound_inputs(c.id)) else {
            continue;
        };
        let inside = |n: NodeId| g.node(n).is_ok_and(|n| n.compound == Some(c.id));
        let count = g.members(c.id).count().max(1) as f32;
        let sum = |i: usize| g.members(c.id).map(|n| n.position[i]).sum::<f32>();
        out.nodes.retain(|n| n.compound != Some(c.id));
        for n in &mut out.nodes {
            // Keys may leave from any of its nodes.
            for i in n.inputs.iter_mut().chain(&mut n.key_input) {
                if inside(*i) {
                    *i = end;
                }
            }
        }
        out.alpha = out.alpha.map(|a| if inside(a) { end } else { a });
        out.nodes.push(Node {
            id: end,
            label: c.label.clone(),
            enabled: c.enabled,
            kind: NodeKind::Corrector {
                corrector: Box::default(),
            },
            inputs,
            key_input: g
                .members(c.id)
                .filter_map(|n| n.key_input)
                .find(|k| !inside(*k)),
            shared: None,
            compound: Some(c.id),
            position: [sum(0) / count, sum(1) / count],
        });
    }
    // Inputs of closed compounds may lie in other closed compounds.
    let ends: Vec<_> = g
        .compounds
        .iter()
        .filter(|c| !is_open(c.id))
        .filter_map(|c| Some((c.id, g.compound_end(c.id).ok()?)))
        .collect();
    let end_of = |id: NodeId| {
        let c = g.node(id).ok().and_then(|n| n.compound);
        ends.iter().find(|e| Some(e.0) == c).map_or(id, |e| e.1)
    };
    for n in &mut out.nodes {
        n.inputs.iter_mut().for_each(|i| *i = end_of(*i));
        n.key_input = n.key_input.map(end_of);
    }
    out
}

fn compound_name(id: CompoundId, label: &str) -> String {
    match label {
        "" => format!("Compound {id}"),
        name => name.to_owned(),
    }
}

impl App {
    /// The compound that is selected. The nodes of one that is open are selected
    /// one by one.
    pub(crate) fn compound(&self, g: &NodeGraph) -> Option<CompoundId> {
        let c = g.node(self.node).ok()?.compound?;
        (!self.nodes.open.contains(&(self.target()?, c))).then_some(c)
    }

    /// The selected node, for what cannot be done to a compound.
    pub(crate) fn single(&self, s: &Session) -> crispen::Result<NodeId> {
        let g = self.target().and_then(|t| s.project().grade(t).ok());
        if g.is_some_and(|g| self.compound(&g.graph).is_some()) {
            let why = "Open the compound and select one of its nodes first";
            return Err(crispen::Error::Invalid(why.into()));
        }
        Ok(self.node)
    }

    /// Select a node, wherever it is.
    pub(crate) fn reveal(&mut self, s: &Session, t: Target, node: NodeId) {
        let g = s.project().grade(t).ok();
        if let Some(c) = g.and_then(|g| g.graph.node(node).ok()?.compound) {
            self.open_compound(t, c, true);
        }
        self.node = node;
    }

    fn open_compound(&mut self, t: Target, c: CompoundId, open: bool) {
        self.nodes.open.retain(|o| *o != (t, c));
        if open {
            self.nodes.open.push((t, c));
        }
    }

    pub(crate) fn make_compound(&mut self) {
        self.act(|a, s| {
            let Some(t) = a.target() else { return Ok(()) };
            let mut nodes = std::mem::take(&mut a.nodes.picked);
            if !nodes.contains(&a.node) {
                nodes.push(a.node);
            }
            let c = s.edit_graph(t, |g| g.make_compound(&nodes, ""))?;
            // The panel shows its name next, ready to be changed.
            a.node = s.project().grade(t)?.graph.compound_end(c)?;
            Ok(())
        });
    }

    pub(crate) fn nodes_panel(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let mut r = r;
        ui.d.fill(r, 0.0, BASE);
        let mut head = r.take_top(28.0);
        ui.d.fill(head, 0.0, HEADER);
        let p = s.snapshot();
        let grouped = self
            .clip
            .and_then(|c| p.clip(c).ok())
            .is_some_and(|c| c.group.is_some());
        let mut scopes = vec![("Clip", Scope::Clip)];
        if grouped {
            scopes.push(("Group before", Scope::GroupPre));
            scopes.push(("Group after", Scope::GroupPost));
        }
        scopes.push(("Timeline", Scope::Timeline));
        if let Some(object) = self.selection.object {
            scopes.push(("Textures", Scope::Textures(object)));
        }
        let current = scopes.iter().position(|t| t.1 == self.scope).unwrap_or(0);
        let add = head.take_right(64.0);
        let names: Vec<&str> = scopes.iter().map(|t| t.0).collect();
        if let Some(i) = ui.tabs(head, &names, current) {
            self.scope = scopes[i].1;
            self.node = NodeId::MAX;
        }
        let Some(t) = self.target() else { return };
        enum Entry {
            Corrector(NodePlacement),
            Script,
            Effect(String),
            Shared(String),
        }
        let entries = || {
            let own = App::placement_hint();
            let own = own.map(|(name, at)| (name.to_owned(), Entry::Corrector(at)));
            let load = ("Load a script…".to_owned(), Entry::Script);
            let effects = s.effects().into_iter().map(|e| {
                let kind = if e.id.starts_with(SCRIPT) {
                    "Script"
                } else {
                    "Effect"
                };
                (format!("{kind}: {}", e.label), Entry::Effect(e.id))
            });
            let shared = s.shared_nodes().into_iter();
            let shared = shared.map(|n| (format!("Shared: {n}"), Entry::Shared(n)));
            own.into_iter().chain([load]).chain(effects).chain(shared)
        };
        let options = || entries().map(|e| e.0).collect();
        if let Some(i) = ui.dropdown(
            rect(add.x, add.y + 3.0, 58.0, 22.0),
            "add node",
            "Add",
            options,
            None,
        ) {
            match entries().nth(i).map(|e| e.1) {
                Some(Entry::Corrector(at)) => self.add_node(at),
                Some(Entry::Script) => self.ask(Ask::Script, String::new()),
                Some(Entry::Effect(id)) => self.add_effect(id),
                Some(Entry::Shared(name)) => {
                    self.add_node(NodePlacement::After);
                    self.share(Some(name));
                }
                None => {}
            }
        }
        let Ok(grade) = p.grade(t) else { return };
        let whole = &grade.graph;
        let open = |c| self.nodes.open.contains(&(t, c));
        let g = &folded(whole, open);
        let opened: Vec<_> = g
            .compounds
            .iter()
            .map(|c| c.id)
            .filter(|c| open(*c))
            .collect();
        let closed = |n: &Node| n.compound.filter(|c| !opened.contains(c));
        let shows = |id: &NodeId| g.node(*id).is_ok_and(|n| closed(n).is_none());
        let picked = std::mem::take(&mut self.nodes.picked);
        self.nodes.picked = picked.into_iter().filter(shows).collect();
        ui.d.push_clip(r);
        if g.nodes.is_empty() {
            // Above the wire from the input to the output.
            let above = rect(r.x, r.center()[1] - 30.0, r.w, 20.0);
            ui.note(above, "No nodes yet. Use Add.", Align::Center);
        }

        // Screen placement, scaled down when the graph outgrows the panel.
        let xs = g.nodes.iter().map(|n| n.position[0]);
        let ys = g.nodes.iter().map(|n| n.position[1]);
        let span = |v: &mut dyn Iterator<Item = f32>| {
            v.fold((f32::MAX, f32::MIN), |a, x| (a.0.min(x), a.1.max(x)))
        };
        let ((x0, x1), (y0, y1)) = (span(&mut xs.clone()), span(&mut ys.clone()));
        let fit = (r.w / (x1 - x0 + SIZE[0] + 110.0))
            .min(r.h / (y1 - y0 + SIZE[1] + 50.0))
            .clamp(0.35, 1.0);
        let k = (fit * (1.0 + self.nodes.zoom)).clamp(0.25, 2.0);
        if ui.hovering(r) && ui.i.wheel != 0.0 {
            self.nodes.zoom = (self.nodes.zoom + ui.i.wheel * 0.1).clamp(-0.6, 1.5);
        }
        let middle = [(x0 + x1 + SIZE[0]) * 0.5, (y0 + y1 + SIZE[1]) * 0.5];
        let c = r.center();
        let pan = self.nodes.pan;
        let place = |q: [f32; 2]| {
            [
                c[0] + pan[0] + (q[0] - middle[0]) * k,
                c[1] + pan[1] + (q[1] - middle[1]) * k,
            ]
        };
        let body = |q: [f32; 2]| {
            let a = place(q);
            rect(a[0], a[1], SIZE[0] * k, SIZE[1] * k)
        };
        let box_of = |n: NodeId| g.node(n).ok().map(|n| body(n.position));
        let input = [r.x + 14.0, c[1] + pan[1] - 6.0 * k];
        let output = [r.right() - 14.0, input[1]];
        let alpha = [output[0], output[1] + 24.0];
        let out_port = |n: NodeId| box_of(n).map_or(input, |b| [b.right(), b.y + b.h * 0.4]);
        let key_out = |b: Rect| [b.right(), b.y + b.h * 0.72];
        let key_in = |b: Rect| [b.x, b.y + b.h * 0.72];
        let in_port = |b: Rect, i: usize, n: usize| {
            [
                b.x,
                b.y + b.h
                    * if n < 2 {
                        0.4
                    } else {
                        0.15 + 0.6 * i as f32 / (n - 1) as f32
                    },
            ]
        };

        // Open compounds lie behind their nodes.
        for c in g.compounds.iter().filter(|c| opened.contains(&c.id)) {
            let boxes = g.members(c.id).map(|n| body(n.position));
            let around = boxes.reduce(|a, b| {
                let (x, y) = (a.x.min(b.x), a.y.min(b.y));
                rect(
                    x,
                    y,
                    a.right().max(b.right()) - x,
                    a.bottom().max(b.bottom()) - y,
                )
            });
            let Some(b) = around.map(|b| b.inset(-12.0)) else {
                continue;
            };
            let b = rect(b.x, b.y - 14.0, b.w, b.h + 14.0);
            ui.d.fill(b, 6.0, HEADER);
            ui.d.stroke(b, 6.0, 1.0, if c.enabled { DIM } else { LINE });
            let mut head = rect(b.x + 8.0, b.y + 2.0, b.w - 12.0, 20.0);
            let close = head.take_right(46.0);
            let color = if c.enabled { TEXT } else { DIM };
            let name = compound_name(c.id, &c.label);
            ui.d.text(head, &name, SMALL, color, Align::Left);
            if ui.button(close, "Close") {
                self.open_compound(t, c.id, false);
                if whole
                    .node(self.node)
                    .is_ok_and(|n| n.compound == Some(c.id))
                {
                    self.node = whole.compound_end(c.id).unwrap_or(self.node);
                }
            }
        }

        let wire = |ui: &mut Ui, a: [f32; 2], b: [f32; 2], color| {
            let d = ((b[0] - a[0]).abs() * 0.5).clamp(12.0, 60.0);
            let line: Vec<_> = (0..=14)
                .map(|i| {
                    let t = i as f32 / 14.0;
                    let s = 1.0 - t;
                    let (k0, k1, k2, k3) = (s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
                    [
                        k0 * a[0] + k1 * (a[0] + d) + k2 * (b[0] - d) + k3 * b[0],
                        (k0 + k1) * a[1] + (k2 + k3) * b[1],
                    ]
                })
                .collect();
            ui.d.polyline(&line, 1.8, color);
        };
        for n in &g.nodes {
            let b = body(n.position);
            let keys = n.kind == NodeKind::KeyMixer;
            for (i, from) in n.inputs.iter().enumerate() {
                let (start, color) = match box_of(*from) {
                    Some(from) if keys => (key_out(from), KEY_COLOR),
                    _ => (out_port(*from), DIM),
                };
                wire(ui, start, in_port(b, i, n.inputs.len()), color);
            }
            if let Some(from) = n.key_input.and_then(box_of) {
                wire(ui, key_out(from), key_in(b), KEY_COLOR);
            }
        }
        wire(ui, out_port(g.output), output, DIM);
        if let Some(from) = g.alpha.and_then(box_of) {
            wire(ui, key_out(from), alpha, KEY_COLOR);
        }
        let mut drop_on: Option<(NodeId, usize)> = None;
        let mut over = false;
        for n in &g.nodes {
            let b = body(n.position);
            let near = b.inset(-6.0);
            if ui.hovering(near) {
                over = true;
                let slots = n.inputs.len().max(1);
                let y = |i| (in_port(b, i, slots)[1] - ui.i.mouse[1]).abs();
                let slot = (0..slots)
                    .min_by(|a, b| y(*a).total_cmp(&y(*b)))
                    .unwrap_or(0);
                drop_on = Some((n.id, slot));
            }
            // Ports lie on the edge and win over the body.
            for (key, at) in [(false, out_port(n.id)), (true, key_out(b))] {
                let mixer = n.kind == NodeKind::KeyMixer;
                if if key {
                    n.kind.is_mixer() && !mixer
                } else {
                    mixer
                } {
                    continue;
                }
                let res = ui.interact(
                    id(("port", n.id, key)),
                    rect(at[0] - 7.0, at[1] - 7.0, 14.0, 14.0),
                );
                if res.pressed {
                    self.nodes.link = Some((n.id, key));
                }
            }
            let res = ui.interact(id(("node", n.id)), b);
            let compound = closed(n);
            if res.pressed {
                if ui.i.mods.shift || ui.i.mods.ctrl {
                    // The node that was selected goes with the others.
                    let was = self.node;
                    let picked = &mut self.nodes.picked;
                    if picked.is_empty() && was != n.id && shows(&was) {
                        picked.push(was);
                    }
                    match picked.iter().position(|p| *p == n.id) {
                        Some(i) => drop(picked.remove(i)),
                        None if compound.is_none() => picked.push(n.id),
                        None => self.say("Take the compound apart to use its nodes in another"),
                    }
                } else if !self.nodes.picked.contains(&n.id) {
                    self.nodes.picked.clear();
                }
                self.node = n.id;
                if let Some(last) = self.nodes.picked.last()
                    && !self.nodes.picked.contains(&n.id)
                {
                    self.node = *last;
                }
            }
            if res.double
                && let Some(c) = compound
            {
                self.open_compound(t, c, true);
            }
            if res.held && res.drag != [0.0; 2] && ui.i.mouse != [0.0; 2] {
                let d = res.drag.map(|v| v / k);
                let ids: Vec<NodeId> = match compound {
                    Some(c) => whole.members(c).map(|n| n.id).collect(),
                    None if self.nodes.picked.contains(&n.id) => self.nodes.picked.clone(),
                    None => vec![n.id],
                };
                let merge = App::merge_key(ui);
                self.act(move |_, s| {
                    s.edit(merge.as_deref(), |p| {
                        let g = &mut p.grade_mut(t)?.graph;
                        for id in ids {
                            let n = g.node_mut(id)?;
                            n.position = [n.position[0] + d[0], n.position[1] + d[1]];
                        }
                        Ok(())
                    })
                });
            }
            match compound {
                Some(c) => self.compound_menu(ui, n.id, c, res.right),
                None => self.node_menu(ui, n.id, res.right),
            }
            let on = self.node == n.id || self.nodes.picked.contains(&n.id);
            if compound.is_some() {
                // A stack of nodes.
                for i in [2.0, 1.0] {
                    let behind = rect(b.x + 4.0 * i, b.y - 4.0 * i, b.w, b.h);
                    ui.d.fill(behind, 5.0, BASE);
                    ui.d.stroke(behind, 5.0, 1.0, LINE);
                }
            }
            let live = n.enabled && (compound.is_some() || whole.is_on(n));
            ui.d.fill(b, 5.0, if on { HOVER } else { FIELD });
            if !n.kind.is_mixer() {
                let thumb = rect(b.x + 3.0, b.y + 3.0, b.w - 6.0, (b.w - 6.0) * 9.0 / 16.0);
                let mut h = DefaultHasher::new();
                (s.revision(), self.frame).hash(&mut h);
                let subject = Subject::Node(t.clip, t.scope, n.id);
                if let Some(slot) = self.thumbs.get(subject, h.finish(), self.frame) {
                    ui.d.thumb(thumb, 3.0, slot, if live { 1.0 } else { 0.25 });
                }
            }
            let kind = match &n.kind {
                NodeKind::Corrector { .. } | NodeKind::Effect { .. } => "",
                NodeKind::Parallel => "Parallel",
                NodeKind::Layer { .. } => "Layers",
                NodeKind::Combiner => "RGB combiner",
                NodeKind::KeyMixer => "Key mixer",
            };
            if !kind.is_empty() {
                ui.d.text(
                    rect(b.x + 4.0, b.y, b.w - 8.0, b.h - 18.0 * k),
                    kind,
                    NORMAL * k.max(0.75),
                    TEXT,
                    Align::Center,
                );
            }
            let mut label = n.id.to_string();
            for part in [Some(n.label.as_str()), n.shared.as_deref()] {
                if let Some(text) = part.filter(|t| !t.is_empty()) {
                    label = format!("{label}  {text}");
                }
            }
            if let Some(c) = compound {
                label = compound_name(c, &n.label);
            }
            let foot = rect(b.x + 6.0, b.bottom() - 18.0 * k, b.w - 12.0, 17.0 * k);
            ui.d.text(
                foot,
                &label,
                SMALL * k.max(0.8),
                if on { BRIGHT } else { TEXT },
                Align::Left,
            );
            if n.corrector().is_some_and(|c| *c != Corrector::default()) {
                let color = if n.shared.is_some() { WARN } else { ACCENT };
                ui.d.disc([b.right() - 9.0 * k, foot.center()[1]], 2.5, color);
            }
            ui.d.stroke(
                b,
                5.0,
                if on { 2.0 } else { 1.0 },
                if on { ACCENT } else { LINE },
            );
            let keys = n.kind == NodeKind::KeyMixer;
            for i in 0..n.inputs.len() {
                let color = if keys { KEY_COLOR } else { GREEN };
                ui.d.disc(in_port(b, i, n.inputs.len()), 3.5, color);
            }
            if keys {
                ui.d.disc(key_out(b), 3.0, KEY_COLOR);
            } else {
                ui.d.disc(out_port(n.id), 3.5, GREEN);
            }
            if !n.kind.is_mixer() {
                ui.d.disc(key_in(b), 3.0, KEY_COLOR);
                ui.d.disc(key_out(b), 3.0, KEY_COLOR);
            }
        }
        for (at, from) in [(input, true), (output, false)] {
            let hit = rect(at[0] - 9.0, at[1] - 9.0, 18.0, 18.0);
            if from && ui.interact(id("graph input"), hit).pressed {
                self.nodes.link = Some((INPUT, false));
            }
            if !from && ui.hovering(hit) {
                drop_on = Some((INPUT, 0));
            }
            ui.d.disc(at, 6.0, GREEN);
            ui.d.disc(at, 3.0, BASE);
        }
        // The finished picture's transparency.
        let hit = rect(alpha[0] - 9.0, alpha[1] - 9.0, 18.0, 18.0);
        let on_alpha = ui.hovering(hit);
        over |= on_alpha;
        ui.d.disc(alpha, 4.5, KEY_COLOR);
        if g.alpha.is_none() {
            ui.d.disc(alpha, 2.5, BASE);
        }
        if on_alpha && self.nodes.link.is_none() {
            let text = if g.alpha.is_some() {
                "Alpha. Click for opaque."
            } else {
                "Alpha. Drag a key here."
            };
            let note = rect(alpha[0] - 170.0, alpha[1] + 10.0, 176.0, 16.0);
            ui.note(note, text, Align::Right);
        }
        if ui.interact(id("graph alpha"), hit).clicked && g.alpha.is_some() {
            self.act(move |_, s| s.edit_graph(t, |g| g.connect_alpha(None)));
        }
        if let Some((from, key)) = self.nodes.link {
            let start = if key {
                box_of(from).map_or(input, key_out)
            } else {
                out_port(from)
            };
            wire(ui, start, ui.i.mouse, if key { KEY_COLOR } else { GREEN });
            let keyed = |to| {
                g.node(to)
                    .is_ok_and(|n| n.key_input.is_some_and(|k| k != from))
            };
            if key && drop_on.is_some_and(|(to, _)| keyed(to)) {
                let note = rect(r.x, r.bottom() - 24.0, r.w, 16.0);
                let text = "Hold Shift to add this key to the connected one.";
                ui.note(note, text, Align::Center);
            }
            if ui.i.released[0] || !ui.i.down[0] {
                self.nodes.link = None;
                let add = ui.i.mods.shift;
                match drop_on {
                    _ if on_alpha => {
                        if key {
                            self.act(move |_, s| s.edit_graph(t, |g| g.connect_alpha(Some(from))));
                        }
                    }
                    Some((INPUT, _)) if from != INPUT && !key => self.act(move |_, s| {
                        s.edit_graph(t, |g| {
                            g.output = from;
                            Ok(())
                        })
                    }),
                    Some((to, slot)) if to != from && to != INPUT => {
                        let into = g.node(to).ok().and_then(closed);
                        self.act(move |_, s| {
                            s.edit_graph(t, |g| {
                                if let Some(c) = into {
                                    if key {
                                        return Err(GraphError::InCompound(to));
                                    }
                                    g.connect_compound(from, c, slot)
                                } else if key && add {
                                    g.add_key(from, to)
                                } else if key {
                                    g.connect_key(Some(from), to)
                                } else {
                                    g.connect(from, to, slot)
                                }
                            })
                        })
                    }
                    _ => {}
                }
            }
        }
        if !over {
            let res = ui.interact(id("graph"), r);
            if res.held {
                self.nodes.pan = [pan[0] + res.drag[0], pan[1] + res.drag[1]];
            }
            if res.clicked {
                self.nodes.picked.clear();
            }
            if res.double {
                (self.nodes.pan, self.nodes.zoom) = Default::default();
            }
        }
        if ui.hovering(r) && !ui.typing() && ui.i.hit(Key::Delete) {
            self.remove_node();
        }
        ui.d.pop_clip();
    }

    fn node_menu(&mut self, ui: &mut Ui, node: NodeId, open: bool) {
        let menu = id(("node menu", node));
        if open {
            self.node = node;
            let mut options: Vec<&str> = App::placement_hint().map(|h| h.0).to_vec();
            options.extend([
                "Turn on or off (Ctrl+D)",
                "Reset grade",
                "Disconnect key",
                "Delete node",
                "Copy settings (Ctrl+C)",
                "Paste settings (Ctrl+V)",
                "Share with other clips",
                "Stop sharing",
                "Make compound (Ctrl+G)",
            ]);
            ui.open_menu(menu, &options);
        }
        let Some(i) = ui.chosen(menu) else { return };
        let Some(t) = self.target() else { return };
        self.node = node;
        match i {
            0..=5 => self.add_node(App::placement_hint()[i].1),
            6 => self.toggle_node(),
            7 => self.act(move |_, s| s.edit_node(t, node, None, |c| *c = Corrector::default())),
            8 => self.act(move |_, s| s.edit_graph(t, |g| g.connect_key(None, node))),
            9 => self.remove_node(),
            10 => self.copy_node(),
            11 => self.paste_node(),
            12 => self.act(move |_, s| {
                let known = s.shared_nodes();
                let name = (1..).map(|n| format!("Shared {n}"));
                let name = name.into_iter().find(|n| !known.contains(n));
                s.share_node(t, node, name.as_deref())
            }),
            13 => self.share(None),
            _ => self.make_compound(),
        }
    }

    fn compound_menu(&mut self, ui: &mut Ui, end: NodeId, c: CompoundId, open: bool) {
        let menu = id(("compound menu", c));
        if open {
            self.node = end;
            let mut options: Vec<&str> = App::placement_hint().map(|h| h.0).to_vec();
            options.extend([
                "Open (double-click)",
                "Turn on or off (Ctrl+D)",
                "Take apart",
                "Delete with its nodes",
            ]);
            ui.open_menu(menu, &options);
        }
        let Some(i) = ui.chosen(menu) else { return };
        let Some(t) = self.target() else { return };
        self.node = end;
        match i {
            0..=5 => self.add_node(App::placement_hint()[i].1),
            6 => self.open_compound(t, c, true),
            7 => self.toggle_node(),
            8 => self.act(move |_, s| s.edit_graph(t, |g| g.dissolve_compound(c))),
            _ => self.remove_node(),
        }
    }

    /// Name and state of the selected compound.
    fn compound_settings(&mut self, ui: &mut Ui, g: &NodeGraph, t: Target, c: CompoundId, r: Rect) {
        let mut r = r.inset(4.0);
        let Ok(compound) = g.compound(c) else { return };
        let mut row = r.take_top(24.0);
        ui.label(row.take_left(60.0), "Name");
        let name = compound_name(c, &compound.label);
        let field = row.take_left(200.0);
        if let Some(new) = ui.text_field(field, ("compound", c), &name, Align::Left) {
            self.act(move |_, s| {
                s.edit_graph(t, |g| {
                    g.compound_mut(c)?.label = new.trim().to_owned();
                    Ok(())
                })
            });
        }
        r.take_top(8.0);
        let mut row = r.take_top(24.0);
        if ui.toggle(row.take_left(60.0), "On", compound.enabled) {
            self.toggle_node();
        }
        row.take_left(6.0);
        if ui.button(row.take_left(90.0), "Open") {
            self.open_compound(t, c, true);
        }
        row.take_left(6.0);
        if ui.button(row.take_left(90.0), "Take apart") {
            self.act(move |_, s| s.edit_graph(t, |g| g.dissolve_compound(c)));
        }
        r.take_top(8.0);
        let text = match g.members(c).count() {
            1 => "One node. Open it to grade it.".to_owned(),
            n => format!("{n} nodes. Open it to grade them one by one."),
        };
        ui.note(r.take_top(20.0), &text, Align::Left);
    }

    fn share(&mut self, name: Option<String>) {
        self.act(move |a, s| match a.target() {
            Some(t) => s.share_node(t, a.single(s)?, name.as_deref()),
            None => Ok(()),
        });
    }

    pub(crate) fn copy_node(&mut self) {
        self.act(|a, s| {
            if let Some(t) = a.target() {
                a.copied = Some(s.project().grade(t)?.graph.corrector(a.single(s)?)?.clone());
            }
            Ok(())
        });
    }

    pub(crate) fn paste_node(&mut self) {
        self.act(|a, s| match (a.target(), a.copied.clone()) {
            (Some(t), Some(c)) => s.edit_node(t, a.single(s)?, None, |n| *n = c),
            _ => Ok(()),
        });
    }

    fn remove_node(&mut self) {
        let (Some(t), node) = (self.target(), self.node) else {
            return;
        };
        self.act(move |a, s| {
            let compound = a.compound(&s.project().grade(t)?.graph);
            s.edit_graph(t, |g| match compound {
                Some(c) => g.remove_compound(c),
                None => g.remove(node),
            })
        });
    }

    /// Settings of nodes other than correctors.
    pub(crate) fn other_node(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let p = s.snapshot();
        let (Some(t), node) = (self.target(), self.node) else {
            return;
        };
        let Ok(g) = p.grade(t) else { return };
        if let Some(c) = self.compound(&g.graph) {
            return self.compound_settings(ui, &g.graph, t, c, r);
        }
        let g = at_frame(&g.graph, &g.animation, self.frame);
        let Ok(n) = g.node(node) else { return };
        if let Some(e) = n.effect() {
            return self.effect_node(ui, s, r, e);
        }
        let mut r = r.inset(14.0);
        let NodeKind::Layer { modes } = &n.kind else {
            ui.note(
                r.take_top(20.0),
                "This node combines others and has no settings. Select a corrector to grade.",
                Align::Left,
            );
            return;
        };
        ui.label(r.take_top(24.0), "Blend mode of each layer, bottom first");
        let names = || {
            BlendMode::ALL
                .iter()
                .map(|m| m.name().to_owned())
                .collect::<Vec<_>>()
        };
        for (i, mode) in modes.iter().enumerate().skip(1) {
            let mut row = r.take_top(28.0);
            let from = n.inputs.get(i).copied().unwrap_or(INPUT);
            ui.label(row.take_left(120.0), &format!("Node {from}"));
            let now = BlendMode::ALL.iter().position(|m| m == mode);
            let field = rect(row.x, row.y + 2.0, 140.0, 24.0);
            if let Some(j) = ui.dropdown(field, ("blend", node, i), mode.name(), names, now) {
                self.act(move |_, s| {
                    s.edit_graph(t, |g| {
                        if let NodeKind::Layer { modes } = &mut g.node_mut(node)?.kind {
                            modes[i] = BlendMode::ALL[j];
                        }
                        Ok(())
                    })
                });
            }
        }
    }
}
