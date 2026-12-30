//! The node graph of a grade.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::tools::Corrector;

/// Stable node identity within one graph. 0 is the graph input.
pub type NodeId = u32;
pub const INPUT: NodeId = 0;

/// How a layer is combined with the layers below it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BlendMode {
    #[default]
    Normal,
    Add,
    Subtract,
    Multiply,
    Divide,
    Screen,
    Overlay,
    SoftLight,
    HardLight,
    LinearLight,
    VividLight,
    PinLight,
    HardMix,
    ColorDodge,
    ColorBurn,
    LinearBurn,
    Darken,
    Lighten,
    DarkerColor,
    LighterColor,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl BlendMode {
    /// Position in [`BlendMode::ALL`], which is how renderers know the modes.
    pub fn index(self) -> u32 {
        Self::ALL.iter().position(|m| *m == self).unwrap_or(0) as u32
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Add => "Add",
            Self::Subtract => "Subtract",
            Self::Multiply => "Multiply",
            Self::Divide => "Divide",
            Self::Screen => "Screen",
            Self::Overlay => "Overlay",
            Self::SoftLight => "Soft light",
            Self::HardLight => "Hard light",
            Self::LinearLight => "Linear light",
            Self::VividLight => "Vivid light",
            Self::PinLight => "Pin light",
            Self::HardMix => "Hard mix",
            Self::ColorDodge => "Color dodge",
            Self::ColorBurn => "Color burn",
            Self::LinearBurn => "Linear burn",
            Self::Darken => "Darken",
            Self::Lighten => "Lighten",
            Self::DarkerColor => "Darker color",
            Self::LighterColor => "Lighter color",
            Self::Difference => "Difference",
            Self::Exclusion => "Exclusion",
            Self::Hue => "Hue",
            Self::Saturation => "Saturation",
            Self::Color => "Color",
            Self::Luminosity => "Luminosity",
        }
    }

    pub const ALL: [BlendMode; 26] = [
        BlendMode::Normal,
        BlendMode::Add,
        BlendMode::Subtract,
        BlendMode::Multiply,
        BlendMode::Divide,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::SoftLight,
        BlendMode::HardLight,
        BlendMode::LinearLight,
        BlendMode::VividLight,
        BlendMode::PinLight,
        BlendMode::HardMix,
        BlendMode::ColorDodge,
        BlendMode::ColorBurn,
        BlendMode::LinearBurn,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::DarkerColor,
        BlendMode::LighterColor,
        BlendMode::Difference,
        BlendMode::Exclusion,
        BlendMode::Hue,
        BlendMode::Saturation,
        BlendMode::Color,
        BlendMode::Luminosity,
    ];
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum NodeKind {
    Corrector {
        corrector: Box<Corrector>,
    },
    /// Adds up what each input changed since the branches parted.
    Parallel,
    /// Stacks its inputs; the last input is on top. `modes[i]` blends input `i`.
    Layer {
        modes: Vec<BlendMode>,
    },
    /// Takes red, green and blue from its first, second and third input.
    Combiner,
    /// Adds the keys of its inputs to each other and passes the first image through.
    KeyMixer,
    /// An external effect, run by whoever renders the graph.
    Effect {
        effect: Effect,
    },
}

/// A plug-in and its settings. The core only carries them.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Effect {
    /// Identifier such as `net.example.blur`.
    pub plugin: String,
    /// Parameters that differ from the plug-in's defaults.
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
}

impl NodeKind {
    /// Whether the node joins several images.
    pub fn is_mixer(&self) -> bool {
        !matches!(self, Self::Corrector { .. } | Self::Effect { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    #[serde(default)]
    pub label: String,
    #[serde(default = "enabled")]
    pub enabled: bool,
    #[serde(flatten)]
    pub kind: NodeKind,
    /// Image inputs in order. A corrector uses the first.
    pub inputs: Vec<NodeId>,
    /// Node whose key limits this corrector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_input: Option<NodeId>,
    /// Correctors of this name have the same settings throughout a project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared: Option<String>,
    /// Position in the node editor.
    #[serde(default)]
    pub position: [f32; 2],
}

fn enabled() -> bool {
    true
}

impl Node {
    pub fn corrector(&self) -> Option<&Corrector> {
        match &self.kind {
            NodeKind::Corrector { corrector } => Some(corrector),
            _ => None,
        }
    }
    pub fn corrector_mut(&mut self) -> Option<&mut Corrector> {
        match &mut self.kind {
            NodeKind::Corrector { corrector } => Some(corrector),
            _ => None,
        }
    }
    pub fn effect(&self) -> Option<&Effect> {
        match &self.kind {
            NodeKind::Effect { effect } => Some(effect),
            _ => None,
        }
    }
    fn sources(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.inputs.iter().copied().chain(self.key_input)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    #[error("node {0} does not exist")]
    UnknownNode(NodeId),
    #[error("this grade has no nodes yet; add one")]
    NoNodes,
    #[error("node {0} is not a corrector")]
    NotACorrector(NodeId),
    #[error("connecting these nodes would create a loop")]
    Loop,
    #[error("node ids must be unique and nonzero; {0} is not")]
    BadId(NodeId),
    #[error("node {0} is not an effect")]
    NotAnEffect(NodeId),
    #[error("node {0} needs at least one input")]
    NoInput(NodeId),
}

/// Nodes and the one whose image leaves the graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeGraph {
    pub nodes: Vec<Node>,
    /// [`INPUT`] passes the image through untouched.
    pub output: NodeId,
    /// Node whose key makes the finished picture transparent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<NodeId>,
}

impl Default for NodeGraph {
    /// A single neutral corrector, ready to be adjusted.
    fn default() -> Self {
        let mut g = Self::empty();
        g.append(Corrector::default());
        g
    }
}

const NODE_SPACING: f32 = 150.0;

impl NodeGraph {
    pub const fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            output: INPUT,
            alpha: None,
        }
    }

    pub fn node(&self, id: NodeId) -> Result<&Node, GraphError> {
        self.nodes
            .iter()
            .find(|n| n.id == id)
            .ok_or_else(|| self.missing(id))
    }

    pub fn node_mut(&mut self, id: NodeId) -> Result<&mut Node, GraphError> {
        let missing = self.missing(id);
        let mut all = self.nodes.iter_mut();
        all.find(|n| n.id == id).ok_or(missing)
    }

    fn missing(&self, id: NodeId) -> GraphError {
        match self.nodes.is_empty() {
            true => GraphError::NoNodes,
            false => GraphError::UnknownNode(id),
        }
    }

    pub fn corrector(&self, id: NodeId) -> Result<&Corrector, GraphError> {
        self.node(id)?
            .corrector()
            .ok_or(GraphError::NotACorrector(id))
    }

    pub fn corrector_mut(&mut self, id: NodeId) -> Result<&mut Corrector, GraphError> {
        self.node_mut(id)?
            .corrector_mut()
            .ok_or(GraphError::NotACorrector(id))
    }

    fn next_id(&self) -> NodeId {
        self.nodes.iter().map(|n| n.id).max().unwrap_or(INPUT) + 1
    }

    fn position_of(&self, id: NodeId) -> [f32; 2] {
        self.node(id).map_or([0.0, 0.0], |n| n.position)
    }

    fn push(&mut self, kind: NodeKind, inputs: Vec<NodeId>, position: [f32; 2]) -> NodeId {
        let id = self.next_id();
        self.nodes.push(Node {
            id,
            label: String::new(),
            enabled: true,
            kind,
            inputs,
            key_input: None,
            shared: None,
            position,
        });
        id
    }

    fn redirect(&mut self, from: NodeId, to: NodeId, except: &[NodeId]) {
        for n in self.nodes.iter_mut().filter(|n| !except.contains(&n.id)) {
            for i in n.inputs.iter_mut().filter(|i| **i == from) {
                *i = to;
            }
        }
        if self.output == from {
            self.output = to;
        }
    }

    /// Add a corrector at the end of the graph.
    pub fn append(&mut self, corrector: Corrector) -> NodeId {
        let after = self.output;
        self.insert_after(after, corrector)
            .expect("the output node exists")
    }

    /// Add all nodes of another graph behind this one. Returns the new ids by
    /// the old ones.
    pub fn append_graph(&mut self, other: &Self) -> HashMap<NodeId, NodeId> {
        let (after, first) = (self.output, self.next_id());
        let right = self.nodes.iter().map(|n| n.position[0]);
        let right = right.fold(self.position_of(after)[0], f32::max);
        let left = other.nodes.iter().map(|n| n.position[0]);
        let left = left.fold(f32::MAX, f32::min);
        let ids: HashMap<NodeId, NodeId> = (first..)
            .zip(&other.nodes)
            .map(|(id, n)| (n.id, id))
            .collect();
        let place = |id: NodeId| ids.get(&id).copied().unwrap_or(after);
        for n in &other.nodes {
            let mut n = n.clone();
            n.id = place(n.id);
            n.inputs.iter_mut().for_each(|i| *i = place(*i));
            n.key_input = n.key_input.map(place);
            n.position[0] += right + NODE_SPACING - left;
            self.nodes.push(n);
        }
        self.output = place(other.output);
        self.alpha = other.alpha.map(place).or(self.alpha);
        ids
    }

    /// Insert a serial corrector directly after `after`.
    pub fn insert_after(
        &mut self,
        after: NodeId,
        corrector: Corrector,
    ) -> Result<NodeId, GraphError> {
        let kind = NodeKind::Corrector {
            corrector: Box::new(corrector),
        };
        self.insert(after, kind)
    }

    /// Insert an effect directly after `after`.
    pub fn insert_effect(&mut self, after: NodeId, effect: Effect) -> Result<NodeId, GraphError> {
        self.insert(after, NodeKind::Effect { effect })
    }

    fn insert(&mut self, after: NodeId, kind: NodeKind) -> Result<NodeId, GraphError> {
        if after != INPUT {
            self.node(after)?;
        }
        let [x, y] = self.position_of(after);
        for n in self.nodes.iter_mut().filter(|n| n.position[0] > x) {
            n.position[0] += NODE_SPACING;
        }
        let id = self.push(kind, vec![after], [x + NODE_SPACING, y]);
        self.redirect(after, id, &[id]);
        Ok(id)
    }

    /// Insert a serial corrector directly before `before`.
    pub fn insert_before(
        &mut self,
        before: NodeId,
        corrector: Corrector,
    ) -> Result<NodeId, GraphError> {
        let node = self.node(before)?;
        let (source, [x, y]) = (*node.inputs.first().unwrap_or(&INPUT), node.position);
        for n in self.nodes.iter_mut().filter(|n| n.position[0] >= x) {
            n.position[0] += NODE_SPACING;
        }
        let kind = NodeKind::Corrector {
            corrector: Box::new(corrector),
        };
        let id = self.push(kind, vec![source], [x, y]);
        self.node_mut(before)?.inputs[0] = id;
        Ok(id)
    }

    /// Add a corrector beside `beside`, joined by a mixer of the given kind.
    /// If `beside` already feeds such a mixer the new node joins it.
    fn branch(&mut self, beside: NodeId, mixer: NodeKind) -> Result<NodeId, GraphError> {
        let source = *self
            .node(beside)?
            .inputs
            .first()
            .ok_or(GraphError::NoInput(beside))?;
        let [x, y] = self.position_of(beside);
        let existing = self
            .nodes
            .iter()
            .find(|n| {
                std::mem::discriminant(&n.kind) == std::mem::discriminant(&mixer)
                    && n.inputs.contains(&beside)
            })
            .map(|n| n.id);
        let kind = NodeKind::Corrector {
            corrector: Box::default(),
        };
        let rows = existing.map_or(1, |m| self.node(m).map_or(1, |n| n.inputs.len()));
        let id = self.push(kind, vec![source], [x, y + 110.0 * rows as f32]);
        let mixer_id = match existing {
            Some(m) => m,
            None => {
                for n in self.nodes.iter_mut().filter(|n| n.position[0] > x) {
                    n.position[0] += NODE_SPACING;
                }
                let m = self.push(mixer, vec![beside], [x + NODE_SPACING, y]);
                self.redirect(beside, m, &[m]);
                m
            }
        };
        let m = self.node_mut(mixer_id)?;
        m.inputs.push(id);
        if let NodeKind::Layer { modes } = &mut m.kind {
            modes.resize(m.inputs.len(), BlendMode::Normal);
        }
        Ok(id)
    }

    pub fn add_parallel(&mut self, beside: NodeId) -> Result<NodeId, GraphError> {
        self.branch(beside, NodeKind::Parallel)
    }

    pub fn add_layer(&mut self, beside: NodeId) -> Result<NodeId, GraphError> {
        self.branch(
            beside,
            NodeKind::Layer {
                modes: vec![BlendMode::Normal],
            },
        )
    }

    /// A serial node limited to everything `of` did not affect.
    pub fn add_outside(&mut self, of: NodeId) -> Result<NodeId, GraphError> {
        self.corrector(of)?;
        let mut c = Corrector::default();
        c.key.input_invert = true;
        let id = self.insert_after(of, c)?;
        self.node_mut(id)?.key_input = Some(of);
        Ok(id)
    }

    /// Three correctors that each keep one channel, recombined afterwards.
    pub fn add_splitter_combiner(&mut self, after: NodeId) -> Result<[NodeId; 3], GraphError> {
        if after != INPUT {
            self.node(after)?;
        }
        let [x, y] = self.position_of(after);
        for n in self.nodes.iter_mut().filter(|n| n.position[0] > x) {
            n.position[0] += 2.0 * NODE_SPACING;
        }
        let ids: [NodeId; 3] = std::array::from_fn(|i| {
            let kind = NodeKind::Corrector {
                corrector: Box::default(),
            };
            let id = self.push(kind, vec![after], [x + NODE_SPACING, y + 110.0 * i as f32]);
            self.nodes.last_mut().expect("just pushed").label = ["Red", "Green", "Blue"][i].into();
            id
        });
        let c = self.push(
            NodeKind::Combiner,
            ids.to_vec(),
            [x + 2.0 * NODE_SPACING, y],
        );
        self.redirect(after, c, &[ids[0], ids[1], ids[2], c]);
        Ok(ids)
    }

    /// Remove a node, joining its first input to everything it fed.
    /// Mixers left with one input dissolve.
    pub fn remove(&mut self, id: NodeId) -> Result<(), GraphError> {
        let node = self.node(id)?;
        let source = *node.inputs.first().unwrap_or(&INPUT);
        // Without its mixer the first key stays connected.
        let key = (node.kind == NodeKind::KeyMixer && source != INPUT).then_some(source);
        for n in &mut self.nodes {
            if n.key_input == Some(id) {
                n.key_input = key;
            }
            if n.kind.is_mixer()
                && n.inputs.len() > 1
                && let Some(i) = n.inputs.iter().position(|&x| x == id)
            {
                n.inputs.remove(i);
                if let NodeKind::Layer { modes } = &mut n.kind
                    && i < modes.len()
                {
                    modes.remove(i);
                }
            }
        }
        self.alpha = self.alpha.filter(|a| *a != id);
        self.redirect(id, source, &[]);
        self.nodes.retain(|n| n.id != id);
        let single = self
            .nodes
            .iter()
            .find(|n| n.kind.is_mixer() && n.kind != NodeKind::Combiner && n.inputs.len() < 2);
        if let Some(m) = single.map(|n| n.id) {
            return self.remove(m);
        }
        Ok(())
    }

    /// Connect the image output of `from` to input `slot` of `to`.
    pub fn connect(&mut self, from: NodeId, to: NodeId, slot: usize) -> Result<(), GraphError> {
        if from != INPUT {
            self.node(from)?;
        }
        if from == to || self.depends_on(from, to) {
            return Err(GraphError::Loop);
        }
        let node = self.node_mut(to)?;
        if slot < node.inputs.len() {
            node.inputs[slot] = from;
        } else if node.kind.is_mixer() || node.inputs.is_empty() {
            node.inputs.push(from);
            if let NodeKind::Layer { modes } = &mut node.kind {
                modes.resize(node.inputs.len(), BlendMode::Normal);
            }
        } else {
            node.inputs[0] = from;
        }
        Ok(())
    }

    /// Limit corrector `to` by the key of `from`, hand it to effect `to`, or clear the
    /// link.
    pub fn connect_key(&mut self, from: Option<NodeId>, to: NodeId) -> Result<(), GraphError> {
        self.takes_key(to)?;
        if let Some(f) = from {
            self.node(f)?;
            if f == to || self.depends_on(f, to) {
                return Err(GraphError::Loop);
            }
        }
        let before = std::mem::replace(&mut self.node_mut(to)?.key_input, from);
        // A key mixer that nothing uses any more goes with its connection.
        if let Some(b) = before.filter(|b| from != Some(*b))
            && self.node(b)?.kind == NodeKind::KeyMixer
            && self.alpha != Some(b)
            && self.output != b
            && !self.nodes.iter().any(|n| n.sources().any(|s| s == b))
        {
            self.nodes.retain(|n| n.id != b);
        }
        Ok(())
    }

    fn takes_key(&self, id: NodeId) -> Result<(), GraphError> {
        match self.node(id)?.kind.is_mixer() {
            true => Err(GraphError::NotACorrector(id)),
            false => Ok(()),
        }
    }

    /// Connect the key of `from` to node `to` beside those already connected. A
    /// key mixer joins them.
    pub fn add_key(&mut self, from: NodeId, to: NodeId) -> Result<(), GraphError> {
        let Some(now) = self.node(to)?.key_input.filter(|k| *k != from) else {
            return self.connect_key(Some(from), to);
        };
        self.takes_key(to)?;
        self.node(from)?;
        let mixed = self.node(now)?.kind == NodeKind::KeyMixer;
        if from == to || self.depends_on(from, to) || (mixed && self.depends_on(from, now)) {
            return Err(GraphError::Loop);
        }
        if let Some(mixer) = self.nodes.iter_mut().find(|n| n.id == now)
            && mixer.kind == NodeKind::KeyMixer
        {
            if !mixer.inputs.contains(&from) {
                mixer.inputs.push(from);
            }
            return Ok(());
        }
        let ([x, y], [x0, y0]) = (self.position_of(to), self.position_of(now));
        let at = [(x + x0) * 0.5, y.max(y0) + 110.0];
        let mixer = self.push(NodeKind::KeyMixer, vec![now, from], at);
        self.node_mut(to)?.key_input = Some(mixer);
        Ok(())
    }

    /// Make the picture as transparent as this node's key says, or opaque.
    pub fn connect_alpha(&mut self, from: Option<NodeId>) -> Result<(), GraphError> {
        if let Some(n) = from {
            self.node(n)?;
        }
        self.alpha = from;
        Ok(())
    }

    fn depends_on(&self, node: NodeId, on: NodeId) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![node];
        while let Some(id) = stack.pop() {
            if id == on {
                return true;
            }
            if seen.insert(id)
                && let Ok(n) = self.node(id)
            {
                stack.extend(n.sources());
            }
        }
        false
    }

    /// Where the branches into a mixer parted: the last node that all of them
    /// come from, following each node's first input.
    pub fn parting(&self, mixer: &Node) -> Result<NodeId, GraphError> {
        let way = |mut id: NodeId| -> Result<Vec<NodeId>, GraphError> {
            let mut way = vec![id];
            while id != INPUT {
                let n = self.node(id)?;
                id = *n.inputs.first().ok_or(GraphError::NoInput(id))?;
                way.push(id);
            }
            Ok(way)
        };
        let ways = mixer.inputs.iter().map(|&i| way(i));
        let ways = ways.collect::<Result<Vec<_>, _>>()?;
        let shared = |id: &NodeId| ways.iter().all(|w| w.contains(id));
        let first = ways.first().ok_or(GraphError::NoInput(mixer.id))?;
        Ok(first.iter().copied().find(shared).unwrap_or(INPUT))
    }

    /// Nodes contributing to `target`, each after everything it reads.
    pub fn order_to(&self, target: NodeId) -> Result<Vec<&Node>, GraphError> {
        enum Mark {
            Open,
            Done,
        }
        let index: HashMap<NodeId, &Node> = self.nodes.iter().map(|n| (n.id, n)).collect();
        let mut marks: HashMap<NodeId, Mark> = HashMap::new();
        let mut order = Vec::new();
        let mut stack = vec![(target, false)];
        while let Some((id, expanded)) = stack.pop() {
            if id == INPUT {
                continue;
            }
            let node = *index.get(&id).ok_or(GraphError::UnknownNode(id))?;
            if expanded {
                marks.insert(id, Mark::Done);
                order.push(node);
                continue;
            }
            match marks.get(&id) {
                Some(Mark::Done) => continue,
                Some(Mark::Open) => return Err(GraphError::Loop),
                None => {}
            }
            marks.insert(id, Mark::Open);
            stack.push((id, true));
            for s in node.sources() {
                if matches!(marks.get(&s), Some(Mark::Open)) {
                    return Err(GraphError::Loop);
                }
                stack.push((s, false));
            }
        }
        Ok(order)
    }

    /// Check a graph that came from outside the process.
    pub fn validate(&self) -> Result<(), GraphError> {
        let mut seen = HashSet::new();
        for n in &self.nodes {
            if n.id == INPUT || !seen.insert(n.id) {
                return Err(GraphError::BadId(n.id));
            }
            if n.inputs.is_empty() {
                return Err(GraphError::NoInput(n.id));
            }
        }
        for n in &self.nodes {
            for s in n.sources() {
                if s != INPUT && !seen.contains(&s) {
                    return Err(GraphError::UnknownNode(s));
                }
            }
            self.order_to(n.id)?;
        }
        self.order_to(self.output)?;
        if let Some(a) = self.alpha {
            self.node(a)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(v: Vec<&Node>) -> Vec<NodeId> {
        v.iter().map(|n| n.id).collect()
    }

    #[test]
    fn a_second_key_joins_the_first_in_a_mixer() {
        let mut g = NodeGraph::default();
        let [b, c, d] = std::array::from_fn(|_| g.append(Corrector::default()));
        g.add_key(1, d).unwrap();
        assert_eq!(g.node(d).unwrap().key_input, Some(1));
        g.add_key(b, d).unwrap();
        let mixer = g.node(d).unwrap().key_input.unwrap();
        g.add_key(c, d).unwrap();
        g.add_key(c, d).unwrap();
        assert_eq!(g.node(mixer).unwrap().inputs, [1, b, c]);
        assert!(g.add_key(d, d).is_err() && g.add_key(d, b).is_err());
        g.validate().unwrap();
        let mut cut = g.clone();
        cut.connect_key(None, d).unwrap();
        assert!(cut.node(mixer).is_err());
        cut.validate().unwrap();
        g.remove(c).unwrap();
        assert_eq!(g.node(mixer).unwrap().inputs, [1, b]);
        g.remove(1).unwrap();
        assert!(g.node(mixer).is_err());
        assert_eq!(g.node(d).unwrap().key_input, Some(b));
        g.validate().unwrap();
    }

    #[test]
    fn serial_insert_and_remove_keep_the_chain_connected() {
        let mut g = NodeGraph::default();
        let b = g.append(Corrector::default());
        let mid = g.insert_after(1, Corrector::default()).unwrap();
        assert_eq!(ids(g.order_to(g.output).unwrap()), [1, mid, b]);
        g.remove(mid).unwrap();
        assert_eq!(ids(g.order_to(g.output).unwrap()), [1, b]);
        g.validate().unwrap();
    }

    #[test]
    fn parallel_nodes_share_a_mixer_that_dissolves() {
        let mut g = NodeGraph::default();
        let a = g.add_parallel(1).unwrap();
        let b = g.add_parallel(1).unwrap();
        let mixer = g.node(g.output).unwrap();
        assert_eq!(mixer.inputs, [1, a, b]);
        g.remove(a).unwrap();
        g.remove(b).unwrap();
        assert_eq!(g.output, 1);
        assert_eq!(g.nodes.len(), 1);
    }

    #[test]
    fn loops_are_refused() {
        let mut g = NodeGraph::default();
        let b = g.append(Corrector::default());
        assert_eq!(g.connect(b, 1, 0), Err(GraphError::Loop));
        g.node_mut(1).unwrap().inputs[0] = b;
        assert_eq!(g.validate(), Err(GraphError::Loop));
    }

    #[test]
    fn graph_survives_json() {
        let mut g = NodeGraph::default();
        g.add_layer(1).unwrap();
        let text = serde_json::to_string(&g).unwrap();
        assert_eq!(serde_json::from_str::<NodeGraph>(&text).unwrap(), g);
    }
}
