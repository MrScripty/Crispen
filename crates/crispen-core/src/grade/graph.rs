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

/// What the identifier of a script starts with; its name in the project follows.
pub const SCRIPT: &str = "dctl:";

/// A plug-in or script and its settings. The core runs scripts, but only carries plug-ins.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Effect {
    /// Identifier such as `net.example.blur`, or `dctl:` and the name of a script.
    pub plugin: String,
    /// Parameters that differ from the plug-in's defaults.
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
}

impl Effect {
    /// The name of the script that it runs.
    pub fn script(&self) -> Option<&str> {
        self.plugin.strip_prefix(SCRIPT)
    }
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
    /// The compound it belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compound: Option<CompoundId>,
    /// Position in the node editor.
    #[serde(default)]
    pub position: [f32; 2],
}

pub type CompoundId = u32;

/// Nodes that are handled as one. They stay part of the graph like any others.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Compound {
    pub id: CompoundId,
    #[serde(default)]
    pub label: String,
    /// While it is off, the image passes by all of its nodes.
    #[serde(default = "enabled")]
    pub enabled: bool,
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
    #[error("compound {0} does not exist")]
    UnknownCompound(CompoundId),
    #[error("node {0} is in a compound already")]
    InCompound(NodeId),
    #[error("a compound needs at least one node")]
    EmptyCompound,
    #[error("these nodes cannot be a compound: node {0} lies between them")]
    Between(NodeId),
    #[error(
        "these nodes cannot be a compound: more than one of their images is used outside. Add the node that joins them"
    )]
    ManyImages,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compounds: Vec<Compound>,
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
            compounds: Vec::new(),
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
            compound: None,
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
        let id = self.insert_after(after, corrector);
        let id = id.expect("the output node exists");
        self.leave_compound(id);
        id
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
        let compounds = self.next_compound();
        self.compounds.extend(other.compounds.iter().map(|c| {
            let id = c.id + compounds;
            Compound { id, ..c.clone() }
        }));
        for n in &other.nodes {
            let mut n = n.clone();
            n.compound = n.compound.map(|c| c + compounds);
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
        self.join_compound_of(after, &[id]);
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
        self.join_compound_of(before, &[id]);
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
        self.join_compound_of(beside, &[id]);
        if existing.is_none() {
            self.join_compound_of(beside, &[mixer_id]);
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
        self.join_compound_of(after, &[ids[0], ids[1], ids[2], c]);
        Ok(ids)
    }

    fn next_compound(&self) -> CompoundId {
        self.compounds.iter().map(|c| c.id).max().unwrap_or(0) + 1
    }

    fn join_compound_of(&mut self, id: NodeId, new: &[NodeId]) {
        let compound = self.node(id).ok().and_then(|n| n.compound);
        let new = self.nodes.iter_mut().filter(|n| new.contains(&n.id));
        new.for_each(|n| n.compound = compound);
    }

    fn leave_compound(&mut self, id: NodeId) {
        if let Ok(n) = self.node_mut(id) {
            n.compound = None;
        }
    }

    /// Whether neither the node nor its compound is turned off.
    pub fn is_on(&self, n: &Node) -> bool {
        let off = |id| self.compounds.iter().any(|c| c.id == id && !c.enabled);
        n.enabled && !n.compound.is_some_and(off)
    }

    pub fn compound(&self, id: CompoundId) -> Result<&Compound, GraphError> {
        let found = self.compounds.iter().find(|c| c.id == id);
        found.ok_or(GraphError::UnknownCompound(id))
    }

    pub fn compound_mut(&mut self, id: CompoundId) -> Result<&mut Compound, GraphError> {
        let found = self.compounds.iter_mut().find(|c| c.id == id);
        found.ok_or(GraphError::UnknownCompound(id))
    }

    pub fn members(&self, id: CompoundId) -> impl Iterator<Item = &Node> + Clone {
        self.nodes.iter().filter(move |n| n.compound == Some(id))
    }

    /// Handle these nodes as one from now on. Only one of their images may be used by
    /// others, and no other node may lie between them.
    pub fn make_compound(
        &mut self,
        nodes: &[NodeId],
        label: &str,
    ) -> Result<CompoundId, GraphError> {
        if nodes.is_empty() {
            return Err(GraphError::EmptyCompound);
        }
        for &id in nodes {
            if self.node(id)?.compound.is_some() {
                return Err(GraphError::InCompound(id));
            }
        }
        for n in self.nodes.iter().filter(|n| !nodes.contains(&n.id)) {
            let after = nodes.iter().any(|&m| self.depends_on(n.id, m));
            if after && nodes.iter().any(|&m| self.depends_on(m, n.id)) {
                return Err(GraphError::Between(n.id));
            }
        }
        if self.used_outside(nodes).count() > 1 {
            return Err(GraphError::ManyImages);
        }
        let id = self.next_compound();
        self.compounds.push(Compound {
            id,
            label: label.to_owned(),
            enabled: true,
        });
        let members = self.nodes.iter_mut().filter(|n| nodes.contains(&n.id));
        members.for_each(|n| n.compound = Some(id));
        Ok(id)
    }

    /// Those of the nodes whose image other nodes or the output use.
    fn used_outside<'a>(&'a self, nodes: &'a [NodeId]) -> impl Iterator<Item = NodeId> + 'a {
        let others = self.nodes.iter().filter(|n| !nodes.contains(&n.id));
        // A key mixer reads keys.
        let others = others.filter(|n| n.kind != NodeKind::KeyMixer);
        let read: HashSet<NodeId> = others.flat_map(|n| n.inputs.iter().copied()).collect();
        let used = move |id: &NodeId| *id == self.output || read.contains(id);
        nodes.iter().copied().filter(used)
    }

    /// The node whose image leaves a compound.
    pub fn compound_end(&self, id: CompoundId) -> Result<NodeId, GraphError> {
        self.compound(id)?;
        let nodes: Vec<NodeId> = self.members(id).map(|n| n.id).collect();
        if let Some(end) = self.used_outside(&nodes).last() {
            return Ok(end);
        }
        // Not connected to anything yet: the one that no other of them builds on.
        let inner = |node: &NodeId| self.members(id).any(|n| n.inputs.contains(node));
        let last = nodes.iter().copied().rfind(|n| !inner(n));
        last.or(nodes.last().copied())
            .ok_or(GraphError::EmptyCompound)
    }

    /// The nodes whose images a compound works on. The first is what it passes on
    /// while it is off.
    pub fn compound_inputs(&self, id: CompoundId) -> Result<Vec<NodeId>, GraphError> {
        let mut at = self.compound_end(id)?;
        let inside = |n: NodeId| self.node(n).is_ok_and(|n| n.compound == Some(id));
        while inside(at) {
            at = *self
                .node(at)?
                .inputs
                .first()
                .ok_or(GraphError::NoInput(at))?;
        }
        let mut all = vec![at];
        let images = self.members(id).filter(|n| n.kind != NodeKind::KeyMixer);
        for &i in images.flat_map(|n| &n.inputs) {
            if !inside(i) && !all.contains(&i) {
                all.push(i);
            }
        }
        Ok(all)
    }

    /// Connect the image output of `from` to one of [`Self::compound_inputs`].
    pub fn connect_compound(
        &mut self,
        from: NodeId,
        id: CompoundId,
        slot: usize,
    ) -> Result<(), GraphError> {
        if from != INPUT {
            self.node(from)?;
        }
        let inputs = self.compound_inputs(id)?;
        let was = inputs[slot.min(inputs.len() - 1)];
        if self.members(id).any(|n| self.depends_on(from, n.id)) {
            return Err(GraphError::Loop);
        }
        let members = self.nodes.iter_mut().filter(|n| n.compound == Some(id));
        for n in members.filter(|n| n.kind != NodeKind::KeyMixer) {
            let same = n.inputs.iter_mut().filter(|i| **i == was);
            same.for_each(|i| *i = from);
        }
        Ok(())
    }

    /// Add nodes around a compound as if it were a single node. `add` gets the node
    /// whose image leaves it, and returns a new one.
    pub fn beside_compound(
        &mut self,
        id: CompoundId,
        add: impl FnOnce(&mut Self, NodeId) -> Result<NodeId, GraphError>,
    ) -> Result<NodeId, GraphError> {
        let (end, first) = (self.compound_end(id)?, self.next_id());
        let (own, source) = (self.node(end)?.inputs[0], self.compound_inputs(id)?[0]);
        let new = add(self, end)?;
        for n in self.nodes.iter_mut().filter(|n| n.id >= first) {
            n.compound = None;
            // A branch beside it starts from what goes into it.
            let same = n.inputs.iter_mut().filter(|i| **i == own && own != end);
            same.for_each(|i| *i = source);
        }
        Ok(new)
    }

    /// Insert a serial corrector in front of a compound.
    pub fn insert_before_compound(
        &mut self,
        id: CompoundId,
        corrector: Corrector,
    ) -> Result<NodeId, GraphError> {
        let source = self.compound_inputs(id)?[0];
        let left = self.members(id).map(|n| n.position);
        let [x, y] = left
            .min_by(|a, b| a[0].total_cmp(&b[0]))
            .unwrap_or_default();
        for n in self.nodes.iter_mut().filter(|n| n.position[0] >= x) {
            n.position[0] += NODE_SPACING;
        }
        let kind = NodeKind::Corrector {
            corrector: Box::new(corrector),
        };
        let new = self.push(kind, vec![source], [x, y]);
        self.connect_compound(new, id, 0)?;
        Ok(new)
    }

    /// Make the nodes of a compound separate nodes again.
    pub fn dissolve_compound(&mut self, id: CompoundId) -> Result<(), GraphError> {
        self.compound(id)?;
        let members = self.nodes.iter_mut().filter(|n| n.compound == Some(id));
        members.for_each(|n| n.compound = None);
        self.compounds.retain(|c| c.id != id);
        Ok(())
    }

    /// Delete a compound with its nodes, joining what goes in to what it fed.
    pub fn remove_compound(&mut self, id: CompoundId) -> Result<(), GraphError> {
        let (end, source) = (self.compound_end(id)?, self.compound_inputs(id)?[0]);
        self.redirect(end, source, &[]);
        while let Some(n) = self.members(id).last().map(|n| n.id) {
            self.remove(n)?;
        }
        self.compounds.retain(|c| c.id != id);
        Ok(())
    }

    /// Forget compounds that have no nodes left.
    pub fn tidy(&mut self) {
        let used: HashSet<_> = self.nodes.iter().filter_map(|n| n.compound).collect();
        self.compounds.retain(|c| used.contains(&c.id));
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
        let mut compounds = HashSet::new();
        for c in &self.compounds {
            if !compounds.insert(c.id) {
                return Err(GraphError::UnknownCompound(c.id));
            }
        }
        for n in &self.nodes {
            if let Some(c) = n.compound.filter(|c| !compounds.contains(c)) {
                return Err(GraphError::UnknownCompound(c));
            }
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
    fn a_compound_is_handled_like_one_node() {
        // 1 → (2 ∥ 3 → mixer 4) → 5
        let mut g = NodeGraph::default();
        let two = g.append(Corrector::default());
        let three = g.add_parallel(two).unwrap();
        let mixer = g.output;
        let last = g.append(Corrector::default());
        assert_eq!(g.make_compound(&[], ""), Err(GraphError::EmptyCompound));
        let between = GraphError::Between(two);
        assert_eq!(g.make_compound(&[1, last, mixer, three], ""), Err(between));
        let many = g.make_compound(&[two, three], "");
        assert_eq!(many, Err(GraphError::ManyImages));
        let c = g.make_compound(&[two, three, mixer], "Skin").unwrap();
        let again = g.make_compound(&[two], "");
        assert_eq!(again, Err(GraphError::InCompound(two)));
        assert_eq!(g.compound_end(c).unwrap(), mixer);
        assert_eq!(g.compound_inputs(c).unwrap(), [1]);
        g.validate().unwrap();

        // Off as a whole, whatever its nodes are.
        g.compound_mut(c).unwrap().enabled = false;
        assert!(!g.is_on(g.node(two).unwrap()) && g.is_on(g.node(last).unwrap()));

        // Beside a node of it means inside, beside itself outside.
        let inside = g.insert_after(two, Corrector::default()).unwrap();
        assert_eq!(g.node(inside).unwrap().compound, Some(c));
        let mut around = g.clone();
        let before = around.insert_before_compound(c, Corrector::default());
        let before = before.unwrap();
        assert_eq!(around.compound_inputs(c).unwrap(), [before]);
        let after = around.beside_compound(c, |g, end| g.insert_after(end, Corrector::default()));
        let after = after.unwrap();
        assert_eq!(around.node(after).unwrap().inputs, [mixer]);
        assert_eq!(around.node(last).unwrap().inputs, [after]);
        let beside = around.beside_compound(c, |g, end| g.add_parallel(end));
        let beside = around.node(beside.unwrap()).unwrap();
        assert_eq!((&beside.inputs[..], beside.compound), (&[before][..], None));
        let joined = around.node(after).unwrap().inputs[0];
        assert_eq!(around.node(joined).unwrap().inputs, [mixer, beside.id]);
        assert_eq!(around.members(c).count(), 4);
        around.validate().unwrap();
        let back = around.connect_compound(last, c, 0);
        assert_eq!(back, Err(GraphError::Loop));

        // Behind another grade it stays a compound of its own.
        let mut two_of_them = g.clone();
        two_of_them.append_graph(&g);
        assert_eq!(two_of_them.compounds.len(), 2);
        two_of_them.validate().unwrap();
        let other = two_of_them.compounds[1].id;
        assert_eq!(two_of_them.members(other).count(), 4);

        let mut apart = g.clone();
        apart.dissolve_compound(c).unwrap();
        assert!(apart.compounds.is_empty() && apart.nodes.len() == 6);
        apart.validate().unwrap();
        g.remove_compound(c).unwrap();
        assert_eq!(ids(g.order_to(g.output).unwrap()), [1, last]);
        assert_eq!(g.nodes.len(), 2);
        g.validate().unwrap();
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
