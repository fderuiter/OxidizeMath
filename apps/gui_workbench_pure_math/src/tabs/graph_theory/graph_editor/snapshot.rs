#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{AffineLatency, BraessCongestionConfig, GraphEditorTool};
use eframe::egui::Pos2;
use serde::ser::{Serialize, SerializeMap, Serializer};
use std::collections::BTreeMap;

/// Undo/redo snapshot of node positions, edges, and affine congestion state.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphSnapshot {
    /// Node coordinates keyed by editor node ID.
    pub node_positions: BTreeMap<usize, Pos2>,
    /// Edge tuples `(u, v, weight)`.
    pub edges: Vec<(usize, usize, f64)>,
    /// Currently selected node ID.
    pub selected_node: Option<usize>,
    /// Next monotonic node ID counter.
    pub next_node_id: usize,
    /// Per-edge affine latency functions.
    pub edge_latencies: Vec<AffineLatency>,
    /// Congestion routing settings.
    pub congestion: BraessCongestionConfig,
    /// Whether editor edges are directed (`u -> v`) or undirected.
    pub directed_edges: bool,
}

/// Maximum undo history entries retained per `GraphEditorTool`.
pub const MAX_SNAPSHOTS: usize = 50;

/// Maximum number of vertices permitted in `GraphEditorTool` to keep $O(|V|^2)$ force-directed layouts responsive.
pub const MAX_GRAPH_NODES: usize = 500;

/// Maximum number of edges permitted in `GraphEditorTool` presets, sessions, and interactive edits.
pub const MAX_GRAPH_EDGES: usize = 2_000;

/// Reserved headroom below `u32::MAX` for loaded graph node counters.
pub(crate) const NODE_ID_HEADROOM: usize = 65_536;

/// Maximum `next_node_id` accepted when loading serialized graph states.
pub(crate) const MAX_NEXT_NODE_ID: usize = (u32::MAX as usize) - NODE_ID_HEADROOM;

pub(super) struct BorrowedNodePositions<'a>(pub(super) &'a BTreeMap<usize, Pos2>);

impl Serialize for BorrowedNodePositions<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (&id, pos) in self.0 {
            map.serialize_entry(&id, &(pos.x, pos.y))?;
        }
        map.end()
    }
}

#[derive(serde::Serialize)]
pub(super) struct SerializedGraphStateRef<'a> {
    pub(super) node_positions: BorrowedNodePositions<'a>,
    pub(super) edges: &'a [(usize, usize, f64)],
    pub(super) selected_node: Option<usize>,
    pub(super) next_node_id: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) edge_latencies: Option<&'a [AffineLatency]>,
    #[serde(skip_serializing_if = "BraessCongestionConfig::is_default")]
    pub(super) congestion: &'a BraessCongestionConfig,
}

/// Owned serializable snapshot of `GraphEditorTool` state for presets and URLs.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerializedGraphState {
    /// Node coordinates keyed by ID.
    pub node_positions: BTreeMap<usize, (f32, f32)>,
    /// Edge tuples `(u, v, weight)`.
    pub edges: Vec<(usize, usize, f64)>,
    /// Optional selected node ID.
    pub selected_node: Option<usize>,
    /// Next monotonic node ID counter.
    pub next_node_id: usize,
    /// Optional per-edge affine congestion latency functions $l_e(f_e) = a_e f_e + b_e$.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edge_latencies: Vec<AffineLatency>,
    /// Optional Braess congestion routing settings.
    #[serde(default, skip_serializing_if = "BraessCongestionConfig::is_default")]
    pub congestion: BraessCongestionConfig,
}

impl SerializedGraphState {
    /// Validates node/edge count caps, finiteness, node counter headroom, node index existence, and affine latency bounds.
    pub fn validate(&self) -> Result<(), crate::GuiError> {
        self.validate_counts_and_ids()?;
        if !self
            .node_positions
            .values()
            .all(|(x, y)| x.is_finite() && y.is_finite())
        {
            return Err(crate::GuiError::from(
                "Node coordinates must be finite".to_string(),
            ));
        }
        if !self.edges.iter().all(|&(u, v, w)| {
            self.node_positions.contains_key(&u)
                && self.node_positions.contains_key(&v)
                && w.is_finite()
        }) {
            return Err(crate::GuiError::from(
                "Edges must reference existing nodes with finite weights".to_string(),
            ));
        }
        if let Some(sel) = self.selected_node {
            if !self.node_positions.contains_key(&sel) {
                return Err(crate::GuiError::from(format!(
                    "selected_node {sel} does not exist"
                )));
            }
        }
        if !self.edge_latencies.is_empty() && self.edge_latencies.len() != self.edges.len() {
            return Err(crate::GuiError::from(
                "edge_latencies length must match edges".to_string(),
            ));
        }
        if !self
            .edge_latencies
            .iter()
            .all(|l| l.a.is_finite() && l.b.is_finite())
            || !self.congestion.total_demand.is_finite()
        {
            return Err(crate::GuiError::from(
                "Congestion parameters must be finite".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_counts_and_ids(&self) -> Result<(), crate::GuiError> {
        if self.node_positions.len() > MAX_GRAPH_NODES {
            return Err(crate::GuiError::from(format!(
                "Graph node count ({}) exceeds maximum allowed limit ({MAX_GRAPH_NODES})",
                self.node_positions.len()
            )));
        }
        if self.edges.len() > MAX_GRAPH_EDGES {
            return Err(crate::GuiError::from(format!(
                "Graph edge count ({}) exceeds maximum allowed limit ({MAX_GRAPH_EDGES})",
                self.edges.len()
            )));
        }
        if self.next_node_id > MAX_NEXT_NODE_ID {
            return Err(crate::GuiError::from(format!(
                "next_node_id ({}) exceeds safe headroom limit ({MAX_NEXT_NODE_ID})",
                self.next_node_id
            )));
        }
        if let Some(&max_id) = self.node_positions.keys().next_back() {
            if self.next_node_id <= max_id {
                return Err(crate::GuiError::from(format!(
                    "next_node_id ({}) must exceed maximum node ID ({max_id})",
                    self.next_node_id
                )));
            }
        }
        Ok(())
    }
}

pub(super) fn compute_state_revision(tool: &GraphEditorTool) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    tool.revision.hash(&mut h);
    tool.node_positions.len().hash(&mut h);
    tool.edges.len().hash(&mut h);
    tool.selected_node.hash(&mut h);
    tool.next_node_id.hash(&mut h);
    tool.directed_edges.hash(&mut h);
    tool.braess.config.enabled.hash(&mut h);
    tool.braess.config.shortcut_enabled.hash(&mut h);
    tool.braess.config.source_node.hash(&mut h);
    tool.braess.config.sink_node.hash(&mut h);
    tool.braess.config.total_demand.to_bits().hash(&mut h);
    tool.braess.config.prediction.hash(&mut h);
    h.finish().max(1)
}

pub(super) fn bump_revision(tool: &mut GraphEditorTool) {
    tool.revision = tool.revision.wrapping_add(1).max(1);
}

pub(super) fn serialize_borrowed_state(tool: &GraphEditorTool) -> Option<String> {
    let include_lats = tool.braess.has_custom_state(&tool.edges)
        && tool.braess.edge_latencies.len() == tool.edges.len();
    serde_json::to_string(&SerializedGraphStateRef {
        node_positions: BorrowedNodePositions(&tool.node_positions),
        edges: &tool.edges,
        selected_node: tool.selected_node,
        next_node_id: tool.next_node_id,
        edge_latencies: include_lats.then_some(tool.braess.edge_latencies.as_slice()),
        congestion: &tool.braess.config,
    })
    .ok()
}

pub(super) fn check_finite_graph(tool: &GraphEditorTool) -> bool {
    tool.node_positions.len() <= MAX_GRAPH_NODES
        && tool.edges.len() <= MAX_GRAPH_EDGES
        && tool.next_node_id <= MAX_NEXT_NODE_ID
        && tool
            .node_positions
            .keys()
            .next_back()
            .is_none_or(|&max_id| tool.next_node_id > max_id)
        && tool
            .node_positions
            .values()
            .all(|p| p.x.is_finite() && p.y.is_finite())
        && tool.edges.iter().all(|&(_, _, w)| w.is_finite())
        && tool.braess.edge_latencies.iter().all(|l| l.is_valid())
        && tool.braess.config.total_demand.is_finite()
}

fn matches_serialized_state(tool: &GraphEditorTool, loaded: &SerializedGraphState) -> bool {
    let lats_match = if loaded.edge_latencies.is_empty() {
        !tool.braess.has_custom_state(&tool.edges)
    } else {
        tool.braess.edge_latencies == loaded.edge_latencies
    };
    lats_match
        && tool.braess.config == loaded.congestion
        && tool.next_node_id == loaded.next_node_id
        && tool.selected_node == loaded.selected_node
        && tool.edges == loaded.edges
        && tool.node_positions.len() == loaded.node_positions.len()
        && tool.node_positions.iter().all(|(&id, &pos)| {
            loaded
                .node_positions
                .get(&id)
                .is_some_and(|&(x, y)| pos.x == x && pos.y == y)
        })
}

pub(super) fn load_serialized_state(tool: &mut GraphEditorTool, state: &str) -> Result<(), String> {
    crate::framework::InteractiveToolExt::state_bounds(tool).validate_json(state)?;
    let loaded: SerializedGraphState =
        serde_json::from_str(state).map_err(|e| format!("Invalid graph state: {e}"))?;
    loaded.validate()?;
    if matches_serialized_state(tool, &loaded) {
        tool.edge_anchor = tool
            .edge_anchor
            .filter(|id| tool.node_positions.contains_key(id));
        tool.selected_edge = tool.selected_edge.filter(|&idx| idx < tool.edges.len());
        return Ok(());
    }
    tool.node_positions = loaded
        .node_positions
        .into_iter()
        .map(|(id, (x, y))| (id, Pos2::new(x, y)))
        .collect();
    tool.edges = loaded.edges;
    tool.selected_node = loaded.selected_node;
    tool.edge_anchor = None;
    tool.selected_edge = None;
    tool.next_node_id = loaded.next_node_id;
    tool.braess.edge_latencies = loaded
        .edge_latencies
        .into_iter()
        .map(|l| AffineLatency::clamped(l.a, l.b))
        .collect();
    tool.braess.sync_with_edges(&tool.edges);
    tool.braess.config = loaded.congestion;
    tool.braess.config.total_demand = tool.braess.config.total_demand.clamp(0.1, 10.0);
    tool.directed_edges = tool.braess.config.enabled;
    tool.dragged_node = None;
    tool.undo_stack.clear();
    tool.redo_stack.clear();
    bump_revision(tool);
    tool.rebuild_graph();
    if tool.braess.config.enabled {
        tool.recompute_braess();
    }
    Ok(())
}

fn build_current_snapshot(tool: &GraphEditorTool) -> GraphSnapshot {
    GraphSnapshot {
        node_positions: tool.node_positions.clone(),
        edges: tool.edges.clone(),
        selected_node: tool.selected_node,
        next_node_id: tool.next_node_id,
        edge_latencies: tool.braess.edge_latencies.clone(),
        congestion: tool.braess.config.clone(),
        directed_edges: tool.directed_edges,
    }
}

pub(super) fn push_undo_snapshot(tool: &mut GraphEditorTool) {
    bump_revision(tool);
    let snapshot = build_current_snapshot(tool);
    tool.undo_stack.push(snapshot);
    if tool.undo_stack.len() > MAX_SNAPSHOTS {
        tool.undo_stack.remove(0);
    }
    tool.redo_stack.clear();
}

pub(super) fn undo(tool: &mut GraphEditorTool) {
    if let Some(previous_state) = tool.undo_stack.pop() {
        let current_state = build_current_snapshot(tool);
        tool.redo_stack.push(current_state);
        restore_snapshot(tool, previous_state);
    }
}

pub(super) fn redo(tool: &mut GraphEditorTool) {
    if let Some(next_state) = tool.redo_stack.pop() {
        let current_state = build_current_snapshot(tool);
        tool.undo_stack.push(current_state);
        restore_snapshot(tool, next_state);
    }
}

pub(super) fn restore_snapshot(tool: &mut GraphEditorTool, snapshot: GraphSnapshot) {
    bump_revision(tool);
    tool.node_positions = snapshot.node_positions;
    tool.edges = snapshot.edges;
    tool.selected_node = snapshot
        .selected_node
        .filter(|id| tool.node_positions.contains_key(id));
    tool.edge_anchor = None;
    tool.selected_edge = None;
    tool.next_node_id = snapshot.next_node_id;
    tool.braess.edge_latencies = snapshot.edge_latencies;
    tool.braess.sync_with_edges(&tool.edges);
    tool.braess.config = snapshot.congestion;
    tool.directed_edges = snapshot.directed_edges;
    tool.rebuild_graph();
    if tool.braess.config.enabled {
        tool.recompute_braess();
    }
}

pub(super) const STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Interactive Graph Layout",
    "domain": "graph_theory",
    "timestamp": "2026-11-16T00:00:00Z"
  },
  "config": {
    "node_positions": {
      "0": [300.0, 220.0],
      "1": [200.0, 140.0],
      "2": [400.0, 140.0],
      "3": [400.0, 300.0],
      "4": [200.0, 300.0]
    },
    "edges": [
      [0, 1, 1.0],
      [0, 2, 1.0],
      [0, 3, 1.0],
      [0, 4, 1.0],
      [1, 2, 1.0],
      [2, 3, 1.0],
      [3, 4, 1.0],
      [4, 1, 1.0]
    ],
    "selected_node": 0,
    "next_node_id": 5
  }
}"#;

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "GraphEditorTool",
        display_name: "Graph Editor",
        domain: "graph_theory",
        tags: &["wardrop", "braess", "congestion", "force-directed", "routing"],
        legacy_aliases: &[],
        module_tokens: &["dijkstra"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(GraphEditorTool::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for GraphEditorTool {
    fn theory_description(&self) -> String {
        format!(
            "Combinatorial graph structure $G = (V, E)$ with $|V| = {}$ nodes and $|E| = {}$ edges under force-directed spring-electrical embedding and Wardrop congestion equilibrium $l_e(f_e) = a_e f_e + b_e$.",
            self.node_positions.len(),
            self.edges.len()
        )
    }
    fn phonetic_description(&self) -> String {
        "Combinatorial graph theory and Wardrop network congestion equilibrium".into()
    }
    fn theory_citation(&self) -> String {
        "Graph Drawing by Force-Directed Placement (Fruchterman & Reingold, 1991); Über ein Paradoxon aus der Verkehrsplanung (Braess, 1968)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "graph_editor_starter",
        title: "Interactive Graph Layout",
        description: "Interactive graph editor with circular, grid, and Fruchterman-Reingold force-directed layouts.",
        category: "Graph Theory",
        icon: "🕸️",
        domain: "graph_theory",
        tool_name: Some("GraphEditorTool"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}
