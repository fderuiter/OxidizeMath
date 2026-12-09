//! Canonical graph, point-cloud, scalar-field, and epidemic-trace payloads for [`super::WorkspaceBus`].

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::HashMap;
use std::sync::Arc;

/// Maximum node count published for live CSR workspace topology snapshots.
#[allow(dead_code)]
pub const MAX_SHARED_GRAPH_NODES: usize = 256;
/// Maximum edge count published for live CSR workspace topology snapshots.
#[allow(dead_code)]
pub const MAX_SHARED_GRAPH_EDGES: usize = 2_048;
/// Upper bound on graph vertices routed over pane pipelines and pipeline URLs.
pub const MAX_DATAFLOW_GRAPH_NODES: usize = 200;
/// Upper bound on graph edges routed over pane pipelines.
#[allow(dead_code)]
pub const MAX_DATAFLOW_GRAPH_EDGES: usize = 2_000;
/// Upper bound on 3D landmarks routed over pane pipelines.
#[allow(dead_code)]
pub const MAX_DATAFLOW_LANDMARKS: usize = 64;
/// Upper bound on 3D landmarks stored in workspace-wide [`SharedPointCloud3D`].
#[allow(dead_code)]
pub const MAX_SHARED_LANDMARKS: usize = 128;
/// Upper bound per axis on 2D scalar field grids routed over pane pipelines.
#[allow(dead_code)]
pub const MAX_DATAFLOW_FIELD_DIM: usize = 64;
/// Maximum neuron count ingested by `NeuralNetworkVizTool` from a shared graph.
#[allow(dead_code)]
pub const MAX_HH_NEURON_BUDGET: usize = 32;
/// Alias for [`MAX_HH_NEURON_BUDGET`] used by neural topology clamping.
#[allow(dead_code)]
pub const MAX_NEURAL_SHARED_NODES: usize = MAX_HH_NEURON_BUDGET;
/// Maximum contact-network node count simulated live in `NetworkPropagationTool`.
#[allow(dead_code)]
pub const MAX_EPIDEMIC_NODE_BUDGET: usize = 500;
/// Maximum spatial game node count simulated live in `ReplicatorDynamicsTool`.
#[allow(dead_code)]
pub const MAX_GAME_NODE_BUDGET: usize = 500;
/// Maximum graph spin count simulated live in `IsingModelTool`.
#[allow(dead_code)]
pub const MAX_SPIN_NODE_BUDGET: usize = 1_000;
/// Maximum node count accepted when validating `.mws` session bus snapshots.
pub const SESSION_MAX_BUS_NODES: usize = 2_000;
/// Maximum edge count accepted when validating `.mws` session bus snapshots.
pub const SESSION_MAX_BUS_EDGES: usize = 10_000;
/// Maximum trajectory sample count accepted in `.mws` epidemic trace snapshots.
pub const SESSION_MAX_TRACE_POINTS: usize = 2_000;
/// Maximum node count accepted when validating `#state=` URL graph payloads.
pub const URL_MAX_BUS_NODES: usize = 500;
/// Maximum edge count accepted when validating `#state=` URL graph payloads.
pub const URL_MAX_BUS_EDGES: usize = 2_000;
/// Maximum trajectory sample count accepted in `#state=` URL epidemic trace payloads.
pub const URL_MAX_TRACE_POINTS: usize = 512;

/// Per-tool topology ingestion mode persisted as a compact tag in tool JSON and URL state.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TopologySource {
    /// Subscribes to workspace bus revisions whenever `Link Topology` or `Follow Workspace Graph` is active.
    #[default]
    SharedBus,
    /// Opts this pane out of workspace topology sync and preserves its local preset topology.
    LocalPreset,
}

impl TopologySource {
    /// Predicate used by `#[serde(skip_serializing_if = "TopologySource::is_default")]`.
    #[must_use]
    pub fn is_default(&self) -> bool {
        matches!(self, Self::SharedBus)
    }

    /// Human-readable UI label for the topology source mode.
    #[allow(dead_code)]
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::SharedBus => "Shared Bus",
            Self::LocalPreset => "Local Preset",
        }
    }
}

/// Normalized 2D node record used for backwards-compatible JSON serialization of [`SharedGraphSnapshot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedNode {
    /// Stable user-facing node identifier from `GraphEditorTool` or preset topology.
    pub id: usize,
    /// Normalized viewport coordinates `[x, y]` in `[0.0, 1.0]^2`.
    pub norm_pos: [f32; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SharedGraphWire {
    revision: u64,
    nodes: Vec<SharedNode>,
    edges: Vec<(usize, usize, f64)>,
}

/// Canonical immutable graph snapshot shared across workspace buses, pane pipelines, and session JSON.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SharedGraphSnapshot {
    /// Monotonically increasing topology revision (`>= 1` once published).
    pub revision: u64,
    /// Whether the authored graph had directed edges enabled.
    pub directed: bool,
    /// Sorted editor node IDs mapped to contiguous `0..n` indices.
    pub node_ids: Vec<usize>,
    /// Raw 2D canvas positions `[x, y]` for each node in `0..n`.
    pub positions: Vec<[f32; 2]>,
    /// Viewport-normalized `[0.0, 1.0]^2` coordinates for cross-tool 2D layout mapping.
    pub normalized_positions: Vec<[f32; 2]>,
    /// Compact signed edges `(u_idx, v_idx, weight)` indexing into `0..node_ids.len()`.
    pub edges: Vec<(usize, usize, f64)>,
    /// Unclamped source node count before applying any cap.
    pub original_node_count: usize,
    /// Unclamped source edge count before applying any cap.
    pub original_edge_count: usize,
    /// True if `original_node_count` exceeded the publication cap.
    pub clamped_nodes: bool,
    /// True if `original_edge_count` exceeded the publication cap.
    pub clamped_edges: bool,
}

impl Serialize for SharedGraphSnapshot {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let nodes: Vec<SharedNode> = self
            .node_ids
            .iter()
            .zip(&self.normalized_positions)
            .map(|(&id, &norm_pos)| SharedNode { id, norm_pos })
            .collect();
        SharedGraphWire {
            revision: self.revision,
            nodes,
            edges: self.edges.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SharedGraphSnapshot {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = SharedGraphWire::deserialize(deserializer)?;
        Ok(Self::from_nodes_and_edges(
            wire.revision,
            wire.nodes,
            wire.edges,
        ))
    }
}

fn normalize_raw_positions(positions: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if positions.is_empty() {
        return Vec::new();
    }
    if positions.len() == 1 {
        return vec![[0.5, 0.5]];
    }
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for &[x, y] in positions {
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return vec![[0.5, 0.5]; positions.len()];
    }
    let (span_x, span_y) = (max_x - min_x, max_y - min_y);
    positions
        .iter()
        .map(|&[x, y]| {
            let nx = if span_x > 1e-4 && x.is_finite() {
                (0.1 + 0.8 * ((x - min_x) / span_x)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let ny = if span_y > 1e-4 && y.is_finite() {
                (0.1 + 0.8 * ((y - min_y) / span_y)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            [nx, ny]
        })
        .collect()
}

impl SharedGraphSnapshot {
    /// Builds an unbounded [`SharedGraphSnapshot`] from pre-validated node IDs, positions, and compact edges.
    #[allow(dead_code)]
    #[must_use]
    pub fn from_unbounded_parts(
        revision: u64,
        directed: bool,
        node_ids: Vec<usize>,
        positions: Vec<[f32; 2]>,
        edges: Vec<(usize, usize, f64)>,
    ) -> Self {
        let normalized_positions = normalize_raw_positions(&positions);
        let original_node_count = node_ids.len();
        let original_edge_count = edges.len();
        Self {
            revision: revision.max(1),
            directed,
            node_ids,
            positions,
            normalized_positions,
            edges,
            original_node_count,
            original_edge_count,
            clamped_nodes: false,
            clamped_edges: false,
        }
    }

    /// Builds a [`SharedGraphSnapshot`] from legacy [`SharedNode`] records and compact edges.
    #[must_use]
    pub fn from_nodes_and_edges(
        revision: u64,
        nodes: Vec<SharedNode>,
        edges: Vec<(usize, usize, f64)>,
    ) -> Self {
        let node_ids: Vec<usize> = nodes.iter().map(|n| n.id).collect();
        let normalized_positions: Vec<[f32; 2]> = nodes.iter().map(|n| n.norm_pos).collect();
        let positions = normalized_positions.clone();
        let original_node_count = node_ids.len();
        let original_edge_count = edges.len();
        Self {
            revision,
            directed: false,
            node_ids,
            positions,
            normalized_positions,
            edges,
            original_node_count,
            original_edge_count,
            clamped_nodes: false,
            clamped_edges: false,
        }
    }

    /// Builds a sanitized, bounded [`SharedGraphSnapshot`] from raw `(node_id, [x, y])` and `(u_id, v_id, w)` slices.
    #[allow(dead_code)]
    #[must_use]
    pub fn from_raw_bounded(
        revision: u64,
        directed: bool,
        raw_nodes: &[(usize, [f32; 2])],
        raw_edges: &[(usize, usize, f64)],
        max_nodes: usize,
        max_edges: usize,
    ) -> Self {
        let mut sorted: Vec<(usize, [f32; 2])> = raw_nodes.to_vec();
        sorted.sort_by_key(|&(id, _)| id);
        sorted.dedup_by_key(|(id, _)| *id);
        let original_node_count = sorted.len();
        let clamped_nodes = original_node_count > max_nodes;
        sorted.truncate(max_nodes);

        let mut node_ids = Vec::with_capacity(sorted.len());
        let mut positions = Vec::with_capacity(sorted.len());
        let mut id_to_idx = HashMap::with_capacity(sorted.len());
        for (idx, (id, mut pos)) in sorted.into_iter().enumerate() {
            if !pos[0].is_finite() {
                pos[0] = 0.0;
            }
            if !pos[1].is_finite() {
                pos[1] = 0.0;
            }
            id_to_idx.insert(id, idx);
            node_ids.push(id);
            positions.push(pos);
        }
        let normalized_positions = normalize_raw_positions(&positions);
        let (edges, clamped_edges) =
            compact_bounded_edges(raw_edges, &id_to_idx, directed, max_edges);
        Self {
            revision: revision.max(1),
            directed,
            node_ids,
            positions,
            normalized_positions,
            edges,
            original_node_count,
            original_edge_count: raw_edges.len(),
            clamped_nodes,
            clamped_edges,
        }
    }

    /// Returns the number of vertices in this snapshot.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.node_ids.len()
    }

    /// Returns `true` when this snapshot contains no vertices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.node_ids.is_empty()
    }

    /// Returns the original node count if this snapshot was clamped on publication.
    #[allow(dead_code)]
    #[must_use]
    pub fn truncated_from(&self) -> Option<usize> {
        self.clamped_nodes.then_some(self.original_node_count)
    }

    /// Validates structural bounds, coordinate finiteness, and endpoint indices.
    pub fn validate(&self, max_nodes: usize, max_edges: usize) -> Result<(), String> {
        if self.node_ids.len() > max_nodes {
            return Err(format!(
                "SharedGraphSnapshot node count ({}) exceeds limit ({max_nodes})",
                self.node_ids.len()
            ));
        }
        if self.edges.len() > max_edges {
            return Err(format!(
                "SharedGraphSnapshot edge count ({}) exceeds limit ({max_edges})",
                self.edges.len()
            ));
        }
        for &[x, y] in &self.normalized_positions {
            if !x.is_finite()
                || !y.is_finite()
                || !(-0.01..=1.01).contains(&x)
                || !(-0.01..=1.01).contains(&y)
            {
                return Err(
                    "SharedGraphSnapshot contains non-finite or out-of-range coordinates".into(),
                );
            }
        }
        let n = self.node_ids.len();
        for &(u, v, w) in &self.edges {
            if u >= n || v >= n || u == v || !w.is_finite() {
                return Err(
                    "SharedGraphSnapshot contains invalid edge endpoint or non-finite weight"
                        .into(),
                );
            }
        }
        Ok(())
    }

    /// Clamps this graph to `max_nodes`, returning `(clamped_graph, Some(original_count))` if truncated.
    #[allow(dead_code)]
    #[must_use]
    pub fn clamped_to_budget(self: &Arc<Self>, max_nodes: usize) -> (Arc<Self>, Option<usize>) {
        let orig = self.original_node_count.max(self.node_ids.len());
        if self.node_ids.len() <= max_nodes {
            let reported = (orig > max_nodes).then_some(orig);
            return (Arc::clone(self), reported);
        }
        let edges = self
            .edges
            .iter()
            .copied()
            .filter(|&(u, v, _)| u < max_nodes && v < max_nodes)
            .collect();
        (
            Arc::new(Self {
                revision: self.revision,
                directed: self.directed,
                node_ids: self.node_ids[..max_nodes].to_vec(),
                positions: self.positions[..max_nodes].to_vec(),
                normalized_positions: self.normalized_positions[..max_nodes].to_vec(),
                edges,
                original_node_count: orig,
                original_edge_count: self.original_edge_count,
                clamped_nodes: true,
                clamped_edges: self.clamped_edges,
            }),
            Some(orig),
        )
    }

    /// Builds an undirected neighbor list from positive-weight (`w > 0.0`) active edges.
    #[allow(dead_code)]
    #[must_use]
    pub fn positive_adjacency(&self) -> Vec<Vec<usize>> {
        let mut adj = vec![Vec::new(); self.node_ids.len()];
        for &(u, v, w) in &self.edges {
            if w > 0.0 && u < adj.len() && v < adj.len() && u != v {
                if !adj[u].contains(&v) {
                    adj[u].push(v);
                }
                if !adj[v].contains(&u) {
                    adj[v].push(u);
                }
            }
        }
        adj
    }

    /// Maps normalized node positions into `[min_x..=max_x] x [min_y..=max_y]`.
    #[allow(dead_code)]
    #[must_use]
    pub fn map_positions_to_bounds(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
    ) -> Vec<[f32; 2]> {
        let w = (max_x - min_x).max(1.0);
        let h = (max_y - min_y).max(1.0);
        self.normalized_positions
            .iter()
            .map(|&[nx, ny]| {
                [
                    min_x + nx.clamp(0.0, 1.0) * w,
                    min_y + ny.clamp(0.0, 1.0) * h,
                ]
            })
            .collect()
    }

    /// Centers and scales up to `limit` raw vertex coordinates into `[-half_span, half_span]^2`.
    #[allow(dead_code)]
    #[must_use]
    pub fn centered_positions(&self, limit: usize, half_span: f32) -> Vec<[f32; 2]> {
        let count = self.positions.len().min(limit);
        let raw = &self.positions[..count];
        if raw.is_empty() {
            return Vec::new();
        }
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for &[x, y] in raw {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let max_extent = ((max_x - min_x).max(max_y - min_y) * 0.5).max(1.0);
        let scale = half_span / max_extent;
        raw.iter()
            .map(|&[x, y]| [(x - cx) * scale, (y - cy) * scale])
            .collect()
    }
}

#[allow(dead_code)]
fn compact_bounded_edges(
    raw_edges: &[(usize, usize, f64)],
    id_to_idx: &HashMap<usize, usize>,
    directed: bool,
    max_edges: usize,
) -> (Vec<(usize, usize, f64)>, bool) {
    let mut clamped_edges = raw_edges.len() > max_edges;
    let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(raw_edges.len().min(max_edges));
    for &(u_id, v_id, w) in raw_edges {
        if !w.is_finite() {
            continue;
        }
        let (Some(&u), Some(&v)) = (id_to_idx.get(&u_id), id_to_idx.get(&v_id)) else {
            continue;
        };
        if u == v {
            continue;
        }
        let (a, b) = if directed || u < v { (u, v) } else { (v, u) };
        if let Some(slot) = edges.iter_mut().find(|(ea, eb, _)| *ea == a && *eb == b) {
            slot.2 = w;
        } else if edges.len() >= max_edges {
            clamped_edges = true;
            break;
        } else {
            edges.push((a, b, w));
        }
    }
    (edges, clamped_edges)
}
