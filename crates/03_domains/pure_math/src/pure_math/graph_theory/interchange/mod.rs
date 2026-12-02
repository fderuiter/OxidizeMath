//! Deterministic Graphviz `.dot`, `.graphml`, and weighted `.csv` topology interchange codecs.

mod csv;
mod dot;
mod graphml;

pub use csv::{parse_edge_csv, to_edge_csv};
pub use dot::{parse_dot, to_dot, to_styled_dot};
pub use graphml::{parse_graphml, to_graphml};

use super::error::GraphTheoryError;
use std::collections::{BTreeMap, BTreeSet};

/// Maximum vertex count permitted when importing or serializing an [`InterchangeGraph`].
pub const MAX_INTERCHANGE_VERTICES: usize = 256;

/// Maximum edge count permitted when importing or serializing an [`InterchangeGraph`].
pub const MAX_INTERCHANGE_EDGES: usize = 2048;

/// Canonical vertex record with optional finite 2D layout coordinates and display label.
#[derive(Clone, Debug, PartialEq)]
pub struct InterchangeNode {
    /// Non-negative integer vertex identifier.
    pub id: usize,
    /// Optional finite `(x, y)` layout position.
    pub pos: Option<(f64, f64)>,
    /// Optional human-readable vertex label.
    pub label: Option<String>,
}

/// Canonical weighted edge record connecting `source` to `target`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterchangeEdge {
    /// Source endpoint vertex identifier.
    pub source: usize,
    /// Target endpoint vertex identifier.
    pub target: usize,
    /// Finite scalar edge weight or capacity.
    pub weight: f64,
}

/// Canonical bounded graph representation shared across `.dot`, `.graphml`, and `.csv` codecs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InterchangeGraph {
    /// `true` for directed (`digraph`), `false` for undirected (`graph`).
    pub directed: bool,
    /// Deterministically ordered vertex table keyed by vertex `id`.
    pub nodes: BTreeMap<usize, InterchangeNode>,
    /// Ordered edge list.
    pub edges: Vec<InterchangeEdge>,
}

/// Optional Graphviz `.dot` styling attributes for an individual vertex.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DotNodeStyle {
    /// Stroke color (e.g., `"#1f77b4"`).
    pub color: Option<String>,
    /// Interior fill color (e.g., `"#ff7f0e"`).
    pub fillcolor: Option<String>,
    /// Border stroke width in points.
    pub penwidth: Option<f64>,
    /// External annotation label (`xlabel`).
    pub xlabel: Option<String>,
}

/// Optional Graphviz `.dot` styling attributes for an individual edge.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DotEdgeStyle {
    /// Edge stroke color (e.g., `"#2ca02c"`).
    pub color: Option<String>,
    /// Edge stroke width in points.
    pub penwidth: Option<f64>,
    /// External edge annotation label (`xlabel`, e.g., flow or cut status).
    pub xlabel: Option<String>,
}

/// Active solver or invariant visual overlay serialized into styled `.dot` exports.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DotStyleOverlay {
    /// Optional top-level graph caption (`label`).
    pub graph_label: Option<String>,
    /// Per-vertex style overrides keyed by vertex `id`.
    pub node_styles: BTreeMap<usize, DotNodeStyle>,
    /// Per-edge style overrides keyed by index in [`InterchangeGraph::edges`].
    pub edge_styles: BTreeMap<usize, DotEdgeStyle>,
}

impl InterchangeGraph {
    /// Creates an empty undirected (`directed == false`) or directed (`directed == true`) topology.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(directed: bool) -> Self {
        Self {
            directed,
            nodes: BTreeMap::new(),
            edges: Vec::new(),
        }
    }

    /// Inserts or updates a vertex after checking finite coordinates and vertex count bounds.
    #[verified_engine::verified]
    pub fn insert_node(&mut self, node: InterchangeNode) -> Result<(), GraphTheoryError> {
        if let Some((x, y)) = node.pos
            && (!x.is_finite() || !y.is_finite())
        {
            return Err(GraphTheoryError::InvalidCoordinate {
                node: node.id,
                x,
                y,
            });
        }
        if !self.nodes.contains_key(&node.id) && self.nodes.len() >= MAX_INTERCHANGE_VERTICES {
            return Err(GraphTheoryError::VertexLimitExceeded {
                count: self.nodes.len() + 1,
                max: MAX_INTERCHANGE_VERTICES,
            });
        }
        self.nodes.insert(node.id, node);
        Ok(())
    }

    /// Ensures vertex `id` exists in `nodes`, inserting a default coordinate-free record if absent.
    #[verified_engine::verified]
    pub fn ensure_node(&mut self, id: usize) -> Result<(), GraphTheoryError> {
        self.ensure_node_with_label(id, None)
    }

    #[verified_engine::verified]
    pub(super) fn ensure_node_with_label(
        &mut self,
        id: usize,
        fallback_label: Option<String>,
    ) -> Result<(), GraphTheoryError> {
        if let Some(existing) = self.nodes.get_mut(&id) {
            if existing.label.is_none() && fallback_label.is_some() {
                existing.label = fallback_label;
            }
            return Ok(());
        }
        self.insert_node(InterchangeNode {
            id,
            pos: None,
            label: fallback_label,
        })
    }

    /// Appends a weighted edge, auto-registering missing endpoints and enforcing size/finiteness bounds.
    #[verified_engine::verified]
    pub fn push_edge(
        &mut self,
        source: usize,
        target: usize,
        weight: f64,
    ) -> Result<(), GraphTheoryError> {
        if !weight.is_finite() {
            return Err(GraphTheoryError::InvalidWeight { value: weight });
        }
        if self.edges.len() >= MAX_INTERCHANGE_EDGES {
            return Err(GraphTheoryError::EdgeLimitExceeded {
                count: self.edges.len() + 1,
                max: MAX_INTERCHANGE_EDGES,
            });
        }
        self.ensure_node(source)?;
        self.ensure_node(target)?;
        self.edges.push(InterchangeEdge {
            source,
            target,
            weight,
        });
        Ok(())
    }

    /// Validates vertex/edge caps, endpoint existence, and coordinate/weight finiteness.
    #[verified_engine::verified]
    pub fn validate(&self) -> Result<(), GraphTheoryError> {
        if self.nodes.len() > MAX_INTERCHANGE_VERTICES {
            return Err(GraphTheoryError::VertexLimitExceeded {
                count: self.nodes.len(),
                max: MAX_INTERCHANGE_VERTICES,
            });
        }
        if self.edges.len() > MAX_INTERCHANGE_EDGES {
            return Err(GraphTheoryError::EdgeLimitExceeded {
                count: self.edges.len(),
                max: MAX_INTERCHANGE_EDGES,
            });
        }
        for (&id, node) in &self.nodes {
            if node.id != id {
                return Err(GraphTheoryError::UnknownEndpoint { node: node.id });
            }
            if let Some((x, y)) = node.pos
                && (!x.is_finite() || !y.is_finite())
            {
                return Err(GraphTheoryError::InvalidCoordinate { node: id, x, y });
            }
        }
        for edge in &self.edges {
            if !self.nodes.contains_key(&edge.source) {
                return Err(GraphTheoryError::UnknownEndpoint { node: edge.source });
            }
            if !self.nodes.contains_key(&edge.target) {
                return Err(GraphTheoryError::UnknownEndpoint { node: edge.target });
            }
            if !edge.weight.is_finite() {
                return Err(GraphTheoryError::InvalidWeight { value: edge.weight });
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct TokenResolver {
    explicit_bare: BTreeSet<usize>,
    reserved_ids: BTreeSet<usize>,
    sym_table: BTreeMap<String, usize>,
    next_sym_id: usize,
}

impl TokenResolver {
    #[verified_engine::verified(alloc_ok = "formatter")]
    pub(super) fn observe_all<I, S>(&mut self, tokens: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let raw_tokens: Vec<String> = tokens.into_iter().map(|s| s.as_ref().to_string()).collect();
        for tok in &raw_tokens {
            let trimmed = tok.trim();
            if let Ok(id) = trimmed.parse::<usize>()
                && id.to_string() == trimmed
            {
                self.explicit_bare.insert(id);
                self.reserved_ids.insert(id);
            }
        }
        for tok in &raw_tokens {
            let trimmed = tok.trim();
            if let Some(rest) = trimmed.strip_prefix('n')
                && let Ok(id) = rest.parse::<usize>()
                && format!("n{id}") == trimmed
                && !self.explicit_bare.contains(&id)
            {
                self.reserved_ids.insert(id);
            }
        }
    }

    #[verified_engine::verified(alloc_ok = "formatter")]
    pub(super) fn resolve(&mut self, raw: &str) -> (usize, Option<String>) {
        let trimmed = raw.trim();
        if let Ok(id) = trimmed.parse::<usize>()
            && id.to_string() == trimmed
        {
            return (id, None);
        }
        if let Some(rest) = trimmed.strip_prefix('n')
            && let Ok(id) = rest.parse::<usize>()
            && format!("n{id}") == trimmed
            && !self.explicit_bare.contains(&id)
        {
            return (id, None);
        }
        if let Some(&existing) = self.sym_table.get(trimmed) {
            return (existing, Some(trimmed.to_string()));
        }
        while self.reserved_ids.contains(&self.next_sym_id) {
            self.next_sym_id = self.next_sym_id.saturating_add(1);
        }
        let assigned = self.next_sym_id;
        self.reserved_ids.insert(assigned);
        self.next_sym_id = self.next_sym_id.saturating_add(1);
        self.sym_table.insert(trimmed.to_string(), assigned);
        (assigned, Some(trimmed.to_string()))
    }
}

#[verified_engine::verified(alloc_ok = "formatter")]
pub(super) fn format_f64(val: f64) -> String {
    let clean = if val == 0.0 { 0.0 } else { val };
    let s = clean.to_string();
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        format!("{s}.0")
    } else {
        s
    }
}

// [cite:graph_parameters_rust]
