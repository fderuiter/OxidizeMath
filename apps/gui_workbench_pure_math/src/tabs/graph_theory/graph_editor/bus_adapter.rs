//! Unified [`WorkspaceBus`] adapter for [`GraphEditorTool`]: publishes one canonical
//! `Arc<SharedGraphSnapshot>` per revision for both workspace sync and pane pipelines.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{snapshot::MAX_NEXT_NODE_ID, GraphEditorTool, MAX_GRAPH_EDGES, MAX_GRAPH_NODES};
use crate::accessibility::AccessibleHoverText;
use crate::app::bus::{
    publish_pane_graph, publish_shared_graph, read_shared_graph, SharedGraphSnapshot, WorkspaceBus,
    MAX_DATAFLOW_GRAPH_EDGES, MAX_DATAFLOW_GRAPH_NODES, MAX_SHARED_GRAPH_EDGES,
    MAX_SHARED_GRAPH_NODES, SESSION_MAX_BUS_EDGES, SESSION_MAX_BUS_NODES,
};
use eframe::egui::{self, Pos2};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

impl GraphEditorTool {
    /// Computes a deterministic structural + geometric fingerprint for copy-on-write publication.
    #[must_use]
    pub fn topology_bus_fingerprint(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let is_directed = self.directed_edges || self.braess.config.enabled;
        is_directed.hash(&mut h);
        self.node_positions.len().hash(&mut h);
        for (&id, pos) in &self.node_positions {
            id.hash(&mut h);
            pos.x.to_bits().hash(&mut h);
            pos.y.to_bits().hash(&mut h);
        }
        self.edges.len().hash(&mut h);
        for &(u, v, w) in &self.edges {
            u.hash(&mut h);
            v.hash(&mut h);
            w.to_bits().hash(&mut h);
        }
        h.finish()
    }

    /// Builds a canonical [`SharedGraphSnapshot`] from the editor's current nodes and signed edges.
    #[must_use]
    pub fn to_shared_graph(&self, revision: u64) -> SharedGraphSnapshot {
        let is_directed = self.directed_edges || self.braess.config.enabled;
        let raw_nodes: Vec<(usize, [f32; 2])> = self
            .node_positions
            .iter()
            .map(|(&id, pos)| (id, [pos.x, pos.y]))
            .collect();
        SharedGraphSnapshot::from_raw_bounded(
            revision.max(1),
            is_directed,
            &raw_nodes,
            &self.edges,
            SESSION_MAX_BUS_NODES,
            SESSION_MAX_BUS_EDGES,
        )
    }

    /// Exports a bounded `0..N` canonical [`SharedGraphSnapshot`] (`N <= 200`) for pane pipelines.
    #[must_use]
    pub fn export_topology_payload(&self) -> Option<SharedGraphSnapshot> {
        if self.node_positions.is_empty() {
            return None;
        }
        let is_directed = self.directed_edges || self.braess.config.enabled;
        let raw_nodes: Vec<(usize, [f32; 2])> = self
            .node_positions
            .iter()
            .map(|(&id, pos)| (id, [pos.x, pos.y]))
            .collect();
        Some(SharedGraphSnapshot::from_raw_bounded(
            self.compute_state_revision(),
            is_directed,
            &raw_nodes,
            &self.edges,
            MAX_DATAFLOW_GRAPH_NODES,
            MAX_DATAFLOW_GRAPH_EDGES,
        ))
    }

    /// Hydrates `GraphEditorTool` from an existing [`SharedGraphSnapshot`] when opened empty on a live bus.
    pub fn hydrate_from_shared_graph(&mut self, shared: &SharedGraphSnapshot) {
        self.node_positions.clear();
        self.edges.clear();

        let mut max_id = 0usize;
        for (&id, &norm_pos) in shared.node_ids.iter().zip(&shared.normalized_positions) {
            if self.node_positions.len() >= MAX_GRAPH_NODES || id >= MAX_NEXT_NODE_ID {
                continue;
            }
            if !norm_pos[0].is_finite() || !norm_pos[1].is_finite() {
                continue;
            }
            let x = 100.0 + norm_pos[0].clamp(0.0, 1.0) * 420.0;
            let y = 80.0 + norm_pos[1].clamp(0.0, 1.0) * 320.0;
            self.node_positions.insert(id, Pos2::new(x, y));
            max_id = max_id.max(id.saturating_add(1));
        }

        for &(u_idx, v_idx, w) in &shared.edges {
            if self.edges.len() >= MAX_GRAPH_EDGES {
                break;
            }
            if let (Some(&u_id), Some(&v_id)) =
                (shared.node_ids.get(u_idx), shared.node_ids.get(v_idx))
            {
                if w.is_finite()
                    && self.node_positions.contains_key(&u_id)
                    && self.node_positions.contains_key(&v_id)
                {
                    self.edges.push((u_id, v_id, w));
                }
            }
        }

        self.next_node_id = max_id;
        self.selected_node = None;
        self.edge_anchor = None;
        self.selected_edge = None;
        self.rebuild_graph();
        self.bump_revision();
        self.last_published_revision = self.revision;
    }

    /// Publishes an immutable [`SharedGraphSnapshot`] onto [`WorkspaceBus`] when nodes, positions, or edges change.
    pub fn publish_shared_topology(&self, ctx: &egui::Context) -> Option<Arc<SharedGraphSnapshot>> {
        let bus = WorkspaceBus::from_context_or_insert(ctx);
        if self.node_positions.is_empty() && bus.latest_graph().is_none() {
            return None;
        }
        let fp = self.topology_bus_fingerprint();
        let is_directed = self.directed_edges || self.braess.config.enabled;
        let raw_nodes: Vec<(usize, [f32; 2])> = self
            .node_positions
            .iter()
            .map(|(&id, pos)| (id, [pos.x, pos.y]))
            .collect();
        let (snap, changed) =
            bus.publish_graph_if_changed(fp, is_directed, &raw_nodes, &self.edges)?;
        if changed && WorkspaceBus::is_link_topology_enabled(ctx) {
            ctx.request_repaint();
        }
        Some(snap)
    }

    /// Synchronizes local graph edits to [`WorkspaceBus`] and active pane pipeline outputs in one pass.
    pub(super) fn sync_workspace_bus(&mut self, ctx: &egui::Context) {
        if self.revision == 0
            && self.node_positions.is_empty()
            && self.edges.is_empty()
            && self.last_published_revision == 0
        {
            if let Some(existing) = read_shared_graph(ctx) {
                if !existing.is_empty() {
                    self.hydrate_from_shared_graph(&existing);
                }
            }
            return;
        }

        if self.revision != self.last_published_revision {
            let published = if WorkspaceBus::is_link_topology_enabled(ctx) {
                self.publish_shared_topology(ctx)
            } else {
                Some(publish_shared_graph(ctx, self.to_shared_graph(1)))
            };
            if let Some(arc) = published {
                let (pipe_snap, _) = arc.clamped_to_budget(MAX_DATAFLOW_GRAPH_NODES);
                publish_pane_graph(ctx, pipe_snap);
            }
            self.last_published_revision = self.revision;
        } else if let Some(existing) = read_shared_graph(ctx) {
            if !self.node_positions.is_empty() {
                let (pipe_snap, _) = existing.clamped_to_budget(MAX_DATAFLOW_GRAPH_NODES);
                publish_pane_graph(ctx, pipe_snap);
            }
        } else if let Some(payload) = self.export_topology_payload() {
            publish_pane_graph(ctx, Arc::new(payload));
        }
    }

    /// Renders directed-edge toggle and shared topology bus status/clamping badges in the sidebar.
    pub(super) fn show_bus_bridge_controls(&mut self, ui: &mut egui::Ui) {
        let prev = self.directed_edges;
        if ui
            .checkbox(&mut self.directed_edges, "Directed Edges (Synapses)")
            .accessible_hover_text("Publish edges as directed u -> v synapses on the Workspace Bus")
            .changed()
            && self.directed_edges != prev
        {
            if self.braess.config.enabled {
                self.recompute_braess();
            }
            self.bump_revision();
        }
        if self.node_positions.len() > MAX_SHARED_GRAPH_NODES
            || self.edges.len() > MAX_SHARED_GRAPH_EDGES
        {
            ui.small(format!(
                "Shared Bus cap: <= {MAX_SHARED_GRAPH_NODES} nodes, <= {MAX_SHARED_GRAPH_EDGES} edges"
            ));
        }
    }

    /// Programmatically adds a node at `pos`, returning its assigned editor node ID.
    pub fn insert_node_at(&mut self, pos: Pos2) -> usize {
        self.push_undo_snapshot();
        let id = self.next_node_id;
        let idx = self.graph.add_node(pos);
        self.node_indices.insert(id, idx);
        self.node_positions.insert(id, pos);
        self.next_node_id += 1;
        self.bump_revision();
        id
    }

    /// Programmatically adds or updates a weighted edge `(u, v, weight)`.
    pub fn upsert_weighted_edge(&mut self, u: usize, v: usize, weight: f64) -> bool {
        if u == v
            || !weight.is_finite()
            || !self.node_positions.contains_key(&u)
            || !self.node_positions.contains_key(&v)
        {
            return false;
        }
        self.push_undo_snapshot();
        if let Some(existing) = self.edges.iter_mut().find(|(eu, ev, _)| {
            (*eu == u && *ev == v) || (!self.directed_edges && *eu == v && *ev == u)
        }) {
            existing.2 = weight;
        } else {
            self.edges.push((u, v, weight));
            self.braess.edge_latencies.push(super::AffineLatency {
                a: 0.0,
                b: weight.max(0.0),
            });
        }
        self.rebuild_graph();
        if self.braess.config.enabled {
            self.recompute_braess();
        }
        self.bump_revision();
        true
    }

    /// Programmatically removes any edge connecting `u` and `v`.
    pub fn remove_edge_between(&mut self, u: usize, v: usize) -> bool {
        let Some(pos) = self
            .edges
            .iter()
            .position(|&(eu, ev, _)| (eu == u && ev == v) || (eu == v && ev == u))
        else {
            return false;
        };
        self.push_undo_snapshot();
        self.edges.remove(pos);
        if pos < self.braess.edge_latencies.len() {
            self.braess.edge_latencies.remove(pos);
        }
        self.selected_edge = None;
        self.rebuild_graph();
        if self.braess.config.enabled {
            self.recompute_braess();
        }
        self.bump_revision();
        true
    }

    /// Recomputes Wardrop congestion routing on the active graph.
    pub fn recompute_braess(&mut self) {
        super::braess_host::recompute_braess(self);
    }

    /// Populates the 4-node Braess diamond network (`s=0, u=1, v=2, t=3`) with optional shortcut.
    pub fn load_braess_preset(&mut self, shortcut_enabled: bool) {
        super::braess_host::load_braess_preset(self, shortcut_enabled);
    }

    /// Enables or removes the zero-cost `u -> v` (`1 -> 2`) shortcut edge.
    pub fn set_braess_shortcut(&mut self, enabled: bool) {
        super::braess_host::set_braess_shortcut(self, enabled);
    }

    pub(crate) fn insert_new_edge(&mut self, u: usize, v: usize) {
        super::braess_host::insert_new_edge(self, u, v);
    }

    pub(crate) fn apply_braess_action(&mut self, action: super::braess::BraessUiAction) {
        super::braess_host::apply_braess_action(self, action);
    }

    pub(crate) fn click_add_edge(&mut self) {
        super::braess_host::click_add_edge(self);
    }

    pub(crate) fn remove_node_by_id(&mut self, node_id: usize) -> usize {
        super::braess_host::remove_node_by_id(self, node_id)
    }

    pub(crate) fn remove_edge_at_index(&mut self, edge_idx: usize) -> Option<(usize, usize, f64)> {
        super::braess_host::remove_edge_at_index(self, edge_idx)
    }

    pub(crate) fn click_remove(&mut self) {
        super::braess_host::click_remove(self);
    }

    pub(crate) fn compute_state_revision(&self) -> u64 {
        super::snapshot::compute_state_revision(self)
    }

    pub(crate) fn bump_revision(&mut self) {
        super::snapshot::bump_revision(self);
    }

    pub(crate) fn serialize_borrowed_state(&self) -> Option<String> {
        super::snapshot::serialize_borrowed_state(self)
    }

    pub(crate) fn check_finite_graph(&self) -> bool {
        super::snapshot::check_finite_graph(self)
    }

    pub(crate) fn load_serialized_state(&mut self, state: &str) -> Result<(), String> {
        super::snapshot::load_serialized_state(self, state)
    }

    /// Saves the current graph and congestion state onto the bounded undo stack.
    pub fn push_undo_snapshot(&mut self) {
        super::snapshot::push_undo_snapshot(self);
    }

    /// Restores the most recent undo snapshot.
    pub fn undo(&mut self) {
        super::snapshot::undo(self);
    }

    /// Reapplies the most recently undone snapshot.
    pub fn redo(&mut self) {
        super::snapshot::redo(self);
    }

    /// Inserts a new graph node using keyboard navigation inside `viewport`.
    pub fn insert_node_from_keyboard(&mut self, viewport: egui::Rect) {
        super::keyboard::insert_node_from_keyboard(self, viewport);
    }

    #[cfg(test)]
    pub(crate) fn connect_selected_node_to_next(&mut self) {
        super::keyboard::connect_selected_node_to_next(self);
    }
}
