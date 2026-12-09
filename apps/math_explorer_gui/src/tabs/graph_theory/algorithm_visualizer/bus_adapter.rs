//! Unified workspace bus adapter for [`super::AlgorithmVisualizerTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{AlgorithmVisualizerState, AlgorithmVisualizerTool};
use crate::app::bus::{
    read_shared_graph, sync_consumer_follow_flag, SharedGraphSnapshot, TopologySource,
    WorkspaceBus, SESSION_MAX_BUS_EDGES, SESSION_MAX_BUS_NODES,
};
use eframe::egui::{self, Pos2};
use math_explorer::pure_math::graph_theory::graph::Graph;
use std::sync::Arc;

impl AlgorithmVisualizerTool {
    pub(super) fn apply_loaded_topology_state(
        &mut self,
        loaded: &AlgorithmVisualizerState,
    ) -> Result<(), String> {
        if let Some(ref g) = loaded.frozen_graph {
            g.validate(SESSION_MAX_BUS_NODES, SESSION_MAX_BUS_EDGES)?;
        }
        self.synced_bus_revision = None;
        if let Some(compact) = &loaded.custom_topology {
            compact.validate()?;
            self.active_shared_graph = None;
            self.load_compact_topology(compact);
        } else if let Some(ref g) = loaded.frozen_graph {
            self.apply_shared_graph(Arc::new(g.clone()));
        } else if self.is_custom_topology || self.active_shared_graph.take().is_some() {
            self.applied_bus_revision = 0;
            self.build_sample_graph();
        }
        let check_local = !loaded.follow_workspace_graph
            || loaded.custom_topology.is_some()
            || loaded.topology_source == TopologySource::LocalPreset;
        if let Some(id) = loaded.start_node {
            if check_local && !self.node_indices.contains_key(&id) {
                return Err(format!("Unknown start_node id: {id}"));
            }
            if id >= SESSION_MAX_BUS_NODES {
                return Err(format!("start_node id out of bounds: {id}"));
            }
        }
        if let Some(sink) = loaded.sink_node {
            if (check_local && !self.node_indices.contains_key(&sink))
                || sink >= SESSION_MAX_BUS_NODES
                || Some(sink) == loaded.start_node
            {
                return Err(format!("Invalid sink_node id: {sink}"));
            }
        }
        Ok(())
    }

    /// Applies a canonical [`SharedGraphSnapshot`] onto the algorithm visualizer graph.
    pub(crate) fn apply_shared_graph(&mut self, shared: Arc<SharedGraphSnapshot>) {
        if shared.is_empty() {
            return;
        }
        self.graph = Graph::new();
        self.node_indices.clear();
        self.node_positions.clear();
        self.edges.clear();

        let mapped = shared.map_positions_to_bounds(60.0, 60.0, 360.0, 320.0);
        for (idx, &orig_id) in shared.node_ids.iter().enumerate() {
            let [x, y] = mapped[idx];
            let pos = Pos2::new(x, y);
            let g_idx = self.graph.add_node(pos);
            self.node_indices.insert(orig_id, g_idx);
            self.node_positions.insert(orig_id, pos);
        }

        for &(u, v, w) in &shared.edges {
            if let (Some(&u_id), Some(&v_id)) = (shared.node_ids.get(u), shared.node_ids.get(v)) {
                if let (Some(&u_idx), Some(&v_idx)) =
                    (self.node_indices.get(&u_id), self.node_indices.get(&v_id))
                {
                    let cost = w.abs().max(0.01);
                    self.edges.push((u_id, v_id, cost));
                    self.graph.add_edge(u_idx, v_idx, cost);
                }
            }
        }

        self.directed = shared.directed;
        self.is_custom_topology = false;
        if self
            .start_node
            .is_none_or(|id| !self.node_indices.contains_key(&id))
        {
            self.start_node = shared.node_ids.first().copied();
        }
        if let Some(id) = self.start_node {
            self.focused_node = id;
        }
        self.sink_node = self
            .sink_node
            .filter(|id| self.node_positions.contains_key(id) && Some(*id) != self.start_node)
            .or_else(|| self.effective_sink_node(self.start_node));
        self.applied_bus_revision = shared.revision;
        self.active_shared_graph = Some(shared);
        self.bump_revision();
        self.run_algorithm();
    }

    /// Synchronizes this tool's graph with `WorkspaceBus` (link-topology mode or follow-workspace mode).
    pub fn sync_shared_topology(&mut self, ctx: &egui::Context) {
        if let Some(snap) = WorkspaceBus::active_graph_for(ctx, self.topology_source) {
            if self.synced_bus_revision != Some(snap.revision) {
                let rev = snap.revision;
                self.apply_shared_graph(snap);
                self.synced_bus_revision = Some(rev);
            }
            return;
        }
        if self.synced_bus_revision.take().is_some() {
            self.applied_bus_revision = 0;
            self.active_shared_graph = None;
            self.build_sample_graph();
            self.bump_revision();
        }
        if !WorkspaceBus::is_link_topology_enabled(ctx) {
            self.sync_from_bus(ctx);
        }
    }

    pub(super) fn sync_from_bus(&mut self, ctx: &egui::Context) {
        if self.topology_source == TopologySource::LocalPreset {
            if self.active_shared_graph.take().is_some() && !self.is_custom_topology {
                self.applied_bus_revision = 0;
                self.build_sample_graph();
                self.bump_revision();
            }
            return;
        }
        if sync_consumer_follow_flag(
            ctx,
            &mut self.follow_workspace_graph,
            "Algorithm Visualizer",
        ) && self.follow_workspace_graph
        {
            self.is_custom_topology = false;
            self.applied_bus_revision = 0;
        }
        if !self.follow_workspace_graph {
            return;
        }
        if let Some(shared) = read_shared_graph(ctx) {
            if shared.revision != self.applied_bus_revision {
                self.apply_shared_graph(shared);
            }
        }
    }

    /// Returns the currently synced workspace bus revision, if active.
    #[cfg(all(test, feature = "epidemiology"))]
    #[must_use]
    pub fn synced_bus_revision(&self) -> Option<u64> {
        self.synced_bus_revision
    }

    /// Returns the number of vertices currently active in the visualizer.
    #[cfg(all(test, feature = "epidemiology"))]
    #[must_use]
    pub fn active_node_count(&self) -> usize {
        self.node_positions.len()
    }

    #[cfg(all(
        test,
        feature = "biology",
        feature = "applied",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn visit_count(&self) -> usize {
        self.visit_order.len()
    }
}
