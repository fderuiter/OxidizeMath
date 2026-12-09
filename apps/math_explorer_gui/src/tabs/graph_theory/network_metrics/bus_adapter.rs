//! Unified workspace bus adapter and sidebar metric controls for [`super::NetworkMetricsTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{MetricType, NetworkMetricsState, NetworkMetricsTool};
use crate::app::bus::{
    read_shared_graph, sync_consumer_follow_flag, SharedGraphSnapshot, TopologySource,
    WorkspaceBus, SESSION_MAX_BUS_EDGES, SESSION_MAX_BUS_NODES,
};
use crate::framework::InteractiveTool;
use eframe::egui::{self, Pos2};
use math_explorer::pure_math::graph_theory::graph::Graph;
use std::sync::Arc;

impl NetworkMetricsTool {
    pub(super) fn render_metric_selector(&mut self, ui: &mut egui::Ui) {
        ui.label("Select Metric to Visualize:");
        let mut changed = false;
        for (metric, label) in [
            (MetricType::DegreeCentrality, "Degree Centrality"),
            (MetricType::ClosenessCentrality, "Closeness Centrality"),
            (
                MetricType::ClusteringCoefficient,
                "Local Clustering Coefficient",
            ),
        ] {
            if ui
                .radio_value(&mut self.selected_metric, metric, label)
                .clicked()
            {
                changed = true;
            }
        }
        if changed {
            self.bump_revision();
            self.compute_metrics();
        }
    }

    pub(super) fn render_invariants_summary(&mut self, ui: &mut egui::Ui) {
        ui.heading("Structural Invariants");
        if let Some(d) = self.global_diameter {
            ui.label(format!("Diameter: {d}"));
        } else {
            ui.label("Diameter: undefined (disconnected)");
        }
        if let Some(c) = self.global_clustering {
            ui.label(format!("Avg Clustering Coefficient: {c:.3}"));
        }
        ui.label(format!("Degeneracy k: {}", self.global_degeneracy));
        let tw_mode = if self.node_positions.len() <= 24 {
            "exact"
        } else {
            "min-fill UB"
        };
        ui.label(format!(
            "Treewidth tw(G): {} ({tw_mode})",
            self.global_treewidth
        ));
        ui.label(format!(
            "Vertex Cover |C| (2-approx): {}",
            self.vertex_cover_nodes.len()
        ));
        if ui
            .checkbox(
                &mut self.highlight_vertex_cover,
                "Highlight Vertex Cover Modulator",
            )
            .changed()
        {
            self.bump_revision();
        }
    }

    /// Applies a canonical [`SharedGraphSnapshot`] onto the network metrics graph.
    pub(crate) fn apply_shared_graph(&mut self, shared: Arc<SharedGraphSnapshot>) {
        if shared.is_empty() {
            return;
        }
        self.graph = Graph::new();
        self.node_indices.clear();
        self.node_positions.clear();
        self.edges.clear();

        let mapped = shared.map_positions_to_bounds(50.0, 50.0, 370.0, 330.0);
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
                    let edge_w = w.abs().max(0.1);
                    self.edges.push((u_id, v_id, w));
                    self.graph.add_edge(u_idx, v_idx, edge_w);
                }
            }
        }

        self.directed = shared.directed;
        self.is_custom_topology = false;
        self.applied_bus_revision = shared.revision;
        self.active_shared_graph = Some(shared);
        self.bump_revision();
        self.compute_metrics();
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
        if sync_consumer_follow_flag(ctx, &mut self.follow_workspace_graph, "Network Metrics")
            && self.follow_workspace_graph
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

    /// Returns the number of nodes currently analyzed.
    #[cfg(all(test, feature = "epidemiology"))]
    #[must_use]
    pub fn active_node_count(&self) -> usize {
        self.node_positions.len()
    }

    /// Returns the active node count in the metrics graph.
    #[cfg(all(
        test,
        feature = "biology",
        feature = "applied",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.node_positions.len()
    }

    pub(super) fn save_metrics_state(&self) -> Option<String> {
        let on_bus = self.synced_bus_revision.is_some();
        let custom_topology = (!on_bus && self.is_custom_topology)
            .then(|| self.export_shared_topology().to_compact_state());
        let frozen_graph = (!self.follow_workspace_graph && !self.is_custom_topology)
            .then(|| self.active_shared_graph.as_deref().cloned())
            .flatten();
        serde_json::to_string(&NetworkMetricsState {
            selected_metric: self.selected_metric,
            highlight_vertex_cover: self.highlight_vertex_cover,
            follow_workspace_graph: self.follow_workspace_graph,
            frozen_graph,
            custom_topology,
            topology_source: self.topology_source,
        })
        .ok()
    }

    pub(super) fn load_metrics_state(&mut self, state: &str) -> Result<(), String> {
        self.state_bounds().validate_json(state)?;
        let loaded: NetworkMetricsState = serde_json::from_str(state)
            .map_err(|e| format!("Invalid NetworkMetrics state: {e}"))?;
        if let Some(ref g) = loaded.frozen_graph {
            g.validate(SESSION_MAX_BUS_NODES, SESSION_MAX_BUS_EDGES)?;
        }
        self.synced_bus_revision = None;
        if let Some(compact) = &loaded.custom_topology {
            compact.validate()?;
            self.active_shared_graph = None;
            self.load_compact_topology(compact);
        } else if let Some(g) = loaded.frozen_graph {
            self.apply_shared_graph(Arc::new(g));
        } else if self.is_custom_topology || self.active_shared_graph.take().is_some() {
            self.applied_bus_revision = 0;
            self.build_sample_graph();
        }
        self.selected_metric = loaded.selected_metric;
        self.highlight_vertex_cover = loaded.highlight_vertex_cover;
        self.topology_source = loaded.topology_source;
        self.follow_workspace_graph =
            loaded.follow_workspace_graph && loaded.custom_topology.is_none();
        if self.follow_workspace_graph {
            self.applied_bus_revision = 0;
        }
        self.bump_revision();
        self.compute_metrics();
        Ok(())
    }
}
