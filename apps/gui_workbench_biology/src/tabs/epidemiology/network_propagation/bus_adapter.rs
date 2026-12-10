//! Unified workspace bus, link-topology, pipeline DAG, and trace adapter for [`super::NetworkPropagationTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::NetworkPropagationTool;
use crate::app::bus::{
    adjacency_degree_moments, poll_pane_graph, publish_epidemic_trace, read_shared_graph,
    render_topology_source_bar, seed_shared_graph_if_empty, sync_consumer_follow_flag,
    EpidemicTraceSignal, SharedGraphSnapshot, TopologySource, WorkspaceBus,
    MAX_DATAFLOW_GRAPH_NODES, MAX_EPIDEMIC_NODE_BUDGET, SESSION_MAX_TRACE_POINTS,
};
use eframe::egui;
use oxidizemath::epidemiology::networks::{
    heterogeneous_r0, NetworkEpidemicModel, NetworkEpidemicModelBuilder, NodeState,
};
use std::sync::Arc;

pub(super) fn build_model_from_shared_graph(
    clamped: &SharedGraphSnapshot,
    beta: f64,
    gamma: f64,
) -> Result<NetworkEpidemicModel, String> {
    let n = clamped.node_count();
    if n == 0 {
        return NetworkEpidemicModelBuilder::new()
            .num_nodes(1)
            .parameters(beta, gamma)
            .states(vec![NodeState::Susceptible])
            .positions(vec![[0.0, 0.0]])
            .adjacency(vec![Vec::new()])
            .build()
            .map_err(|e| e.to_string());
    }
    let adj = clamped.positive_adjacency();
    let hub_idx = adj
        .iter()
        .enumerate()
        .max_by_key(|(_, nb)| nb.len())
        .map_or(0, |(idx, _)| idx);
    let mut states = vec![NodeState::Susceptible; n];
    states[hub_idx] = NodeState::Infected;
    let positions: Vec<[f32; 2]> = clamped
        .normalized_positions
        .iter()
        .map(|&p| {
            [
                (p[0].clamp(0.0, 1.0) - 0.5) * 260.0,
                (p[1].clamp(0.0, 1.0) - 0.5) * 220.0,
            ]
        })
        .collect();
    NetworkEpidemicModelBuilder::new()
        .num_nodes(n)
        .parameters(beta, gamma)
        .states(states)
        .positions(positions)
        .adjacency(adj)
        .build()
        .map_err(|e| e.to_string())
}

impl NetworkPropagationTool {
    /// Computes structural degree moments $(\langle k \rangle, \operatorname{Var}(k))$ and $R_0^{\text{het}}$.
    #[must_use]
    pub fn degree_moments_and_r0(&self) -> (f64, f64, f64) {
        let (mean_k, var_k) = adjacency_degree_moments(self.model.adjacency());
        let r0_het = heterogeneous_r0(self.model.beta(), self.model.gamma(), mean_k, var_k);
        (mean_k, var_k, r0_het)
    }

    pub(super) fn count_compartment(&self, target: NodeState) -> usize {
        self.model
            .states()
            .iter()
            .take(self.model.num_nodes())
            .filter(|&&s| s == target)
            .count()
    }

    pub(super) fn reset_empirical_trace(&mut self) {
        self.trace_step = 0;
        self.trace_s.clear();
        self.trace_i.clear();
        self.trace_r.clear();
        self.record_trace_sample();
    }

    pub(super) fn record_trace_sample(&mut self) {
        if self.trace_s.len() >= SESSION_MAX_TRACE_POINTS {
            self.trace_s.remove(0);
            self.trace_i.remove(0);
            self.trace_r.remove(0);
        }
        let t = self.trace_step as f64;
        self.trace_s
            .push([t, self.count_compartment(NodeState::Susceptible) as f64]);
        self.trace_i
            .push([t, self.count_compartment(NodeState::Infected) as f64]);
        self.trace_r
            .push([t, self.count_compartment(NodeState::Recovered) as f64]);
        self.trace_dirty = true;
    }

    pub(super) fn flush_trace_to_bus(&mut self, ctx: &egui::Context) {
        if !self.trace_dirty {
            return;
        }
        let (_, _, r0_het) = self.degree_moments_and_r0();
        let signal = EpidemicTraceSignal {
            revision: 1,
            population: self.model.num_nodes().max(1),
            beta: self.model.beta(),
            gamma: self.model.gamma(),
            heterogeneous_r0: r0_het,
            susceptible: self.trace_s.clone(),
            infected: self.trace_i.clone(),
            recovered: self.trace_r.clone(),
        };
        let _ = publish_epidemic_trace(ctx, signal);
        self.trace_dirty = false;
    }

    /// Applies a canonical [`SharedGraphSnapshot`] from `WorkspaceBus`.
    pub(crate) fn apply_shared_graph(&mut self, shared: &Arc<SharedGraphSnapshot>) {
        let (clamped, orig_count) = shared.clamped_to_budget(MAX_EPIDEMIC_NODE_BUDGET);
        self.clamped_source_nodes = orig_count;
        self.applied_bus_revision = shared.revision;
        self.active_shared_graph = Some(Arc::clone(&clamped));

        if let Ok(built) =
            build_model_from_shared_graph(&clamped, self.model.beta(), self.model.gamma())
        {
            self.model = built;
            self.vaccinated_nodes.clear();
            self.quarantined_edges.clear();
            self.clamp_focus_indices();
            self.rng = oxidizemath::math_rng::OxidizeRng::new(self.seed);
            self.rebuild_baseline_twin();
            self.reset_empirical_trace();
            self.bump_revision();
        }
    }

    /// Synchronizes contact topology from `WorkspaceBus` link-topology mode or restores local graph.
    pub fn sync_shared_topology(&mut self, ctx: &egui::Context) {
        if self.is_challenge_locked() {
            if self.synced_bus_revision.take().is_some() {
                self.enforce_challenge_locks();
            }
            return;
        }
        match WorkspaceBus::active_graph_for(ctx, self.topology_source) {
            Some(snap) => {
                if self.synced_bus_revision != Some(snap.revision)
                    && self.apply_shared_contact_graph(&snap)
                {
                    self.synced_bus_revision = Some(snap.revision);
                }
            }
            None => {
                if self.synced_bus_revision.take().is_some() {
                    let _ = self.model.set_num_nodes(self.local_num_nodes);
                    self.vaccinated_nodes.clear();
                    self.quarantined_edges.clear();
                    self.rebuild_seeded_graph();
                }
            }
        }
    }

    fn apply_shared_contact_graph(&mut self, snap: &SharedGraphSnapshot) -> bool {
        let n = snap.node_count();
        if n == 0 {
            return false;
        }
        let csr = snap.csr_view();
        let patient_zero = (0..n)
            .find(|&u| csr.sym_row_ptr[u] < csr.sym_row_ptr[u + 1])
            .unwrap_or(0);
        let positions = snap.map_positions_to_bounds(-170.0, -170.0, 170.0, 170.0);
        let mut states = vec![NodeState::Susceptible; n];
        states[patient_zero] = NodeState::Infected;
        let (beta, gamma) = (self.model.beta(), self.model.gamma());

        let Ok(built) = NetworkEpidemicModel::builder()
            .num_nodes(n)
            .parameters(beta, gamma)
            .states(states.clone())
            .positions(positions.clone())
            .csr_adjacency(&csr.sym_row_ptr, &csr.sym_col_idx)
            .and_then(|b| b.build())
        else {
            return false;
        };
        let Ok(built_baseline) = NetworkEpidemicModel::builder()
            .num_nodes(n)
            .parameters(beta, gamma)
            .states(states)
            .positions(positions)
            .csr_adjacency(&csr.sym_row_ptr, &csr.sym_col_idx)
            .and_then(|b| b.build())
        else {
            return false;
        };

        self.model = built;
        self.baseline_model = built_baseline;
        self.rng = oxidizemath::math_rng::OxidizeRng::new(self.seed);
        self.baseline_rng = oxidizemath::math_rng::OxidizeRng::new(self.seed);
        self.vaccinated_nodes.clear();
        self.quarantined_edges.clear();
        self.last_upstream_graph_rev = 0;
        self.is_running = false;
        self.clamp_focus_indices();
        self.reset_empirical_trace();
        self.sim_steps = 0;
        self.bump_revision();
        true
    }

    pub(super) fn sync_from_bus(&mut self, ctx: &egui::Context) {
        if self.is_challenge_locked() {
            return;
        }
        if self.topology_source == TopologySource::LocalPreset {
            if self.active_shared_graph.is_some() && self.seeded_graph.is_none() {
                self.active_shared_graph = None;
                self.applied_bus_revision = 0;
                self.clamped_source_nodes = None;
                let _ = self.model.set_num_nodes(self.local_num_nodes);
                self.vaccinated_nodes.clear();
                self.quarantined_edges.clear();
                self.rebuild_seeded_graph();
            }
            return;
        }
        if sync_consumer_follow_flag(ctx, &mut self.follow_workspace_graph, "Network Propagation")
            && self.follow_workspace_graph
        {
            self.applied_bus_revision = 0;
        }
        if self.pending_seed_publish {
            self.pending_seed_publish = false;
            if let Some(ref seeded) = self.seeded_graph {
                let arc = seed_shared_graph_if_empty(ctx, seeded);
                if self.follow_workspace_graph {
                    self.apply_shared_graph(&arc);
                }
            }
        }
        if !self.follow_workspace_graph {
            return;
        }
        if let Some(shared) = read_shared_graph(ctx) {
            if shared.revision != self.applied_bus_revision {
                self.apply_shared_graph(&shared);
            }
        }
    }

    /// Polls `PanePipelineDag` and rebuilds the contact graph only when `revision` advances.
    pub(super) fn poll_upstream_graph(&mut self, ctx: &egui::Context) {
        if self.is_challenge_locked() {
            self.upstream_linked = false;
            return;
        }
        let Some(payload) = poll_pane_graph(ctx) else {
            if self.upstream_linked {
                self.upstream_linked = false;
                self.last_upstream_graph_rev = 0;
                let _ = self.model.set_num_nodes(self.local_num_nodes);
                self.vaccinated_nodes.clear();
                self.quarantined_edges.clear();
                self.rebuild_seeded_graph();
            }
            return;
        };
        self.upstream_linked = true;
        if payload.revision != self.last_upstream_graph_rev {
            let _ = self.ingest_graph_topology(&payload);
        }
    }

    /// Rebuilds [`NetworkEpidemicModel`] from a live [`SharedGraphSnapshot`] via `builder()`.
    pub fn ingest_graph_topology(
        &mut self,
        payload: &Arc<SharedGraphSnapshot>,
    ) -> Result<(), String> {
        let (clamped, _) = payload.clamped_to_budget(MAX_DATAFLOW_GRAPH_NODES);
        let n = clamped.node_count();
        if n == 0 {
            self.last_upstream_graph_rev = payload.revision;
            return Ok(());
        }
        let positions = clamped.map_positions_to_bounds(-165.0, -165.0, 165.0, 165.0);
        let adjacency = clamped.positive_adjacency();
        let prev_quarantined_pairs: Vec<[usize; 2]> = self
            .quarantined_edges
            .iter()
            .filter_map(|&idx| self.model.edges().get(idx).copied())
            .collect();
        let states = self.seed_states_for_topology(n, &adjacency);
        let (next_model, unmitigated_twin) =
            self.build_topology_models(n, positions, adjacency, states)?;
        self.apply_rebuilt_topology_model(
            next_model,
            unmitigated_twin,
            &prev_quarantined_pairs,
            payload.revision,
        );
        Ok(())
    }

    fn build_topology_models(
        &self,
        n: usize,
        positions: Vec<[f32; 2]>,
        adjacency: Vec<Vec<usize>>,
        states: Vec<NodeState>,
    ) -> Result<(NetworkEpidemicModel, NetworkEpidemicModel), String> {
        let unmitigated_states: Vec<NodeState> = states
            .iter()
            .map(|&st| {
                if st == NodeState::Vaccinated {
                    NodeState::Susceptible
                } else {
                    st
                }
            })
            .collect();
        let unmitigated_twin = NetworkEpidemicModel::builder()
            .num_nodes(n)
            .parameters(self.model.beta(), self.model.gamma())
            .states(unmitigated_states)
            .positions(positions.clone())
            .adjacency(adjacency.clone())
            .build()
            .map_err(|e| e.to_string())?;
        let next_model = NetworkEpidemicModel::builder()
            .num_nodes(n)
            .parameters(self.model.beta(), self.model.gamma())
            .states(states)
            .positions(positions)
            .adjacency(adjacency)
            .build()
            .map_err(|e| e.to_string())?;
        Ok((next_model, unmitigated_twin))
    }

    fn seed_states_for_topology(&self, n: usize, adjacency: &[Vec<usize>]) -> Vec<NodeState> {
        let prev_states = self.model.states();
        let mut states = vec![NodeState::Susceptible; n];
        if self.last_upstream_graph_rev != 0 {
            for (i, slot) in states.iter_mut().enumerate() {
                if let Some(&st) = prev_states.get(i) {
                    *slot = st;
                }
            }
        }
        if !states.contains(&NodeState::Infected) {
            let seed_node = (0..n).max_by_key(|&i| adjacency[i].len()).unwrap_or(0);
            if states[seed_node] == NodeState::Susceptible {
                states[seed_node] = NodeState::Infected;
            } else if let Some(first_s) = states.iter().position(|&s| s == NodeState::Susceptible) {
                states[first_s] = NodeState::Infected;
            }
        }
        states
    }

    fn apply_rebuilt_topology_model(
        &mut self,
        mut next_model: NetworkEpidemicModel,
        unmitigated_twin: NetworkEpidemicModel,
        prev_quarantined_pairs: &[[usize; 2]],
        revision: u64,
    ) {
        self.vaccinated_nodes = next_model
            .states()
            .iter()
            .enumerate()
            .filter_map(|(idx, &st)| (st == NodeState::Vaccinated).then_some(idx))
            .collect();
        self.quarantined_edges.clear();
        let new_edges = next_model.edges().to_vec();
        for &pair in prev_quarantined_pairs {
            if let Ok(edge_idx) = new_edges.binary_search(&pair) {
                if next_model
                    .set_edge_quarantined(pair[0], pair[1], true)
                    .is_ok()
                {
                    self.quarantined_edges.push(edge_idx);
                }
            }
        }
        self.quarantined_edges.sort_unstable();
        self.quarantined_edges.dedup();
        self.baseline_model = unmitigated_twin;
        self.model = next_model;
        self.enforce_budget_cap();
        self.clamp_focus_indices();
        self.synced_bus_revision = None;
        self.last_upstream_graph_rev = revision;
        self.reset_empirical_trace();
        self.bump_revision();
    }

    /// Renders the `Topology Source` bar and live heterogeneous $R_0$ readout in controls.
    pub(super) fn render_topology_sync_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let locked = self.is_challenge_locked();
        let mut changed = false;
        ui.add_enabled_ui(!locked, |ui| {
            changed = render_topology_source_bar(
                ui,
                "network_propagation",
                &mut self.topology_source,
                self.synced_bus_revision,
                None,
            );
        });
        if changed {
            self.sync_shared_topology(&ctx);
            if !WorkspaceBus::is_link_topology_enabled(&ctx) {
                self.sync_from_bus(&ctx);
            }
        }
        if self.synced_bus_revision.is_some() {
            ui.small(format!(
                "Shared Contact Network: |V| = {}, |E| = {}, R0(het) = {:.3}",
                self.model.num_nodes(),
                self.model.edges().len(),
                self.live_heterogeneous_r0()
            ));
        }
    }

    #[must_use]
    pub(super) fn topology_observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("node_count", self.model.num_nodes() as f64),
            ("edge_count", self.model.edges().len() as f64),
            ("heterogeneous_r0", self.live_heterogeneous_r0()),
            (
                "synced_bus_revision",
                self.synced_bus_revision.unwrap_or(0) as f64,
            ),
        ]
    }

    #[must_use]
    /// `synced_bus_revision` (a method).
    pub fn synced_bus_revision(&self) -> Option<u64> {
        self.synced_bus_revision
    }

    /// Evaluates the live heterogeneous basic reproduction number $R_0$ on the active contact graph.
    #[must_use]
    pub fn live_heterogeneous_r0(&self) -> f64 {
        self.model.effective_r0()
    }

    #[must_use]
    /// `active_node_count` (a method).
    pub fn active_node_count(&self) -> usize {
        self.model.num_nodes()
    }

    #[must_use]
    /// `sim_steps` (a method).
    pub fn sim_steps(&self) -> u64 {
        self.sim_steps
    }

    #[cfg(test)]
    pub(super) fn focused_canvas_id(&self) -> Option<egui::Id> {
        self.canvas_id
    }

    #[must_use]
    /// `current_effective_r0` (a method).
    pub fn current_effective_r0(&self) -> f64 {
        super::analytics::compute_network_analytics(&self.model).effective_r0
    }
}
