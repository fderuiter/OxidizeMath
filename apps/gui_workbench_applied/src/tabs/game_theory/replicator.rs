#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::app::{SharedSimulationBus, TopologySource};
use crate::framework::math_input::{MathExpressionInputBar, ParameterSliderBank};
use crate::framework::{CalloutManager, CalloutSpec, InteractiveTool};
use crate::presets::ReplicatorPresetConfig;
use eframe::egui;
use oxidizemath::engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use crate::math_commons::ast::{CompiledExpr, Expr};
use oxidizemath::applied::game_theory::evolutionary::{
    GraphReplicatorFitness, GraphUpdateRule, ReplicatorDynamics,
};
use std::collections::BTreeMap;
use symbolic::build_static_symbolic_grid;

#[path = "replicator/presets.rs"]
mod presets;
#[path = "replicator/spatial.rs"]
mod spatial;
#[path = "replicator/symbolic.rs"]
mod symbolic;
#[path = "replicator/ui.rs"]
mod ui;

#[cfg(test)]
#[path = "replicator/tests.rs"]
mod tests;

const fn default_true() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplicatorToolState {
    payoff_matrix: Vec<Vec<f64>>,
    initial_population: Vec<f64>,
    time_horizon: f64,
    dt: f64,
    strategy_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    symbolic_payoffs: Option<Vec<Vec<String>>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    symbolic_params: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "TopologySource::is_default")]
    topology_source: TopologySource,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    follow_workspace_graph: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seeded_graph: Option<crate::app::data_bus::SharedGraph>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frozen_graph: Option<crate::app::data_bus::SharedGraph>,
}

pub struct ReplicatorDynamicsTool {
    payoff_matrix: DMatrix<f64>,
    initial_population: DVector<f64>,
    trajectory: Vec<(f64, DVector<f64>)>,
    mean_fitness_series: Vec<[f64; 2]>,
    time_horizon: f64,
    dt: f64,
    strategy_names: Vec<String>,
    playback_time: f64,
    is_playing: bool,
    playback_speed: f64,
    callout_manager: CalloutManager,
    spatial: spatial::SpatialReplicatorState,
    symbolic_mode: bool,
    pub(crate) symbolic_bars: Vec<Vec<MathExpressionInputBar>>,
    last_valid_exprs: Vec<Vec<Expr>>,
    symbolic_compiled: Vec<Vec<Option<CompiledExpr>>>,
    pub(crate) symbolic_sliders: ParameterSliderBank,
    symbolic_error: Option<String>,
    pub topology_source: TopologySource,
    pub(crate) synced_bus_revision: Option<u64>,
    pub(crate) shared_mean_degree: Option<f64>,
}

impl Default for ReplicatorDynamicsTool {
    fn default() -> Self {
        let payoff = DMatrix::from_row_slice(2, 2, &[-1.0, 2.0, 0.0, 1.0]);
        let init = DVector::from_vec(vec![0.1, 0.9]);
        let (bars, exprs) = build_static_symbolic_grid(presets::HAWK_DOVE_FORMULAS);
        let rows = bars.len();
        let mut sliders = ParameterSliderBank::new().with_range(-5.0..=10.0, 2.0);
        sliders.set_params_map(&presets::default_hawk_dove_params());
        let mut tool = Self {
            payoff_matrix: payoff,
            initial_population: init,
            trajectory: Vec::new(),
            mean_fitness_series: Vec::new(),
            time_horizon: 20.0,
            dt: 0.05,
            strategy_names: vec!["Hawk".to_string(), "Dove".to_string()],
            playback_time: 0.0,
            is_playing: false,
            playback_speed: 1.0,
            callout_manager: CalloutManager::new(),
            spatial: spatial::SpatialReplicatorState::default(),
            symbolic_mode: false,
            symbolic_bars: bars,
            last_valid_exprs: exprs,
            symbolic_compiled: vec![vec![None; rows]; rows],
            symbolic_sliders: sliders,
            symbolic_error: None,
            topology_source: TopologySource::SharedBus,
            synced_bus_revision: None,
            shared_mean_degree: None,
        };
        tool.run_simulation();
        tool
    }
}

impl ReplicatorDynamicsTool {
    /// Synchronizes Ohtsuki-Nowak mean degree $k$ with [`SharedSimulationBus`].
    pub fn sync_shared_topology(&mut self, ctx: &egui::Context) {
        match SharedSimulationBus::active_graph_for(ctx, self.topology_source) {
            Some(snap) => {
                if self.synced_bus_revision != Some(snap.revision) {
                    self.synced_bus_revision = Some(snap.revision);
                    self.shared_mean_degree =
                        (snap.mean_active_degree > 0.0).then_some(snap.mean_active_degree);
                    self.recompute_trajectory_preserving_playback();
                }
            }
            None => {
                if self.synced_bus_revision.take().is_some()
                    || self.shared_mean_degree.take().is_some()
                {
                    self.shared_mean_degree = None;
                    self.recompute_trajectory_preserving_playback();
                }
            }
        }
    }

    /// Returns the currently synced shared bus revision, if active.
    #[cfg(all(test, feature = "physics"))]
    #[must_use]
    pub fn synced_bus_revision(&self) -> Option<u64> {
        self.synced_bus_revision
    }

    /// Returns the active Ohtsuki-Nowak mean degree $k$ ingested from the shared graph, if `k > 2`.
    #[cfg(all(test, feature = "physics"))]
    #[must_use]
    pub fn active_graph_mean_degree(&self) -> Option<f64> {
        self.shared_mean_degree
    }

    /// Returns the final simulated strategy proportion vector $x(T)$.
    #[cfg(all(test, feature = "physics"))]
    #[must_use]
    pub fn final_population(&self) -> Option<&DVector<f64>> {
        self.trajectory.last().map(|(_, x)| x)
    }

    fn validate_and_normalize_step_inputs(&mut self) -> Result<(), String> {
        if crate::presets::checked_ode_step_count(self.dt, self.time_horizon).is_none() {
            return Err(format!(
                "Invalid replicator step parameters: dt ({}) and time_horizon ({}) must be finite, positive, and within {} steps",
                self.dt,
                self.time_horizon,
                crate::presets::MAX_ODE_STEPS
            ));
        }
        let n = self.initial_population.len();
        if n == 0
            || self
                .initial_population
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(
                "Initial population proportions must be finite and non-negative".to_string(),
            );
        }
        let sum = self.initial_population.sum();
        if sum.is_finite() && sum > 0.0 {
            self.initial_population /= sum;
        } else {
            self.initial_population = DVector::from_element(n, 1.0 / n as f64);
        }
        Ok(())
    }

    pub(crate) fn try_recompute_trajectory_preserving_playback(&mut self) -> Result<(), String> {
        self.validate_and_normalize_step_inputs()?;

        if let Some(k) = self.shared_mean_degree {
            if let Ok(fit) = GraphReplicatorFitness::new(
                self.payoff_matrix.clone(),
                k,
                GraphUpdateRule::DeathBirth,
            ) {
                let eff = fit.effective_payoff_matrix().clone();
                let system = ReplicatorDynamics::new_with_fitness(fit);
                self.trajectory = system
                    .try_simulate(self.initial_population.clone(), self.time_horizon, self.dt)
                    .map_err(|e| e.to_string())?;
                self.mean_fitness_series = self
                    .trajectory
                    .iter()
                    .filter_map(|(t, x)| {
                        let avg = x.dot(&(&eff * x));
                        (t.is_finite() && avg.is_finite()).then_some([*t, avg])
                    })
                    .collect();
                self.playback_time = self.playback_time.clamp(0.0, self.time_horizon);
                return Ok(());
            }
        }

        let system =
            ReplicatorDynamics::new(self.payoff_matrix.clone()).map_err(|e| e.to_string())?;
        self.trajectory = system
            .try_simulate(self.initial_population.clone(), self.time_horizon, self.dt)
            .map_err(|e| e.to_string())?;
        self.mean_fitness_series = self
            .trajectory
            .iter()
            .filter_map(|(t, x)| {
                let avg = x.dot(&(&self.payoff_matrix * x));
                (t.is_finite() && avg.is_finite()).then_some([*t, avg])
            })
            .collect();
        self.playback_time = self.playback_time.clamp(0.0, self.time_horizon);
        self.try_recompute_spatial_trajectory()
    }

    pub(crate) fn recompute_trajectory_preserving_playback(&mut self) {
        let _ = self.try_recompute_trajectory_preserving_playback();
    }

    pub(crate) fn try_run_simulation(&mut self) -> Result<(), String> {
        self.try_recompute_trajectory_preserving_playback()?;
        self.playback_time = 0.0;
        self.is_playing = false;
        Ok(())
    }

    pub(crate) fn run_simulation(&mut self) {
        let _ = self.try_run_simulation();
    }

    pub(crate) fn step_once(&mut self) {
        self.is_playing = false;
        if self.trajectory.is_empty() || !self.dt.is_finite() || self.dt <= 0.0 {
            return;
        }
        self.playback_time += self.dt;
        if self.playback_time > self.time_horizon {
            self.playback_time = 0.0;
        }
    }

    pub(crate) fn reset_playback(&mut self) {
        self.is_playing = false;
        self.playback_time = 0.0;
    }

    fn compute_oscillation_span(&self) -> f64 {
        if self.trajectory.is_empty() {
            return 0.0;
        }
        let half = self.trajectory.len() / 2;
        let mut min_x0 = f64::INFINITY;
        let mut max_x0 = f64::NEG_INFINITY;
        for (_, state) in &self.trajectory[half..] {
            if let Some(&v) = state.get(0) {
                min_x0 = min_x0.min(v);
                max_x0 = max_x0.max(v);
            }
        }
        if min_x0.is_finite() && max_x0.is_finite() {
            (max_x0 - min_x0).max(0.0)
        } else {
            0.0
        }
    }
}

impl InteractiveTool for ReplicatorDynamicsTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Replicator Dynamics"
    }
    fn domain(&self) -> &'static str {
        "game_theory"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let ctx = parent_ui.ctx().clone();
        self.sync_shared_topology(&ctx);
        if !SharedSimulationBus::is_link_topology_enabled(&ctx) {
            self.sync_spatial_from_bus(&ctx);
        }
        if self.is_playing && !self.trajectory.is_empty() {
            let dt = f64::from(parent_ui.ctx().input(|i| i.stable_dt));
            self.playback_time += dt * self.playback_speed;
            if self.playback_time > self.time_horizon {
                self.playback_time = 0.0;
            }
            parent_ui.ctx().request_repaint();
        }

        let panel_id = crate::framework::scoped_panel_id(parent_ui, "replicator_control_panel");
        crate::framework::PaneSidePanel::left(panel_id).show_inside(parent_ui, |ui| {
            self.show_settings_panel(ui);
        });

        self.show_bottom_panel(parent_ui);

        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.show_trajectory_plot(ui);
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> { crate::framework::ToolCapabilities { persistence: Some(self), challenge: Some(self), any: Some(self), ..Default::default() } }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> { Some(self) }
}

impl crate::framework::ToolCapabilitiesMut for ReplicatorDynamicsTool  { fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> { Some(self) } fn challenge_mut(&mut self) -> Option<&mut dyn crate::framework::ToolChallengeHost> { Some(self) } fn any_mut(&mut self) -> Option<&mut dyn std::any::Any> { Some(self) } }

impl crate::framework::ToolPersistence for ReplicatorDynamicsTool {
    fn has_finite_parameters(&self) -> bool {
        crate::presets::checked_ode_step_count(self.dt, self.time_horizon).is_some()
            && (1e-6..=5.0).contains(&self.dt)
            && self.time_horizon <= 10_000.0
            && self
                .payoff_matrix
                .iter()
                .all(|v| v.is_finite() && (-1e4..=1e4).contains(v))
            && self
                .initial_population
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    }

    fn state_revision(&self) -> u64 {
        let cfg = self.export_config();
        crate::framework::hash_state_revision(&(
            &cfg.payoff_matrix,
            &cfg.initial_population,
            cfg.time_horizon,
            cfg.dt,
            &cfg.strategy_names,
            &cfg.symbolic_payoffs,
            &cfg.symbolic_params,
            cfg.topology_source,
            self.spatial.follow_workspace_graph,
            &self.spatial.seeded_graph,
        ))
    }

    fn save_state(&self) -> Option<String> {
        let cfg = self.export_config();
        let frozen_graph = (!self.spatial.follow_workspace_graph)
            .then(|| self.spatial.active_graph.as_ref().map(|g| (**g).clone()))
            .flatten();
        serde_json::to_string(&ReplicatorToolState {
            payoff_matrix: cfg.payoff_matrix,
            initial_population: cfg.initial_population,
            time_horizon: cfg.time_horizon,
            dt: cfg.dt,
            strategy_names: cfg.strategy_names,
            symbolic_payoffs: cfg.symbolic_payoffs,
            symbolic_params: cfg.symbolic_params,
            topology_source: cfg.topology_source,
            follow_workspace_graph: self.spatial.follow_workspace_graph,
            seeded_graph: self.spatial.seeded_graph.clone(),
            frozen_graph,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        self.state_bounds().validate_json(state)?;
        let s: ReplicatorToolState = serde_json::from_str(state)
            .map_err(|e| format!("Invalid ReplicatorDynamicsTool state: {e}"))?;
        for g in [&s.seeded_graph, &s.frozen_graph].into_iter().flatten() {
            g.validate(
                crate::app::data_bus::SESSION_MAX_BUS_NODES,
                crate::app::data_bus::SESSION_MAX_BUS_EDGES,
            )?;
        }
        self.apply_config(ReplicatorPresetConfig {
            payoff_matrix: s.payoff_matrix,
            initial_population: s.initial_population,
            time_horizon: s.time_horizon,
            dt: s.dt,
            strategy_names: s.strategy_names,
            symbolic_payoffs: s.symbolic_payoffs,
            symbolic_params: s.symbolic_params,
            topology_source: s.topology_source,
        })?;
        self.spatial.follow_workspace_graph = s.follow_workspace_graph;
        self.spatial.seeded_graph = s.seeded_graph.clone();
        self.spatial.pending_seed_publish =
            s.seeded_graph.is_some() && s.topology_source == TopologySource::SharedBus;
        if let Some(g) = s.frozen_graph.or(s.seeded_graph) {
            self.apply_shared_game_graph(&std::sync::Arc::new(g));
        } else if self.spatial.follow_workspace_graph
            || self.topology_source == TopologySource::LocalPreset
        {
            self.spatial.active_graph = None;
            self.spatial.applied_bus_revision = 0;
            self.spatial.clamped_source_nodes = None;
            self.spatial.trajectory.clear();
        } else {
            self.recompute_spatial_trajectory();
        }
        Ok(())
    }
}

impl crate::framework::ToolChallengeHost for ReplicatorDynamicsTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        if self.trajectory.is_empty() || self.mean_fitness_series.is_empty() {
            return Vec::new();
        }
        let init_fit = self.mean_fitness_series.first().map_or(0.0, |p| p[1]);
        let final_fit = self.mean_fitness_series.last().map_or(0.0, |p| p[1]);
        let idx = if self.dt.is_finite() && self.dt > 0.0 && self.playback_time.is_finite() {
            ((self.playback_time / self.dt).round().max(0.0) as usize)
                .min(self.mean_fitness_series.len().saturating_sub(1))
        } else {
            0
        };
        let cur_fit = self.mean_fitness_series[idx][1];
        let first_state = &self.trajectory[0].1;
        let last_state = &self.trajectory[self.trajectory.len() - 1].1;
        let x0_init = first_state.get(0).copied().unwrap_or(0.0);
        let x0_final = last_state.get(0).copied().unwrap_or(0.0);
        let x1_init = first_state.get(1).copied().unwrap_or(0.0);
        let x1_final = last_state.get(1).copied().unwrap_or(0.0);
        vec![
            ("initial_mean_fitness", init_fit),
            ("final_mean_fitness", final_fit),
            ("current_mean_fitness", cur_fit),
            ("fitness_change", final_fit - init_fit),
            ("x0_initial", x0_init),
            ("x0_final", x0_final),
            ("x1_initial", x1_init),
            ("x1_final", x1_final),
            ("oscillation_span", self.compute_oscillation_span()),
            (
                "synced_bus_revision",
                self.synced_bus_revision.unwrap_or(0) as f64,
            ),
            ("shared_mean_degree", self.shared_mean_degree.unwrap_or(0.0)),
        ]
    }

    fn sync_callouts(&mut self, callouts: &[CalloutSpec]) {
        self.callout_manager.sync_specs(callouts);
    }
}

// [cite:graph_parameters_rust]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "ReplicatorDynamicsTool",
        display_name: "Replicator Dynamics",
        domain: "game_theory",
        tags: &["evolutionary", "nash equilibrium", "payoff", "hawk-dove", "simplex"],
        legacy_aliases: &[],
        module_tokens: &[],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(ReplicatorDynamicsTool::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for ReplicatorDynamicsTool {
    fn theory_description(&self) -> String {
        "Multi-strategy evolutionary replicator dynamics: $\\dot{x}_i = x_i \\left( (A x)_i - x^T A x \\right)$, where strategy frequency $x_i$ increases if its expected payoff $(A x)_i$ exceeds the population average fitness $x^T A x$.".into()
    }
    fn phonetic_description(&self) -> String {
        "Evolutionary game theory replicator dynamics".into()
    }
    fn theory_citation(&self) -> String {
        "Evolution and the Theory of Games (Maynard Smith, 1982); Evolutionary Games and Population Dynamics (Hofbauer & Sigmund, 1998)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}
