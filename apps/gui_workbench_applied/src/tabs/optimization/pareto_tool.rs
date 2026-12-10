//! Multi-Objective Pareto Frontier Workbench (`ParetoWorkbenchTool`) comparing
//! `sweep_weighted_sum`, `sweep_epsilon_constraint_2d`, and `extract_pareto_frontier`.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:pure_math]

use crate::framework::{CalloutManager, CalloutSpec, ExportCapabilities, InteractiveTool};
use eframe::egui;
use oxidizemath::engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use oxidizemath::pure_math::analysis::optimization::{
    extract_pareto_frontier, sweep_epsilon_constraint_2d, sweep_weighted_sum, BoxBounds,
    ParetoPoint,
};
use serde::{Deserialize, Serialize};

/// Bi-objective benchmark selectable in [`ParetoWorkbenchTool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParetoBenchmarkKind {
    /// Non-convex concave Pareto front where weighted-sum scalarization misses interior points.
    #[default]
    NonConvexConcave,
    /// Convex bi-quadratic trade-off between two displaced quadratic wells.
    ConvexBiQuadratic,
}

impl ParetoBenchmarkKind {
    /// `ALL` (an associated constant).
    pub const ALL: [Self; 2] = [Self::NonConvexConcave, Self::ConvexBiQuadratic];

    #[must_use]
    /// `fn` (a method).
    pub const fn label(self) -> &'static str {
        match self {
            Self::NonConvexConcave => "Non-Convex Concave Front (Weighted-Sum Gap)",
            Self::ConvexBiQuadratic => "Convex Bi-Quadratic Trade-Off",
        }
    }
}

/// Serializable bounded state for [`ParetoWorkbenchTool`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParetoWorkbenchState {
    /// Concavity / separation parameter $\gamma \in [0.3, 2.5]$.
    pub curvature_gamma: f64,
    /// Bi-objective benchmark family.
    pub benchmark: ParetoBenchmarkKind,
    /// Number of scalarization sweep grid points (`5..=25`).
    pub sweep_samples: usize,
    /// Selected trade-off highlight slider $t \in [0, 1]$ along the $\varepsilon$-frontier.
    pub highlight_fraction: f64,
    /// Whether to display deterministic dominated sample cloud filtered by `extract_pareto_frontier`.
    pub show_candidate_cloud: bool,
}

impl Default for ParetoWorkbenchState {
    fn default() -> Self {
        Self {
            curvature_gamma: 1.0,
            benchmark: ParetoBenchmarkKind::NonConvexConcave,
            sweep_samples: 15,
            highlight_fraction: 0.5,
            show_candidate_cloud: true,
        }
    }
}

impl ParetoWorkbenchState {
    pub(super) fn validate(&self) -> Result<(), String> {
        let ok = self.curvature_gamma.is_finite()
            && (0.3..=2.5).contains(&self.curvature_gamma)
            && (5..=25).contains(&self.sweep_samples)
            && self.highlight_fraction.is_finite()
            && (0.0..=1.0).contains(&self.highlight_fraction);
        if !ok {
            return Err("Pareto workbench state out of valid bounds".into());
        }
        Ok(())
    }
}

/// Interactive Multi-Objective Pareto Frontier Workbench.
pub struct ParetoWorkbenchTool {
    pub(super) state: ParetoWorkbenchState,
    pub(super) weighted_front: Vec<ParetoPoint>,
    pub(super) epsilon_front: Vec<ParetoPoint>,
    pub(super) cloud_all: Vec<[f64; 2]>,
    pub(super) cloud_nondominated: Vec<[f64; 2]>,
    pub(super) revision: u64,
    pub(super) callouts: CalloutManager,
}

impl Default for ParetoWorkbenchTool {
    fn default() -> Self {
        let mut tool = Self {
            state: ParetoWorkbenchState::default(),
            weighted_front: Vec::new(),
            epsilon_front: Vec::new(),
            cloud_all: Vec::new(),
            cloud_nondominated: Vec::new(),
            revision: 1,
            callouts: CalloutManager::new(),
        };
        tool.recompute();
        tool
    }
}

fn uniform_epsilons(max_val: f64, samples: usize) -> Vec<f64> {
    let denom = samples.saturating_sub(1).max(1) as f64;
    (0..samples).map(|i| max_val * (i as f64) / denom).collect()
}

impl ParetoWorkbenchTool {
    #[cfg(test)]
    #[must_use]
    /// Returns the number of points on the epsilon-constraint Pareto frontier.
    pub fn epsilon_frontier_len(&self) -> usize {
        self.epsilon_front.len()
    }

    pub(super) fn active_highlight_point(&self) -> Option<&ParetoPoint> {
        if self.epsilon_front.is_empty() {
            return None;
        }
        let idx =
            ((self.state.highlight_fraction * ((self.epsilon_front.len() - 1) as f64)).round()
                as usize)
                .min(self.epsilon_front.len() - 1);
        self.epsilon_front.get(idx)
    }

    pub(super) fn recompute(&mut self) {
        let gamma = self.state.curvature_gamma;
        let samples = self.state.sweep_samples.clamp(5, 25);
        let weights: Vec<Vec<f64>> = (0..samples)
            .map(|i| {
                let w0 = (i as f64) / ((samples - 1) as f64);
                vec![w0, 1.0 - w0]
            })
            .collect();

        match self.state.benchmark {
            ParetoBenchmarkKind::NonConvexConcave => {
                self.recompute_nonconvex(gamma, samples, &weights);
            }
            ParetoBenchmarkKind::ConvexBiQuadratic => {
                self.recompute_convex(gamma, samples, &weights);
            }
        }
        self.recompute_cloud(gamma);
        self.revision = self.revision.wrapping_add(1);
    }

    fn recompute_nonconvex(&mut self, gamma: f64, samples: usize, weights: &[Vec<f64>]) {
        let Ok(bounds) = BoxBounds::new(
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 1.0]),
        ) else {
            return;
        };
        let x0 = DVector::from_vec(vec![0.45, 0.25]);
        let eval = |x: &[f64], f_out: &mut [f64], jac: &mut DMatrix<f64>| {
            let p = 1.0 + gamma;
            f_out[0] = x[0] + x[1] * x[1];
            f_out[1] = 1.0 - x[0].max(0.0).powf(p) + x[1] * x[1];
            jac[(0, 0)] = 1.0;
            jac[(0, 1)] = 2.0 * x[1];
            jac[(1, 0)] = -p * x[0].max(0.0).powf(p - 1.0);
            jac[(1, 1)] = 2.0 * x[1];
        };
        self.weighted_front =
            sweep_weighted_sum(eval, &x0, &bounds, weights, 1e-4).unwrap_or_default();
        let epsilons = uniform_epsilons(1.0, samples);
        self.epsilon_front = sweep_epsilon_constraint_2d(
            |x, pair, jac| eval(x, pair, jac),
            &x0,
            &bounds,
            &epsilons,
            1e-4,
        )
        .unwrap_or_default();
    }

    fn recompute_convex(&mut self, gamma: f64, samples: usize, weights: &[Vec<f64>]) {
        let Ok(bounds) = BoxBounds::new(
            DVector::from_vec(vec![-0.5, -0.5]),
            DVector::from_vec(vec![2.5, 2.5]),
        ) else {
            return;
        };
        let x0 = DVector::from_vec(vec![0.6, 0.4]);
        let eval = |x: &[f64], f_out: &mut [f64], jac: &mut DMatrix<f64>| {
            let dx = x[0] - 1.4 * gamma;
            let dy = x[1] - 0.9 * gamma;
            f_out[0] = x[0] * x[0] + x[1] * x[1];
            f_out[1] = dx * dx + dy * dy;
            jac[(0, 0)] = 2.0 * x[0];
            jac[(0, 1)] = 2.0 * x[1];
            jac[(1, 0)] = 2.0 * dx;
            jac[(1, 1)] = 2.0 * dy;
        };
        let max_f1 = (1.4 * gamma).powi(2) + (0.9 * gamma).powi(2);
        self.weighted_front =
            sweep_weighted_sum(eval, &x0, &bounds, weights, 1e-4).unwrap_or_default();
        let epsilons = uniform_epsilons(max_f1, samples);
        self.epsilon_front = sweep_epsilon_constraint_2d(
            |x, pair, jac| eval(x, pair, jac),
            &x0,
            &bounds,
            &epsilons,
            1e-4,
        )
        .unwrap_or_default();
    }

    fn recompute_cloud(&mut self, gamma: f64) {
        self.cloud_all.clear();
        self.cloud_nondominated.clear();
        let mut candidates = Vec::with_capacity(81);
        for i in 0..9 {
            for j in 0..9 {
                let u = (i as f64) / 8.0;
                let v = (j as f64) / 8.0;
                let (x, y, obj) = match self.state.benchmark {
                    ParetoBenchmarkKind::NonConvexConcave => {
                        let o0 = u + 0.45 * v * v;
                        let o1 = 1.0 - u.powf(1.0 + gamma) + 0.45 * v * v;
                        (u, v, vec![o0, o1])
                    }
                    ParetoBenchmarkKind::ConvexBiQuadratic => {
                        let px = 1.6 * gamma * u;
                        let py = 1.2 * gamma * v;
                        let o0 = px * px + py * py;
                        let o1 = (px - 1.4 * gamma).powi(2) + (py - 0.9 * gamma).powi(2);
                        (px, py, vec![o0, o1])
                    }
                };
                self.cloud_all.push([obj[0], obj[1]]);
                candidates.push(ParetoPoint {
                    x: DVector::from_vec(vec![x, y]),
                    objectives: obj,
                });
            }
        }
        if let Ok(front) = extract_pareto_frontier(&candidates, 1e-5) {
            self.cloud_nondominated = front
                .into_iter()
                .map(|p| [p.objectives[0], p.objectives[1]])
                .collect();
        }
    }
}

impl InteractiveTool for ParetoWorkbenchTool {
    fn name(&self) -> &'static str {
        "Multi-Objective Pareto Frontier"
    }
    fn domain(&self) -> &'static str {
        "optimization"
    }
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        self.render_pareto_inside(parent_ui);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for ParetoWorkbenchTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn challenge_mut(&mut self) -> Option<&mut dyn crate::framework::ToolChallengeHost> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for ParetoWorkbenchTool {
    fn state_revision(&self) -> u64 {
        self.revision
    }
    fn has_finite_parameters(&self) -> bool {
        self.state.validate().is_ok()
    }
    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&self.state).ok()
    }
    fn try_load_state(&mut self, json: &str) -> Result<(), crate::GuiError> {
        self.state_bounds().validate_json(json)?;
        let parsed: ParetoWorkbenchState =
            serde_json::from_str(json).map_err(|e| format!("Invalid Pareto state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.recompute();
        Ok(())
    }
    fn clamp_parameters(&mut self) -> bool {
        self.state.curvature_gamma = self.state.curvature_gamma.clamp(0.3, 2.5);
        self.state.sweep_samples = self.state.sweep_samples.clamp(5, 25);
        self.state.highlight_fraction = self.state.highlight_fraction.clamp(0.0, 1.0);
        self.recompute();
        true
    }
}

impl crate::framework::ToolChallengeHost for ParetoWorkbenchTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("epsilon_points", self.epsilon_front.len() as f64),
            ("weighted_points", self.weighted_front.len() as f64),
        ]
    }
    fn sync_callouts(&mut self, specs: &[CalloutSpec]) {
        self.callouts.sync_specs(specs);
    }
}

impl crate::framework::ToolExporter for ParetoWorkbenchTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![
            (
                "Epsilon-Constraint Pareto Frontier".into(),
                self.epsilon_front
                    .iter()
                    .map(|p| [p.objectives[0], p.objectives[1]])
                    .collect(),
            ),
            (
                "Weighted-Sum Scalarization".into(),
                self.weighted_front
                    .iter()
                    .map(|p| [p.objectives[0], p.objectives[1]])
                    .collect(),
            ),
        ]
    }
}
