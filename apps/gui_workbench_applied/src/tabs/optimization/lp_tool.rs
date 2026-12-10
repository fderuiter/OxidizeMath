//! 2D Two-Phase Simplex Linear Programming tool (`LpSimplexTool`) with Bland's anti-cycling
//! pivot trajectory, feasible polytope shading, active constraints, and dual shadow prices.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:pure_math]

use super::clip_polygon_le;
use crate::framework::{CalloutManager, CalloutSpec, ExportCapabilities, InteractiveTool};
use eframe::egui;
use oxidizemath::engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use oxidizemath::pure_math::analysis::optimization::{
    LinearProgram, LpConstraintSense, LpStatus, SimplexSolver,
};
use serde::{Deserialize, Serialize};

/// Serializable bounded state for [`LpSimplexTool`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LpSimplexState {
    /// Objective coefficient $c_1$ on variable $x_1 \ge 0$.
    pub obj_c1: f64,
    /// Objective coefficient $c_2$ on variable $x_2 \ge 0$.
    pub obj_c2: f64,
    /// Whether to maximize $\mathbf{c}^\top \mathbf{x}$ (true) or minimize $\mathbf{c}^\top \mathbf{x}$ (false).
    pub maximize: bool,
    /// Constraint 1 normal and RHS `[a11, a12, b1]`.
    pub c1: [f64; 3],
    /// Constraint 1 sense (`0 => <=`, `1 => >=`, `2 => ==`).
    pub sense1: u8,
    /// Constraint 2 normal and RHS `[a21, a22, b2]`.
    pub c2: [f64; 3],
    /// Constraint 2 sense (`0 => <=`, `1 => >=`, `2 => ==`).
    pub sense2: u8,
    /// Constraint 3 normal and RHS `[a31, a32, b3]`.
    pub c3: [f64; 3],
    /// Constraint 3 sense (`0 => <=`, `1 => >=`, `2 => ==`).
    pub sense3: u8,
    /// Whether Constraint 3 is enabled (disabling when sense1/2 are `>=` allows testing unboundedness).
    pub enable_c3: bool,
}

impl Default for LpSimplexState {
    fn default() -> Self {
        Self {
            obj_c1: 3.0,
            obj_c2: 5.0,
            maximize: true,
            c1: [1.0, 0.0, 4.0],
            sense1: 0,
            c2: [0.0, 2.0, 12.0],
            sense2: 0,
            c3: [3.0, 2.0, 18.0],
            sense3: 0,
            enable_c3: true,
        }
    }
}

pub(super) const fn decode_sense(code: u8) -> LpConstraintSense {
    match code {
        1 => LpConstraintSense::GreaterEqual,
        2 => LpConstraintSense::Equal,
        _ => LpConstraintSense::LessEqual,
    }
}

impl LpSimplexState {
    pub(super) fn validate(&self) -> Result<(), String> {
        let scalars_ok = self.obj_c1.is_finite()
            && (-20.0..=20.0).contains(&self.obj_c1)
            && self.obj_c2.is_finite()
            && (-20.0..=20.0).contains(&self.obj_c2)
            && self.sense1 <= 2
            && self.sense2 <= 2
            && self.sense3 <= 2;
        let rows_ok = [self.c1, self.c2, self.c3].iter().all(|r| {
            r[0].is_finite()
                && (-10.0..=10.0).contains(&r[0])
                && r[1].is_finite()
                && (-10.0..=10.0).contains(&r[1])
                && r[2].is_finite()
                && (-10.0..=40.0).contains(&r[2])
        });
        if !scalars_ok || !rows_ok {
            return Err("LP parameter out of valid bounds".into());
        }
        Ok(())
    }
}

/// Solved LP primal/dual metrics and Simplex vertex trajectory.
#[derive(Clone, Debug)]
pub struct LpSimplexMetrics {
    /// Termination status (`Optimal`, `Infeasible`, `Unbounded`).
    pub status: LpStatus,
    /// Optimal primal decision point `[x1*, x2*]`.
    pub primal: [f64; 2],
    /// Optimal user objective value (accounting for `maximize`).
    pub objective: f64,
    /// Dual shadow prices $\mathbf{y}^*$ for each active row.
    pub shadow_prices: Vec<f64>,
    /// Indices (`1..=3`) of binding constraints $|a_i^\top x^* - b_i| \le 10^{-5}$.
    pub active_rows: Vec<usize>,
    /// Sequence of basic feasible 2D vertices visited by Phase II Simplex.
    pub pivot_path: Vec<[f64; 2]>,
    /// Total Simplex pivots executed across Phase I and Phase II.
    pub iterations: usize,
    /// Clipped 2D feasible polygon vertices over `[0, 14]^2`.
    pub feasible_polygon: Vec<[f64; 2]>,
}

impl Default for LpSimplexMetrics {
    fn default() -> Self {
        Self {
            status: LpStatus::Optimal,
            primal: [0.0, 0.0],
            objective: 0.0,
            shadow_prices: Vec::new(),
            active_rows: Vec::new(),
            pivot_path: Vec::new(),
            iterations: 0,
            feasible_polygon: Vec::new(),
        }
    }
}

/// Interactive 2D Linear Programming & Two-Phase Simplex workbench.
pub struct LpSimplexTool {
    pub(super) state: LpSimplexState,
    pub(super) metrics: LpSimplexMetrics,
    pub(super) revision: u64,
    pub(super) callouts: CalloutManager,
}

impl Default for LpSimplexTool {
    fn default() -> Self {
        let mut tool = Self {
            state: LpSimplexState::default(),
            metrics: LpSimplexMetrics::default(),
            revision: 1,
            callouts: CalloutManager::new(),
        };
        tool.recompute();
        tool
    }
}

impl LpSimplexTool {
    /// Latest Simplex primal/dual solution metrics.
    #[cfg(test)]
    #[must_use]
    pub fn metrics(&self) -> &LpSimplexMetrics {
        &self.metrics
    }

    pub(super) fn active_constraint_rows(&self) -> Vec<([f64; 3], LpConstraintSense, usize)> {
        let mut rows = vec![
            (self.state.c1, decode_sense(self.state.sense1), 1),
            (self.state.c2, decode_sense(self.state.sense2), 2),
        ];
        if self.state.enable_c3 {
            rows.push((self.state.c3, decode_sense(self.state.sense3), 3));
        }
        rows
    }

    pub(super) fn recompute(&mut self) {
        let rows = self.active_constraint_rows();
        let (a_mat, b, senses, poly) = build_lp_matrices_and_polytope(&rows);
        let sign = if self.state.maximize { -1.0 } else { 1.0 };
        let c = DVector::from_vec(vec![sign * self.state.obj_c1, sign * self.state.obj_c2]);

        if let Ok(lp) = LinearProgram::new(c, a_mat, b, senses) {
            if let Ok(sol) = SimplexSolver::default().solve(&lp) {
                let x_opt = if sol.x.len() >= 2 {
                    [sol.x[0], sol.x[1]]
                } else {
                    [0.0, 0.0]
                };
                let user_obj = if self.state.maximize {
                    -sol.objective
                } else {
                    sol.objective
                };
                let duals: Vec<f64> = sol
                    .shadow_prices
                    .iter()
                    .map(|&y| if self.state.maximize { -y } else { y })
                    .collect();
                let mut active_rows = Vec::new();
                if sol.status == LpStatus::Optimal {
                    for &(r, _, id) in &rows {
                        if (r[0] * x_opt[0] + r[1] * x_opt[1] - r[2]).abs() <= 1e-5 {
                            active_rows.push(id);
                        }
                    }
                }
                let path = sol.pivot_path.iter().map(|step| step.vertex_2d).collect();
                self.metrics = LpSimplexMetrics {
                    status: sol.status,
                    primal: x_opt,
                    objective: user_obj,
                    shadow_prices: duals,
                    active_rows,
                    pivot_path: path,
                    iterations: sol.iterations,
                    feasible_polygon: poly,
                };
            }
        }
        self.revision = self.revision.wrapping_add(1);
    }
}

fn build_lp_matrices_and_polytope(
    rows: &[([f64; 3], LpConstraintSense, usize)],
) -> (
    DMatrix<f64>,
    DVector<f64>,
    Vec<LpConstraintSense>,
    Vec<[f64; 2]>,
) {
    let m = rows.len();
    let mut flat_a = Vec::with_capacity(m * 2);
    let mut b_vec = Vec::with_capacity(m);
    let mut senses = Vec::with_capacity(m);
    let mut poly = vec![[0.0, 0.0], [14.0, 0.0], [14.0, 14.0], [0.0, 14.0]];
    for &(r, sense, _) in rows {
        flat_a.push(r[0]);
        flat_a.push(r[1]);
        b_vec.push(r[2]);
        senses.push(sense);
        match sense {
            LpConstraintSense::LessEqual => poly = clip_polygon_le(&poly, r[0], r[1], r[2]),
            LpConstraintSense::GreaterEqual => poly = clip_polygon_le(&poly, -r[0], -r[1], -r[2]),
            LpConstraintSense::Equal => {
                poly = clip_polygon_le(&poly, r[0], r[1], r[2]);
                poly = clip_polygon_le(&poly, -r[0], -r[1], -r[2]);
            }
        }
    }
    (
        DMatrix::from_row_slice(m, 2, &flat_a),
        DVector::from_vec(b_vec),
        senses,
        poly,
    )
}

impl InteractiveTool for LpSimplexTool {
    fn name(&self) -> &'static str {
        "Linear Programming (Simplex)"
    }
    fn domain(&self) -> &'static str {
        "optimization"
    }
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        self.render_lp_inside(parent_ui);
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

impl crate::framework::ToolCapabilitiesMut for LpSimplexTool {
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

impl crate::framework::ToolPersistence for LpSimplexTool {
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
        let parsed: LpSimplexState =
            serde_json::from_str(json).map_err(|e| format!("Invalid LP state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.recompute();
        Ok(())
    }
    fn clamp_parameters(&mut self) -> bool {
        self.state.obj_c1 = self.state.obj_c1.clamp(-20.0, 20.0);
        self.state.obj_c2 = self.state.obj_c2.clamp(-20.0, 20.0);
        self.state.sense1 = self.state.sense1.min(2);
        self.state.sense2 = self.state.sense2.min(2);
        self.state.sense3 = self.state.sense3.min(2);
        for r in [&mut self.state.c1, &mut self.state.c2, &mut self.state.c3] {
            r[0] = r[0].clamp(-10.0, 10.0);
            r[1] = r[1].clamp(-10.0, 10.0);
            r[2] = r[2].clamp(-10.0, 40.0);
        }
        self.recompute();
        true
    }
}

impl crate::framework::ToolChallengeHost for LpSimplexTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("x1_opt", self.metrics.primal[0]),
            ("x2_opt", self.metrics.primal[1]),
            ("objective", self.metrics.objective),
            ("pivots", self.metrics.iterations as f64),
        ]
    }
    fn sync_callouts(&mut self, specs: &[CalloutSpec]) {
        self.callouts.sync_specs(specs);
    }
}

impl crate::framework::ToolExporter for LpSimplexTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![
            (
                "Feasible Polytope".into(),
                self.metrics.feasible_polygon.clone(),
            ),
            ("Simplex Pivot Path".into(), self.metrics.pivot_path.clone()),
        ]
    }
}
