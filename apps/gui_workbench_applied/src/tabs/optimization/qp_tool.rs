//! 2D Strictly Convex Primal Active-Set Quadratic Programming tool (`QpActiveSetTool`)
//! visualizing elliptical iso-contours, active KKT constraints, and Lagrange multipliers.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:pure_math]

use super::clip_polygon_le;
use crate::framework::{CalloutManager, CalloutSpec, ExportCapabilities, InteractiveTool};
use eframe::egui;
use oxidizemath::engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use oxidizemath::pure_math::analysis::optimization::{QpConfig, QpStatus, QuadraticProgram};
use serde::{Deserialize, Serialize};

/// Serializable bounded state for [`QpActiveSetTool`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QpActiveSetState {
    /// Target unconstrained center $x_{1,\text{unc}}$.
    pub target_x1: f64,
    /// Target unconstrained center $x_{2,\text{unc}}$.
    pub target_x2: f64,
    /// Principal Hessian curvature $\lambda_1 > 0$.
    pub eig1: f64,
    /// Secondary Hessian curvature $\lambda_2 > 0$.
    pub eig2: f64,
    /// Principal axis rotation angle $\theta$ (degrees).
    pub angle_deg: f64,
    /// Inequality 1 `[c11, c12, d1]` ($c_{11} x_1 + c_{12} x_2 \le d_1$).
    pub ineq1: [f64; 3],
    /// Inequality 2 `[c21, c22, d2]` ($c_{21} x_1 + c_{22} x_2 \le d_2$).
    pub ineq2: [f64; 3],
    /// Whether non-negativity $x_1 \ge 0, x_2 \ge 0$ is enforced.
    pub non_negative: bool,
    /// Whether linear equality $a_1 x_1 + a_2 x_2 = b_{\text{eq}}$ is active.
    pub enable_eq: bool,
    /// Equality constraint `[a1, a2, b_eq]`.
    pub eq_row: [f64; 3],
}

impl Default for QpActiveSetState {
    fn default() -> Self {
        Self {
            target_x1: 3.2,
            target_x2: 2.8,
            eig1: 3.0,
            eig2: 1.0,
            angle_deg: 30.0,
            ineq1: [1.0, 1.0, 3.6],
            ineq2: [2.0, -1.0, 3.2],
            non_negative: true,
            enable_eq: false,
            eq_row: [1.0, 2.0, 3.0],
        }
    }
}

impl QpActiveSetState {
    pub(super) fn build_hessian_and_linear(&self) -> ([[f64; 2]; 2], [f64; 2]) {
        let (s, c) = self.angle_deg.to_radians().sin_cos();
        let q11 = self.eig1 * c * c + self.eig2 * s * s;
        let q12 = (self.eig1 - self.eig2) * s * c;
        let q22 = self.eig1 * s * s + self.eig2 * c * c;
        let lin0 = -(q11 * self.target_x1 + q12 * self.target_x2);
        let lin1 = -(q12 * self.target_x1 + q22 * self.target_x2);
        ([[q11, q12], [q12, q22]], [lin0, lin1])
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        let ok = self.target_x1.is_finite()
            && (-8.0..=8.0).contains(&self.target_x1)
            && self.target_x2.is_finite()
            && (-8.0..=8.0).contains(&self.target_x2)
            && self.eig1.is_finite()
            && (0.2..=12.0).contains(&self.eig1)
            && self.eig2.is_finite()
            && (0.2..=12.0).contains(&self.eig2)
            && self.angle_deg.is_finite()
            && (-90.0..=90.0).contains(&self.angle_deg)
            && [self.ineq1, self.ineq2, self.eq_row].iter().all(|r| {
                r[0].is_finite()
                    && (-8.0..=8.0).contains(&r[0])
                    && r[1].is_finite()
                    && (-8.0..=8.0).contains(&r[1])
                    && r[2].is_finite()
                    && (-10.0..=20.0).contains(&r[2])
            });
        if !ok {
            return Err("QP state parameter out of valid bounds".into());
        }
        Ok(())
    }
}

/// Solved Active-Set QP primal and KKT multiplier summary.
#[derive(Clone, Debug)]
pub struct QpActiveSetMetrics {
    /// Termination status (`Optimal`, `Infeasible`, `MaxIterationsReached`).
    pub status: QpStatus,
    /// Constrained primal solution `[x1*, x2*]`.
    pub x_opt: [f64; 2],
    /// Objective value $\frac{1}{2} x^{*\top} Q x^* + c^\top x^*$.
    pub objective: f64,
    /// Equality KKT multiplier $\lambda_1^*$ (if `enable_eq`).
    pub eq_multiplier: Option<f64>,
    /// Inequality KKT multipliers $\mu_i^* \ge 0$.
    pub ineq_multipliers: Vec<(String, f64)>,
    /// Active inequality indices (`0..m_ineq`).
    pub active_inequalities: Vec<usize>,
    /// Active-set working-set iterations.
    pub iterations: usize,
    /// Clipped feasible polygon over `[-4, 6]^2`.
    pub feasible_polygon: Vec<[f64; 2]>,
}

impl Default for QpActiveSetMetrics {
    fn default() -> Self {
        Self {
            status: QpStatus::Optimal,
            x_opt: [0.0, 0.0],
            objective: 0.0,
            eq_multiplier: None,
            ineq_multipliers: Vec::new(),
            active_inequalities: Vec::new(),
            iterations: 0,
            feasible_polygon: Vec::new(),
        }
    }
}

/// Interactive 2D Active-Set Convex Quadratic Programming tool.
pub struct QpActiveSetTool {
    pub(super) state: QpActiveSetState,
    pub(super) metrics: QpActiveSetMetrics,
    pub(super) revision: u64,
    pub(super) callouts: CalloutManager,
}

impl Default for QpActiveSetTool {
    fn default() -> Self {
        let mut tool = Self {
            state: QpActiveSetState::default(),
            metrics: QpActiveSetMetrics::default(),
            revision: 1,
            callouts: CalloutManager::new(),
        };
        tool.recompute();
        tool
    }
}

type QpInequalitySpec = (
    Vec<(String, [f64; 3])>,
    DMatrix<f64>,
    DVector<f64>,
    Vec<[f64; 2]>,
);

impl QpActiveSetTool {
    /// Latest QP primal/KKT solution metrics.
    #[cfg(test)]
    #[must_use]
    pub fn metrics(&self) -> &QpActiveSetMetrics {
        &self.metrics
    }

    fn build_qp_inequalities(&self) -> QpInequalitySpec {
        let mut ineq_rows: Vec<(String, [f64; 3])> = vec![
            ("Ineq 1".into(), self.state.ineq1),
            ("Ineq 2".into(), self.state.ineq2),
        ];
        if self.state.non_negative {
            ineq_rows.push(("x₁ ≥ 0".into(), [-1.0, 0.0, 0.0]));
            ineq_rows.push(("x₂ ≥ 0".into(), [0.0, -1.0, 0.0]));
        }
        let mut poly = vec![[-4.0, -4.0], [6.0, -4.0], [6.0, 6.0], [-4.0, 6.0]];
        let mut c_flat = Vec::with_capacity(ineq_rows.len() * 2);
        let mut d_vec = Vec::with_capacity(ineq_rows.len());
        for (_, r) in &ineq_rows {
            c_flat.push(r[0]);
            c_flat.push(r[1]);
            d_vec.push(r[2]);
            poly = clip_polygon_le(&poly, r[0], r[1], r[2]);
        }
        let c_ineq = DMatrix::from_row_slice(ineq_rows.len(), 2, &c_flat);
        let d_ineq = DVector::from_vec(d_vec);
        (ineq_rows, c_ineq, d_ineq, poly)
    }

    pub(super) fn recompute(&mut self) {
        let (q_arr, c_arr) = self.state.build_hessian_and_linear();
        let q_mat =
            DMatrix::from_row_slice(2, 2, &[q_arr[0][0], q_arr[0][1], q_arr[1][0], q_arr[1][1]]);
        let c_vec = DVector::from_vec(vec![c_arr[0], c_arr[1]]);

        let (a_eq, b_eq) = if self.state.enable_eq {
            (
                DMatrix::from_row_slice(1, 2, &[self.state.eq_row[0], self.state.eq_row[1]]),
                DVector::from_vec(vec![self.state.eq_row[2]]),
            )
        } else {
            (DMatrix::zeros(0, 2), DVector::zeros(0))
        };

        let (ineq_rows, c_ineq, d_ineq, poly) = self.build_qp_inequalities();

        if let Ok(qp) = QuadraticProgram::new(q_mat, c_vec, a_eq, b_eq, c_ineq, d_ineq) {
            let cfg = QpConfig {
                max_iterations: 60,
                tolerance: 1e-8,
            };
            if let Ok(sol) = qp.solve(&cfg) {
                let x_opt = if sol.x.len() >= 2 {
                    [sol.x[0], sol.x[1]]
                } else {
                    [0.0, 0.0]
                };
                let eq_mult =
                    (!sol.equality_multipliers.is_empty()).then(|| sol.equality_multipliers[0]);
                let ineq_mults = ineq_rows
                    .iter()
                    .enumerate()
                    .map(|(i, (lbl, _))| {
                        (
                            lbl.clone(),
                            sol.inequality_multipliers.get(i).copied().unwrap_or(0.0),
                        )
                    })
                    .collect();
                self.metrics = QpActiveSetMetrics {
                    status: sol.status,
                    x_opt,
                    objective: sol.objective,
                    eq_multiplier: eq_mult,
                    ineq_multipliers: ineq_mults,
                    active_inequalities: sol.active_inequalities,
                    iterations: sol.iterations,
                    feasible_polygon: poly,
                };
            }
        }
        self.revision = self.revision.wrapping_add(1);
    }
}

impl InteractiveTool for QpActiveSetTool {
    fn name(&self) -> &'static str {
        "Quadratic Programming (Active-Set)"
    }
    fn domain(&self) -> &'static str {
        "optimization"
    }
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        self.render_qp_inside(parent_ui);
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

impl crate::framework::ToolCapabilitiesMut for QpActiveSetTool {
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

impl crate::framework::ToolPersistence for QpActiveSetTool {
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
        let parsed: QpActiveSetState =
            serde_json::from_str(json).map_err(|e| format!("Invalid QP state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.recompute();
        Ok(())
    }
    fn clamp_parameters(&mut self) -> bool {
        self.state.target_x1 = self.state.target_x1.clamp(-8.0, 8.0);
        self.state.target_x2 = self.state.target_x2.clamp(-8.0, 8.0);
        self.state.eig1 = self.state.eig1.clamp(0.2, 12.0);
        self.state.eig2 = self.state.eig2.clamp(0.2, 12.0);
        self.state.angle_deg = self.state.angle_deg.clamp(-90.0, 90.0);
        for r in [
            &mut self.state.ineq1,
            &mut self.state.ineq2,
            &mut self.state.eq_row,
        ] {
            r[0] = r[0].clamp(-8.0, 8.0);
            r[1] = r[1].clamp(-8.0, 8.0);
            r[2] = r[2].clamp(-10.0, 20.0);
        }
        self.recompute();
        true
    }
}

impl crate::framework::ToolChallengeHost for QpActiveSetTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("x1_opt", self.metrics.x_opt[0]),
            ("x2_opt", self.metrics.x_opt[1]),
            ("objective", self.metrics.objective),
            (
                "active_count",
                self.metrics.active_inequalities.len() as f64,
            ),
        ]
    }
    fn sync_callouts(&mut self, specs: &[CalloutSpec]) {
        self.callouts.sync_specs(specs);
    }
}

impl crate::framework::ToolExporter for QpActiveSetTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![
            (
                "QP Feasible Region".into(),
                self.metrics.feasible_polygon.clone(),
            ),
            (
                "Unconstrained vs Constrained Optimum".into(),
                vec![
                    [self.state.target_x1, self.state.target_x2],
                    self.metrics.x_opt,
                ],
            ),
        ]
    }
}
