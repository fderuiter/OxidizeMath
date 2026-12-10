//! 2D Constrained Nonlinear Optimization Workbench (`ConstrainedContourTool`) comparing
//! `LbfgsBSolver`, `ProjectedGradientSolver`, `AugmentedLagrangianSolver`, and `NelderMeadSolver`.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:pure_math]

use crate::framework::{CalloutManager, CalloutSpec, ExportCapabilities, InteractiveTool};
use eframe::egui;
use oxidizemath::engine_linalg::DenseVector as DVector;
use oxidizemath::pure_math::analysis::optimization::{
    AugmentedLagrangianConfig, AugmentedLagrangianSolver, BoxBounds, LbfgsBConfig, LbfgsBSolver,
    NelderMeadConfig, NelderMeadSolver, ProjectedGradientConfig, ProjectedGradientSolver,
};
use serde::{Deserialize, Serialize};

/// Solver family selectable in [`ConstrainedContourTool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConstrainedSolverKind {
    /// Augmented Lagrangian handling box bounds + smooth nonlinear inequalities & equalities.
    #[default]
    AugmentedLagrangian,
    /// Limited-memory BFGS with active box-bound masking (`L-BFGS-B`).
    LbfgsB,
    /// Projected gradient descent with Armijo backtracking onto box bounds.
    ProjectedGradient,
    /// Derivative-free Nelder-Mead simplex with exterior quadratic constraint penalty.
    NelderMead,
}

impl ConstrainedSolverKind {
    /// Undocumented an associated constant.
    pub const ALL: [Self; 4] = [
        Self::AugmentedLagrangian,
        Self::LbfgsB,
        Self::ProjectedGradient,
        Self::NelderMead,
    ];
    /// Undocumented a method.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AugmentedLagrangian => "Augmented Lagrangian",
            Self::LbfgsB => "L-BFGS-B (Box Quasi-Newton)",
            Self::ProjectedGradient => "Projected Gradient",
            Self::NelderMead => "Nelder-Mead Simplex",
        }
    }
}

/// 2D benchmark objective landscape for [`ConstrainedContourTool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum NonlinearLandscapeKind {
    /// Curved Rosenbrock banana valley $(1 - x_1)^2 + 25 (x_2 - x_1^2)^2$.
    #[default]
    Rosenbrock,
    /// Multi-modal Himmelblau quartic $(x_1^2 + x_2 - 11)^2 + (x_1 + x_2^2 - 7)^2 / 25$.
    Himmelblau,
    /// Anisotropic tilted quadratic bowl.
    QuadraticBowl,
}

impl NonlinearLandscapeKind {
    /// Undocumented an associated constant.
    pub const ALL: [Self; 3] = [Self::Rosenbrock, Self::Himmelblau, Self::QuadraticBowl];
    /// Undocumented a method.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Rosenbrock => "Rosenbrock Valley",
            Self::Himmelblau => "Scaled Himmelblau Quartic",
            Self::QuadraticBowl => "Anisotropic Quadratic Bowl",
        }
    }
    /// Undocumented a method.
    #[must_use]
    pub fn eval_and_grad(self, x: &[f64], g: &mut [f64]) -> f64 {
        let (x0, x1) = (x[0], x[1]);
        match self {
            Self::Rosenbrock => {
                let d0 = x0 - 1.0;
                let d1 = x1 - x0 * x0;
                g[0] = 2.0 * d0 - 100.0 * x0 * d1;
                g[1] = 50.0 * d1;
                d0 * d0 + 25.0 * d1 * d1
            }
            Self::Himmelblau => {
                let u = x0 * x0 + x1 - 2.2;
                let v = x0 + x1 * x1 - 1.8;
                g[0] = 4.0 * x0 * u + 2.0 * v;
                g[1] = 2.0 * u + 4.0 * x1 * v;
                u * u + v * v
            }
            Self::QuadraticBowl => {
                let dx = x0 - 1.4;
                let dy = x1 - 1.1;
                g[0] = 4.0 * dx + 1.2 * dy;
                g[1] = 1.2 * dx + 2.0 * dy;
                2.0 * dx * dx + 1.2 * dx * dy + dy * dy
            }
        }
    }
}

/// Serializable bounded state for [`ConstrainedContourTool`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConstrainedContourState {
    /// Initial guess $x_{1,0}$.
    pub start_x1: f64,
    /// Initial guess $x_{2,0}$.
    pub start_x2: f64,
    /// Active solver algorithm.
    pub solver: ConstrainedSolverKind,
    /// Active 2D objective landscape.
    pub landscape: NonlinearLandscapeKind,
    /// Box bounds `[x_min, x_max, y_min, y_max]`.
    pub box_bounds: [f64; 4],
    /// Whether nonlinear disk inequality $x_1^2 + x_2^2 \le r^2$ is active.
    pub enable_disk: bool,
    /// Disk radius $r > 0$.
    pub disk_radius: f64,
    /// Whether linear equality $x_1 + x_2 = s$ is active.
    pub enable_eq_line: bool,
    /// Equality sum $s$.
    pub eq_sum: f64,
}

impl Default for ConstrainedContourState {
    fn default() -> Self {
        Self {
            start_x1: -1.1,
            start_x2: 0.9,
            solver: ConstrainedSolverKind::AugmentedLagrangian,
            landscape: NonlinearLandscapeKind::Rosenbrock,
            box_bounds: [-1.8, 1.8, -1.8, 1.8],
            enable_disk: true,
            disk_radius: 1.0,
            enable_eq_line: false,
            eq_sum: 1.0,
        }
    }
}

impl ConstrainedContourState {
    pub(super) fn validate(&self) -> Result<(), String> {
        let [x0, x1, y0, y1] = self.box_bounds;
        let ok = self.start_x1.is_finite()
            && (-4.0..=4.0).contains(&self.start_x1)
            && self.start_x2.is_finite()
            && (-4.0..=4.0).contains(&self.start_x2)
            && x0.is_finite()
            && x1.is_finite()
            && y0.is_finite()
            && y1.is_finite()
            && (-4.0..=4.0).contains(&x0)
            && (-4.0..=4.0).contains(&x1)
            && (-4.0..=4.0).contains(&y0)
            && (-4.0..=4.0).contains(&y1)
            && x0 < x1
            && y0 < y1
            && self.disk_radius.is_finite()
            && (0.25..=3.5).contains(&self.disk_radius)
            && self.eq_sum.is_finite()
            && (-3.0..=3.0).contains(&self.eq_sum);
        if !ok {
            return Err("Constrained nonlinear state out of valid bounds".into());
        }
        Ok(())
    }
}

/// Converged solution and multiplier diagnostics for [`ConstrainedContourTool`].
#[derive(Clone, Debug, Default)]
pub struct ConstrainedContourMetrics {
    /// Undocumented a struct field.
    pub x_opt: [f64; 2],
    /// Undocumented a struct field.
    pub objective: f64,
    /// Undocumented a struct field.
    pub stationarity: f64,
    /// Undocumented a struct field.
    pub max_violation: f64,
    /// Undocumented a struct field.
    pub iterations: usize,
    /// Undocumented a struct field.
    pub converged: bool,
    /// Undocumented a struct field.
    pub disk_multiplier: Option<f64>,
    /// Undocumented a struct field.
    pub eq_multiplier: Option<f64>,
}

/// Interactive 2D Constrained Nonlinear Optimization Workbench.
pub struct ConstrainedContourTool {
    pub(super) state: ConstrainedContourState,
    pub(super) metrics: ConstrainedContourMetrics,
    pub(super) contours: Vec<Vec<[f64; 2]>>,
    pub(super) revision: u64,
    pub(super) callouts: CalloutManager,
}

impl Default for ConstrainedContourTool {
    fn default() -> Self {
        let mut tool = Self {
            state: ConstrainedContourState::default(),
            metrics: ConstrainedContourMetrics::default(),
            contours: Vec::new(),
            revision: 1,
            callouts: CalloutManager::new(),
        };
        tool.recompute();
        tool
    }
}

impl ConstrainedContourTool {
    /// Returns the latest constrained contour optimization metrics.
    #[cfg(test)]
    #[must_use]
    pub fn metrics(&self) -> &ConstrainedContourMetrics {
        &self.metrics
    }
    pub(super) fn recompute(&mut self) {
        let [lx, ux, ly, uy] = self.state.box_bounds;
        let Ok(bounds) = BoxBounds::new(
            DVector::from_vec(vec![lx, ly]),
            DVector::from_vec(vec![ux, uy]),
        ) else {
            return;
        };
        let x0 = DVector::from_vec(vec![self.state.start_x1, self.state.start_x2]);
        self.metrics = solve_selected_nonlinear(&self.state, &x0, &bounds);
        self.contours = super::nonlinear_ui::sample_landscape_contours(self.state.landscape);
        self.revision = self.revision.wrapping_add(1);
    }
}

fn solve_selected_nonlinear(
    s: &ConstrainedContourState,
    x0: &DVector<f64>,
    bounds: &BoxBounds,
) -> ConstrainedContourMetrics {
    match s.solver {
        ConstrainedSolverKind::AugmentedLagrangian => solve_via_aug_lagrangian(s, x0, bounds),
        ConstrainedSolverKind::LbfgsB => {
            let res = LbfgsBSolver::new(LbfgsBConfig::default()).solve(
                |x, g| eval_penalized(s, x, g),
                x0,
                bounds,
            );
            metrics_from_box_res(s, res)
        }
        ConstrainedSolverKind::ProjectedGradient => {
            let res = ProjectedGradientSolver::new(ProjectedGradientConfig::default()).solve(
                |x, g| eval_penalized(s, x, g),
                x0,
                bounds,
            );
            metrics_from_box_res(s, res)
        }
        ConstrainedSolverKind::NelderMead => solve_via_nelder_mead(s, x0, bounds),
    }
}

fn eval_penalized(s: &ConstrainedContourState, x: &[f64], g: &mut [f64]) -> f64 {
    let mut val = s.landscape.eval_and_grad(x, g);
    if s.enable_disk {
        let viol = (x[0] * x[0] + x[1] * x[1] - s.disk_radius * s.disk_radius).max(0.0);
        if viol > 0.0 {
            val += 60.0 * viol * viol;
            g[0] += 240.0 * viol * x[0];
            g[1] += 240.0 * viol * x[1];
        }
    }
    if s.enable_eq_line {
        let h = x[0] + x[1] - s.eq_sum;
        val += 60.0 * h * h;
        g[0] += 120.0 * h;
        g[1] += 120.0 * h;
    }
    val
}

fn constraint_violation(s: &ConstrainedContourState, x: [f64; 2]) -> f64 {
    let d_v = if s.enable_disk {
        (x[0] * x[0] + x[1] * x[1] - s.disk_radius * s.disk_radius).max(0.0)
    } else {
        0.0
    };
    let e_v = if s.enable_eq_line {
        (x[0] + x[1] - s.eq_sum).abs()
    } else {
        0.0
    };
    d_v.max(e_v)
}

fn solve_via_aug_lagrangian(
    s: &ConstrainedContourState,
    x0: &DVector<f64>,
    bounds: &BoxBounds,
) -> ConstrainedContourMetrics {
    let m_ineq = usize::from(s.enable_disk);
    let m_eq = usize::from(s.enable_eq_line);
    let res = AugmentedLagrangianSolver::new(AugmentedLagrangianConfig::default()).solve(
        |x, g, in_v, in_j, eq_v, eq_j| {
            if s.enable_disk {
                in_v[0] = x[0] * x[0] + x[1] * x[1] - s.disk_radius * s.disk_radius;
                in_j[(0, 0)] = 2.0 * x[0];
                in_j[(0, 1)] = 2.0 * x[1];
            }
            if s.enable_eq_line {
                eq_v[0] = x[0] + x[1] - s.eq_sum;
                eq_j[(0, 0)] = 1.0;
                eq_j[(0, 1)] = 1.0;
            }
            s.landscape.eval_and_grad(x, g)
        },
        x0,
        bounds,
        m_ineq,
        m_eq,
    );
    let Ok(sol) = res else {
        return ConstrainedContourMetrics::default();
    };
    ConstrainedContourMetrics {
        x_opt: [sol.x[0], sol.x[1]],
        objective: sol.objective,
        stationarity: 0.0,
        max_violation: sol.max_violation,
        iterations: sol.outer_iterations,
        converged: sol.converged,
        disk_multiplier: s.enable_disk.then(|| sol.inequality_multipliers[0]),
        eq_multiplier: s.enable_eq_line.then(|| sol.equality_multipliers[0]),
    }
}

fn metrics_from_box_res(
    s: &ConstrainedContourState,
    res: Result<
        oxidizemath::pure_math::analysis::optimization::ConstrainedSolution,
        oxidizemath::pure_math::analysis::optimization::OptimizationError,
    >,
) -> ConstrainedContourMetrics {
    let Ok(sol) = res else {
        return ConstrainedContourMetrics::default();
    };
    let mut g_dummy = [0.0; 2];
    let pt = [sol.x[0], sol.x[1]];
    ConstrainedContourMetrics {
        x_opt: pt,
        objective: s.landscape.eval_and_grad(&pt, &mut g_dummy),
        stationarity: sol.projected_grad_norm,
        max_violation: constraint_violation(s, pt),
        iterations: sol.iterations,
        converged: sol.converged,
        disk_multiplier: None,
        eq_multiplier: None,
    }
}

fn solve_via_nelder_mead(
    s: &ConstrainedContourState,
    x0: &DVector<f64>,
    bounds: &BoxBounds,
) -> ConstrainedContourMetrics {
    let Ok(sol) = NelderMeadSolver::new(NelderMeadConfig::default()).solve(
        |x| {
            let mut g = [0.0; 2];
            let mut v = eval_penalized(s, x, &mut g);
            for (i, &xi) in x.iter().enumerate().take(2) {
                let low_v = (bounds.lower[i] - xi).max(0.0);
                let up_v = (xi - bounds.upper[i]).max(0.0);
                v += 120.0 * (low_v * low_v + up_v * up_v);
            }
            v
        },
        x0,
    ) else {
        return ConstrainedContourMetrics::default();
    };
    let pt = [
        sol.x[0].clamp(bounds.lower[0], bounds.upper[0]),
        sol.x[1].clamp(bounds.lower[1], bounds.upper[1]),
    ];
    let mut g_dummy = [0.0; 2];
    ConstrainedContourMetrics {
        x_opt: pt,
        objective: s.landscape.eval_and_grad(&pt, &mut g_dummy),
        stationarity: 0.0,
        max_violation: constraint_violation(s, pt),
        iterations: sol.iterations,
        converged: sol.converged,
        disk_multiplier: None,
        eq_multiplier: None,
    }
}

impl InteractiveTool for ConstrainedContourTool {
    fn name(&self) -> &'static str {
        "Constrained Nonlinear Workbench"
    }
    fn domain(&self) -> &'static str {
        "optimization"
    }
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        self.render_nonlinear_inside(parent_ui);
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

impl crate::framework::ToolCapabilitiesMut for ConstrainedContourTool {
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

impl crate::framework::ToolPersistence for ConstrainedContourTool {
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
        let parsed: ConstrainedContourState = serde_json::from_str(json)
            .map_err(|e| format!("Invalid ConstrainedContour state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.recompute();
        Ok(())
    }
    fn clamp_parameters(&mut self) -> bool {
        self.state.start_x1 = self.state.start_x1.clamp(-4.0, 4.0);
        self.state.start_x2 = self.state.start_x2.clamp(-4.0, 4.0);
        self.state.disk_radius = self.state.disk_radius.clamp(0.25, 3.5);
        self.state.eq_sum = self.state.eq_sum.clamp(-3.0, 3.0);
        self.state.box_bounds[0] = self.state.box_bounds[0].clamp(-4.0, 3.5);
        self.state.box_bounds[1] =
            self.state.box_bounds[1].clamp(self.state.box_bounds[0] + 0.2, 4.0);
        self.state.box_bounds[2] = self.state.box_bounds[2].clamp(-4.0, 3.5);
        self.state.box_bounds[3] =
            self.state.box_bounds[3].clamp(self.state.box_bounds[2] + 0.2, 4.0);
        self.recompute();
        true
    }
}

impl crate::framework::ToolChallengeHost for ConstrainedContourTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("x1_opt", self.metrics.x_opt[0]),
            ("x2_opt", self.metrics.x_opt[1]),
            ("objective", self.metrics.objective),
            ("max_violation", self.metrics.max_violation),
        ]
    }
    fn sync_callouts(&mut self, specs: &[CalloutSpec]) {
        self.callouts.sync_specs(specs);
    }
}

impl crate::framework::ToolExporter for ConstrainedContourTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![(
            "Start to Optimum".into(),
            vec![
                [self.state.start_x1, self.state.start_x2],
                self.metrics.x_opt,
            ],
        )]
    }
}
