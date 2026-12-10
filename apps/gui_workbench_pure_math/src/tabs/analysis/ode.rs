#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

mod annotations;
pub mod atlas;
pub mod budget;
mod canvas;
mod code_export;
/// Undocumented a module.
pub mod comparison;
mod custom_spec;
mod dopri5_export;
mod persistence;
pub mod phase;
pub mod phase_plane;
mod planar_spec;
pub mod poincare_map;
/// Undocumented a module.
pub mod recovery;
mod series_cache;
mod substates;
pub mod systems;
mod theory;
/// Undocumented a module.
pub mod ui;

use comparison::simulate_ode;
#[cfg(test)]
use comparison::simulate_preset;
#[cfg(any(test, feature = "test-support"))]
use comparison::SolverDiscrepancy;
pub(super) use planar_spec::default_ode_math_inputs;
use poincare_map::trace_det_from_matrix;
use substates::{OdeAnalysisState, OdeCustomExprs, OdeDisplayState, OdeModelParams, OdePhaseState};
use systems::CustomOdeSpec;

use crate::async_sim::atlas::ParameterAtlasController;
use crate::framework::recovery::emit_divergence_telemetry;
pub use crate::framework::recovery::{DiagnosticReport, FiniteStateGuard};
use crate::framework::{CalloutManager, MathExpressionInputBar, TraceSnapshotManager};
use crate::presets::OdePreset;
#[cfg(test)]
use eframe::egui;
#[cfg(any(test, feature = "test-support"))]
use oxidizemath::pure_math::analysis::ode::IntegrationMethod;

/// Undocumented a struct.
pub struct OdeSolverTool {
    /// Undocumented a struct field.
    pub time_series: Vec<f64>,
    /// Undocumented a struct field.
    pub y_series: Vec<f64>,
    /// Undocumented a struct field.
    pub v_series: Vec<f64>,
    /// Undocumented a struct field.
    pub atlas: ParameterAtlasController,
    /// Undocumented a struct field.
    pub snapshot_manager: TraceSnapshotManager,
    /// Undocumented a struct field.
    pub callout_manager: CalloutManager,
    /// Undocumented a struct field.
    pub show_annotations: bool,
    params: OdeModelParams,
    display: OdeDisplayState,
    phase: OdePhaseState,
    custom: OdeCustomExprs,
    analysis: OdeAnalysisState,
}

pub(super) fn default_scalar_ode_input() -> MathExpressionInputBar {
    MathExpressionInputBar::new(
        "y'",
        "-k * y * sin(t)",
        vec![
            ("y' = -k*y*sin(t) (Non-linear Sine)", "-k * y * sin(t)"),
            ("y' = k*y (Exponential)", "k * y"),
            (
                "y' = r*y*(1 - y/cap_k) (Logistic)",
                "r * y * (1 - y / cap_k)",
            ),
            ("y' = -k * y^2 (Stiff Decay)", "-k * y^2"),
            ("y' = cos(t) - y (Forced Damped)", "cos(t) - y"),
        ],
    )
    .with_axes(&["t", "y"])
    .with_disallowed_vars(&[
        ("x", "allowed variables: t, y"),
        ("z", "allowed variables: t, y"),
        (
            "v",
            "allowed variables: t, y; enable Coupled (y', v') mode to use v",
        ),
    ])
    .with_param_spec("k", "k (Rate / Parameter)", -5.0..=5.0, 1.0)
    .with_param_spec("r", "r (Growth Rate)", 0.0..=5.0, 1.0)
    .with_param_spec("cap_k", "K (Carrying Capacity)", 1.0..=100.0, 10.0)
    .with_param_spec("K", "K (Carrying Capacity)", 1.0..=100.0, 10.0)
}

impl Default for OdeSolverTool {
    fn default() -> Self {
        let (math_input, planar_x_input, planar_y_input) = default_ode_math_inputs();
        let mut tool = Self {
            time_series: Vec::new(),
            y_series: Vec::new(),
            v_series: Vec::new(),
            atlas: ParameterAtlasController::new(atlas::ODE_ATLAS_AXIS_PAIRS.to_vec()),
            snapshot_manager: TraceSnapshotManager::new(),
            callout_manager: CalloutManager::new(),
            show_annotations: true,
            params: OdeModelParams::default(),
            display: OdeDisplayState::default(),
            phase: OdePhaseState::default(),
            custom: OdeCustomExprs::new(math_input, planar_x_input, planar_y_input),
            analysis: OdeAnalysisState::default(),
        };
        custom_spec::seed_default_custom_params(&mut tool);
        tool.recalculate();
        tool
    }
}

impl OdeSolverTool {
    #[doc(hidden)]
    pub fn bump_revision(&mut self) {
        self.display.revision = self.display.revision.wrapping_add(1).max(1);
    }
    #[must_use]
    pub(crate) fn has_second_state(&self) -> bool {
        self.params.preset.is_2d()
            || (self.params.preset == OdePreset::Custom && self.custom.custom_coupled)
    }
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub(crate) fn active_state_labels(
        &self,
    ) -> (&'static str, &'static str, &'static str, &'static str) {
        if self.params.preset == OdePreset::Custom && self.custom.custom_coupled {
            ("y(t)", "v(t)", "y", "v")
        } else {
            self.params.preset.state_labels()
        }
    }
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub(crate) fn second_state_label(&self) -> &'static str {
        self.active_state_labels().1
    }
    #[oxidizemath::verified_engine::verified]
    pub(crate) fn has_custom_input_error(&self) -> bool {
        match self.params.preset {
            OdePreset::Custom if self.custom.custom_coupled => !self.custom.coupled_bank.is_valid(),
            OdePreset::Custom => !self.custom.math_input.is_valid(),
            OdePreset::PlanarCustom => !self
                .custom
                .planar_bank
                .is_valid(&self.custom.planar_x_input, &self.custom.planar_y_input),
            _ => false,
        }
    }
    #[oxidizemath::verified_engine::verified]
    pub(crate) fn build_custom_ode_spec(&self) -> Option<CustomOdeSpec> {
        match self.params.preset {
            OdePreset::Custom if self.custom.custom_coupled => {
                CustomOdeSpec::from_coupled_bank(&self.custom.coupled_bank)
            }
            OdePreset::Custom => CustomOdeSpec::from_scalar_bar(
                &self.custom.math_input,
                self.params.param_k,
                self.params.param_r,
                self.params.param_cap_k,
            ),
            OdePreset::PlanarCustom => Some(self.custom.planar_bank.to_coupled_spec(
                &self.custom.planar_x_input,
                &self.custom.planar_y_input,
                [
                    self.params.param_k,
                    self.params.param_r,
                    self.params.param_cap_k,
                ],
                self.params.synced_legacy_params,
            )),
            _ => None,
        }
    }
    /// Undocumented a method.
    #[oxidizemath::verified_engine::verified]
    pub fn param_summary(&self) -> String {
        match self.params.preset {
            OdePreset::Exponential | OdePreset::HarmonicOscillator => {
                format!(
                    r"k={:.2}, \Delta t={:.2}",
                    self.params.param_k, self.params.dt
                )
            }
            OdePreset::LogisticGrowth => format!(
                r"r={:.2}, K={:.2}, \Delta t={:.2}",
                self.params.param_r, self.params.param_cap_k, self.params.dt
            ),
            OdePreset::LinearSystem2D => {
                let (tau, delta) = trace_det_from_matrix(self.params.matrix_a);
                format!(
                    r"\tau={tau:.2}, \Delta={delta:.2}, \Delta t={:.2}",
                    self.params.dt
                )
            }
            OdePreset::PlanarCustom => {
                crate::tabs::analysis::ode::custom_spec::planar_param_summary(self)
            }
            OdePreset::Custom if self.custom.custom_coupled => {
                crate::tabs::analysis::ode::custom_spec::coupled_param_summary(self)
            }
            OdePreset::Custom => {
                crate::tabs::analysis::ode::custom_spec::custom_param_summary(self)
            }
        }
    }
    /// Undocumented a method.
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub fn diverged(&self) -> bool {
        self.analysis.diverged || !FiniteStateGuard::is_finite_state(self)
    }
    /// Undocumented a method.
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub fn diagnostic_report(&self) -> Option<&DiagnosticReport> {
        self.analysis.diagnostic_report.as_ref()
    }
    /// Returns the active integration method.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub fn method(&self) -> IntegrationMethod {
        self.params.method
    }
    /// Sets the active integration method and recalculates.
    #[cfg(any(test, feature = "test-support"))]
    #[oxidizemath::verified_engine::verified]
    pub fn set_method(&mut self, method: IntegrationMethod) {
        self.params.method = method;
        self.recalculate();
    }
    /// Returns whether multi-method comparison mode is enabled.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub fn comparison_mode(&self) -> bool {
        self.analysis.comparison_mode
    }
    /// Enables or disables multi-method comparison mode and recalculates.
    #[cfg(any(test, feature = "test-support"))]
    #[oxidizemath::verified_engine::verified]
    pub fn set_comparison_mode(&mut self, enabled: bool) {
        self.analysis.comparison_mode = enabled;
        self.recalculate();
    }
    /// Returns the Euler vs RK4 solver discrepancy.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub fn discrepancy_euler_rk4(&self) -> SolverDiscrepancy {
        self.analysis.discrepancy_euler_rk4
    }
    /// Returns the Heun vs RK4 solver discrepancy.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn discrepancy_heun_rk4(&self) -> SolverDiscrepancy {
        self.analysis.discrepancy_heun_rk4
    }
    /// Returns the Euler vs Heun solver discrepancy.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn discrepancy_euler_heun(&self) -> SolverDiscrepancy {
        self.analysis.discrepancy_euler_heun
    }
    /// Returns a reference to the trace snapshot comparison manager.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn comparison_manager(&self) -> &TraceSnapshotManager {
        &self.analysis.comparison_manager
    }
    /// Returns a mutable reference to the trace snapshot comparison manager.
    #[cfg(any(test, feature = "test-support"))]
    pub fn comparison_manager_mut(&mut self) -> &mut TraceSnapshotManager {
        &mut self.analysis.comparison_manager
    }
    /// Returns the primary scalar parameter `k`.
    #[must_use]
    pub fn param_k(&self) -> f64 {
        self.params.param_k
    }
    /// Sets the primary scalar parameter `k` for tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_param_k(&mut self, k: f64) {
        self.params.param_k = k;
    }
    /// Configures the logistic growth preset parameters for tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn configure_logistic_test(
        &mut self,
        method: IntegrationMethod,
        total_time: f64,
        dt: f64,
        param_r: f64,
        param_cap_k: f64,
        ic_y0: f64,
    ) {
        self.params.preset = OdePreset::LogisticGrowth;
        self.params.method = method;
        self.params.total_time = total_time;
        self.params.dt = dt;
        self.params.param_r = param_r;
        self.params.param_cap_k = param_cap_k;
        self.params.ic_y0 = ic_y0;
    }
    /// Returns `(param_r, param_cap_k, ic_y0, total_time)` for logistic tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn logistic_test_params(&self) -> (f64, f64, f64, f64) {
        (
            self.params.param_r,
            self.params.param_cap_k,
            self.params.ic_y0,
            self.params.total_time,
        )
    }
    /// Configures ODE preset and optional parameters for code-export tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn configure_code_export_test(
        &mut self,
        preset: OdePreset,
        expr: Option<&str>,
        param_k: Option<f64>,
        ic_y0: Option<f64>,
        dt: Option<f64>,
        total_time: Option<f64>,
    ) {
        self.params.preset = preset;
        if let Some(expr) = expr {
            self.custom.math_input.set_expression(expr);
        }
        if let Some(k) = param_k {
            self.params.param_k = k;
        }
        if let Some(y0) = ic_y0 {
            self.params.ic_y0 = y0;
        }
        if let Some(dt_val) = dt {
            self.params.dt = dt_val;
        }
        if let Some(t) = total_time {
            self.params.total_time = t;
        }
    }
    pub(super) fn apply_sidebar_changes(&mut self, changed: bool, sweep_active: bool) {
        if sweep_active {
            if changed {
                if self.analysis.pending_sweep_run.is_none() {
                    let series = self.build_current_trace_series();
                    self.analysis.pending_sweep_run =
                        Some((self.params.last_param_summary.clone(), series));
                }
                self.recalculate();
            }
            return;
        }
        if let Some((summary, series)) = self.analysis.pending_sweep_run.take() {
            self.snapshot_manager.push_history_run(summary, series);
            if changed {
                self.recalculate();
            } else {
                self.bump_revision();
            }
        } else if changed {
            let series = self.build_current_trace_series();
            self.snapshot_manager
                .push_history_run(&self.params.last_param_summary, series);
            self.recalculate();
        }
    }
    /// Undocumented a method.
    pub fn recalculate(&mut self) {
        crate::tabs::analysis::ode::custom_spec::sync_custom_params(self);
        self.bump_revision();
        self.time_series.clear();
        self.y_series.clear();
        self.v_series.clear();
        self.analysis.diverged = false;
        self.analysis.diagnostic_report = None;
        self.display.active_baseline_hash = None;
        let (primary_dt, primary_notice) =
            crate::tabs::analysis::ode::budget::effective_primary_dt(self);
        self.analysis.budget_state.effective_dt = primary_dt;
        self.analysis.budget_state.primary_notice = primary_notice;
        self.analysis.budget_state.comparison_notice = None;
        self.recalculate_active(primary_dt);
        crate::tabs::analysis::ode::phase_plane::recalculate_seeded_orbits(self, primary_dt);
        self.display.series_cache.rebuild(
            &self.time_series,
            &self.y_series,
            &self.v_series,
            self.params.total_time,
            self.params.ic_y0,
            self.params.ic_v0,
        );
        let cap = crate::framework::MAX_DISPLAY_POLYLINE_POINTS;
        self.display.display_y =
            crate::framework::decimate_xy_series_minmax(&self.time_series, &self.y_series, cap);
        self.display.display_v =
            crate::framework::decimate_xy_series_minmax(&self.time_series, &self.v_series, cap);
        self.display.display_phase =
            crate::framework::decimate_xy_series_minmax(&self.y_series, &self.v_series, cap);
        if !self.phase.t_slice.is_finite() || self.phase.t_slice < 0.0 {
            self.phase.t_slice = 0.0;
        } else if self.params.total_time.is_finite() && self.params.total_time > 0.0 {
            self.phase.t_slice = self.phase.t_slice.min(self.params.total_time);
        }
        self.recalculate_comparison();
        self.params.last_param_summary = self.param_summary();
        self.update_callouts();
    }
    fn recalculate_active(&mut self, primary_dt: f64) {
        let input_has_err = self.has_custom_input_error();
        let custom_spec = self.build_custom_ode_spec();
        let active_traj = simulate_ode(&self.sim_spec_with_dt(
            self.params.method,
            primary_dt,
            custom_spec.as_ref(),
        ));
        if input_has_err && (active_traj.diverged || active_traj.divergence_info.is_some()) {
            return;
        }
        self.time_series = active_traj.time_series;
        self.y_series = active_traj.y_series;
        self.v_series = active_traj.v_series;
        self.analysis.diverged = active_traj.diverged;
        if let Some((t_div, step_idx, var_name)) = active_traj.divergence_info {
            self.analysis.diverged = true;
            let message = format!(
                "Simulation diverged at t={t_div:.4}s (step {step_idx}) in variable {var_name}"
            );
            emit_divergence_telemetry("OdeSolverTool", t_div, step_idx, &var_name, &message);
            self.analysis.diagnostic_report =
                Some(DiagnosticReport::new(t_div, step_idx, var_name, message));
        } else if !self.analysis.diverged {
            self.display.active_baseline_hash =
                Some(self.compute_active_baseline_hash(custom_spec.as_ref()));
        }
    }
}

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "OdeSolverTool",
        display_name: "ODE Solvers",
        domain: "analysis",
        tags: &[
            "ode",
            "rk4",
            "runge-kutta",
            "euler",
            "dormand-prince",
            "differential equation",
            "van der pol",
            "lotka-volterra",
            "phase portrait",
            "poincare",
        ],
        legacy_aliases: &[],
        module_tokens: &[],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(OdeSolverTool::default()),
    }
}

#[cfg(test)]
mod budget_tests;
#[cfg(test)]
mod comparison_tests;
#[cfg(test)]
mod coupled_tests;
#[cfg(test)]
mod custom_tests;

#[cfg(test)]
mod ode_tests;
#[cfg(test)]
mod planar_custom_tests;
#[cfg(test)]
mod planar_poincare_tests;
#[cfg(test)]
mod recovery_tests;
#[cfg(test)]
mod sensitivity_tests;

#[cfg(test)]
mod solver_poi_tests;

#[cfg(test)]
mod phase_atlas_tests;
