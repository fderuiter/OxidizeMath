//! Encapsulated sub-component structs owned by [`super::OdeSolverTool`].

use super::budget::OdeBudgetState;
use super::comparison::{SolverDiscrepancy, SolverTrajectory};
use super::phase::{PlotViewMode, QuiverCache};
use super::phase_plane::DEFAULT_QUIVER_GRID;
use super::planar_spec::PlanarCustomBank;
use super::poincare_map::DEFAULT_MATRIX_A;
use super::series_cache::OdeSeriesCache;
use super::systems::default_coupled_ode_bank;
use crate::framework::math_input::CoupledExpressionBank;
use crate::framework::{
    DiagnosticReport, MathExpressionInputBar, TraceSeries, TraceSnapshotManager,
};
use crate::presets::OdePreset;
use eframe::egui;
use math_explorer::pure_math::analysis::ode::IntegrationMethod;

/// Core numerical model parameters and initial conditions for [`super::OdeSolverTool`].
pub(in crate::tabs::analysis::ode) struct OdeModelParams {
    pub(in crate::tabs::analysis::ode) preset: OdePreset,
    pub(in crate::tabs::analysis::ode) method: IntegrationMethod,
    pub(in crate::tabs::analysis::ode) dt: f64,
    pub(in crate::tabs::analysis::ode) total_time: f64,
    pub(in crate::tabs::analysis::ode) param_k: f64,
    pub(in crate::tabs::analysis::ode) param_r: f64,
    pub(in crate::tabs::analysis::ode) param_cap_k: f64,
    pub(in crate::tabs::analysis::ode) ic_y0: f64,
    pub(in crate::tabs::analysis::ode) ic_v0: f64,
    pub(in crate::tabs::analysis::ode) matrix_a: [[f64; 2]; 2],
    pub(in crate::tabs::analysis::ode) synced_legacy_params: [f64; 3],
    pub(in crate::tabs::analysis::ode) last_param_summary: String,
}

impl Default for OdeModelParams {
    fn default() -> Self {
        Self {
            preset: OdePreset::Exponential,
            method: IntegrationMethod::RungeKutta4,
            dt: 0.05,
            total_time: 10.0,
            param_k: 1.0,
            param_r: 1.0,
            param_cap_k: 10.0,
            ic_y0: 1.0,
            ic_v0: 0.0,
            matrix_a: DEFAULT_MATRIX_A,
            synced_legacy_params: [1.0, 1.0, 10.0],
            last_param_summary: String::new(),
        }
    }
}

/// Decimated plot buffers, series cache, and revision tracking for [`super::OdeSolverTool`].
pub(in crate::tabs::analysis::ode) struct OdeDisplayState {
    pub(in crate::tabs::analysis::ode) display_y: std::sync::Arc<Vec<egui_plot::PlotPoint>>,
    pub(in crate::tabs::analysis::ode) display_v: std::sync::Arc<Vec<egui_plot::PlotPoint>>,
    pub(in crate::tabs::analysis::ode) display_phase: std::sync::Arc<Vec<egui_plot::PlotPoint>>,
    pub(in crate::tabs::analysis::ode) series_cache: OdeSeriesCache,
    pub(in crate::tabs::analysis::ode) revision: u64,
    pub(in crate::tabs::analysis::ode) active_baseline_hash: Option<u64>,
}

impl Default for OdeDisplayState {
    fn default() -> Self {
        Self {
            display_y: std::sync::Arc::new(Vec::new()),
            display_v: std::sync::Arc::new(Vec::new()),
            display_phase: std::sync::Arc::new(Vec::new()),
            series_cache: OdeSeriesCache::default(),
            revision: 1,
            active_baseline_hash: None,
        }
    }
}

/// Phase-plane viewport, vector-field quiver, and seeded orbit state for [`super::OdeSolverTool`].
pub(in crate::tabs::analysis::ode) struct OdePhaseState {
    pub(in crate::tabs::analysis::ode) view_mode: PlotViewMode,
    pub(in crate::tabs::analysis::ode) t_slice: f64,
    pub(in crate::tabs::analysis::ode) phase_cursor: Option<[f64; 2]>,
    pub(in crate::tabs::analysis::ode) focused_canvas: Option<egui::Id>,
    pub(in crate::tabs::analysis::ode) quiver_cache: QuiverCache,
    pub(in crate::tabs::analysis::ode) phase_plane_mode: bool,
    pub(in crate::tabs::analysis::ode) show_quiver: bool,
    pub(in crate::tabs::analysis::ode) quiver_density: usize,
    pub(in crate::tabs::analysis::ode) show_nullclines: bool,
    pub(in crate::tabs::analysis::ode) seeded_ic: Vec<[f64; 2]>,
    pub(in crate::tabs::analysis::ode) seeded_trajectories: Vec<SolverTrajectory>,
}

impl Default for OdePhaseState {
    fn default() -> Self {
        Self {
            view_mode: PlotViewMode::TimeSeries,
            t_slice: 0.0,
            phase_cursor: None,
            focused_canvas: None,
            quiver_cache: QuiverCache::default(),
            phase_plane_mode: false,
            show_quiver: true,
            quiver_density: DEFAULT_QUIVER_GRID,
            show_nullclines: false,
            seeded_ic: Vec::new(),
            seeded_trajectories: Vec::new(),
        }
    }
}

/// Custom scalar, coupled, and planar expression editors for [`super::OdeSolverTool`].
pub(in crate::tabs::analysis::ode) struct OdeCustomExprs {
    pub(in crate::tabs::analysis::ode) math_input: MathExpressionInputBar,
    pub(in crate::tabs::analysis::ode) custom_coupled: bool,
    pub(in crate::tabs::analysis::ode) coupled_bank: CoupledExpressionBank,
    pub(in crate::tabs::analysis::ode) planar_x_input: MathExpressionInputBar,
    pub(in crate::tabs::analysis::ode) planar_y_input: MathExpressionInputBar,
    pub(in crate::tabs::analysis::ode) planar_bank: PlanarCustomBank,
}

impl OdeCustomExprs {
    pub(in crate::tabs::analysis::ode) fn new(
        math_input: MathExpressionInputBar,
        planar_x_input: MathExpressionInputBar,
        planar_y_input: MathExpressionInputBar,
    ) -> Self {
        let planar_bank = PlanarCustomBank::new(&planar_x_input, &planar_y_input);
        Self {
            math_input,
            custom_coupled: false,
            coupled_bank: default_coupled_ode_bank(),
            planar_x_input,
            planar_y_input,
            planar_bank,
        }
    }
}

/// Divergence diagnostics, solver comparison, sensitivity sweep, and budget state.
pub(in crate::tabs::analysis::ode) struct OdeAnalysisState {
    pub(in crate::tabs::analysis::ode) diverged: bool,
    pub(in crate::tabs::analysis::ode) diagnostic_report: Option<DiagnosticReport>,
    pub(in crate::tabs::analysis::ode) comparison_mode: bool,
    pub(in crate::tabs::analysis::ode) discrepancy_euler_rk4: SolverDiscrepancy,
    pub(in crate::tabs::analysis::ode) discrepancy_heun_rk4: SolverDiscrepancy,
    pub(in crate::tabs::analysis::ode) discrepancy_euler_heun: SolverDiscrepancy,
    pub(in crate::tabs::analysis::ode) comparison_manager: TraceSnapshotManager,
    pub(in crate::tabs::analysis::ode) sensitivity_engine: crate::sensitivity::SensitivityEngine,
    pub(in crate::tabs::analysis::ode) pending_sweep_run: Option<(String, Vec<TraceSeries>)>,
    pub(in crate::tabs::analysis::ode) budget_state: OdeBudgetState,
}

impl Default for OdeAnalysisState {
    fn default() -> Self {
        Self {
            diverged: false,
            diagnostic_report: None,
            comparison_mode: false,
            discrepancy_euler_rk4: SolverDiscrepancy::default(),
            discrepancy_heun_rk4: SolverDiscrepancy::default(),
            discrepancy_euler_heun: SolverDiscrepancy::default(),
            comparison_manager: TraceSnapshotManager::new(),
            sensitivity_engine: crate::sensitivity::SensitivityEngine::new(),
            pending_sweep_run: None,
            budget_state: OdeBudgetState::default(),
        }
    }
}

fn format_named_param_summary(names: &[String], vals: &[f64], dt: f64) -> String {
    if names.is_empty() {
        return format!(r"\Delta t={dt:.2}");
    }
    let mut parts: Vec<String> = names
        .iter()
        .zip(vals)
        .map(|(name, val)| format!("{name}={val:.2}"))
        .collect();
    parts.push(format!(r"\Delta t={dt:.2}"));
    parts.join(", ")
}

pub(crate) fn custom_param_summary(tool: &super::OdeSolverTool) -> String {
    format_named_param_summary(
        tool.custom.math_input.active_param_names(),
        tool.custom.math_input.param_slice(),
        tool.params.dt,
    )
}

pub(crate) fn coupled_param_summary(tool: &super::OdeSolverTool) -> String {
    format_named_param_summary(
        tool.custom.coupled_bank.param_names(),
        tool.custom.coupled_bank.param_slice(),
        tool.params.dt,
    )
}

pub(crate) fn planar_param_summary(tool: &super::OdeSolverTool) -> String {
    format_named_param_summary(
        tool.custom.planar_bank.param_names(),
        tool.custom.planar_bank.param_slice(),
        tool.params.dt,
    )
}
