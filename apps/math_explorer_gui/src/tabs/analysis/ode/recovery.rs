#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::phase_plane::{DEFAULT_QUIVER_GRID, MAX_QUIVER_GRID, MAX_SEEDED_ORBITS};
use super::poincare_map::DEFAULT_MATRIX_A;
use super::systems::default_coupled_ode_bank;
use super::OdeSolverTool;
use crate::framework::recovery::{render_recovery_banner, FiniteStateGuard, RecoveryAction};
use crate::presets::OdePreset;
use eframe::egui;

/// Halves `dt` (floored at `1e-6`) and clamps `total_time` within `MAX_ODE_STEPS`.
pub fn auto_scale_step_size(tool: &mut OdeSolverTool) {
    let min_dt = 1e-6;
    if !tool.params.total_time.is_finite() || tool.params.total_time <= 0.0 {
        tool.params.total_time = 10.0;
    } else {
        tool.params.total_time = tool.params.total_time.min(100.0);
    }
    tool.params.dt = if !tool.params.dt.is_finite() || tool.params.dt <= 0.0 {
        0.05
    } else {
        (tool.params.dt * 0.5).max(min_dt)
    };
    let max_horizon = tool.params.dt * crate::presets::MAX_ODE_STEPS as f64;
    if tool.params.total_time > max_horizon {
        tool.params.total_time = max_horizon;
        for _ in 0..4 {
            if crate::presets::checked_ode_step_count(tool.params.dt, tool.params.total_time)
                .is_some()
                || tool.params.total_time <= 0.0
            {
                break;
            }
            tool.params.total_time = tool.params.total_time.next_down();
        }
    }
    tool.recalculate();
}

/// Clamps unstable or non-finite parameters, custom slider maps, planar matrix/orbits, and step settings.
pub fn clamp_instability_parameters(tool: &mut OdeSolverTool) {
    crate::tabs::analysis::ode::custom_spec::sync_custom_params(tool);
    clamp_ode_parameters(
        tool.params.preset,
        &mut tool.params.param_k,
        &mut tool.params.param_r,
        &mut tool.params.param_cap_k,
        &mut tool.params.ic_y0,
        &mut tool.params.ic_v0,
    );
    tool.custom.math_input.clamp_active_params(-10.0..=10.0);
    tool.custom.coupled_bank.clamp_active_params(-10.0..=10.0);
    tool.custom.planar_bank.clamp_active_params(-10.0..=10.0);
    crate::tabs::analysis::ode::custom_spec::push_clamped_legacy_params_to_bar(tool);

    clamp_planar_state(
        &mut tool.params.matrix_a,
        &mut tool.phase.quiver_density,
        &mut tool.phase.seeded_ic,
    );
    clamp_ode_step_settings(&mut tool.params.dt, &mut tool.params.total_time);
    clamp_finite(&mut tool.phase.t_slice, 0.0, tool.params.total_time, 0.0);
    tool.recalculate();
}

/// Resets parameters, initial conditions, and seeded orbits for the active preset.
pub fn reset_parameters(tool: &mut OdeSolverTool) {
    match tool.params.preset {
        OdePreset::Exponential => {
            tool.params.param_k = 1.0;
            tool.params.ic_y0 = 1.0;
        }
        OdePreset::HarmonicOscillator => {
            tool.params.param_k = 1.0;
            tool.params.ic_y0 = 1.0;
            tool.params.ic_v0 = 0.0;
        }
        OdePreset::LogisticGrowth => {
            tool.params.param_r = 1.0;
            tool.params.param_cap_k = 10.0;
            tool.params.ic_y0 = 1.0;
        }
        OdePreset::LinearSystem2D => {
            tool.params.matrix_a = DEFAULT_MATRIX_A;
            tool.params.ic_y0 = 1.0;
            tool.params.ic_v0 = 0.0;
        }
        OdePreset::PlanarCustom => {
            crate::tabs::analysis::ode::custom_spec::reset_planar_custom_parameters(tool);
        }
        OdePreset::Custom if tool.custom.custom_coupled => {
            tool.params.ic_y0 = 1.0;
            tool.params.ic_v0 = 0.0;
            tool.custom.coupled_bank = default_coupled_ode_bank();
        }
        OdePreset::Custom => {
            crate::tabs::analysis::ode::custom_spec::reset_custom_parameters(tool);
        }
    }
    tool.phase.seeded_ic.clear();
    tool.params.dt = 0.05;
    tool.params.total_time = 10.0;
    tool.phase.t_slice = 0.0;
    tool.phase.phase_cursor = None;
    tool.analysis.pending_sweep_run = None;
    tool.recalculate();
}

fn are_seeded_orbits_finite(tool: &OdeSolverTool) -> bool {
    tool.phase
        .seeded_ic
        .iter()
        .all(|pt| pt[0].is_finite() && pt[1].is_finite())
        && tool.phase.seeded_trajectories.iter().all(|traj| {
            traj.time_series.iter().all(|t| t.is_finite())
                && traj.y_series.iter().all(|x| x.is_finite())
                && traj.v_series.iter().all(|y| y.is_finite())
        })
}

fn preset_params_finite(tool: &OdeSolverTool) -> bool {
    match tool.params.preset {
        OdePreset::Exponential => tool.params.param_k.is_finite(),
        OdePreset::Custom if tool.custom.custom_coupled => {
            tool.params.ic_v0.is_finite()
                && tool
                    .custom
                    .coupled_bank
                    .param_slice()
                    .iter()
                    .all(|v| v.is_finite())
        }
        OdePreset::Custom => {
            tool.params.param_k.is_finite()
                && tool.params.param_r.is_finite()
                && tool.params.param_cap_k.is_finite()
                && tool
                    .custom
                    .math_input
                    .param_slice()
                    .iter()
                    .all(|v| v.is_finite())
        }
        OdePreset::HarmonicOscillator => {
            tool.params.param_k.is_finite() && tool.params.ic_v0.is_finite()
        }
        OdePreset::LogisticGrowth => {
            tool.params.param_r.is_finite() && tool.params.param_cap_k.is_finite()
        }
        OdePreset::LinearSystem2D => {
            tool.params.ic_v0.is_finite()
                && tool.params.matrix_a.iter().flatten().all(|v| v.is_finite())
        }
        OdePreset::PlanarCustom => {
            tool.params.param_k.is_finite()
                && tool.params.param_r.is_finite()
                && tool.params.param_cap_k.is_finite()
                && tool.params.ic_v0.is_finite()
                && tool
                    .custom
                    .planar_bank
                    .param_slice()
                    .iter()
                    .all(|v| v.is_finite())
        }
    }
}

/// Checks whether an [`OdeSolverTool`] is in a completely finite numerical state.
pub(super) fn is_finite_ode_state(tool: &OdeSolverTool) -> bool {
    if tool.analysis.diverged
        || !tool.params.dt.is_finite()
        || !tool.params.total_time.is_finite()
        || !tool.params.ic_y0.is_finite()
        || !tool.phase.t_slice.is_finite()
        || !preset_params_finite(tool)
        || !are_seeded_orbits_finite(tool)
    {
        return false;
    }
    if tool
        .display
        .series_cache
        .matches_series(&tool.time_series, &tool.y_series, &tool.v_series)
    {
        tool.display.series_cache.is_series_finite()
    } else {
        tool.time_series.iter().all(|t| t.is_finite())
            && tool.y_series.iter().all(|y| y.is_finite())
            && tool.v_series.iter().all(|v| v.is_finite())
    }
}

fn clamp_finite(val: &mut f64, lo: f64, hi: f64, fallback: f64) {
    *val = if val.is_finite() {
        val.clamp(lo, hi)
    } else {
        fallback
    };
}

/// Clamps solver parameters and initial conditions to stable, finite bounds.
pub fn clamp_ode_parameters(
    preset: OdePreset,
    param_k: &mut f64,
    param_r: &mut f64,
    param_cap_k: &mut f64,
    ic_y0: &mut f64,
    ic_v0: &mut f64,
) {
    clamp_finite(ic_y0, -10.0, 10.0, 1.0);
    clamp_finite(ic_v0, -10.0, 10.0, 0.0);

    match preset {
        OdePreset::Exponential => clamp_finite(param_k, -5.0, 5.0, 1.0),
        OdePreset::HarmonicOscillator => clamp_finite(param_k, 0.01, 10.0, 1.0),
        OdePreset::LogisticGrowth => {
            clamp_finite(param_r, 0.01, 5.0, 1.0);
            clamp_finite(param_cap_k, 0.1, 100.0, 10.0);
        }
        OdePreset::LinearSystem2D | OdePreset::PlanarCustom => {
            clamp_finite(param_k, -10.0, 10.0, 1.0);
            clamp_finite(param_r, -10.0, 10.0, 1.0);
            clamp_finite(param_cap_k, 0.1, 100.0, 10.0);
        }
        OdePreset::Custom => {
            clamp_finite(param_k, -10.0, 10.0, 1.0);
            clamp_finite(param_r, 0.01, 5.0, 1.0);
            clamp_finite(param_cap_k, 0.1, 100.0, 10.0);
        }
    }
}

/// Clamps 2D linear matrix entries, quiver density, and seeded orbit initial states.
pub fn clamp_planar_state(
    matrix_a: &mut [[f64; 2]; 2],
    quiver_density: &mut usize,
    seeded_ic: &mut Vec<[f64; 2]>,
) {
    for (row_idx, row) in matrix_a.iter_mut().enumerate() {
        for (col_idx, val) in row.iter_mut().enumerate() {
            *val = if val.is_finite() {
                val.clamp(-10.0, 10.0)
            } else {
                DEFAULT_MATRIX_A[row_idx][col_idx]
            };
        }
    }
    if !(2..=MAX_QUIVER_GRID).contains(quiver_density) {
        *quiver_density = DEFAULT_QUIVER_GRID;
    }
    seeded_ic.retain(|pt| pt[0].is_finite() && pt[1].is_finite());
    if seeded_ic.len() > MAX_SEEDED_ORBITS {
        let excess = seeded_ic.len() - MAX_SEEDED_ORBITS;
        seeded_ic.drain(0..excess);
    }
    for pt in seeded_ic.iter_mut() {
        pt[0] = pt[0].clamp(-10.0, 10.0);
        pt[1] = pt[1].clamp(-10.0, 10.0);
    }
}

/// Clamps step size `dt` and `total_time` to valid finite solver bounds.
pub fn clamp_ode_step_settings(dt: &mut f64, total_time: &mut f64) {
    if !total_time.is_finite() || *total_time <= 0.0 {
        *total_time = 10.0;
    } else {
        *total_time = total_time.clamp(0.1, 100.0);
    }
    let min_dt = (*total_time / crate::presets::MAX_ODE_STEPS as f64).max(1e-6);
    if !dt.is_finite() || *dt <= 0.0 {
        *dt = 0.05_f64.max(min_dt);
    } else {
        *dt = dt.clamp(min_dt, 0.1);
    }
    for _ in 0..4 {
        if crate::presets::checked_ode_step_count(*dt, *total_time).is_some() {
            break;
        }
        *dt = dt.next_up();
    }
}

/// Applies a centralized [`RecoveryAction`] to [`OdeSolverTool`] via [`FiniteStateGuard`]
/// and refreshes the active plot point buffers.
#[cfg(test)]
pub fn apply_recovery_action(
    tool: &mut OdeSolverTool,
    action: RecoveryAction,
    changed: &mut bool,
    plot_points_y: &mut Vec<[f64; 2]>,
    plot_points_v: &mut Vec<[f64; 2]>,
) {
    match action {
        RecoveryAction::AutoScaleStepSize => FiniteStateGuard::auto_scale_step_size(tool),
        RecoveryAction::ClampParameters => FiniteStateGuard::clamp_parameters(tool),
        RecoveryAction::ResetParameters => FiniteStateGuard::reset_parameters(tool),
    }
    *changed = true;
    plot_points_y.clear();
    plot_points_v.clear();
    for (i, &t) in tool.time_series.iter().enumerate() {
        if let Some(&y) = tool.y_series.get(i) {
            plot_points_y.push([t, y]);
        }
        if let Some(&v) = tool.v_series.get(i) {
            plot_points_v.push([t, v]);
        }
    }
}

/// Renders the centralized recovery banner and immediately applies recovery remedies to the tool.
#[cfg(test)]
pub fn render_recovery_ui(
    ui: &mut egui::Ui,
    tool: &mut super::OdeSolverTool,
    changed: &mut bool,
    plot_points_y: &mut Vec<[f64; 2]>,
    plot_points_v: &mut Vec<[f64; 2]>,
) {
    if let Some(action) = render_recovery_banner(ui, FiniteStateGuard::diagnostic_report(tool)) {
        apply_recovery_action(tool, action, changed, plot_points_y, plot_points_v);
        tool.run_sensitivity_analysis(false);
    }
}

pub(super) fn render_recovery_ui_in_place(
    ui: &mut egui::Ui,
    tool: &mut super::OdeSolverTool,
    changed: &mut bool,
) {
    if let Some(action) = render_recovery_banner(ui, FiniteStateGuard::diagnostic_report(tool)) {
        match action {
            RecoveryAction::AutoScaleStepSize => FiniteStateGuard::auto_scale_step_size(tool),
            RecoveryAction::ClampParameters => FiniteStateGuard::clamp_parameters(tool),
            RecoveryAction::ResetParameters => FiniteStateGuard::reset_parameters(tool),
        }
        *changed = true;
        tool.sync_series_cache();
        tool.run_sensitivity_analysis(false);
    }
}
