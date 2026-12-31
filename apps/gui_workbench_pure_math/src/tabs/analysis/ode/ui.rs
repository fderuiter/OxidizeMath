#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::OdeSolverTool;
use crate::accessibility::{attach_accessible_label, labeled_drag_value};
use crate::framework::TraceSeries;
use crate::presets::OdePreset;
use crate::reflective_ui::AnimatedSlider;
use eframe::egui;
use oxidizemath::pure_math::analysis::ode::IntegrationMethod;

pub(super) fn render_sidebar_controls(
    tool: &mut OdeSolverTool,
    ui: &mut egui::Ui,
    sweeps_before: usize,
) -> bool {
    let mut changed = false;
    changed |= render_preset_selector(tool, ui);
    changed |= render_view_and_atlas_controls(tool, ui);
    if tool.has_second_state() {
        changed |= crate::tabs::analysis::ode::phase_plane::render_phase_plane_controls(tool, ui);
    }
    changed |= render_parameter_inputs(tool, ui);
    if tool.params.preset == OdePreset::LinearSystem2D
        || (tool.params.preset.is_2d() && tool.is_phase_plane_active())
    {
        changed |= crate::tabs::analysis::ode::poincare_map::render_poincare_minimap(tool, ui);
    }
    changed |= render_initial_condition_inputs(tool, ui);
    changed |= render_solver_settings_controls(tool, ui);

    let sweep_active =
        crate::reflective_ui::slider::current_pass_active_sweep_count(ui.ctx()) > sweeps_before;
    tool.apply_sidebar_changes(changed, sweep_active);
    tool.sync_series_cache();
    crate::tabs::analysis::ode::budget::render_budget_notices(tool, ui);

    if tool.analysis.comparison_mode {
        tool.render_discrepancy_panel(ui);
    }
    let defer_sensitivity =
        crate::sensitivity::is_transient_parameter_gesture(ui.ctx(), sweep_active);
    render_snapshots_and_sensitivity(tool, ui, defer_sensitivity);
    if tool.callout_manager.render_ui(ui) {
        tool.bump_revision();
        changed = true;
    }
    changed
}

fn render_view_and_atlas_controls(tool: &mut OdeSolverTool, ui: &mut egui::Ui) -> bool {
    use super::phase::PlotViewMode;

    let mut view_updated = false;
    let plot_mode_active = !tool.is_phase_plane_active();
    ui.add_space(8.0);
    ui.heading("Visualization Mode");
    ui.horizontal_wrapped(|ui| {
        for mode in [PlotViewMode::TimeSeries, PlotViewMode::PhasePortrait] {
            if ui
                .selectable_label(
                    plot_mode_active && tool.phase.view_mode == mode,
                    mode.label(),
                )
                .clicked()
                && (!plot_mode_active || tool.phase.view_mode != mode)
            {
                tool.set_view_mode(mode);
            }
        }
        let _ = tool.atlas.show_toggle_button(ui);
    });
    if plot_mode_active && tool.phase.view_mode == PlotViewMode::PhasePortrait {
        let max_t = tool.params.total_time.max(0.1);
        let mut slice = tool.phase.t_slice.clamp(0.0, max_t);
        if ui
            .add(egui::Slider::new(&mut slice, 0.0..=max_t).text("t_slice (Quiver Time)"))
            .changed()
        {
            tool.set_t_slice(slice);
            view_updated = false;
        }
    }
    view_updated
}

fn render_preset_selector(tool: &mut OdeSolverTool, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    ui.heading("ODE System");
    ui.separator();

    let prev_preset = tool.params.preset;
    let combo = egui::ComboBox::from_id_salt("ode_preset")
        .selected_text(tool.params.preset.name())
        .show_ui(ui, |ui| {
            for p in OdePreset::ALL {
                if ui
                    .selectable_value(&mut tool.params.preset, p, p.name())
                    .changed()
                {
                    changed = true;
                }
            }
        });
    attach_accessible_label(combo.response, "ODE system preset");
    if tool.params.preset != prev_preset
        && matches!(
            tool.params.preset,
            OdePreset::LinearSystem2D | OdePreset::PlanarCustom
        )
    {
        tool.phase.phase_plane_mode = true;
    }

    changed |= render_preset_equations_ui(tool, ui);
    changed
}

fn render_preset_equations_ui(tool: &mut OdeSolverTool, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    match tool.params.preset {
        OdePreset::Custom => {
            changed |= render_custom_ode_editor(tool, ui);
        }
        OdePreset::PlanarCustom => {
            if tool.custom.planar_bank.ui_editor(
                ui,
                &mut tool.custom.planar_x_input,
                &mut tool.custom.planar_y_input,
            ) {
                crate::tabs::analysis::ode::custom_spec::sync_legacy_params_from_planar_bank(tool);
                changed = true;
            }
        }
        OdePreset::Exponential => {
            crate::reflective_ui::render_formula_with_export(
                ui,
                r"\frac{dy}{dt} = k y",
                Some("dy/dt = k*y"),
            );
        }
        OdePreset::HarmonicOscillator => {
            crate::reflective_ui::render_formula_with_export(
                ui,
                r"\frac{d^2 y}{dt^2} = -k y",
                Some("d^2y/dt^2 = -k*y"),
            );
        }
        OdePreset::LogisticGrowth => {
            crate::reflective_ui::render_formula_with_export(
                ui,
                r"\frac{dy}{dt} = r y (1 - \frac{y}{K})",
                Some("dy/dt = r*y*(1 - y/K)"),
            );
        }
        OdePreset::LinearSystem2D => {
            crate::reflective_ui::render_formula_with_export(
                ui,
                r"\dot{\mathbf{x}} = A \mathbf{x}",
                Some("x' = a11*x + a12*y, y' = a21*x + a22*y"),
            );
        }
    }
    changed
}

fn render_custom_ode_editor(tool: &mut OdeSolverTool, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label("Dimension:");
        if ui
            .selectable_value(&mut tool.custom.custom_coupled, false, "Scalar y'(t, y)")
            .changed()
            || ui
                .selectable_value(&mut tool.custom.custom_coupled, true, "Coupled (y', v')")
                .changed()
        {
            changed = true;
        }
    });
    ui.add_space(4.0);
    if tool.custom.custom_coupled {
        changed |= tool.custom.coupled_bank.ui_inputs(ui, "ode_coupled_bank");
    } else if tool.custom.math_input.ui(ui) {
        crate::tabs::analysis::ode::custom_spec::sync_legacy_params_from_math_input(tool);
        changed = true;
    }
    changed
}

fn prepare_parameter_section(tool: &mut OdeSolverTool) -> bool {
    if tool.params.preset == OdePreset::Custom && !tool.custom.custom_coupled {
        return false;
    }
    if tool.params.preset == OdePreset::PlanarCustom {
        if !tool
            .custom
            .planar_bank
            .is_synced(&tool.custom.planar_x_input, &tool.custom.planar_y_input)
        {
            tool.custom
                .planar_bank
                .recompile(&tool.custom.planar_x_input, &tool.custom.planar_y_input);
        }
        return !tool.custom.planar_bank.param_names().is_empty();
    }
    true
}

fn render_parameter_inputs(tool: &mut OdeSolverTool, ui: &mut egui::Ui) -> bool {
    if !prepare_parameter_section(tool) {
        return false;
    }
    let mut changed = false;
    ui.add_space(10.0);
    ui.heading("Parameters");
    match tool.params.preset {
        OdePreset::Exponential => {
            changed |= ui
                .add(
                    AnimatedSlider::new(&mut tool.params.param_k, -5.0..=5.0)
                        .text("k (Rate / Parameter)")
                        .widget_id("ode_param_k_exp"),
                )
                .changed();
        }
        OdePreset::Custom => {
            changed |= tool
                .custom
                .coupled_bank
                .sliders_ui(ui, "ode_coupled_params");
        }
        OdePreset::HarmonicOscillator => {
            changed |= ui
                .add(
                    AnimatedSlider::new(&mut tool.params.param_k, 0.1..=10.0)
                        .text("k (Spring Constant)")
                        .widget_id("ode_param_k_osc"),
                )
                .changed();
        }
        OdePreset::LogisticGrowth => {
            changed |= ui
                .add(
                    AnimatedSlider::new(&mut tool.params.param_r, 0.0..=5.0)
                        .text("r (Growth Rate)")
                        .widget_id("ode_param_r"),
                )
                .changed();
            changed |= ui
                .add(
                    AnimatedSlider::new(&mut tool.params.param_cap_k, 1.0..=100.0)
                        .text("K (Carrying Capacity)")
                        .widget_id("ode_param_cap_k"),
                )
                .changed();
        }
        OdePreset::LinearSystem2D => {
            changed |= crate::tabs::analysis::ode::poincare_map::render_matrix_inputs(tool, ui);
        }
        OdePreset::PlanarCustom => {
            if tool.custom.planar_bank.sliders_ui(ui, "ode_planar_params") {
                crate::tabs::analysis::ode::custom_spec::sync_legacy_params_from_planar_bank(tool);
                changed = true;
            }
        }
    }
    changed
}

fn render_initial_condition_inputs(tool: &mut OdeSolverTool, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    let (_, _, px_lbl, py_lbl) = tool.active_state_labels();
    ui.add_space(10.0);
    ui.heading("Initial Conditions");
    let first_lbl = if tool.params.preset.is_2d() {
        format!("{px_lbl}(0):")
    } else {
        "y(0):".to_string()
    };
    ui.horizontal(|ui| {
        let dv = egui::DragValue::new(&mut tool.params.ic_y0).speed(0.1);
        changed |= labeled_drag_value(ui, first_lbl, dv).changed();
    });
    if tool.has_second_state() {
        ui.horizontal(|ui| {
            let dv = egui::DragValue::new(&mut tool.params.ic_v0).speed(0.1);
            changed |= labeled_drag_value(ui, format!("{py_lbl}(0):"), dv).changed();
        });
    }
    changed
}

fn render_solver_settings_controls(tool: &mut OdeSolverTool, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    ui.add_space(10.0);
    ui.heading("Solver Settings");
    ui.horizontal(|ui| {
        let lbl = ui.label("Solver Algorithm:");
        let combo = egui::ComboBox::from_id_salt("ode_solver_method")
            .selected_text(tool.params.method.name())
            .show_ui(ui, |ui| {
                for m in IntegrationMethod::ALL {
                    if ui
                        .selectable_value(&mut tool.params.method, m, m.name())
                        .changed()
                    {
                        changed = true;
                    }
                }
            });
        combo.response.labelled_by(lbl.id);
    });
    changed |= ui
        .checkbox(
            &mut tool.analysis.comparison_mode,
            "Multi-Solver Comparison",
        )
        .changed();

    let min_dt = (tool.params.total_time.max(0.1) / crate::presets::MAX_ODE_STEPS as f64).max(1e-6);
    ui.horizontal(|ui| {
        let dv = egui::DragValue::new(&mut tool.params.dt)
            .speed(0.01)
            .range(min_dt..=1.0);
        changed |= labeled_drag_value(ui, "dt (Step Size):", dv).changed();
    });
    ui.horizontal(|ui| {
        let dv = egui::DragValue::new(&mut tool.params.total_time)
            .speed(1.0)
            .range(1.0..=100.0);
        changed |= labeled_drag_value(ui, "Total Time:", dv).changed();
    });

    ui.add_space(5.0);
    changed |= ui
        .checkbox(&mut tool.show_annotations, "Show Annotations")
        .changed();
    changed
}

fn render_snapshots_and_sensitivity(
    tool: &mut OdeSolverTool,
    ui: &mut egui::Ui,
    defer_gesture: bool,
) {
    ui.add_space(10.0);
    let param_summary = tool.param_summary();
    let (t1_lbl, t2_lbl, _, _) = tool.active_state_labels();
    let has_v = tool.has_second_state();
    let current_len = tool.snapshot_manager.len();
    let (py, pv) = tool.display.series_cache.shared_points();

    if tool.snapshot_manager.render_ui(ui, move || {
        let label = format!("Baseline {}", current_len + 1);
        let mut series = vec![TraceSeries::new(t1_lbl, py)];
        if has_v && !pv.is_empty() {
            series.push(TraceSeries::new(t2_lbl, pv));
        }
        Some((label, param_summary, series))
    }) {
        tool.bump_revision();
    }

    tool.run_sensitivity_analysis(defer_gesture);
    crate::sensitivity::render_sensitivity_panel_ui(
        ui,
        &tool.analysis.sensitivity_engine,
        "ode_tool",
    );
}

fn push_coupled_sensitivity_params(tool: &OdeSolverTool, out: &mut Vec<(String, f64)>) {
    push_2d_bank_sensitivity_params(
        tool.custom.coupled_bank.param_names(),
        tool.custom.coupled_bank.param_slice(),
        tool.params.ic_y0,
        tool.params.ic_v0,
        out,
    );
}

fn push_planar_sensitivity_params(tool: &OdeSolverTool, out: &mut Vec<(String, f64)>) {
    let (dx, _, vals, len) = tool.custom.planar_bank.snapshot_compiled_and_params(
        &tool.custom.planar_x_input,
        &tool.custom.planar_y_input,
        [
            tool.params.param_k,
            tool.params.param_r,
            tool.params.param_cap_k,
        ],
        tool.params.synced_legacy_params,
    );
    push_2d_bank_sensitivity_params(
        dx.param_names(),
        &vals[..len],
        tool.params.ic_y0,
        tool.params.ic_v0,
        out,
    );
}

fn push_scalar_custom_sensitivity_params(tool: &OdeSolverTool, out: &mut Vec<(String, f64)>) {
    if let Some(compiled) = tool.custom.math_input.active_compiled() {
        for (name, &val) in compiled
            .param_names()
            .iter()
            .zip(tool.custom.math_input.param_slice())
        {
            out.push((name.clone(), val));
        }
    }
    if !out.iter().any(|(name, _)| name == "y0") {
        out.push(("y0".to_string(), tool.params.ic_y0));
    }
}

pub(super) fn collect_sensitivity_params(tool: &OdeSolverTool) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> = Vec::with_capacity(8);
    let push_pairs = |dst: &mut Vec<(String, f64)>, pairs: &[(&str, f64)]| {
        dst.extend(pairs.iter().map(|&(k, v)| (k.to_string(), v)));
    };
    match tool.params.preset {
        OdePreset::Exponential => {
            push_pairs(
                &mut out,
                &[("k", tool.params.param_k), ("y0", tool.params.ic_y0)],
            );
        }
        OdePreset::HarmonicOscillator => {
            push_pairs(
                &mut out,
                &[
                    ("k", tool.params.param_k),
                    ("y0", tool.params.ic_y0),
                    ("v0", tool.params.ic_v0),
                ],
            );
        }
        OdePreset::LogisticGrowth => push_pairs(
            &mut out,
            &[
                ("r", tool.params.param_r),
                ("cap_k", tool.params.param_cap_k),
                ("y0", tool.params.ic_y0),
            ],
        ),
        OdePreset::LinearSystem2D => push_pairs(
            &mut out,
            &[
                ("a11", tool.params.matrix_a[0][0]),
                ("a12", tool.params.matrix_a[0][1]),
                ("a21", tool.params.matrix_a[1][0]),
                ("a22", tool.params.matrix_a[1][1]),
                ("y0", tool.params.ic_y0),
                ("v0", tool.params.ic_v0),
            ],
        ),
        OdePreset::PlanarCustom => {
            push_planar_sensitivity_params(tool, &mut out);
        }
        OdePreset::Custom if tool.custom.custom_coupled => {
            push_coupled_sensitivity_params(tool, &mut out);
        }
        OdePreset::Custom => push_scalar_custom_sensitivity_params(tool, &mut out),
    }
    out
}

fn push_2d_bank_sensitivity_params(
    names: &[String],
    vals: &[f64],
    ic_y0: f64,
    ic_v0: f64,
    out: &mut Vec<(String, f64)>,
) {
    for (name, &val) in names.iter().zip(vals) {
        out.push((name.clone(), val));
    }
    if !out.iter().any(|(name, _)| name == "y0") {
        out.push(("y0".to_string(), ic_y0));
    }
    if !out.iter().any(|(name, _)| name == "v0") {
        out.push(("v0".to_string(), ic_v0));
    }
}
