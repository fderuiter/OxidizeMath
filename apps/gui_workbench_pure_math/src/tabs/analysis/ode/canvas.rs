#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::comparison::{
    compute_series_discrepancy, simulate_ode, OdeSimSpec, SolverDiscrepancy, SolverTrajectory,
};
use super::recovery;
use super::systems::CustomOdeSpec;
use super::OdeSolverTool;
use crate::framework::recovery::FiniteStateGuard;
use crate::framework::{InteractiveTool, TraceSeries};
use crate::reflective_ui::render_copyable_metric;
use eframe::egui;
use egui_plot::{Line, Plot, PlotPoints};
use oxidizemath::pure_math::analysis::ode::IntegrationMethod;
use std::sync::Arc;

impl InteractiveTool for OdeSolverTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "ODE Solvers"
    }
    fn domain(&self) -> &'static str {
        "analysis"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let mut changed = false;
        self.sync_series_cache();

        let sweeps_before =
            crate::reflective_ui::slider::current_pass_active_sweep_count(parent_ui.ctx());
        let panel_id = crate::framework::scoped_panel_id(parent_ui, "ode_controls");
        crate::framework::PaneSidePanel::left(panel_id).show_inside(parent_ui, |ui| {
            changed |=
                crate::tabs::analysis::ode::ui::render_sidebar_controls(self, ui, sweeps_before);
        });
        self.sync_series_cache();

        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.render_plot_canvas(ui, &mut changed);
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            input: Some(self),
            persistence: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            any: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for OdeSolverTool {
    fn input_mut(&mut self) -> Option<&mut dyn crate::framework::ToolInputTarget> {
        Some(self)
    }
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn stepping_mut(&mut self) -> Option<&mut dyn crate::framework::ToolStepping> {
        Some(self)
    }
    fn any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

impl crate::framework::ToolInputTarget for OdeSolverTool {
    fn focused_canvas_id(&self) -> Option<egui::Id> {
        self.phase.focused_canvas
    }
}

impl crate::framework::ToolPersistence for OdeSolverTool {
    fn state_revision(&self) -> u64 {
        self.compute_state_revision()
    }

    fn url_state_revision(&self) -> u64 {
        self.compute_url_state_revision()
    }

    fn has_finite_parameters(&self) -> bool {
        recovery::has_finite_ode_parameters(self)
    }

    fn runtime_divergence_status(&self) -> Option<crate::framework::DiagnosticReport> {
        crate::framework::guard_divergence_status(self)
    }

    fn apply_runtime_recovery(&mut self, action: crate::framework::RecoveryAction) -> bool {
        let applied = crate::framework::apply_guard_recovery(self, action);
        if applied {
            self.sync_series_cache();
            self.run_sensitivity_analysis(false);
        }
        applied
    }

    fn save_state(&self) -> Option<String> {
        self.serialize_full_state()
    }

    fn save_recovery_state(&self) -> Option<String> {
        self.serialize_recovery_state()
    }

    fn export_url_state(&self) -> Option<String> {
        self.serialize_recovery_state()
    }

    fn try_load_recovery_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        self.state_bounds().validate_json(state)?;
        (self.deserialize_state(state, true)).map_err(crate::GuiError::from)
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        (self.deserialize_state(state, false)).map_err(crate::GuiError::from)
    }

    fn clamp_parameters(&mut self) -> bool {
        FiniteStateGuard::clamp_parameters(self);
        true
    }
}

impl crate::framework::ToolExporter for OdeSolverTool {
    fn export_capabilities(&self) -> crate::framework::ExportCapabilities {
        crate::framework::ExportCapabilities::plot_with_code().with_compute_shader()
    }

    fn export_compute_shader_wgsl(&self) -> Result<String, crate::GuiError> {
        (self.build_ode_compute_wgsl()).map_err(crate::GuiError::from)
    }

    fn export_code_artifact(&self) -> Option<crate::framework::CodeArtifact> {
        self.build_code_artifact()
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        self.build_full_export_datasets()
    }
}

impl crate::framework::ToolStepping for OdeSolverTool {
    fn set_suspended(&mut self, suspended: bool) {
        self.atlas.set_suspended(suspended);
    }
}

struct TrajectoryView<'a> {
    method: IntegrationMethod,
    time_series: &'a [f64],
    y_series: &'a [f64],
    v_series: &'a [f64],
    diverged: bool,
    is_active_reused: bool,
}

fn build_view_trace_series(
    view: &TrajectoryView<'_>,
    labels: (&'static str, &'static str, &'static str, &'static str),
    has_v: bool,
    phase_active: bool,
) -> Vec<TraceSeries> {
    let (t1_lbl, t2_lbl, px_lbl, py_lbl) = labels;
    if phase_active {
        let pts_phase: Vec<[f64; 2]> = view
            .y_series
            .iter()
            .zip(view.v_series)
            .map(|(&x, &y)| [x, y])
            .collect();
        return vec![TraceSeries::new(format!("({px_lbl}, {py_lbl})"), pts_phase)];
    }
    let pts_y: Vec<[f64; 2]> = view
        .time_series
        .iter()
        .zip(view.y_series)
        .map(|(&t, &y)| [t, y])
        .collect();
    let mut series = vec![TraceSeries::new(t1_lbl, pts_y)];
    if has_v && !view.v_series.is_empty() {
        let pts_v: Vec<[f64; 2]> = view
            .time_series
            .iter()
            .zip(view.v_series)
            .map(|(&t, &v)| [t, v])
            .collect();
        series.push(TraceSeries::new(t2_lbl, pts_v));
    }
    series
}

struct ComparisonBundle {
    any_diverged: bool,
    euler_rk4: SolverDiscrepancy,
    heun_rk4: SolverDiscrepancy,
    euler_heun: SolverDiscrepancy,
    snapshots: Vec<(&'static str, Vec<TraceSeries>)>,
}

impl OdeSolverTool {
    pub(super) fn sim_spec_with_dt<'a>(
        &'a self,
        method: IntegrationMethod,
        dt: f64,
        custom_spec: Option<&'a CustomOdeSpec>,
    ) -> OdeSimSpec<'a> {
        OdeSimSpec {
            preset: self.params.preset,
            method,
            dt,
            total_time: self.params.total_time,
            param_k: self.params.param_k,
            param_r: self.params.param_r,
            param_cap_k: self.params.param_cap_k,
            ic_y0: self.params.ic_y0,
            ic_v0: self.params.ic_v0,
            matrix_a: self.params.matrix_a,
            custom_spec,
        }
    }

    fn simulate_if_inactive(
        &self,
        target: IntegrationMethod,
        dt: f64,
        reuse_active: bool,
        custom_spec: Option<&CustomOdeSpec>,
    ) -> Option<SolverTrajectory> {
        if reuse_active && self.params.method == target {
            None
        } else {
            Some(simulate_ode(&self.sim_spec_with_dt(
                target,
                dt,
                custom_spec,
            )))
        }
    }

    fn trajectory_view<'a>(
        &'a self,
        target: IntegrationMethod,
        simulated: &'a Option<SolverTrajectory>,
    ) -> TrajectoryView<'a> {
        if let Some(traj) = simulated {
            TrajectoryView {
                method: traj.method,
                time_series: &traj.time_series,
                y_series: &traj.y_series,
                v_series: &traj.v_series,
                diverged: traj.diverged,
                is_active_reused: false,
            }
        } else {
            TrajectoryView {
                method: target,
                time_series: &self.time_series,
                y_series: &self.y_series,
                v_series: &self.v_series,
                diverged: self.analysis.diverged,
                is_active_reused: true,
            }
        }
    }

    fn build_comparison_snapshot_series(
        &self,
        views: &[TrajectoryView<'_>],
    ) -> Vec<(&'static str, Vec<TraceSeries>)> {
        let labels = self.active_state_labels();
        let (t1_lbl, t2_lbl, _, _) = labels;
        let phase_active = self.is_phase_plane_active();
        let has_v = self.has_second_state();
        let cache_matches = !phase_active
            && self.display.series_cache.matches_series(
                &self.time_series,
                &self.y_series,
                &self.v_series,
            );
        views
            .iter()
            .map(|view| {
                let series = if view.is_active_reused && cache_matches {
                    let (py, pv) = self.display.series_cache.shared_points();
                    let mut out = vec![TraceSeries::new(t1_lbl, py)];
                    if has_v && !pv.is_empty() {
                        out.push(TraceSeries::new(t2_lbl, pv));
                    }
                    out
                } else {
                    build_view_trace_series(view, labels, has_v, phase_active)
                };
                (view.method.name(), series)
            })
            .collect()
    }

    fn collect_comparison_bundle(
        &self,
        comp_dt: f64,
        reuse_active: bool,
        custom_spec: Option<&CustomOdeSpec>,
    ) -> ComparisonBundle {
        let [rk4_sim, euler_sim, heun_sim] = [
            IntegrationMethod::RungeKutta4,
            IntegrationMethod::Euler,
            IntegrationMethod::Heun,
        ]
        .map(|m| self.simulate_if_inactive(m, comp_dt, reuse_active, custom_spec));
        let symp_sim = self.params.method.is_symplectic().then(|| {
            self.simulate_if_inactive(self.params.method, comp_dt, reuse_active, custom_spec)
        });

        let rk4 = self.trajectory_view(IntegrationMethod::RungeKutta4, &rk4_sim);
        let euler = self.trajectory_view(IntegrationMethod::Euler, &euler_sim);
        let heun = self.trajectory_view(IntegrationMethod::Heun, &heun_sim);

        let mut any_diverged = rk4.diverged || euler.diverged || heun.diverged;
        let euler_rk4 =
            compute_series_discrepancy(euler.y_series, euler.v_series, rk4.y_series, rk4.v_series);
        let heun_rk4 =
            compute_series_discrepancy(heun.y_series, heun.v_series, rk4.y_series, rk4.v_series);
        let euler_heun = compute_series_discrepancy(
            euler.y_series,
            euler.v_series,
            heun.y_series,
            heun.v_series,
        );
        let snapshots = if let Some(ref symp_opt) = symp_sim {
            let symp = self.trajectory_view(self.params.method, symp_opt);
            any_diverged |= symp.diverged;
            self.build_comparison_snapshot_series(&[rk4, euler, heun, symp])
        } else {
            self.build_comparison_snapshot_series(&[rk4, euler, heun])
        };

        ComparisonBundle {
            any_diverged,
            euler_rk4,
            heun_rk4,
            euler_heun,
            snapshots,
        }
    }

    pub(super) fn recalculate_comparison(&mut self) {
        self.analysis.comparison_manager.clear();
        if !self.analysis.comparison_mode {
            self.analysis.budget_state.comparison_notice = None;
            return;
        }

        let primary_dt = self.analysis.budget_state.effective_dt.max(self.params.dt);
        let (comp_dt, comp_notice) =
            crate::tabs::analysis::ode::budget::effective_comparison_dt(self, primary_dt);
        self.analysis.budget_state.comparison_notice = comp_notice;
        let reuse_active = (comp_dt - primary_dt).abs() <= 1e-15
            && (!self.has_custom_input_error()
                || !self.time_series.is_empty()
                || self.analysis.diverged);
        self.populate_comparison_for_dt(comp_dt, reuse_active);
    }

    fn populate_comparison_for_dt(&mut self, comp_dt: f64, reuse_active: bool) {
        let custom_spec = self.build_custom_ode_spec();
        let bundle = self.collect_comparison_bundle(comp_dt, reuse_active, custom_spec.as_ref());

        if !self.has_custom_input_error() && bundle.any_diverged {
            self.analysis.diverged = true;
        }
        self.analysis.discrepancy_euler_rk4 = bundle.euler_rk4;
        self.analysis.discrepancy_heun_rk4 = bundle.heun_rk4;
        self.analysis.discrepancy_euler_heun = bundle.euler_heun;
        for (label, series) in bundle.snapshots {
            self.analysis
                .comparison_manager
                .add_snapshot(label, "", series);
        }
    }

    pub(super) fn render_discrepancy_panel(&self, ui: &mut egui::Ui) {
        ui.add_space(10.0);
        ui.heading("Discrepancy Metrics");
        ui.group(|ui| {
            for (label, disc) in [
                ("Euler vs RK4", self.analysis.discrepancy_euler_rk4),
                ("Heun vs RK4", self.analysis.discrepancy_heun_rk4),
                ("Euler vs Heun", self.analysis.discrepancy_euler_heun),
            ] {
                render_copyable_metric(
                    ui,
                    &format!("{label} (Max)"),
                    &format!("{:.4e}", disc.max_error),
                );
                render_copyable_metric(
                    ui,
                    &format!("{label} (RMS)"),
                    &format!("{:.4e}", disc.rms_error),
                );
            }
        });
    }

    pub(super) fn render_plot_canvas(&mut self, ui: &mut egui::Ui, changed: &mut bool) {
        if self.is_phase_plane_active() {
            crate::tabs::analysis::ode::phase_plane::render_phase_plane_canvas(self, ui, changed);
            self.render_ode_atlas_panel(ui, changed);
            return;
        }

        let heading = match self.phase.view_mode {
            super::phase::PlotViewMode::TimeSeries => "Solution Trajectory",
            super::phase::PlotViewMode::PhasePortrait if self.has_second_state() => {
                "2D Phase Portrait"
            }
            super::phase::PlotViewMode::PhasePortrait => "Slope Field & Trajectory",
        };
        ui.heading(heading);

        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        if self.phase.view_mode == super::phase::PlotViewMode::PhasePortrait {
            crate::tabs::analysis::ode::phase::canvas_seeding::render_phase_portrait_canvas(
                self, ui, &palette, changed,
            );
            self.render_ode_atlas_panel(ui, changed);
            return;
        }

        self.render_time_series_plot(ui, &palette, changed);
        self.render_ode_atlas_panel(ui, changed);
    }

    fn render_time_series_plot(
        &mut self,
        ui: &mut egui::Ui,
        palette: &crate::app::SemanticPalette,
        changed: &mut bool,
    ) {
        let (t1_lbl, t2_lbl, _, _) = self.active_state_labels();
        let has_v = self.has_second_state();
        crate::tabs::analysis::ode::phase::canvas_seeding::handle_pre_plot_keyboard_seeding(
            self, ui, changed,
        );
        let line_y = Line::new(
            t1_lbl,
            PlotPoints::from_shared(Arc::clone(&self.display.display_y)),
        )
        .color(palette.series_color(0));
        let mut hover_coord = None;

        let plot_resp = Plot::new("ode_plot")
            .view_aspect(2.0)
            .x_axis_label("t \\text{ (Time)}")
            .y_axis_label(t1_lbl)
            .legend(egui_plot::Legend::default())
            .show(ui, |plot_ui| {
                if !self.analysis.comparison_mode {
                    plot_ui.line(line_y);
                    if has_v && !self.display.display_v.is_empty() {
                        let line_v = Line::new(
                            t2_lbl,
                            PlotPoints::from_shared(Arc::clone(&self.display.display_v)),
                        )
                        .color(palette.series_color(1));
                        plot_ui.line(line_v);
                    }
                } else {
                    self.analysis.comparison_manager.render_on_plot(plot_ui);
                }
                if self.show_annotations && !FiniteStateGuard::diverged(self) {
                    super::annotations::render_ode_callouts(plot_ui, self);
                }
                self.snapshot_manager.render_on_plot(plot_ui);
                self.callout_manager.render_on_plot(plot_ui);
                hover_coord = plot_ui.pointer_coordinate().map(|pt| [pt.x, pt.y]);
            });

        crate::tabs::analysis::ode::phase::canvas_seeding::attach_ode_plot_accessibility_and_seeding(self,
            ui,
            plot_resp.response,
            hover_coord,
            changed,
        );
    }
}
