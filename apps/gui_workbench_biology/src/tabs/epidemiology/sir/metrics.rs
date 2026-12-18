#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use eframe::egui;
use egui_plot::{Line, Plot, PlotPoint, PlotPoints};
use oxidizemath::epidemiology::compartmental::SIRModel;
use std::sync::Arc;

use super::{SirForkDescriptor, SirTool, SIR_STEP_DT};
use crate::accessibility::{mark_tooltip_announced, AccessibleHoverText};
use crate::app::SemanticPalette;
use crate::framework::{
    branch_a_ghost_line, branch_b_solid_line, fork_marker_callout, fork_marker_vline,
    render_divergence_strip, InteractiveTool, TraceSeries,
};
use crate::reflective_ui::render_copyable_metric;

#[oxidizemath::verified_engine::verified]
pub(super) fn validate_sir_fork_descriptor(
    f: &SirForkDescriptor,
    max_steps: usize,
) -> Result<(), String> {
    if f.fork_step == 0
        || f.fork_step > max_steps
        || ![
            f.baseline_n,
            f.baseline_i0,
            f.baseline_beta,
            f.baseline_gamma,
            f.delta_x,
        ]
        .iter()
        .all(|v| v.is_finite())
        || !(100.0..=100_000.0).contains(&f.baseline_n)
        || !(1.0..=f.baseline_n).contains(&f.baseline_i0)
        || !(0.0..=5.0).contains(&f.baseline_beta)
        || !(0.0..=1.0).contains(&f.baseline_gamma)
    {
        return Err("SIR fork descriptor out of bounds".into());
    }
    Ok(())
}

impl SirTool {
    #[oxidizemath::verified_engine::verified]
    pub(super) fn collect_sir_export_datasets(
        &self,
        ctx: Option<&egui::Context>,
    ) -> Vec<(String, Vec<[f64; 2]>)> {
        let mut datasets = Vec::new();
        if !self.s_points.is_empty() {
            let to_pairs = |pts: &[PlotPoint]| pts.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>();
            if self.cf.fork.is_some() {
                datasets.push((
                    "Susceptible (Branch B)".to_string(),
                    to_pairs(&self.s_points),
                ));
                datasets.push(("Infected (Branch B)".to_string(), to_pairs(&self.i_points)));
                datasets.push(("Recovered (Branch B)".to_string(), to_pairs(&self.r_points)));
                datasets.push((
                    "Susceptible (Branch A)".to_string(),
                    to_pairs(&self.cf.s_points_a),
                ));
                datasets.push((
                    "Infected (Branch A)".to_string(),
                    to_pairs(&self.cf.i_points_a),
                ));
                datasets.push((
                    "Recovered (Branch A)".to_string(),
                    to_pairs(&self.cf.r_points_a),
                ));
            } else {
                datasets.push(("Susceptible".to_string(), to_pairs(&self.s_points)));
                datasets.push(("Infected".to_string(), to_pairs(&self.i_points)));
                datasets.push(("Recovered".to_string(), to_pairs(&self.r_points)));
            }
        }
        datasets.extend(self.snapshot_manager.export_datasets());
        if let Some(ctx) = ctx {
            for (name, pts) in egui_plot::get_last_plot_datasets(ctx) {
                if !datasets.iter().any(|(existing, _)| existing == &name) {
                    datasets.push((name, pts));
                }
            }
        }
        datasets
    }

    #[oxidizemath::verified_engine::verified]
    pub(super) fn current_series_key(&self) -> (usize, usize, usize, usize, usize, usize) {
        (
            self.s_points.as_ptr() as usize,
            self.s_points.len(),
            self.i_points.as_ptr() as usize,
            self.i_points.len(),
            self.r_points.as_ptr() as usize,
            self.r_points.len(),
        )
    }

    #[doc(hidden)]
    pub fn sync_series_cache(&mut self) {
        let key = self.current_series_key();
        if self.series_key != key {
            self.series_finite = self
                .s_points
                .iter()
                .all(|p| p.x.is_finite() && p.y.is_finite())
                && self
                    .i_points
                    .iter()
                    .all(|p| p.x.is_finite() && p.y.is_finite())
                && self
                    .r_points
                    .iter()
                    .all(|p| p.x.is_finite() && p.y.is_finite());
            self.cached_peak = compute_epidemic_peak(&self.i_points);
            let cap = crate::framework::MAX_DISPLAY_POLYLINE_POINTS;
            self.display_s = crate::framework::decimate_plot_points_minmax(&self.s_points, cap);
            self.display_i = crate::framework::decimate_plot_points_minmax(&self.i_points, cap);
            self.display_r = crate::framework::decimate_plot_points_minmax(&self.r_points, cap);
            self.series_key = key;
        }
    }

    pub(super) fn epidemic_peak(&self) -> Option<(f64, f64)> {
        if self.series_key == self.current_series_key() {
            self.cached_peak
        } else {
            compute_epidemic_peak(&self.i_points)
        }
    }

    pub(super) fn evaluate_sensitivity(&mut self, ui: &mut egui::Ui, defer_gesture: bool) {
        if defer_gesture {
            self.sensitivity_engine.defer_for_gesture();
            crate::sensitivity::render_sensitivity_panel_ui(
                ui,
                &self.sensitivity_engine,
                "sir_tool",
            );
            return;
        }

        let params = [
            ("N", self.n),
            ("I0", self.i0),
            ("beta", self.beta),
            ("gamma", self.gamma),
        ];
        let duration_bits = crate::sensitivity::canonical_f64_bits(self.duration);

        self.sensitivity_engine
            .compute_with_context(&params, &duration_bits, |p_map| {
                let n = p_map.get("N").copied().unwrap_or(1000.0).max(1.0);
                let i0 = p_map.get("I0").copied().unwrap_or(10.0).clamp(0.0, n);
                let beta = p_map.get("beta").copied().unwrap_or(0.5).max(0.0);
                let gamma = p_map.get("gamma").copied().unwrap_or(0.1).max(0.0001);

                if let Ok(mut model) = SIRModel::new(n, i0, beta, gamma) {
                    let dt = 0.2;
                    let mut max_i: f64 = 0.0;
                    for _ in 0..250 {
                        max_i = max_i.max(model.state().i);
                        model.step(dt);
                    }
                    max_i
                } else {
                    0.0
                }
            });

        crate::sensitivity::render_sensitivity_panel_ui(ui, &self.sensitivity_engine, "sir_tool");
    }

    pub(super) fn render_snapshot_bar(&mut self, ui: &mut egui::Ui) {
        let param_summary = self.param_summary();
        let current_len = self.snapshot_manager.len();
        let s_points = &self.s_points;
        let i_points = &self.i_points;
        let r_points = &self.r_points;
        if self.snapshot_manager.render_ui(ui, move || {
            let label = format!("Baseline {}", current_len + 1);
            let to_pairs = |pts: &[PlotPoint]| pts.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>();
            let series = vec![
                TraceSeries::new("Susceptible", to_pairs(s_points)),
                TraceSeries::new("Infected", to_pairs(i_points)),
                TraceSeries::new("Recovered", to_pairs(r_points)),
            ];
            Some((label, param_summary, series))
        }) {
            self.revision = self.revision.wrapping_add(1).max(1);
        }
    }
}

struct PlotPointSlice<'a>(&'a [PlotPoint]);

impl oxidizemath::prelude::PointSeries for PlotPointSlice<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn x_at(&self, index: usize) -> f64 {
        self.0[index].x
    }

    fn y_at(&self, index: usize) -> f64 {
        self.0[index].y
    }
}

/// Computes interpolated `(peak_day, peak_infected)` from simulated `Infected` points.
pub(crate) fn compute_epidemic_peak(i_points: &[PlotPoint]) -> Option<(f64, f64)> {
    oxidizemath::poi::peak_extremum(&PlotPointSlice(i_points)).map(|[day, peak]| (day, peak))
}

/// Renders copyable epidemic summary metrics (`R₀`, `Peak Infected`, and `Peak Day`).
pub(super) fn render_epidemic_metrics(ui: &mut egui::Ui, tool: &SirTool) {
    let r0 = if tool.gamma > 0.0 {
        tool.beta / tool.gamma
    } else {
        f64::INFINITY
    };
    ui.horizontal_wrapped(|ui| {
        render_copyable_metric(ui, "Basic Reproduction Number (R₀)", &format!("{r0:.2}"));
        if let Some((peak_day, peak_infected)) = tool.epidemic_peak() {
            render_copyable_metric(ui, "Peak Infected", &format!("{peak_infected:.1}"));
            render_copyable_metric(ui, "Peak Day", &format!("Day {peak_day:.2}"));
        }
    });
}

/// Renders the live empirical network overlay toggle and heterogeneous R₀ badge inline.
fn render_network_overlay_controls(
    ui: &mut egui::Ui,
    tool: &mut SirTool,
    net_trace: Option<&crate::app::EpidemicTraceSignal>,
) {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    let resp = ui
        .checkbox(
            &mut tool.show_network_overlay,
            "Overlay Network Epidemic Trace",
        )
        .accessible_hover_text(
            "Plot live empirical S(t), I(t), and R(t) trajectories streamed from Network Propagation.",
        );
    if resp.changed() {
        mark_tooltip_announced(ui.ctx(), resp.id);
        let status = if tool.show_network_overlay {
            "SIR Model: Network epidemic overlay enabled"
        } else {
            "SIR Model: Network epidemic overlay hidden"
        };
        crate::accessibility::announce_live_status(ui.ctx(), status);
    }
    if let Some(trace) = net_trace {
        ui.label(
            egui::RichText::new(format!(
                "Network rev #{} (N={}, R₀_het={:.2})",
                trace.revision, trace.population, trace.heterogeneous_r0
            ))
            .small()
            .color(palette.info),
        );
    } else {
        ui.label(
            egui::RichText::new("No active Network Propagation stream")
                .small()
                .color(palette.muted_text),
        );
    }
}

fn render_empirical_overlay_lines(
    plot_ui: &mut egui_plot::PlotUi<'_>,
    palette: &crate::app::SemanticPalette,
    n_pop: f64,
    trace: &crate::app::EpidemicTraceSignal,
) {
    if trace.population == 0 {
        return;
    }
    let scale = n_pop / (trace.population as f64);
    let style = egui_plot::LineStyle::dashed_dense();
    let s_emp: Vec<[f64; 2]> = trace
        .susceptible
        .iter()
        .map(|p| [p[0], p[1] * scale])
        .collect();
    let i_emp: Vec<[f64; 2]> = trace
        .infected
        .iter()
        .map(|p| [p[0], p[1] * scale])
        .collect();
    let r_emp: Vec<[f64; 2]> = trace
        .recovered
        .iter()
        .map(|p| [p[0], p[1] * scale])
        .collect();
    plot_ui.line(
        Line::new("Network S (empirical)", s_emp)
            .color(palette.axis_z)
            .style(style),
    );
    plot_ui.line(
        Line::new("Network I (empirical)", i_emp)
            .color(palette.axis_x)
            .style(style),
    );
    plot_ui.line(
        Line::new("Network R (empirical)", r_emp)
            .color(palette.axis_y)
            .style(style),
    );
}

/// Renders the SIR simulation plot and inline network overlay toggle.
pub(super) fn render_simulation_plot(
    ui: &mut egui::Ui,
    tool: &mut SirTool,
    net_trace: Option<&crate::app::EpidemicTraceSignal>,
) {
    let plot_id = ui.make_persistent_id("sir_plot");
    ui.horizontal_wrapped(|ui| {
        ui.heading("Simulation");
        ui.separator();
        render_network_overlay_controls(ui, tool, net_trace);
    });

    if let Some(ref snap) = tool.cf.branch_engine.active_snapshot {
        render_divergence_strip(ui, tool.name(), snap);
    }

    let palette = SemanticPalette::from_visuals(ui.visuals());
    let plot_height = (ui.available_width() * 0.5).clamp(220.0, 340.0);
    let plot = Plot::new("sir_plot")
        .id(plot_id)
        .height(plot_height)
        .legend(egui_plot::Legend::default());

    plot.show(ui, |plot_ui| {
        render_sir_plot_curves(tool, plot_ui, &palette, net_trace);
    });
}

fn render_sir_plot_curves<'a>(
    tool: &'a SirTool,
    plot_ui: &mut egui_plot::PlotUi<'a>,
    palette: &SemanticPalette,
    net_trace: Option<&crate::app::EpidemicTraceSignal>,
) {
    let shared = |arc: &Arc<Vec<PlotPoint>>| PlotPoints::from_shared(Arc::clone(arc));
    if let Some(ref desc) = tool.cf.fork {
        plot_ui.line(branch_a_ghost_line(
            "Susceptible (Branch A)",
            shared(&tool.cf.display_s_a),
            palette.axis_z,
        ));
        plot_ui.line(branch_a_ghost_line(
            "Infected (Branch A)",
            shared(&tool.cf.display_i_a),
            palette.axis_x,
        ));
        plot_ui.line(branch_a_ghost_line(
            "Recovered (Branch A)",
            shared(&tool.cf.display_r_a),
            palette.axis_y,
        ));
        plot_ui.line(branch_b_solid_line(
            "Susceptible (Branch B)",
            shared(&tool.display_s),
            palette.axis_z,
        ));
        plot_ui.line(branch_b_solid_line(
            "Infected (Branch B)",
            shared(&tool.display_i),
            palette.axis_x,
        ));
        plot_ui.line(branch_b_solid_line(
            "Recovered (Branch B)",
            shared(&tool.display_r),
            palette.axis_y,
        ));
        let fork_t = desc.fork_step as f64 * SIR_STEP_DT;
        plot_ui.vline(fork_marker_vline(palette, fork_t));
        plot_ui.callout(fork_marker_callout(
            [fork_t, tool.cf.fork_infected_y],
            fork_t,
            palette,
        ));
    } else {
        plot_ui.line(Line::new("Susceptible", shared(&tool.display_s)).color(palette.axis_z));
        plot_ui.line(Line::new("Infected", shared(&tool.display_i)).color(palette.axis_x));
        plot_ui.line(Line::new("Recovered", shared(&tool.display_r)).color(palette.axis_y));
    }
    if tool.show_network_overlay {
        if let Some(trace) = net_trace {
            render_empirical_overlay_lines(plot_ui, palette, tool.n, trace);
        }
    }
    tool.snapshot_manager.render_on_plot(plot_ui);
}
