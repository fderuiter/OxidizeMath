//! Constrained `L-BFGS-B` fluence solver and clinical Tumor-RMSE vs OAR-Max Pareto trade-off
//! workbench panel for [`super::DoseCalculationTool`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:medical]
// [cite:pure_math]

use super::DoseCalculationTool;
use crate::accessibility::{announce_live_status, mark_tooltip_announced, AccessibleHoverText};
use crate::app::SemanticPalette;
use crate::framework::scoped_panel_id;
use crate::tabs::medical::imrt::{
    IMRT_BEAM_COUNT, IMRT_COST_ALPHA, IMRT_COST_BETA_OAR, IMRT_VOXEL_COUNT,
};
use eframe::egui::{self, RichText};
use egui_plot::{Legend, Line, MarkerShape, Plot, PlotPoints, Points};
use oxidizemath::engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use oxidizemath::physics::medical::optimization::{
    solve_imrt_weights, sweep_imrt_pareto_frontier, ImrtOptConfig, ImrtParetoPoint, ImrtProblem,
};

const PARETO_BETA_GRID: [f64; 10] = [0.0, 0.15, 0.4, 1.0, 2.5, 5.0, 10.0, 22.0, 50.0, 110.0];

/// Transient clinical optimization and Pareto trade-off UI state for [`DoseCalculationTool`].
#[derive(Clone, Debug)]
pub struct ImrtParetoUiState {
    /// Tunable OAR quadratic penalty weight $\beta_{\text{OAR}} \ge 0$ for `solve_imrt_weights`.
    pub oar_weight_beta: f64,
    /// Cached non-dominated `(tumor_rmse_gy, oar_max_gy)` clinical plans.
    pub frontier: Vec<ImrtParetoPoint>,
    /// Selected index along `frontier`, if any.
    pub selected_idx: Option<usize>,
    /// Iterations taken by the most recent `L-BFGS-B` solve.
    pub last_iterations: Option<usize>,
    /// Whether the most recent `L-BFGS-B` solve met tolerance.
    pub last_converged: bool,
}

impl Default for ImrtParetoUiState {
    fn default() -> Self {
        Self {
            oar_weight_beta: IMRT_COST_BETA_OAR,
            frontier: Vec::new(),
            selected_idx: None,
            last_iterations: None,
            last_converged: false,
        }
    }
}

fn build_unit_beam_matrix(tool: &DoseCalculationTool) -> DMatrix<f64> {
    let mut cols = Vec::with_capacity(IMRT_VOXEL_COUNT * IMRT_BEAM_COUNT);
    for b in 0..IMRT_BEAM_COUNT {
        cols.extend_from_slice(&tool.imrt_workspace.unit_beams[b]);
    }
    DMatrix::from_column_slice(IMRT_VOXEL_COUNT, IMRT_BEAM_COUNT, &cols)
}

fn current_tumor_rmse_gy(tool: &DoseCalculationTool) -> f64 {
    let indices = &tool.imrt_workspace.tumor_indices;
    if indices.is_empty() {
        return 0.0;
    }
    let dose = &tool.imrt_workspace.dose_vec;
    let mut sq = 0.0;
    for &idx in indices {
        let diff = dose[idx] - tool.prescription_gy;
        sq += diff * diff;
    }
    (sq / (indices.len() as f64)).sqrt()
}

/// Solves non-negative box-constrained IMRT beam weights via `L-BFGS-B` (`[0, 6]^4`).
pub fn solve_optimal_imrt_plan(tool: &mut DoseCalculationTool) -> bool {
    let k_mat = build_unit_beam_matrix(tool);
    let problem = ImrtProblem {
        influence: &k_mat,
        tumor_indices: &tool.imrt_workspace.tumor_indices,
        organ_indices: &tool.imrt_workspace.organ_indices,
        prescription: tool.prescription_gy,
        limit: tool.oar_limit_gy,
        alpha: IMRT_COST_ALPHA,
    };
    let w0 = DVector::from_column_slice(&tool.beam_weights);
    let cfg = ImrtOptConfig {
        max_iterations: 200,
        tolerance: 1e-5,
        max_beam_weight: 6.0,
    };
    let Ok(sol) = solve_imrt_weights(&problem, tool.opt_state.oar_weight_beta, &w0, &cfg) else {
        return false;
    };
    for b in 0..IMRT_BEAM_COUNT {
        tool.beam_weights[b] = sol.weights[b].clamp(0.0, 6.0);
    }
    tool.opt_state.last_iterations = Some(sol.iterations);
    tool.opt_state.last_converged = sol.converged;
    tool.imrt_workspace.reset_4d_dose();
    true
}

/// Sweeps $\beta_{\text{OAR}}$ across `PARETO_BETA_GRID` to extract the clinical Pareto curve.
pub fn recompute_imrt_pareto_frontier(tool: &mut DoseCalculationTool) {
    let k_mat = build_unit_beam_matrix(tool);
    let problem = ImrtProblem {
        influence: &k_mat,
        tumor_indices: &tool.imrt_workspace.tumor_indices,
        organ_indices: &tool.imrt_workspace.organ_indices,
        prescription: tool.prescription_gy,
        limit: tool.oar_limit_gy,
        alpha: IMRT_COST_ALPHA,
    };
    let cfg = ImrtOptConfig {
        max_iterations: 180,
        tolerance: 1e-5,
        max_beam_weight: 6.0,
    };
    if let Ok(front) = sweep_imrt_pareto_frontier(&problem, &PARETO_BETA_GRID, &cfg) {
        tool.opt_state.frontier = front;
        tool.opt_state.selected_idx = None;
    }
}

/// Renders `L-BFGS-B` inverse-planning controls and the clinical Tumor-vs-OAR Pareto frontier plot.
pub fn render_imrt_solver_and_pareto_panel(
    tool: &mut DoseCalculationTool,
    ui: &mut egui::Ui,
) -> bool {
    let mut changed = false;
    ui.separator();
    ui.group(|ui| {
        ui.label(RichText::new("Inverse Optimizer & Clinical Pareto Curve").strong());
        let beta_job = plot_workbench::parse_prose_with_inline_math(
            "OAR Penalty β_OAR",
            egui::TextStyle::Body,
            ui,
            ui.visuals().text_color(),
        );
        ui.add(
            egui::Slider::new(&mut tool.opt_state.oar_weight_beta, 0.0..=50.0)
                .logarithmic(true)
                .text(beta_job),
        );
        ui.horizontal_wrapped(|ui| {
            let solve_btn = ui
                .button("⚡ Solve L-BFGS-B Plan")
                .accessible_hover_text("Solve box-constrained non-negative beam weights w* in [0, 6]^4 via L-BFGS-B");
            if solve_btn.clicked() && solve_optimal_imrt_plan(tool) {
                changed = true;
                mark_tooltip_announced(ui.ctx(), solve_btn.id);
                announce_live_status(
                    ui.ctx(),
                    format!(
                        "Solved L-BFGS-B IMRT weights in {} iterations",
                        tool.opt_state.last_iterations.unwrap_or(0)
                    ),
                );
            }
            let sweep_btn = ui
                .button("📈 Sweep Pareto Frontier")
                .accessible_hover_text("Sweep OAR penalty weights to extract the non-dominated Tumor RMSE vs OAR Max Dose frontier");
            if sweep_btn.clicked() {
                recompute_imrt_pareto_frontier(tool);
                mark_tooltip_announced(ui.ctx(), sweep_btn.id);
                announce_live_status(
                    ui.ctx(),
                    format!(
                        "Extracted {} non-dominated IMRT Pareto plans",
                        tool.opt_state.frontier.len()
                    ),
                );
            }
        });
        if let Some(iters) = tool.opt_state.last_iterations {
            let status = if tool.opt_state.last_converged {
                "converged"
            } else {
                "step limit"
            };
            ui.small(format!("L-BFGS-B: {iters} iters ({status})"));
        }
        if !tool.opt_state.frontier.is_empty() {
            changed |= render_pareto_tradeoff_plot(tool, ui);
        }
    });
    changed
}

fn render_pareto_tradeoff_plot(tool: &mut DoseCalculationTool, ui: &mut egui::Ui) -> bool {
    let mut changed = false;
    let palette = SemanticPalette::from_visuals(ui.visuals());
    let front_pts: Vec<[f64; 2]> = tool
        .opt_state
        .frontier
        .iter()
        .map(|p| [p.tumor_rmse_gy, p.oar_max_gy])
        .collect();
    let active_pt = [
        current_tumor_rmse_gy(tool),
        tool.imrt_workspace.summary.oar_max_gy.0,
    ];
    Plot::new(scoped_panel_id(ui, "imrt_pareto_front"))
        .height(175.0)
        .legend(Legend::default())
        .x_axis_label("PTV RMSE (Gy)")
        .y_axis_label("OAR Max (Gy)")
        .show(ui, |plot_ui| {
            plot_ui.line(
                Line::new("Pareto Frontier", PlotPoints::from(front_pts.clone()))
                    .color(palette.accent)
                    .width(2.2_f32),
            );
            plot_ui.points(
                Points::new("Pareto Plans", front_pts)
                    .color(palette.info)
                    .radius(4.5_f32),
            );
            plot_ui.points(
                Points::new("Active Plan", vec![active_pt])
                    .color(palette.warning)
                    .shape(MarkerShape::Diamond)
                    .radius(6.5_f32),
            );
        });
    ui.horizontal_wrapped(|ui| {
        ui.small("Load Pareto Plan:");
        for idx in 0..tool.opt_state.frontier.len() {
            let beta = tool.opt_state.frontier[idx].oar_weight_beta;
            let selected = tool.opt_state.selected_idx == Some(idx);
            if ui
                .selectable_label(selected, format!("β={beta:.1}"))
                .clicked()
            {
                let weights = &tool.opt_state.frontier[idx].weights;
                for b in 0..IMRT_BEAM_COUNT {
                    tool.beam_weights[b] = weights[b].clamp(0.0, 6.0);
                }
                tool.opt_state.oar_weight_beta = beta;
                tool.opt_state.selected_idx = Some(idx);
                tool.imrt_workspace.reset_4d_dose();
                changed = true;
            }
        }
    });
    changed
}
