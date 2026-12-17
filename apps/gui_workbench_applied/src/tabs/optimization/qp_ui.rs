//! UI controls, elliptical iso-contour & KKT multiplier visualization, `TheoryDescribable`,
//! and starter preset for [`super::qp_tool::QpActiveSetTool`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:pure_math]

use super::clip_line_to_box;
use super::qp_tool::QpActiveSetTool;
use super::render_tool_header;
use crate::accessibility::register_canvas_accessibility;
use crate::app::SemanticPalette;
use crate::framework::{scoped_panel_id, PaneSidePanel, StarterPresetMetadata, ToolMetadata};
use eframe::egui::{self, Color32, RichText, Stroke};
use egui_plot::{
    Legend, Line, LineStyle, MarkerShape, Plot, PlotPoint, PlotPoints, Points, Polygon,
};
use oxidizemath::pure_math::analysis::optimization::QpStatus;

impl QpActiveSetTool {
    pub(super) fn render_qp_inside(&mut self, parent_ui: &mut egui::Ui) {
        let mut changed = false;
        let panel_id = scoped_panel_id(parent_ui, "qp_active_set_controls");
        PaneSidePanel::left(panel_id)
            .default_width(315.0)
            .show_inside(parent_ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    render_tool_header(ui, "Quadratic Programming (Active-Set)");
                    changed |= self.render_qp_controls(ui);
                    ui.separator();
                    self.render_qp_readouts(ui);
                });
            });
        if changed {
            self.recompute();
        }
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.render_qp_plot(ui);
        });
    }

    fn render_qp_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Quadratic Bowl ½x'Qx + c'x");
        changed |= ui
            .add(egui::Slider::new(&mut self.state.target_x1, -3.5..=5.5).text("Unconstrained x₁"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.target_x2, -3.5..=5.5).text("Unconstrained x₂"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.eig1, 0.3..=8.0).text("Curvature λ₁"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.eig2, 0.3..=8.0).text("Curvature λ₂"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.angle_deg, -90.0..=90.0).text("Tilt θ (deg)"))
            .changed();
        ui.separator();
        ui.strong("Linear Constraints");
        changed |= ui
            .checkbox(&mut self.state.non_negative, "Enforce x₁ ≥ 0, x₂ ≥ 0")
            .changed();
        changed |= render_linear_triple(ui, "Ineq 1 (≤)", &mut self.state.ineq1);
        changed |= render_linear_triple(ui, "Ineq 2 (≤)", &mut self.state.ineq2);
        let eq_job = plot_workbench::parse_prose_with_inline_math(
            "Enforce Equality a'x = b_eq",
            egui::TextStyle::Body,
            ui,
            ui.visuals().text_color(),
        );
        changed |= ui.checkbox(&mut self.state.enable_eq, eq_job).changed();
        if self.state.enable_eq {
            changed |= render_linear_triple(ui, "Eq (=)", &mut self.state.eq_row);
        }
        changed
    }

    fn render_qp_readouts(&self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let m = &self.metrics;
        let (lbl, col) = match m.status {
            QpStatus::Optimal => ("KKT OPTIMAL", p.success),
            QpStatus::Infeasible => ("INFEASIBLE", p.error),
            QpStatus::Unbounded => ("UNBOUNDED", p.error),
            QpStatus::MaxIterationsReached => ("MAX ITERATIONS", p.warning),
        };
        ui.horizontal_wrapped(|ui| {
            ui.label("Status:");
            ui.label(RichText::new(lbl).strong().color(col));
            ui.label(format!("({} working-set steps)", m.iterations));
        });
        if m.status == QpStatus::Optimal {
            ui.label(format!(
                "Constrained x* = [{:.4}, {:.4}]",
                m.x_opt[0], m.x_opt[1]
            ));
            ui.label(format!("Objective q(x*) = {:.4}", m.objective));
            if let Some(lam) = m.eq_multiplier {
                let lam_job = plot_workbench::parse_prose_with_inline_math(
                    &format!("  λ_eq* = {lam:+.4}"),
                    egui::TextStyle::Monospace,
                    ui,
                    ui.visuals().text_color(),
                );
                ui.label(lam_job);
            }
            let kkt_job = plot_workbench::parse_prose_with_inline_math(
                "KKT Multipliers (μ_i* ≥ 0):",
                egui::TextStyle::Body,
                ui,
                ui.visuals().strong_text_color(),
            );
            ui.label(kkt_job);
            for (idx, (name, mu)) in m.ineq_multipliers.iter().enumerate() {
                let active = m.active_inequalities.contains(&idx);
                let mark = if active { "● active" } else { "○ slack" };
                ui.monospace(format!("  {name:<8}: μ* = {mu:+.4} ({mark})"));
            }
        }
    }

    fn render_qp_plot(&mut self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let view_box = [-2.0, 5.5, -2.0, 5.5];
        let ellipses = sample_qp_ellipses(&self.state);

        let resp = Plot::new(scoped_panel_id(ui, "qp_active_set_plot"))
            .legend(Legend::default())
            .data_aspect(1.0)
            .x_axis_label("x₁")
            .y_axis_label("x₂")
            .show(ui, |plot_ui| {
                self.draw_qp_region_and_lines(plot_ui, &p, ellipses, view_box);
                self.draw_qp_optima(plot_ui, &p);
                self.callouts.render_on_plot(plot_ui);
            })
            .response;

        let m = &self.metrics;
        let summary = format!(
            "Active-Set QP {:?}, x*=[{:.2}, {:.2}], {} active inequalities",
            m.status,
            m.x_opt[0],
            m.x_opt[1],
            m.active_inequalities.len()
        );
        register_canvas_accessibility(
            ui,
            &resp,
            crate::accessibility::CanvasSemanticRole::GraphicsDocument,
            "Active-set convex quadratic programming elliptical contours and KKT optimum",
            Some(&summary),
        );
    }

    fn draw_qp_region_and_lines(
        &self,
        plot_ui: &mut egui_plot::PlotUi<'_>,
        p: &SemanticPalette,
        ellipses: Vec<Vec<[f64; 2]>>,
        view_box: [f64; 4],
    ) {
        let m = &self.metrics;
        if m.feasible_polygon.len() >= 3 {
            let pts: Vec<PlotPoint> = m
                .feasible_polygon
                .iter()
                .map(|&[x, y]| PlotPoint::new(x, y))
                .collect();
            let fill = Color32::from_rgba_unmultiplied(p.info.r(), p.info.g(), p.info.b(), 40);
            plot_ui.polygon(
                Polygon::new("Feasible Polytope", std::sync::Arc::new(pts))
                    .fill_color(fill)
                    .stroke(Stroke::new(1.6_f32, p.info)),
            );
        }
        for (k, loop_pts) in ellipses.into_iter().enumerate() {
            let name = if k == 0 { "Iso-Cost Contours" } else { "" };
            plot_ui.line(
                Line::new(name, PlotPoints::from(loop_pts))
                    .color(p.muted_text)
                    .width(1.3_f32),
            );
        }
        for (idx, (lbl, r)) in [("Ineq 1", self.state.ineq1), ("Ineq 2", self.state.ineq2)]
            .into_iter()
            .enumerate()
        {
            if let Some([p0, p1]) = clip_line_to_box(r[0], r[1], r[2], view_box) {
                let active = m.active_inequalities.contains(&idx);
                plot_ui.line(
                    Line::new(lbl, PlotPoints::from(vec![p0, p1]))
                        .color(p.series_color(idx))
                        .width(if active { 2.8_f32 } else { 1.6_f32 }),
                );
            }
        }
        if self.state.enable_eq {
            let r = self.state.eq_row;
            if let Some([p0, p1]) = clip_line_to_box(r[0], r[1], r[2], view_box) {
                plot_ui.line(
                    Line::new("Equality Manifold a'x = b", PlotPoints::from(vec![p0, p1]))
                        .color(p.warning)
                        .width(2.8_f32),
                );
            }
        }
    }

    fn draw_qp_optima(&self, plot_ui: &mut egui_plot::PlotUi<'_>, p: &SemanticPalette) {
        let m = &self.metrics;
        let x_unc = [self.state.target_x1, self.state.target_x2];
        plot_ui.points(
            Points::new("Unconstrained Minimum -inv(Q)c", vec![x_unc])
                .color(p.warning)
                .shape(MarkerShape::Cross)
                .radius(6.5_f32),
        );
        if m.status == QpStatus::Optimal {
            plot_ui.line(
                Line::new(
                    "Q-Metric Projection",
                    PlotPoints::from(vec![x_unc, m.x_opt]),
                )
                .color(p.accent)
                .style(LineStyle::Dashed { length: 6.0_f32 })
                .width(2.0_f32),
            );
            plot_ui.points(
                Points::new("Active-Set Optimum x*", vec![m.x_opt])
                    .color(p.success)
                    .shape(MarkerShape::Diamond)
                    .radius(7.5_f32),
            );
        }
    }
}

fn sample_qp_ellipses(s: &super::qp_tool::QpActiveSetState) -> Vec<Vec<[f64; 2]>> {
    let (sin_t, cos_t) = s.angle_deg.to_radians().sin_cos();
    let radii = [0.6, 1.2, 1.9, 2.7, 3.6];
    let mut out = Vec::with_capacity(radii.len());
    for rad in radii {
        let a = rad / s.eig1.max(0.1).sqrt();
        let b = rad / s.eig2.max(0.1).sqrt();
        let mut pts = Vec::with_capacity(65);
        for k in 0..=64 {
            let phi = std::f64::consts::TAU * (k as f64) / 64.0;
            let (sp, cp) = phi.sin_cos();
            let u = a * cp;
            let v = b * sp;
            pts.push([
                s.target_x1 + u * cos_t - v * sin_t,
                s.target_x2 + u * sin_t + v * cos_t,
            ]);
        }
        out.push(pts);
    }
    out
}

fn render_linear_triple(ui: &mut egui::Ui, label: &str, r: &mut [f64; 3]) -> bool {
    let mut changed = false;
    ui.group(|ui| {
        ui.strong(label);
        changed |= ui
            .add(egui::Slider::new(&mut r[0], -4.0..=4.0).text("c₁"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut r[1], -4.0..=4.0).text("c₂"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut r[2], -4.0..=10.0).text("d"))
            .changed();
    });
    changed
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for QpActiveSetTool {
    fn theory_description(&self) -> String {
        "Primal Active-Set Quadratic Programming minimizes $\\frac{1}{2}\\mathbf{x}^\\top Q\\mathbf{x} + \\mathbf{c}^\\top \\mathbf{x}$ ($Q ≻ 0$) subject to $A_{\\text{eq}}\\mathbf{x} = \\mathbf{b}_{\\text{eq}}$ and $C_{\\text{ineq}}\\mathbf{x} \\le \\mathbf{d}_{\\text{ineq}}$ by solving equality-constrained KKT saddle-point systems on the working set $\\mathcal{W}_k$, blocking along primal rays, and dropping constraints with negative KKT multipliers $\\mu_i < 0$.".into()
    }
    fn phonetic_description(&self) -> String {
        "Primal active set convex quadratic programming solver with K K T Lagrange multipliers"
            .into()
    }
    fn theory_citation(&self) -> String {
        "Nocedal & Wright (2006), Numerical Optimization (2nd ed.), Algorithm 16.3, pp. 472-477, DOI: 10.1007/978-0-387-40065-5".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
    fn theory_parameters(
        &self,
    ) -> std::collections::HashMap<
        String,
        oxidizemath::scientific_metadata::theory::ParameterConstraint,
    > {
        use oxidizemath::scientific_metadata::theory::ParameterConstraint;
        std::collections::HashMap::from([
            (
                "target_x1".to_string(),
                ParameterConstraint {
                    min: -3.5,
                    max: 5.5,
                    step: 0.1,
                },
            ),
            (
                "eig1".to_string(),
                ParameterConstraint {
                    min: 0.3,
                    max: 8.0,
                    step: 0.1,
                },
            ),
        ])
    }
}

pub const PRESET_QP_ACTIVE_SET: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Oblique Elliptical QP & KKT Multipliers",
    "domain": "optimization",
    "timestamp": "2026-12-01T00:00:00Z"
  },
  "config": {
    "target_x1": 3.2,
    "target_x2": 2.8,
    "eig1": 3.0,
    "eig2": 1.0,
    "angle_deg": 30.0,
    "ineq1": [1.0, 1.0, 3.6],
    "ineq2": [2.0, -1.0, 3.2],
    "non_negative": true,
    "enable_eq": false,
    "eq_row": [1.0, 2.0, 3.0]
  }
}"#;

inventory::submit! {
    ToolMetadata {
        id: "QpActiveSetTool",
        display_name: "Quadratic Programming (Active-Set)",
        domain: "optimization",
        tags: &["quadratic_programming", "active_set", "kkt", "convex"],
        legacy_aliases: &[],
        module_tokens: &["pure_math"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(QpActiveSetTool::default()),
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "qp_active_set_portfolio_starter",
        title: "Oblique Elliptical QP & KKT Multipliers",
        description: "Projects an oblique quadratic bowl onto linear inequalities via primal active-set KKT subproblems.",
        category: "Optimization",
        icon: "🎯",
        domain: "optimization",
        tool_name: Some("QpActiveSetTool"),
        preset_generator: || PRESET_QP_ACTIVE_SET,
    }
}
