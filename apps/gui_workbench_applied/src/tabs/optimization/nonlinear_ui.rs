//! UI controls, contour/disk/box rendering, `TheoryDescribable`, and starter presets
//! for [`super::nonlinear_tool::ConstrainedContourTool`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:pure_math]

use super::clip_line_to_box;
use super::nonlinear_tool::{
    ConstrainedContourTool, ConstrainedSolverKind, NonlinearLandscapeKind,
};
use super::render_tool_header;
use crate::accessibility::register_canvas_accessibility;
use crate::app::SemanticPalette;
use crate::framework::{
    enforce_ordered_drag_range, scoped_panel_id, PaneSidePanel, StarterPresetMetadata, ToolMetadata,
};
use eframe::egui::{self, RichText};
use egui_plot::{Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, PlotUi, Points};

pub(super) fn sample_landscape_contours(kind: NonlinearLandscapeKind) -> Vec<Vec<[f64; 2]>> {
    let n = 44usize;
    let (x_min, x_max, y_min, y_max) = (-2.2, 2.2, -2.2, 2.2);
    let mut vals = vec![vec![0.0; n]; n];
    let mut g = [0.0; 2];
    for (iy, row) in vals.iter_mut().enumerate() {
        let y = y_min + (y_max - y_min) * (iy as f64) / ((n - 1) as f64);
        for (ix, slot) in row.iter_mut().enumerate() {
            let x = x_min + (x_max - x_min) * (ix as f64) / ((n - 1) as f64);
            *slot = kind.eval_and_grad(&[x, y], &mut g);
        }
    }
    let levels = [0.25, 0.8, 2.0, 5.0, 12.0, 28.0];
    let mut segments = Vec::new();
    for lvl in levels {
        collect_marching_segments(&vals, [x_min, x_max, y_min, y_max], lvl, &mut segments);
    }
    segments
}

fn collect_marching_segments(
    vals: &[Vec<f64>],
    bounds: [f64; 4],
    lvl: f64,
    out: &mut Vec<Vec<[f64; 2]>>,
) {
    let n = vals.len();
    let [x0, x1, y0, y1] = bounds;
    let dx = (x1 - x0) / ((n - 1) as f64);
    let dy = (y1 - y0) / ((n - 1) as f64);
    for iy in 0..(n - 1) {
        let py = y0 + (iy as f64) * dy;
        for ix in 0..(n - 1) {
            let px = x0 + (ix as f64) * dx;
            let corners = [
                ([px, py], vals[iy][ix] - lvl),
                ([px + dx, py], vals[iy][ix + 1] - lvl),
                ([px + dx, py + dy], vals[iy + 1][ix + 1] - lvl),
                ([px, py + dy], vals[iy + 1][ix] - lvl),
            ];
            let mut hits = Vec::with_capacity(4);
            for k in 0..4 {
                let (pa, va) = corners[k];
                let (pb, vb) = corners[(k + 1) % 4];
                if (va <= 0.0) != (vb <= 0.0) && (va - vb).abs() > 1e-12 {
                    let t = (va / (va - vb)).clamp(0.0, 1.0);
                    hits.push([pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])]);
                }
            }
            if hits.len() >= 2 {
                out.push(vec![hits[0], hits[1]]);
            }
        }
    }
}

impl ConstrainedContourTool {
    pub(super) fn render_nonlinear_inside(&mut self, parent_ui: &mut egui::Ui) {
        let mut changed = false;
        let panel_id = scoped_panel_id(parent_ui, "constrained_nonlinear_controls");
        PaneSidePanel::left(panel_id)
            .default_width(315.0)
            .show_inside(parent_ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    render_tool_header(ui, "Constrained Nonlinear Workbench");
                    changed |= self.render_nonlinear_controls(ui);
                    ui.separator();
                    self.render_nonlinear_readouts(ui);
                });
            });
        if changed {
            self.recompute();
        }
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.render_nonlinear_plot(ui);
        });
    }

    fn render_nonlinear_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        egui::ComboBox::from_label("Solver")
            .selected_text(self.state.solver.label())
            .show_ui(ui, |ui| {
                for s in ConstrainedSolverKind::ALL {
                    changed |= ui
                        .selectable_value(&mut self.state.solver, s, s.label())
                        .changed();
                }
            });
        egui::ComboBox::from_label("Objective")
            .selected_text(self.state.landscape.label())
            .show_ui(ui, |ui| {
                for l in NonlinearLandscapeKind::ALL {
                    changed |= ui
                        .selectable_value(&mut self.state.landscape, l, l.label())
                        .changed();
                }
            });
        changed |= ui
            .add(egui::Slider::new(&mut self.state.start_x1, -2.0..=2.0).text("Start x₁,₀"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.start_x2, -2.0..=2.0).text("Start x₂,₀"))
            .changed();
        ui.separator();
        changed |= self.render_box_and_manifold_controls(ui);
        changed
    }

    fn render_box_and_manifold_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Box Bounds & Smooth Constraints");
        let [b0, b1, b2, b3] = &mut self.state.box_bounds;
        let c0 = ui
            .add(egui::Slider::new(b0, -2.2..=1.5).text("x₁ min"))
            .changed();
        let c1 = ui
            .add(egui::Slider::new(b1, -1.5..=2.2).text("x₁ max"))
            .changed();
        enforce_ordered_drag_range(b0, b1, -2.5, 2.5, 0.3, c0, c1);
        let c2 = ui
            .add(egui::Slider::new(b2, -2.2..=1.5).text("x₂ min"))
            .changed();
        let c3 = ui
            .add(egui::Slider::new(b3, -1.5..=2.2).text("x₂ max"))
            .changed();
        enforce_ordered_drag_range(b2, b3, -2.5, 2.5, 0.3, c2, c3);
        changed |= c0 || c1 || c2 || c3;

        changed |= ui
            .checkbox(
                &mut self.state.enable_disk,
                "Disk Inequality x₁² + x₂² ≤ r²",
            )
            .changed();
        if self.state.enable_disk {
            changed |= ui
                .add(egui::Slider::new(&mut self.state.disk_radius, 0.35..=2.2).text("Radius r"))
                .changed();
        }
        changed |= ui
            .checkbox(&mut self.state.enable_eq_line, "Equality Line x₁ + x₂ = s")
            .changed();
        if self.state.enable_eq_line {
            changed |= ui
                .add(egui::Slider::new(&mut self.state.eq_sum, -2.0..=2.0).text("Sum s"))
                .changed();
        }
        changed
    }

    fn render_nonlinear_readouts(&self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let m = &self.metrics;
        let col = if m.converged { p.success } else { p.warning };
        let status = if m.converged {
            "CONVERGED"
        } else {
            "ITERATION CAP"
        };
        ui.horizontal_wrapped(|ui| {
            ui.label("Status:");
            ui.label(RichText::new(status).strong().color(col));
            ui.label(format!("({} steps)", m.iterations));
        });
        ui.label(format!(
            "Optimum x* = [{:.4}, {:.4}]",
            m.x_opt[0], m.x_opt[1]
        ));
        ui.label(format!("Objective f(x*) = {:.5}", m.objective));
        ui.label(format!(
            "Max Constraint Violation = {:.2e}",
            m.max_violation
        ));
        if m.stationarity > 0.0 {
            let grad_job = plot_workbench::parse_prose_with_inline_math(
                &format!("Projected Grad ‖g_P‖∞ = {:.2e}", m.stationarity),
                egui::TextStyle::Body,
                ui,
                ui.visuals().text_color(),
            );
            ui.label(grad_job);
        }
        if let Some(mu) = m.disk_multiplier {
            let mu_job = plot_workbench::parse_prose_with_inline_math(
                &format!("  μ_disk* = {mu:+.4}"),
                egui::TextStyle::Monospace,
                ui,
                ui.visuals().text_color(),
            );
            ui.label(mu_job);
        }
        if let Some(lam) = m.eq_multiplier {
            let lam_job = plot_workbench::parse_prose_with_inline_math(
                &format!("  λ_eq*   = {lam:+.4}"),
                egui::TextStyle::Monospace,
                ui,
                ui.visuals().text_color(),
            );
            ui.label(lam_job);
        }
    }

    fn render_nonlinear_plot(&mut self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let resp = Plot::new(scoped_panel_id(ui, "constrained_nonlinear_plot"))
            .legend(Legend::default())
            .data_aspect(1.0)
            .x_axis_label("x₁")
            .y_axis_label("x₂")
            .show(ui, |plot_ui| {
                self.draw_nonlinear_overlays(plot_ui, &p);
                self.callouts.render_on_plot(plot_ui);
            })
            .response;
        let desc = format!(
            "{} on {} -> x*=[{:.3}, {:.3}], f={:.4}",
            self.state.solver.label(),
            self.state.landscape.label(),
            self.metrics.x_opt[0],
            self.metrics.x_opt[1],
            self.metrics.objective
        );
        register_canvas_accessibility(
            ui,
            &resp,
            crate::accessibility::CanvasSemanticRole::GraphicsDocument,
            "Constrained nonlinear optimization contour and barrier canvas",
            Some(&desc),
        );
    }

    fn draw_nonlinear_overlays(&self, plot_ui: &mut PlotUi<'_>, p: &SemanticPalette) {
        for (idx, seg) in self.contours.iter().enumerate() {
            let name = if idx == 0 { "Objective Contours" } else { "" };
            plot_ui.line(
                Line::new(name, PlotPoints::from(seg.clone()))
                    .color(p.muted_text)
                    .width(1.2_f32),
            );
        }
        let [lx, ux, ly, uy] = self.state.box_bounds;
        let box_loop = vec![[lx, ly], [ux, ly], [ux, uy], [lx, uy], [lx, ly]];
        plot_ui.line(
            Line::new("Box Bounds [l, u]", PlotPoints::from(box_loop))
                .color(p.error)
                .style(LineStyle::Dashed { length: 7.0_f32 })
                .width(2.2_f32),
        );
        self.draw_nonlinear_constraints_and_points(plot_ui, p);
    }

    fn draw_nonlinear_constraints_and_points(&self, plot_ui: &mut PlotUi<'_>, p: &SemanticPalette) {
        if self.state.enable_disk {
            let r = self.state.disk_radius;
            let circle: Vec<[f64; 2]> = (0..=72)
                .map(|k| {
                    let th = std::f64::consts::TAU * (k as f64) / 72.0;
                    [r * th.cos(), r * th.sin()]
                })
                .collect();
            plot_ui.line(
                Line::new("Disk Inequality x₁²+x₂² ≤ r²", PlotPoints::from(circle))
                    .color(p.info)
                    .width(2.4_f32),
            );
        }
        if self.state.enable_eq_line {
            if let Some([p0, p1]) =
                clip_line_to_box(1.0, 1.0, self.state.eq_sum, [-2.3, 2.3, -2.3, 2.3])
            {
                plot_ui.line(
                    Line::new("Equality x₁ + x₂ = s", PlotPoints::from(vec![p0, p1]))
                        .color(p.warning)
                        .width(2.4_f32),
                );
            }
        }
        let x_start = [self.state.start_x1, self.state.start_x2];
        plot_ui.line(
            Line::new(
                "Solver Displacement",
                PlotPoints::from(vec![x_start, self.metrics.x_opt]),
            )
            .color(p.accent)
            .width(2.2_f32),
        );
        plot_ui.points(
            Points::new("Initial Guess x₀", vec![x_start])
                .color(p.warning)
                .shape(MarkerShape::Circle)
                .radius(6.0_f32),
        );
        plot_ui.points(
            Points::new("Converged Optimum x*", vec![self.metrics.x_opt])
                .color(p.success)
                .shape(MarkerShape::Diamond)
                .radius(7.5_f32),
        );
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for ConstrainedContourTool {
    fn theory_description(&self) -> String {
        "Constrained nonlinear optimization compares bound-constrained `L-BFGS-B` and `ProjectedGradient` against `AugmentedLagrangian` ($\\mathcal{L}_\\rho(x,\\lambda,\\mu) = f(x) + \\lambda^\\top h(x) + \\frac{\\rho}{2}\\|h(x)\\|_2^2 + \\frac{1}{2\\rho}\\|\\max(0, \\mu + \\rho g(x))\\|_2^2$) and derivative-free `NelderMead` simplex reflections.".into()
    }
    fn phonetic_description(&self) -> String {
        "Constrained nonlinear optimization workbench with L B F G S B, projected gradient, augmented Lagrangian, and Nelder Mead".into()
    }
    fn theory_citation(&self) -> String {
        "Byrd et al. (1995), SIAM J. Sci. Comput. 16(5), DOI: 10.1137/0916069; Birgin & Martinez (2014), Practical Augmented Lagrangian Methods, DOI: 10.1137/1.9781611973365".into()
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
        std::collections::HashMap::from([(
            "disk_radius".to_string(),
            ParameterConstraint {
                min: 0.35,
                max: 2.2,
                step: 0.05,
            },
        )])
    }
}

pub const PRESET_ROSENBROCK_DISK: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Constrained Rosenbrock Unit Disk (Augmented Lagrangian)",
    "domain": "optimization",
    "timestamp": "2026-12-01T00:00:00Z"
  },
  "config": {
    "start_x1": -1.1,
    "start_x2": 0.9,
    "solver": "AugmentedLagrangian",
    "landscape": "Rosenbrock",
    "box_bounds": [-1.8, 1.8, -1.8, 1.8],
    "enable_disk": true,
    "disk_radius": 1.0,
    "enable_eq_line": false,
    "eq_sum": 1.0
  }
}"#;

pub const PRESET_HIMMELBLAU_LBFGSB: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Box-Constrained Himmelblau Basin (L-BFGS-B)",
    "domain": "optimization",
    "timestamp": "2026-12-01T00:00:00Z"
  },
  "config": {
    "start_x1": -0.8,
    "start_x2": -0.7,
    "solver": "LbfgsB",
    "landscape": "Himmelblau",
    "box_bounds": [-1.4, 1.0, -1.4, 1.0],
    "enable_disk": false,
    "disk_radius": 1.4,
    "enable_eq_line": false,
    "eq_sum": 0.5
  }
}"#;

inventory::submit! {
    ToolMetadata {
        id: "ConstrainedContourTool",
        display_name: "Constrained Nonlinear Workbench",
        domain: "optimization",
        tags: &["lbfgsb", "augmented_lagrangian", "projected_gradient", "nelder_mead"],
        legacy_aliases: &[],
        module_tokens: &["pure_math"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(ConstrainedContourTool::default()),
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "constrained_rosenbrock_disk_starter",
        title: "Constrained Rosenbrock Unit Disk (Augmented Lagrangian)",
        description: "Minimizes Rosenbrock's curved valley inside x₁² + x₂² ≤ 1 via safeguarded Augmented Lagrangian multipliers.",
        category: "Optimization",
        icon: "🧭",
        domain: "optimization",
        tool_name: Some("ConstrainedContourTool"),
        preset_generator: || PRESET_ROSENBROCK_DISK,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "constrained_lbfgsb_box_starter",
        title: "Box-Constrained Himmelblau Basin (L-BFGS-B)",
        description: "Demonstrates active bound masking in L-BFGS-B when unconstrained quartic minima lie outside [l, u].",
        category: "Optimization",
        icon: "📦",
        domain: "optimization",
        tool_name: Some("ConstrainedContourTool"),
        preset_generator: || PRESET_HIMMELBLAU_LBFGSB,
    }
}
