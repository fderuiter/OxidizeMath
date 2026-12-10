//! UI controls, objective-space Pareto frontier plotting, `TheoryDescribable`, and
//! starter preset for [`super::pareto_tool::ParetoWorkbenchTool`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:pure_math]

use super::pareto_tool::{ParetoBenchmarkKind, ParetoWorkbenchTool};
use super::render_tool_header;
use crate::accessibility::register_canvas_accessibility;
use crate::app::SemanticPalette;
use crate::framework::{scoped_panel_id, PaneSidePanel, StarterPresetMetadata, ToolMetadata};
use eframe::egui::{self, RichText};
use egui_plot::{Legend, Line, MarkerShape, Plot, PlotPoints, PlotUi, Points};

impl ParetoWorkbenchTool {
    pub(super) fn render_pareto_inside(&mut self, parent_ui: &mut egui::Ui) {
        let mut changed = false;
        let panel_id = scoped_panel_id(parent_ui, "pareto_workbench_controls");
        PaneSidePanel::left(panel_id)
            .default_width(315.0)
            .show_inside(parent_ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    render_tool_header(ui, "Multi-Objective Pareto Frontier");
                    changed |= self.render_pareto_controls(ui);
                    ui.separator();
                    self.render_pareto_readouts(ui);
                });
            });
        if changed {
            self.recompute();
        }
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.render_pareto_plot(ui);
        });
    }

    fn render_pareto_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        egui::ComboBox::from_label("Benchmark")
            .selected_text(self.state.benchmark.label())
            .show_ui(ui, |ui| {
                for b in ParetoBenchmarkKind::ALL {
                    changed |= ui
                        .selectable_value(&mut self.state.benchmark, b, b.label())
                        .changed();
                }
            });
        changed |= ui
            .add(
                egui::Slider::new(&mut self.state.curvature_gamma, 0.3..=2.5)
                    .text("Concavity / Separation γ"),
            )
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.sweep_samples, 5..=25).text("Sweep Grid N"))
            .changed();
        let mut view_changed = false;
        view_changed |= ui
            .add(
                egui::Slider::new(&mut self.state.highlight_fraction, 0.0..=1.0)
                    .text("Inspect Trade-Off t"),
            )
            .changed();
        view_changed |= ui
            .checkbox(
                &mut self.state.show_candidate_cloud,
                "Show Dominated Cloud & Frontier",
            )
            .changed();
        if view_changed {
            self.revision = self.revision.wrapping_add(1);
        }
        changed
    }

    fn render_pareto_readouts(&self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        ui.colored_label(
            p.success,
            format!(
                "ε-Constraint Frontier: {} non-dominated solutions",
                self.epsilon_front.len()
            ),
        );
        ui.colored_label(
            p.warning,
            format!(
                "Weighted-Sum Sweep: {} distinct convex-hull solutions",
                self.weighted_front.len()
            ),
        );
        if self.state.benchmark == ParetoBenchmarkKind::NonConvexConcave
            && self.epsilon_front.len() > self.weighted_front.len()
        {
            ui.small(
                RichText::new(
                    "Note: On concave fronts, linear scalarization w₁f₁ + w₂f₂ collapses to extreme endpoints while ε-constraint recovers interior Pareto solutions.",
                )
                .italics(),
            );
        }
        if let Some(pt) = self.active_highlight_point() {
            ui.separator();
            ui.strong("Selected Trade-Off Operating Point:");
            ui.monospace(format!("  x* = [{:.4}, {:.4}]", pt.x[0], pt.x[1]));
            ui.monospace(format!(
                "  f(x*) = [{:.4}, {:.4}]",
                pt.objectives[0], pt.objectives[1]
            ));
        }
    }

    fn render_pareto_plot(&mut self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let resp = Plot::new(scoped_panel_id(ui, "pareto_frontier_plot"))
            .legend(Legend::default())
            .x_axis_label("Objective f₁(x) (minimize)")
            .y_axis_label("Objective f₂(x) (minimize)")
            .show(ui, |plot_ui| {
                self.draw_pareto_series(plot_ui, &p);
                self.callouts.render_on_plot(plot_ui);
            })
            .response;
        let summary = format!(
            "Pareto frontier ({}) — {} epsilon-constraint points vs {} weighted-sum points",
            self.state.benchmark.label(),
            self.epsilon_front.len(),
            self.weighted_front.len()
        );
        register_canvas_accessibility(
            ui,
            &resp,
            crate::accessibility::CanvasSemanticRole::GraphicsDocument,
            "Bi-objective Pareto frontier comparison canvas",
            Some(&summary),
        );
    }

    fn draw_pareto_series(&self, plot_ui: &mut PlotUi<'_>, p: &SemanticPalette) {
        if self.state.show_candidate_cloud {
            plot_ui.points(
                Points::new("Dominated Sample Cloud", self.cloud_all.clone())
                    .color(p.muted_text)
                    .radius(3.2_f32),
            );
            plot_ui.points(
                Points::new(
                    "Cloud Non-Dominated Frontier",
                    self.cloud_nondominated.clone(),
                )
                .color(p.info)
                .shape(MarkerShape::Square)
                .radius(4.8_f32),
            );
        }
        let eps_pts: Vec<[f64; 2]> = self
            .epsilon_front
            .iter()
            .map(|pt| [pt.objectives[0], pt.objectives[1]])
            .collect();
        plot_ui.line(
            Line::new(
                "ε-Constraint Pareto Curve",
                PlotPoints::from(eps_pts.clone()),
            )
            .color(p.success)
            .width(2.6_f32),
        );
        plot_ui.points(
            Points::new("ε-Constraint Samples", eps_pts)
                .color(p.success)
                .radius(4.8_f32),
        );
        let ws_pts: Vec<[f64; 2]> = self
            .weighted_front
            .iter()
            .map(|pt| [pt.objectives[0], pt.objectives[1]])
            .collect();
        plot_ui.points(
            Points::new("Weighted-Sum Solutions", ws_pts)
                .color(p.warning)
                .shape(MarkerShape::Cross)
                .radius(7.0_f32),
        );
        if let Some(sel) = self.active_highlight_point() {
            plot_ui.points(
                Points::new(
                    "Selected Trade-Off x*",
                    vec![[sel.objectives[0], sel.objectives[1]]],
                )
                .color(p.accent)
                .shape(MarkerShape::Diamond)
                .radius(8.0_f32),
            );
        }
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for ParetoWorkbenchTool {
    fn theory_description(&self) -> String {
        "Multi-objective Pareto analysis compares linear weighted-sum scalarization $\\min \\sum_i w_i f_i(x)$ (which supports only the convex hull of $\\mathcal{F}$) against $\\varepsilon$-constraint optimization $\\min f_1(x)$ s.t. $f_2(x) \\le \\varepsilon_k$ (which recovers non-convex Pareto-optimal trade-offs) and pairwise dominance filtering.".into()
    }
    fn phonetic_description(&self) -> String {
        "Multi objective Pareto frontier workbench comparing weighted sum scalarization and epsilon constraint sweeps".into()
    }
    fn theory_citation(&self) -> String {
        "Miettinen (1999), Nonlinear Multiobjective Optimization, DOI: 10.1007/978-1-4615-5563-6; Haimes, Lasdon & Wismer (1971), DOI: 10.1109/TSMC.1971.4308298".into()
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
            "curvature_gamma".to_string(),
            ParameterConstraint {
                min: 0.3,
                max: 2.5,
                step: 0.05,
            },
        )])
    }
}

pub const PRESET_PARETO_NONCONVEX: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Non-Convex Pareto Front: Weighted-Sum vs ε-Constraint",
    "domain": "optimization",
    "timestamp": "2026-12-01T00:00:00Z"
  },
  "config": {
    "curvature_gamma": 1.2,
    "benchmark": "NonConvexConcave",
    "sweep_samples": 15,
    "highlight_fraction": 0.5,
    "show_candidate_cloud": true
  }
}"#;

inventory::submit! {
    ToolMetadata {
        id: "ParetoWorkbenchTool",
        display_name: "Multi-Objective Pareto Frontier",
        domain: "optimization",
        tags: &["pareto", "multi_objective", "epsilon_constraint", "scalarization"],
        legacy_aliases: &[],
        module_tokens: &["pure_math"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(ParetoWorkbenchTool::default()),
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "pareto_nonconvex_frontier_starter",
        title: "Non-Convex Pareto Front: Weighted-Sum vs ε-Constraint",
        description: "Shows weighted-sum collapsing to extreme points on a concave front while ε-constraint sweeps recover the full frontier.",
        category: "Optimization",
        icon: "⚖",
        domain: "optimization",
        tool_name: Some("ParetoWorkbenchTool"),
        preset_generator: || PRESET_PARETO_NONCONVEX,
    }
}
