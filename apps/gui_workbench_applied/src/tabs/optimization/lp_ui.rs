//! UI controls, `egui_plot` polytope & Simplex pivot-path rendering, `TheoryDescribable`,
//! and starter presets for [`super::lp_tool::LpSimplexTool`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:pure_math]

use super::clip_line_to_box;
use super::lp_tool::{decode_sense, LpSimplexState, LpSimplexTool};
use super::render_tool_header;
use crate::accessibility::register_canvas_accessibility;
use crate::app::SemanticPalette;
use crate::framework::{scoped_panel_id, PaneSidePanel, StarterPresetMetadata, ToolMetadata};
use eframe::egui::{self, Color32, RichText, Stroke};
use egui_plot::{
    Legend, Line, LineStyle, MarkerShape, Plot, PlotPoint, PlotPoints, Points, Polygon,
};
use oxidizemath::pure_math::analysis::optimization::LpStatus;

impl LpSimplexTool {
    pub(super) fn render_lp_inside(&mut self, parent_ui: &mut egui::Ui) {
        let mut changed = false;
        let panel_id = scoped_panel_id(parent_ui, "lp_simplex_controls");
        PaneSidePanel::left(panel_id)
            .default_width(315.0)
            .show_inside(parent_ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    render_tool_header(ui, "Linear Programming (Simplex)");
                    changed |= self.render_lp_controls(ui);
                    ui.separator();
                    self.render_lp_readouts(ui);
                });
            });
        if changed {
            self.recompute();
        }
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.render_lp_plot(ui);
        });
    }

    fn render_lp_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label("Direction:");
            if ui
                .selectable_label(self.state.maximize, "Maximize")
                .clicked()
            {
                self.state.maximize = true;
                changed = true;
            }
            if ui
                .selectable_label(!self.state.maximize, "Minimize")
                .clicked()
            {
                self.state.maximize = false;
                changed = true;
            }
        });
        changed |= ui
            .add(egui::Slider::new(&mut self.state.obj_c1, -12.0..=12.0).text("Objective c₁"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.obj_c2, -12.0..=12.0).text("Objective c₂"))
            .changed();
        ui.separator();
        changed |=
            render_constraint_row_editor(ui, "C1", &mut self.state.c1, &mut self.state.sense1);
        changed |=
            render_constraint_row_editor(ui, "C2", &mut self.state.c2, &mut self.state.sense2);
        changed |= ui
            .checkbox(&mut self.state.enable_c3, "Enable Constraint C3")
            .changed();
        if self.state.enable_c3 {
            changed |=
                render_constraint_row_editor(ui, "C3", &mut self.state.c3, &mut self.state.sense3);
        }
        ui.separator();
        changed |= self.render_lp_quick_presets(ui);
        changed
    }

    fn render_lp_quick_presets(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            if ui.button("Wyndor Glass (Optimal)").clicked() {
                self.state = LpSimplexState::default();
                changed = true;
            }
            if ui.button("Infeasible Set").clicked() {
                self.state = LpSimplexState {
                    sense1: 1,
                    c1: [1.0, 1.0, 10.0],
                    c2: [1.0, 1.0, 4.0],
                    sense2: 0,
                    enable_c3: false,
                    ..LpSimplexState::default()
                };
                changed = true;
            }
            if ui.button("Unbounded Cone").clicked() {
                self.state = LpSimplexState {
                    maximize: true,
                    obj_c1: 2.0,
                    obj_c2: 3.0,
                    c1: [-1.0, 1.0, 3.0],
                    sense1: 0,
                    c2: [1.0, -2.0, 2.0],
                    sense2: 0,
                    enable_c3: false,
                    ..LpSimplexState::default()
                };
                changed = true;
            }
        });
        changed
    }

    fn render_lp_readouts(&self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let m = &self.metrics;
        let (badge, col) = match m.status {
            LpStatus::Optimal => ("OPTIMAL (Phase II)", p.success),
            LpStatus::Infeasible => ("INFEASIBLE (Phase I > 0)", p.error),
            LpStatus::Unbounded => ("UNBOUNDED RAY", p.warning),
        };
        ui.horizontal_wrapped(|ui| {
            ui.label("Status:");
            ui.label(RichText::new(badge).strong().color(col));
        });
        ui.label(format!("Simplex Pivots (Bland's Rule): {}", m.iterations));
        if m.status == LpStatus::Optimal {
            ui.label(format!(
                "Primal Optimum x* = [{:.4}, {:.4}]",
                m.primal[0], m.primal[1]
            ));
            ui.label(format!("Optimal Objective z* = {:.4}", m.objective));
            let active_txt = if m.active_rows.is_empty() {
                "x >= 0 only".to_owned()
            } else {
                format!("C{:?}", m.active_rows)
            };
            ui.label(format!("Binding Constraints: {active_txt}"));
            ui.separator();
            let dual_job = plot_workbench::parse_prose_with_inline_math(
                "Dual Shadow Prices (∂z*/∂b_i):",
                egui::TextStyle::Body,
                ui,
                ui.visuals().strong_text_color(),
            );
            ui.label(dual_job);
            for (idx, &y) in m.shadow_prices.iter().enumerate() {
                let y_job = plot_workbench::parse_prose_with_inline_math(
                    &format!("  y_{} = {:+.4}", idx + 1, y),
                    egui::TextStyle::Monospace,
                    ui,
                    ui.visuals().text_color(),
                );
                ui.label(y_job);
            }
        }
    }

    fn render_lp_plot(&mut self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let rows = self.active_constraint_rows();
        let view_box = [-0.5, 13.0, -0.5, 13.0];

        let resp = Plot::new(scoped_panel_id(ui, "lp_simplex_plot"))
            .legend(Legend::default())
            .data_aspect(1.0)
            .x_axis_label("Decision Variable x₁ ≥ 0")
            .y_axis_label("Decision Variable x₂ ≥ 0")
            .show(ui, |plot_ui| {
                self.draw_lp_polytope_and_constraints(plot_ui, &p, &rows, view_box);
                self.draw_lp_pivots_and_optimum(plot_ui, &p, view_box);
                self.callouts.render_on_plot(plot_ui);
            })
            .response;

        let m = &self.metrics;
        let a11y_desc = format!(
            "Simplex LP status {:?}, x*=[{:.2}, {:.2}], z*={:.2}, {} pivots",
            m.status, m.primal[0], m.primal[1], m.objective, m.iterations
        );
        register_canvas_accessibility(
            ui,
            &resp,
            crate::accessibility::CanvasSemanticRole::GraphicsDocument,
            "Linear programming feasible polytope and Simplex pivot trajectory",
            Some(&a11y_desc),
        );
    }

    fn draw_lp_polytope_and_constraints(
        &self,
        plot_ui: &mut egui_plot::PlotUi<'_>,
        p: &SemanticPalette,
        rows: &[(
            [f64; 3],
            oxidizemath::pure_math::analysis::optimization::LpConstraintSense,
            usize,
        )],
        view_box: [f64; 4],
    ) {
        use oxidizemath::pure_math::analysis::optimization::LpConstraintSense;
        let m = &self.metrics;
        if m.feasible_polygon.len() >= 3 {
            let poly_pts: Vec<PlotPoint> = m
                .feasible_polygon
                .iter()
                .map(|&[x, y]| PlotPoint::new(x, y))
                .collect();
            let fill =
                Color32::from_rgba_unmultiplied(p.success.r(), p.success.g(), p.success.b(), 45);
            plot_ui.polygon(
                Polygon::new("Feasible Polytope", std::sync::Arc::new(poly_pts))
                    .fill_color(fill)
                    .stroke(Stroke::new(1.8_f32, p.success)),
            );
        }
        for (idx, &(r, sense, id)) in rows.iter().enumerate() {
            if let Some([p0, p1]) = clip_line_to_box(r[0], r[1], r[2], view_box) {
                let is_active = m.active_rows.contains(&id);
                let sense_sym = match sense {
                    LpConstraintSense::LessEqual => "≤",
                    LpConstraintSense::GreaterEqual => "≥",
                    LpConstraintSense::Equal => "=",
                };
                let label = format!(
                    "C{id}: {:.1}x₁ + {:.1}x₂ {sense_sym} {:.1}",
                    r[0], r[1], r[2]
                );
                plot_ui.line(
                    Line::new(label, PlotPoints::from(vec![p0, p1]))
                        .color(p.series_color(idx))
                        .width(if is_active { 2.8_f32 } else { 1.6_f32 }),
                );
            }
        }
    }

    fn draw_lp_pivots_and_optimum(
        &self,
        plot_ui: &mut egui_plot::PlotUi<'_>,
        p: &SemanticPalette,
        view_box: [f64; 4],
    ) {
        let m = &self.metrics;
        if !m.pivot_path.is_empty() {
            plot_ui.line(
                Line::new("Simplex Pivot Path", PlotPoints::from(m.pivot_path.clone()))
                    .color(p.warning)
                    .width(2.6_f32),
            );
            plot_ui.points(
                Points::new("Visited Vertices", m.pivot_path.clone())
                    .color(p.warning)
                    .shape(MarkerShape::Circle)
                    .radius(5.0_f32),
            );
        }
        if m.status == LpStatus::Optimal {
            let z_opt = self.state.obj_c1 * m.primal[0] + self.state.obj_c2 * m.primal[1];
            if let Some([q0, q1]) =
                clip_line_to_box(self.state.obj_c1, self.state.obj_c2, z_opt, view_box)
            {
                plot_ui.line(
                    Line::new(
                        "Optimal Iso-Profit c'x = z*",
                        PlotPoints::from(vec![q0, q1]),
                    )
                    .color(p.accent)
                    .style(LineStyle::Dashed { length: 7.0_f32 })
                    .width(2.0_f32),
                );
            }
            plot_ui.points(
                Points::new("Optimal Vertex x*", vec![m.primal])
                    .color(p.accent)
                    .shape(MarkerShape::Diamond)
                    .radius(7.5_f32),
            );
        }
    }
}

fn render_constraint_row_editor(
    ui: &mut egui::Ui,
    tag: &str,
    row: &mut [f64; 3],
    sense_code: &mut u8,
) -> bool {
    let mut changed = false;
    ui.group(|ui| {
        ui.horizontal(|ui| {
            ui.strong(format!("{tag}:"));
            for (code, sym) in [(0u8, "≤"), (1u8, "≥"), (2u8, "=")] {
                if ui.selectable_label(*sense_code == code, sym).clicked() {
                    *sense_code = code;
                    changed = true;
                }
            }
            ui.small(format!("{:?}", decode_sense(*sense_code)));
        });
        changed |= ui
            .add(egui::Slider::new(&mut row[0], -6.0..=6.0).text(format!("{tag} a₁")))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut row[1], -6.0..=6.0).text(format!("{tag} a₂")))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut row[2], -4.0..=28.0).text(format!("{tag} b")))
            .changed();
    });
    changed
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for LpSimplexTool {
    fn theory_description(&self) -> String {
        "Two-Phase Revised Simplex with Bland's anti-cycling rule solves $\\min / \\max \\mathbf{c}^\\top \\mathbf{x}$ subject to $A\\mathbf{x} (\\le, =, \\ge) \\mathbf{b}, \\mathbf{x} \\ge \\mathbf{0}$, certifying `Optimal` vertices with dual shadow prices $\\mathbf{y}^* = B^{-\\top}\\mathbf{c}_B$, `Infeasible` sets via Phase I artificial variables, and `Unbounded` recession rays.".into()
    }
    fn phonetic_description(&self) -> String {
        "Two phase Simplex linear programming solver with Bland anti cycling rule and dual shadow prices".into()
    }
    fn theory_citation(&self) -> String {
        "Dantzig (1963), Linear Programming and Extensions, DOI: 10.1515/9781400884179; Bland (1977), Math. Oper. Res. 2(2), 103-107, DOI: 10.1287/moor.2.2.103".into()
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
                "obj_c1".to_string(),
                ParameterConstraint {
                    min: -12.0,
                    max: 12.0,
                    step: 0.25,
                },
            ),
            (
                "obj_c2".to_string(),
                ParameterConstraint {
                    min: -12.0,
                    max: 12.0,
                    step: 0.25,
                },
            ),
        ])
    }
}

pub const PRESET_LP_WYNDOR: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Wyndor Resource Allocation & Shadow Prices",
    "domain": "optimization",
    "timestamp": "2026-12-01T00:00:00Z"
  },
  "config": {
    "obj_c1": 3.0,
    "obj_c2": 5.0,
    "maximize": true,
    "c1": [1.0, 0.0, 4.0],
    "sense1": 0,
    "c2": [0.0, 2.0, 12.0],
    "sense2": 0,
    "c3": [3.0, 2.0, 18.0],
    "sense3": 0,
    "enable_c3": true
  }
}"#;

pub const PRESET_LP_TIGHT_VERTEX: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Three-Edge Simplex Vertex & Equality Floor",
    "domain": "optimization",
    "timestamp": "2026-12-01T00:00:00Z"
  },
  "config": {
    "obj_c1": 4.0,
    "obj_c2": 3.5,
    "maximize": true,
    "c1": [2.0, 1.0, 14.0],
    "sense1": 0,
    "c2": [1.0, 2.0, 13.0],
    "sense2": 0,
    "c3": [1.0, 1.0, 3.0],
    "sense3": 1,
    "enable_c3": true
  }
}"#;

inventory::submit! {
    ToolMetadata {
        id: "LpSimplexTool",
        display_name: "Linear Programming (Simplex)",
        domain: "optimization",
        tags: &["linear_programming", "simplex", "duality", "shadow_prices"],
        legacy_aliases: &[],
        module_tokens: &["pure_math"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(LpSimplexTool::default()),
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "lp_resource_allocation_starter",
        title: "Wyndor Resource Allocation & Shadow Prices",
        description: "Two-phase Simplex vertex walk on 3 plant capacity constraints with dual marginal shadow prices.",
        category: "Optimization",
        icon: "📐",
        domain: "optimization",
        tool_name: Some("LpSimplexTool"),
        preset_generator: || PRESET_LP_WYNDOR,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "lp_tight_corner_starter",
        title: "Mixed-Sense Polytope (Phase I + Phase II)",
        description: "Combines a >= minimum production floor with <= capacity walls, requiring Phase I artificial variables.",
        category: "Optimization",
        icon: "🔺",
        domain: "optimization",
        tool_name: Some("LpSimplexTool"),
        preset_generator: || PRESET_LP_TIGHT_VERTEX,
    }
}
