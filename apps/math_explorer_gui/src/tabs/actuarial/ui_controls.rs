#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::state::{ActuarialState, ActuarialView};
use super::ActuarialWorkbenchTool;
use crate::accessibility::AccessibleHoverText;
use eframe::egui;

impl ActuarialWorkbenchTool {
    pub(super) fn show_controls_panel(&mut self, ui: &mut egui::Ui) {
        let scroll = egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Actuarial Science");
            ui.label("SOA SULT life reserves, Panjer/ruin, Mack IBNR & Solvency II EVT.");
            ui.separator();

            let mut dirty = self.show_view_selector(ui);
            ui.separator();
            self.show_io_controls(ui);
            ui.separator();

            dirty |= match self.state.view {
                ActuarialView::LifeAndThiele => self.show_life_controls(ui),
                ActuarialView::PanjerAndRuin => self.show_ruin_controls(ui),
                ActuarialView::ChainLadderCredibility => self.show_reserving_controls(ui),
                ActuarialView::GpdAndTailCopulas => self.show_evt_controls(ui),
            };
            if dirty {
                self.recalculate();
            }
        });
        crate::accessibility::register_scroll_area_a11y(
            ui.ctx(),
            scroll.id,
            "Actuarial controls",
            true,
            false,
        );
    }

    fn show_view_selector(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Actuarial Workbench Lens");
        ui.horizontal_wrapped(|ui| {
            for mode in ActuarialView::ALL {
                changed |= ui
                    .selectable_value(&mut self.state.view, mode, mode.label())
                    .accessible_hover_text("Switch active actuarial model view")
                    .changed();
            }
        });
        changed
    }

    fn show_io_controls(&mut self, ui: &mut egui::Ui) {
        self.poll_triangle_import();
        if self.triangle_import_rx.is_pending() {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(100));
        }
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        ui.strong("Audit Export & Triangle I/O");
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("📂 Import Triangle")
                .accessible_hover_text(
                    "Import a custom CSV or JSON cumulative loss triangle (up to 2 MiB)",
                )
                .clicked()
            {
                self.trigger_triangle_import();
            }
            if ui
                .button("📋 Copy CSV")
                .accessible_hover_text("Copy formula-safe actuarial audit summary as CSV")
                .clicked()
            {
                let csv = super::io::format_actuarial_csv(&self.state, &self.cache);
                ui.ctx().copy_text(csv);
                self.status_msg = Some(("Copied CSV audit summary to clipboard".into(), false));
            }
            if ui
                .button("📋 Copy JSON")
                .accessible_hover_text("Copy structured actuarial audit summary as JSON")
                .clicked()
            {
                let json = super::io::format_actuarial_json(&self.state, &self.cache);
                ui.ctx().copy_text(json);
                self.status_msg = Some(("Copied JSON audit summary to clipboard".into(), false));
            }
            if ui
                .button("↺ SULT Defaults")
                .accessible_hover_text("Reset all actuarial parameters to SOA SULT benchmarks")
                .clicked()
            {
                self.state = ActuarialState::default();
                self.custom_triangle = None;
                self.recalculate();
                self.status_msg = Some(("Reset to canonical actuarial benchmarks".into(), false));
            }
        });
        if let Some((ref msg, is_err)) = self.status_msg {
            ui.colored_label(if is_err { palette.error } else { palette.info }, msg);
        }
    }

    fn show_life_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Gompertz-Makeham & Thiele ODE");
        egui::Grid::new("act_life_grid")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                ui.label("Issue Age x:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.issue_age, 18..=75).text("x"))
                    .changed();
                ui.end_row();
                ui.label("Duration t (yrs):");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.duration, 1..=50).text("t"))
                    .changed();
                ui.end_row();
                let face_lbl = ui.label("Face Benefit ($):");
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut self.state.face_benefit)
                            .speed(10_000.0)
                            .range(10_000.0..=10_000_000.0),
                    )
                    .labelled_by(face_lbl.id)
                    .changed();
                ui.end_row();
                ui.label("Interest Rate i:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.interest_rate, 0.005..=0.12).text("i"))
                    .changed();
                ui.end_row();
                ui.label("Makeham A / B:");
                ui.horizontal(|ui| {
                    changed |= crate::accessibility::attach_accessible_label(
                        ui.add(
                            egui::DragValue::new(&mut self.state.gm_a)
                                .speed(1e-5)
                                .range(0.0..=0.01),
                        ),
                        "Makeham A",
                    )
                    .changed();
                    changed |= crate::accessibility::attach_accessible_label(
                        ui.add(
                            egui::DragValue::new(&mut self.state.gm_b)
                                .speed(1e-7)
                                .range(1e-7..=1e-3),
                        ),
                        "Makeham B",
                    )
                    .changed();
                });
                ui.end_row();
                ui.label("Gompertz c:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.gm_c, 1.05..=1.20).text("c"))
                    .changed();
                ui.end_row();
            });
        changed
    }

    fn show_ruin_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Panjer (a,b,0) & Pareto Ruin");
        egui::Grid::new("act_ruin_grid")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                ui.label("Pareto Shape α:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.pareto_alpha, 1.5..=8.0).text("α"))
                    .changed();
                ui.end_row();
                ui.label("Pareto Scale:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.pareto_scale, 0.5..=10.0).text("Scale"))
                    .changed();
                ui.end_row();
                ui.label("Safety Loading θ:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.safety_loading, 0.05..=1.0).text("θ"))
                    .changed();
                ui.end_row();
                ui.label("Initial Surplus u:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.initial_surplus, 5.0..=150.0).text("u"))
                    .changed();
                ui.end_row();
                ui.label("Poisson λ:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.poisson_lambda, 0.5..=10.0).text("λ"))
                    .changed();
                ui.end_row();
            });
        changed
    }

    fn show_reserving_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Chain-Ladder & Bühlmann-Straub");
        egui::Grid::new("act_res_grid")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                ui.label("Triangle Scale:");
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.state.triangle_scale, 0.25..=10.0)
                            .text("Scale"),
                    )
                    .changed();
                ui.end_row();
                ui.label("Class Exposure w:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.cred_exposure, 1.0..=200.0).text("w"))
                    .changed();
                ui.end_row();
                let cm_lbl = ui.label("Class Mean Ȳ ($):");
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut self.state.cred_class_mean)
                            .speed(25.0)
                            .range(100.0..=25_000.0),
                    )
                    .labelled_by(cm_lbl.id)
                    .changed();
                ui.end_row();
                let coll_lbl = ui.label("Collective μ ($):");
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut self.state.cred_collective_mean)
                            .speed(25.0)
                            .range(100.0..=25_000.0),
                    )
                    .labelled_by(coll_lbl.id)
                    .changed();
                ui.end_row();
                ui.label("Bühlmann k = v/a:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.cred_k, 1.0..=500.0).text("k"))
                    .changed();
                ui.end_row();
            });
        changed
    }

    fn show_evt_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Solvency II GPD & Tail Copulas");
        egui::Grid::new("act_evt_grid")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                ui.label("GPD Threshold u ($M):");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.gpd_threshold, 1.0..=50.0).text("u"))
                    .changed();
                ui.end_row();
                ui.label("GPD Shape ξ:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.gpd_xi, -0.2..=0.6).text("ξ"))
                    .changed();
                ui.end_row();
                ui.label("GPD Scale β ($M):");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.gpd_beta, 0.5..=25.0).text("β"))
                    .changed();
                ui.end_row();
                ui.label("Copula Corr ρ:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.copula_rho, 0.05..=0.90).text("ρ"))
                    .changed();
                ui.end_row();
                ui.label("Lines d / Quantile q:");
                ui.horizontal(|ui| {
                    changed |= crate::accessibility::attach_accessible_label(
                        ui.add(egui::DragValue::new(&mut self.state.copula_dim).range(2..=12)),
                        "Copula Lines d",
                    )
                    .changed();
                    changed |= crate::accessibility::attach_accessible_label(
                        ui.add(
                            egui::DragValue::new(&mut self.state.copula_q)
                                .speed(0.001)
                                .range(0.001..=0.10),
                        ),
                        "Copula Quantile q",
                    )
                    .changed();
                });
                ui.end_row();
            });
        changed
    }
}
