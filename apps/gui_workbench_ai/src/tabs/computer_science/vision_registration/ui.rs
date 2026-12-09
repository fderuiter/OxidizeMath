#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{VisionMode, VisionOutput, VisionRegistrationTool};
use crate::accessibility::labeled_controls::{labeled_bounded_drag_value, labeled_drag_value};
use crate::app::theme::ThemeMode;
use crate::app::SemanticPalette;
use eframe::egui;
use egui_plot::{Legend, Plot, PlotPoints, Points};

impl VisionRegistrationTool {
    pub(super) fn draw_controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Solver:");
            for (mode, label) in [
                (VisionMode::KabschUmeyama, "Kabsch-Umeyama"),
                (VisionMode::IcpPointToPlane, "ICP Point-to-Plane"),
                (VisionMode::PinholeDlt, "Pinhole DLT"),
                (VisionMode::HomographyRansac, "Homography RANSAC"),
                (VisionMode::Triangulation, "DLT Triangulation"),
            ] {
                if ui.selectable_label(self.mode == mode, label).clicked() {
                    self.mode = mode;
                }
            }
        });
        ui.add_space(4.0_f32);
        ui.horizontal_wrapped(|ui| {
            labeled_bounded_drag_value(ui, "Yaw (deg):", &mut self.yaw_deg, -180.0..=180.0, 1.0);
            labeled_bounded_drag_value(ui, "Baseline / tx:", &mut self.tx, 0.1..=5.0, 0.05);
            if self.mode == VisionMode::KabschUmeyama {
                labeled_bounded_drag_value(ui, "Scale:", &mut self.scale, 0.25..=4.0, 0.05);
                ui.checkbox(&mut self.estimate_scale, "Estimate Scale");
            }
            if self.mode == VisionMode::HomographyRansac {
                labeled_drag_value(
                    ui,
                    "RANSAC Iters:",
                    egui::DragValue::new(&mut self.ransac_iters).range(8..=256),
                );
            }
        });
    }

    pub(super) fn render_workspace(&mut self, parent_ui: &mut egui::Ui, out: VisionOutput) {
        let palette = SemanticPalette::for_theme(ThemeMode::from_visuals(parent_ui.visuals()));
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            ui.colored_label(palette.info, egui::RichText::new(&out.headline).strong());
            egui::Grid::new("cs_vision_table")
                .striped(true)
                .show(ui, |ui| {
                    for (k, v) in &out.rows {
                        ui.strong(k);
                        ui.monospace(v);
                        ui.end_row();
                    }
                });
            ui.add_space(4.0_f32);
            Plot::new("cs_vision_plot")
                .legend(Legend::default())
                .data_aspect(1.0_f32)
                .show(ui, |plot_ui| {
                    plot_ui.points(
                        Points::new("Source", PlotPoints::new(out.src_pts))
                            .radius(5.0_f32)
                            .color(palette.series[0]),
                    );
                    plot_ui.points(
                        Points::new("Target / Reconstructed", PlotPoints::new(out.dst_pts))
                            .radius(5.0_f32)
                            .color(palette.series[2]),
                    );
                });
        });
    }
}

// [cite:cs]
