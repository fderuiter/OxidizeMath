#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{CodingLabTool, CodingMode, CodingSummary};
use crate::accessibility::labeled_controls::{labeled_drag_value, labeled_text_edit};
use crate::app::theme::ThemeMode;
use crate::app::SemanticPalette;
use eframe::egui;
use egui_plot::{Bar, BarChart, Legend, Plot};

impl CodingLabTool {
    pub(super) fn draw_controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Codec:");
            for (mode, label) in [
                (CodingMode::Crc32, "CRC-32"),
                (CodingMode::HammingSecded, "Hamming SECDED"),
                (CodingMode::ReedSolomon, "Reed-Solomon"),
                (CodingMode::LdpcMinSum, "LDPC Min-Sum"),
                (CodingMode::RansEntropy, "rANS Entropy"),
            ] {
                if ui.selectable_label(self.mode == mode, label).clicked() {
                    self.mode = mode;
                }
            }
        });
        ui.add_space(4.0_f32);
        self.draw_mode_inputs(ui);
    }

    fn draw_mode_inputs(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            labeled_text_edit(
                ui,
                "Payload:",
                egui::TextEdit::singleline(&mut self.payload).desired_width(180.0_f32),
            );
            match self.mode {
                CodingMode::HammingSecded => {
                    labeled_drag_value(
                        ui,
                        "Nibble (0-15):",
                        egui::DragValue::new(&mut self.hamming_nibble).range(0..=15),
                    );
                    labeled_drag_value(
                        ui,
                        "Flip Mask:",
                        egui::DragValue::new(&mut self.flip_bit_mask).range(0..=255),
                    );
                }
                CodingMode::ReedSolomon => {
                    labeled_drag_value(
                        ui,
                        "Parity nsym:",
                        egui::DragValue::new(&mut self.rs_nsym).range(2..=16),
                    );
                    labeled_drag_value(
                        ui,
                        "Injected Errors:",
                        egui::DragValue::new(&mut self.rs_errors).range(0..=10),
                    );
                }
                CodingMode::LdpcMinSum => {
                    labeled_drag_value(
                        ui,
                        "SNR (dB):",
                        egui::DragValue::new(&mut self.ldpc_snr_db)
                            .range(0.5..=10.0)
                            .speed(0.1),
                    );
                    labeled_drag_value(
                        ui,
                        "Max Iters:",
                        egui::DragValue::new(&mut self.ldpc_max_iters).range(1..=100),
                    );
                }
                CodingMode::Crc32 | CodingMode::RansEntropy => {}
            }
        });
    }

    pub(super) fn render_workspace(&mut self, parent_ui: &mut egui::Ui, summary: &CodingSummary) {
        let palette = SemanticPalette::for_theme(ThemeMode::from_visuals(parent_ui.visuals()));
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            let color = if summary.ok {
                palette.success
            } else {
                palette.error
            };
            ui.colored_label(color, egui::RichText::new(&summary.headline).strong());
            ui.add_space(4.0_f32);
            egui::Grid::new("cs_coding_metrics")
                .striped(true)
                .show(ui, |ui| {
                    for (k, v) in &summary.metrics {
                        ui.strong(k);
                        ui.monospace(v);
                        ui.end_row();
                    }
                });
            ui.add_space(6.0_f32);
            let bars: Vec<Bar> = summary
                .bars
                .iter()
                .enumerate()
                .map(|(i, (lbl, val))| Bar::new(i as f64, *val).name(lbl))
                .collect();
            Plot::new("cs_coding_bar_plot")
                .legend(Legend::default())
                .show(ui, |plot_ui| {
                    plot_ui
                        .bar_chart(BarChart::new("Codec Metrics", bars).color(palette.series[0]));
                });
        });
    }
}

// [cite:cs]
