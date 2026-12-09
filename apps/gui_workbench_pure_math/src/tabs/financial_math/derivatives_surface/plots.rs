//! UI controls, implied volatility smile plot, contract telemetry, and exports for [`super::DerivativesRoughVolTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::DerivativesRoughVolTool;
use crate::app::palette::SemanticPalette;
use eframe::egui;
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};

impl DerivativesRoughVolTool {
    pub(super) fn render_workspace(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        ui.columns(2, |cols| {
            cols[0].group(|ui| {
                changed |= self.render_contract_controls(ui);
            });
            cols[1].group(|ui| {
                changed |= self.render_vol_matrix_controls(ui);
            });
        });
        if changed {
            self.recompute();
        }
        self.render_contract_summary(ui);
        self.render_smile_plot(ui);
    }

    fn render_contract_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Contract Parameters");
        changed |= ui
            .add(egui::Slider::new(&mut self.spot, 50.0..=150.0).text("Spot S0"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.strike, 60.0..=180.0).text("Strike K"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.expiry, 0.05..=2.0).text("Expiry T (yr)"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.rate, 0.0..=0.10).text("Risk-free r"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.barrier_level, 50.0..=140.0).text("Barrier H"))
            .changed();
        changed
    }

    fn render_vol_matrix_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Rough & Heston Matrix");
        changed |= ui
            .add(egui::Slider::new(&mut self.hurst, 0.04..=0.46).text("Hurst Exp (H)"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.vol_of_vol, 0.15..=1.25).text("Vol-of-Vol (nu)"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.rho, -0.95..=0.10).text("Correlation (rho)"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.base_vol, 0.08..=0.60).text("Base Vol (sigma0)"))
            .changed();
        let pal = SemanticPalette::from_visuals(ui.visuals());
        let feller_color = if self.feller_ratio < 1.0 {
            pal.warning
        } else {
            pal.success
        };
        let guard = if self.feller_ratio < 1.0 {
            "Feller < 1 [QE Guard Active]"
        } else {
            "Feller >= 1 [Interior]"
        };
        ui.colored_label(
            feller_color,
            format!(
                "Feller (2*kappa*theta/nu^2) = {:.2} — {guard}",
                self.feller_ratio
            ),
        );
        changed
    }

    fn render_contract_summary(&self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("BSM Call: ${:.4}", self.bsm_call));
            ui.separator();
            ui.label(format!("BSM Put: ${:.4}", self.bsm_put));
            ui.separator();
            ui.label(format!("American Put (CRR): ${:.4}", self.amer_put_crr));
            ui.separator();
            ui.label(format!("Down-Out Call: ${:.4}", self.barrier_down_out_call));
            ui.separator();
            ui.label(format!("Geo Asian Call: ${:.4}", self.geo_asian_call));
            ui.separator();
            ui.label(format!(
                "Halley-Brent IV: {:.2}%",
                self.recovered_iv * 100.0
            ));
            ui.separator();
            ui.label(format!("ATM Skew: {:.3}", self.atm_skew));
            ui.separator();
            ui.small(format!("{:.2} ms", self.last_compute_ms));
        });
        if let Some(ref err) = self.last_error {
            let pal = SemanticPalette::from_visuals(ui.visuals());
            ui.colored_label(pal.error, err);
        }
    }

    fn render_smile_plot(&mut self, ui: &mut egui::Ui) {
        let pal = SemanticPalette::from_visuals(ui.visuals());
        Plot::new("derivatives_iv_smile_plot")
            .legend(Legend::default())
            .x_axis_label("Log-Moneyness ln(K/S0)")
            .y_axis_label("Implied Volatility (%)")
            .height(300.0)
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        format!("rBergomi (H={:.2})", self.hurst),
                        PlotPoints::Borrowed(&self.rbergomi_pts),
                    )
                    .color(pal.series[0])
                    .width(2.2_f32),
                );
                plot_ui.line(
                    Line::new(
                        format!("Heston FFT (nu={:.2})", self.vol_of_vol),
                        PlotPoints::Borrowed(&self.heston_pts),
                    )
                    .color(pal.series[1])
                    .width(1.8_f32),
                );
                plot_ui.line(
                    Line::new("Hagan SABR", PlotPoints::Borrowed(&self.sabr_pts))
                        .color(pal.series[2])
                        .width(1.6_f32),
                );
                plot_ui.line(
                    Line::new(
                        format!("BS Flat ({:.1}%)", self.base_vol * 100.0),
                        PlotPoints::Borrowed(&self.bs_flat_pts),
                    )
                    .color(pal.muted_text)
                    .style(LineStyle::dashed_dense()),
                );
                self.callout_manager.render_on_plot(plot_ui);
            });
    }

    pub(super) fn build_export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        let to_pairs = |pts: &[egui_plot::PlotPoint]| -> Vec<[f64; 2]> {
            pts.iter().map(|p| [p.x, p.y]).collect()
        };
        vec![
            ("rBergomi_IV_Smile".into(), to_pairs(&self.rbergomi_pts)),
            ("Heston_FFT_IV_Smile".into(), to_pairs(&self.heston_pts)),
            ("Hagan_SABR_IV_Smile".into(), to_pairs(&self.sabr_pts)),
            ("BS_Flat_Benchmark".into(), to_pairs(&self.bs_flat_pts)),
        ]
    }

    pub(super) fn build_export_primitives(&self) -> Vec<egui_plot::ExportPrimitive> {
        let pal = crate::app::palette::DARK_PALETTE;
        self.build_export_datasets()
            .into_iter()
            .enumerate()
            .filter(|(_, (_, pts))| pts.len() >= 2)
            .map(|(i, (name, points))| egui_plot::ExportPrimitive::Polyline {
                name,
                points: points.into(),
                color: pal.series[i % pal.series.len()],
                stroke_width: 2.0_f32,
                closed: false,
                fill: None,
            })
            .collect()
    }
}

// [cite:quantitative_finance]
