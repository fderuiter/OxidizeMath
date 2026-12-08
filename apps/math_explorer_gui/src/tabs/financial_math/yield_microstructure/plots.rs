//! UI rendering and export builders for [`super::YieldMicrostructureTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::YieldMicrostructureTool;
use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};

const COLOR_VASICEK: egui::Color32 = egui::Color32::from_rgb(56, 189, 248);
const COLOR_CIR: egui::Color32 = egui::Color32::from_rgb(16, 185, 129);
const COLOR_HW: egui::Color32 = egui::Color32::from_rgb(168, 85, 247);
const COLOR_FWD: egui::Color32 = egui::Color32::from_rgb(245, 158, 11);
const COLOR_BID: egui::Color32 = egui::Color32::from_rgb(16, 185, 129);
const COLOR_ASK: egui::Color32 = egui::Color32::from_rgb(239, 68, 68);
const COLOR_PNL: egui::Color32 = egui::Color32::from_rgb(59, 130, 246);
const COLOR_AC: egui::Color32 = egui::Color32::from_rgb(245, 158, 11);

impl YieldMicrostructureTool {
    pub(super) fn render_workspace(&mut self, ui: &mut egui::Ui) {
        self.render_header_strip(ui);
        ui.add_space(6.0);
        let changed = self.render_controls(ui);
        if changed {
            self.recompute();
        }
        if let Some(err) = &self.last_error {
            ui.colored_label(egui::Color32::from_rgb(239, 68, 68), err);
        }
        ui.add_space(6.0);
        self.render_kpi_strip(ui);
        ui.add_space(8.0);
        self.render_yield_curve_plot(ui);
        ui.add_space(8.0);
        self.render_microstructure_plots(ui);
    }

    fn render_header_strip(&self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.heading("Yield Curves & Hawkes Microstructure");
            ui.separator();
            let feller_ok = self.feller_ratio >= 1.0;
            let feller_color = if feller_ok {
                egui::Color32::from_rgb(16, 185, 129)
            } else {
                egui::Color32::from_rgb(245, 158, 11)
            };
            ui.colored_label(
                feller_color,
                format!(
                    "CIR Feller: {:.2} ({})",
                    self.feller_ratio,
                    if feller_ok {
                        "STRICTLY POSITIVE"
                    } else {
                        "BOUNDARY REACHABLE"
                    }
                ),
            );
            ui.separator();
            let hawkes_ok = self.hawkes_branching < 1.0;
            let hawkes_color = if hawkes_ok {
                egui::Color32::from_rgb(16, 185, 129)
            } else {
                egui::Color32::from_rgb(239, 68, 68)
            };
            ui.colored_label(
                hawkes_color,
                format!("Hawkes Branching: {:.2}", self.hawkes_branching),
            );
            ui.separator();
            ui.label(format!("Solve: {:.2} ms", self.last_compute_ms));
        });
    }

    fn render_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.collapsing("Short-Rate & Microstructure Parameters", |ui| {
            egui::Grid::new("yield_micro_params_grid")
                .num_columns(4)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Short Rate r0:");
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.short_rate, 0.005..=0.12).fixed_decimals(4),
                        )
                        .changed();
                    ui.label("CIR / Vasicek kappa:");
                    changed |= ui
                        .add(egui::Slider::new(&mut self.kappa, 0.05..=3.0).fixed_decimals(2))
                        .changed();
                    ui.end_row();

                    ui.label("Long-Run Mean theta:");
                    changed |= ui
                        .add(egui::Slider::new(&mut self.theta, 0.005..=0.12).fixed_decimals(4))
                        .changed();
                    ui.label("Rate Volatility sigma:");
                    changed |= ui
                        .add(egui::Slider::new(&mut self.rate_sigma, 0.01..=0.35).fixed_decimals(3))
                        .changed();
                    ui.end_row();

                    ui.label("Hawkes alpha:");
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.hawkes_alpha, 0.05..=1.40)
                                .fixed_decimals(2),
                        )
                        .changed();
                    ui.label("Hawkes beta:");
                    changed |= ui
                        .add(egui::Slider::new(&mut self.hawkes_beta, 0.5..=6.0).fixed_decimals(2))
                        .changed();
                    ui.end_row();

                    ui.label("Risk Aversion gamma:");
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.risk_aversion, 0.02..=0.60)
                                .fixed_decimals(2),
                        )
                        .changed();
                    ui.label("Order Horizon T (s):");
                    changed |= ui
                        .add(egui::Slider::new(&mut self.horizon, 2.0..=30.0).fixed_decimals(1))
                        .changed();
                    ui.end_row();
                });
        });
        changed
    }

    fn render_kpi_strip(&self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.group(|ui| {
                ui.vertical(|ui| {
                    ui.small("A-S Optimal Spread");
                    ui.strong(format!("{:.2} bps", self.optimal_spread_bps));
                });
            });
            ui.group(|ui| {
                ui.vertical(|ui| {
                    ui.small("L2 Book Spread");
                    ui.strong(format!("${:.3}", self.book_spread));
                });
            });
            ui.group(|ui| {
                ui.vertical(|ui| {
                    ui.small("Hawkes Arrivals");
                    ui.strong(format!(
                        "{} (B:{} / S:{})",
                        self.mm_summary.total_arrivals,
                        self.mm_summary.buy_arrivals,
                        self.mm_summary.sell_arrivals
                    ));
                });
            });
            ui.group(|ui| {
                ui.vertical(|ui| {
                    ui.small("Market-Maker PnL");
                    ui.strong(format!("${:.2}", self.mm_summary.final_pnl));
                });
            });
            ui.group(|ui| {
                ui.vertical(|ui| {
                    ui.small("Terminal Inventory");
                    ui.strong(format!("{:.1} sh", self.mm_summary.final_inventory));
                });
            });
        });
    }

    fn render_yield_curve_plot(&mut self, ui: &mut egui::Ui) {
        Plot::new("affine_yield_curves_plot")
            .height(240.0)
            .legend(Legend::default())
            .x_axis_label("Maturity tau (years)")
            .y_axis_label("Rate (%)")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "Vasicek Spot Yield",
                        PlotPoints::Borrowed(&self.vasicek_yield_pts),
                    )
                    .color(COLOR_VASICEK)
                    .width(2.0_f32),
                );
                plot_ui.line(
                    Line::new("CIR Spot Yield", PlotPoints::Borrowed(&self.cir_yield_pts))
                        .color(COLOR_CIR)
                        .width(2.2_f32),
                );
                plot_ui.line(
                    Line::new(
                        "Hull-White Spot Yield",
                        PlotPoints::Borrowed(&self.hw_yield_pts),
                    )
                    .color(COLOR_HW)
                    .width(2.0_f32),
                );
                plot_ui.line(
                    Line::new(
                        "CIR Instantaneous Forward",
                        PlotPoints::Borrowed(&self.cir_forward_pts),
                    )
                    .color(COLOR_FWD)
                    .style(egui_plot::LineStyle::Dashed { length: 6.0_f32 }),
                );
                self.callout_manager.render_on_plot(plot_ui);
            });
    }

    fn render_microstructure_plots(&self, ui: &mut egui::Ui) {
        ui.columns(2, |cols| {
            Plot::new("hawkes_l2_book_depth_plot")
                .height(220.0)
                .legend(Legend::default())
                .x_axis_label("Price Level ($)")
                .y_axis_label("Cumulative Depth (sh)")
                .show(&mut cols[0], |plot_ui| {
                    plot_ui.line(
                        Line::new("Bid Depth", PlotPoints::Borrowed(&self.bid_depth_pts))
                            .color(COLOR_BID)
                            .width(2.2_f32),
                    );
                    plot_ui.line(
                        Line::new("Ask Depth", PlotPoints::Borrowed(&self.ask_depth_pts))
                            .color(COLOR_ASK)
                            .width(2.2_f32),
                    );
                });

            Plot::new("hawkes_mm_ac_plot")
                .height(220.0)
                .legend(Legend::default())
                .x_axis_label("Time (s)")
                .y_axis_label("PnL ($) / Remaining (%)")
                .show(&mut cols[1], |plot_ui| {
                    plot_ui.line(
                        Line::new(
                            "Avellaneda-Stoikov PnL",
                            PlotPoints::Borrowed(&self.mm_pnl_pts),
                        )
                        .color(COLOR_PNL)
                        .width(2.0_f32),
                    );
                    plot_ui.line(
                        Line::new(
                            "Almgren-Chriss Remaining %",
                            PlotPoints::Borrowed(&self.ac_schedule_pts),
                        )
                        .color(COLOR_AC)
                        .width(2.0_f32),
                    );
                });
        });
    }

    pub(super) fn build_export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![
            (
                "Vasicek Spot Yield (%)".into(),
                self.vasicek_yield_pts.iter().map(|p| [p.x, p.y]).collect(),
            ),
            (
                "CIR Spot Yield (%)".into(),
                self.cir_yield_pts.iter().map(|p| [p.x, p.y]).collect(),
            ),
            (
                "Hull-White Spot Yield (%)".into(),
                self.hw_yield_pts.iter().map(|p| [p.x, p.y]).collect(),
            ),
            (
                "Almgren-Chriss Schedule (%)".into(),
                self.ac_schedule_pts.iter().map(|p| [p.x, p.y]).collect(),
            ),
        ]
    }

    pub(super) fn build_export_primitives(&self) -> Vec<egui_plot::ExportPrimitive> {
        let pal = crate::app::palette::DARK_PALETTE;
        let to_pairs = |pts: &[egui_plot::PlotPoint]| -> Vec<[f64; 2]> {
            pts.iter().map(|p| [p.x, p.y]).collect()
        };
        let curves = [
            ("Vasicek Spot Yield (%)", to_pairs(&self.vasicek_yield_pts)),
            ("CIR Spot Yield (%)", to_pairs(&self.cir_yield_pts)),
            ("Hull-White Spot Yield (%)", to_pairs(&self.hw_yield_pts)),
            (
                "CIR Instantaneous Forward (%)",
                to_pairs(&self.cir_forward_pts),
            ),
        ];
        curves
            .into_iter()
            .enumerate()
            .filter(|(_, (_, pts))| pts.len() >= 2)
            .map(|(i, (name, points))| egui_plot::ExportPrimitive::Polyline {
                name: name.into(),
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
