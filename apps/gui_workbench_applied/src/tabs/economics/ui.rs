#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::state::EconomicsView;
use super::EconomicsWorkbenchTool;
use crate::app::SemanticPalette;
use eframe::egui;
use egui_plot::{Bar, BarChart, Legend, Line, LineStyle, Plot, PlotPoints, Points};

impl EconomicsWorkbenchTool {
    pub(super) fn show_main_workbench(&self, ui: &mut egui::Ui) {
        let scroll = egui::ScrollArea::vertical().show(ui, |ui| match self.state.view {
            EconomicsView::Econometrics => self.show_econometrics_view(ui),
            EconomicsView::Macroeconomics => self.show_macro_view(ui),
            EconomicsView::SocialChoice => self.show_social_choice_view(ui),
            EconomicsView::TimeSeries => self.show_time_series_view(ui),
        });
        crate::accessibility::register_scroll_area_a11y(
            ui.ctx(),
            scroll.id,
            "Economics viewport",
            true,
            false,
        );
    }

    fn show_econ_kpis(ui: &mut egui::Ui, items: &[(&str, String)]) {
        ui.horizontal_wrapped(|ui| {
            for (label, value) in items {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.small(*label);
                        ui.strong(value);
                    });
                });
            }
        });
    }

    fn show_econometrics_view(&self, ui: &mut egui::Ui) {
        let palette = SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Econometrics: OLS, 2SLS/GMM, TWFE DiD & ZIP Count Inference");
        let Some(cache) = self.econ_cache.as_ref() else {
            return;
        };
        if let Some(ref err) = cache.error {
            ui.colored_label(palette.error, err);
            return;
        }
        Self::show_econ_kpis(
            ui,
            &[
                (
                    "OLS Slope β₁",
                    format!("{:.3} (SE {:.3})", cache.ols_slope, cache.ols_se),
                ),
                ("OLS R²", format!("{:.3}", cache.ols_r2)),
                ("2SLS Slope", format!("{:.3}", cache.tsls_slope)),
                (
                    "GMM Hansen J",
                    format!("{:.3} (p={:.3})", cache.gmm_hansen_j, cache.gmm_j_p),
                ),
                (
                    "TWFE DiD ATT",
                    format!("{:.3} (p={:.3})", cache.did_att, cache.did_p),
                ),
                ("ZIP Count AIC", format!("{:.1}", cache.zip_aic)),
            ],
        );
        ui.add_space(6.0);
        Plot::new("econ_ols_scatter_plot")
            .height(290.0)
            .legend(Legend::default())
            .x_axis_label("Regressor X")
            .y_axis_label("Outcome Y")
            .show(ui, |plot_ui| {
                plot_ui.points(
                    Points::new("Sample Observations", cache.scatter_pts.clone())
                        .color(palette.series_color(2))
                        .radius(3.2_f32),
                );
                plot_ui.line(
                    Line::new(
                        "OLS Fitted Line",
                        PlotPoints::from(cache.ols_fit_line.clone()),
                    )
                    .color(palette.series_color(0))
                    .width(2.2_f32),
                );
                plot_ui.line(
                    Line::new(
                        "2SLS IV Line",
                        PlotPoints::from(cache.tsls_fit_line.clone()),
                    )
                    .color(palette.series_color(1))
                    .style(LineStyle::Dashed { length: 6.0 })
                    .width(2.0_f32),
                );
            });
    }

    fn show_macro_view(&self, ui: &mut egui::Ui) {
        let palette = SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Macroeconomics: Blanchard-Kahn DSGE, Aiyagari HANK & Kalman Filter");
        let Some(cache) = self.macro_cache.as_ref() else {
            return;
        };
        if let Some(ref err) = cache.error {
            ui.colored_label(palette.error, err);
            return;
        }
        Self::show_econ_kpis(
            ui,
            &[
                ("DSGE BK Status", cache.dsge_status.clone()),
                (
                    "Stable / Unstable",
                    format!("{} / {}", cache.dsge_stable, cache.dsge_unstable),
                ),
                ("Aiyagari r*", format!("{:.3}%", cache.aiyagari_r * 100.0)),
                ("Equilibrium Wage w*", format!("{:.3}", cache.aiyagari_w)),
                ("Capital Stock K*", format!("{:.3}", cache.aiyagari_k)),
            ],
        );
        ui.add_space(6.0);
        Plot::new("econ_macro_wealth_plot")
            .height(240.0)
            .legend(Legend::default())
            .x_axis_label("Asset Grid a")
            .y_axis_label("Stationary Mass")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "Aiyagari Wealth Distribution",
                        PlotPoints::from(cache.wealth_dist.clone()),
                    )
                    .color(palette.series_color(0))
                    .width(2.2_f32),
                );
            });
        ui.add_space(6.0);
        Plot::new("econ_macro_kalman_plot")
            .height(200.0)
            .legend(Legend::default())
            .x_axis_label("Period t")
            .y_axis_label("Filtered State")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "Kalman Filtered Output Gap",
                        PlotPoints::from(cache.kalman_states.clone()),
                    )
                    .color(palette.series_color(1))
                    .width(2.0_f32),
                );
            });
    }

    fn show_social_choice_view(&self, ui: &mut egui::Ui) {
        let palette = SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Social Choice: Condorcet, Schulze, Borda, IRV, Matching & Shapley");
        let Some(cache) = self.social_cache.as_ref() else {
            return;
        };
        if let Some(ref err) = cache.error {
            ui.colored_label(palette.error, err);
            return;
        }
        let cond_lbl = cache
            .condorcet_winner
            .map_or("Cycle (None)".into(), |c| format!("Cand {c}"));
        Self::show_econ_kpis(
            ui,
            &[
                ("Condorcet", cond_lbl),
                ("Schulze Winner", format!("Cand {}", cache.schulze_winner)),
                ("Borda Winner", format!("Cand {}", cache.borda_winner)),
                ("IRV Winner", format!("Cand {}", cache.irv_winner)),
                ("Stable Pairs", format!("{}", cache.matching_pairs.len())),
            ],
        );
        ui.add_space(6.0);
        let bars: Vec<Bar> = cache
            .shapley_bars
            .iter()
            .map(|&[x, y]| Bar::new(x, y).width(0.55).fill(palette.series_color(0)))
            .collect();
        Plot::new("econ_social_shapley_plot")
            .height(230.0)
            .legend(Legend::default())
            .x_axis_label("Player Index")
            .y_axis_label("Shapley Value φ_i")
            .show(ui, |plot_ui| {
                plot_ui.bar_chart(BarChart::new("Exact Shapley Allocation", bars));
            });
        ui.add_space(6.0);
        egui::Grid::new("econ_matching_table")
            .striped(true)
            .show(ui, |ui| {
                ui.strong("Proposer");
                ui.strong("Matched Receiver");
                ui.end_row();
                for &(p, r) in &cache.matching_pairs {
                    ui.label(format!("P{p}"));
                    ui.label(format!("R{r}"));
                    ui.end_row();
                }
            });
    }

    fn show_time_series_view(&self, ui: &mut egui::Ui) {
        let palette = SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Time Series: VAR(p), Cholesky SVAR IRF, FEVD & GARCH(1,1)");
        let Some(cache) = self.ts_cache.as_ref() else {
            return;
        };
        if let Some(ref err) = cache.error {
            ui.colored_label(palette.error, err);
            return;
        }
        Self::show_econ_kpis(
            ui,
            &[
                (
                    "VAR(p) Obs",
                    format!("{} (p={})", cache.var_effective_obs, cache.var_lag),
                ),
                (
                    "FEVD Cross Share",
                    format!("{:.1}%", cache.fevd_share_h * 100.0),
                ),
                (
                    "GARCH α + β",
                    format!("{:.3}", cache.garch_alpha + cache.garch_beta),
                ),
                ("GARCH Log-Lik", format!("{:.2}", cache.garch_ll)),
                ("ARCH(2) ω", format!("{:.5}", cache.arch_omega)),
            ],
        );
        ui.add_space(6.0);
        Self::render_ts_plots(ui, cache, &palette);
    }

    fn render_ts_plots(
        ui: &mut egui::Ui,
        cache: &super::engine_social_ts::TimeSeriesCache,
        palette: &SemanticPalette,
    ) {
        Plot::new("econ_ts_irf_plot")
            .height(220.0)
            .legend(Legend::default())
            .x_axis_label("Horizon h")
            .y_axis_label("Impulse Response")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "Own Shock IRF (0 <- 0)",
                        PlotPoints::from(cache.irf_own.clone()),
                    )
                    .color(palette.series_color(0))
                    .width(2.2_f32),
                );
                plot_ui.line(
                    Line::new(
                        "Cross Shock IRF (1 <- 0)",
                        PlotPoints::from(cache.irf_cross.clone()),
                    )
                    .color(palette.series_color(1))
                    .style(LineStyle::Dashed { length: 6.0 })
                    .width(2.0_f32),
                );
            });
        ui.add_space(6.0);
        Plot::new("econ_ts_garch_plot")
            .height(210.0)
            .legend(Legend::default())
            .x_axis_label("Time t")
            .y_axis_label("Conditional Volatility σ_t")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "GARCH(1,1) Conditional σ_t",
                        PlotPoints::from(cache.garch_vol_curve.clone()),
                    )
                    .color(palette.series_color(2))
                    .width(2.0_f32),
                );
            });
    }
}

// [cite:economics]
