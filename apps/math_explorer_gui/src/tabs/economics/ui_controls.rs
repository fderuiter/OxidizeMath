#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::InteractiveToolExt;
use super::presets::{
    format_econ_csv, PRESET_ECON_ECONOMETRICS, PRESET_ECON_MACRO, PRESET_ECON_SOCIAL_CHOICE,
    PRESET_ECON_TIME_SERIES,
};
use super::state::{CovEstimatorChoice, EconomicsView};
use super::EconomicsWorkbenchTool;
use crate::accessibility::{labeled_combo_box, AccessibleHoverText};
use crate::framework::InteractiveTool;
use eframe::egui;

impl EconomicsWorkbenchTool {
    pub(super) fn show_controls_panel(&mut self, ui: &mut egui::Ui) {
        let scroll = egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Economics");
            ui.small("Parameters & Controls");
            ui.separator();

            let mut dirty = self.show_view_switcher(ui);
            ui.separator();
            dirty |= match self.state.view {
                EconomicsView::Econometrics => self.show_econometrics_controls(ui),
                EconomicsView::Macroeconomics => self.show_macro_controls(ui),
                EconomicsView::SocialChoice => self.show_social_choice_controls(ui),
                EconomicsView::TimeSeries => self.show_time_series_controls(ui),
            };
            ui.separator();
            self.show_preset_and_actions(ui, &mut dirty);
            if dirty {
                self.recompute_active_view();
            }
        });
        crate::accessibility::register_scroll_area_a11y(
            ui.ctx(),
            scroll.id,
            "Economics controls",
            true,
            false,
        );
    }

    fn show_view_switcher(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Model View");
        egui::Grid::new("econ_view_switcher_grid")
            .num_columns(2)
            .spacing([6.0, 6.0])
            .show(ui, |ui| {
                for (idx, mode) in EconomicsView::ALL.iter().copied().enumerate() {
                    let resp = ui
                        .selectable_value(&mut self.state.view, mode, mode.label())
                        .accessible_hover_text("Switch Economics model view");
                    changed |= resp.changed();
                    if idx % 2 == 1 {
                        ui.end_row();
                    }
                }
            });
        changed
    }

    fn show_econometrics_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut c = false;
        ui.strong("Econometrics Parameters");
        c |= ui
            .add(egui::Slider::new(&mut self.state.sample_size, 24..=160).text("Sample N"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.true_slope, -4.0..=6.0).text("Slope β₁"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.noise_std, 0.1..=2.5).text("Noise σ"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.endogeneity, -0.7..=0.7).text("Endogeneity"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.did_effect, -4.0..=6.0).text("DiD ATT"))
            .changed();
        labeled_combo_box(
            ui,
            "Covariance",
            egui::ComboBox::from_id_salt("econ_cov_combo")
                .selected_text(self.state.cov_choice.label()),
            |ui| {
                for choice in CovEstimatorChoice::ALL {
                    c |= ui
                        .selectable_value(&mut self.state.cov_choice, choice, choice.label())
                        .changed();
                }
            },
        );
        c
    }

    fn show_macro_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut c = false;
        ui.strong("Macroeconomics Parameters");
        c |= ui
            .add(egui::Slider::new(&mut self.state.dsge_taylor_phi, 0.6..=2.8).text("Taylor φ_π"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.dsge_persistence, 0.2..=0.92).text("Shock ρ"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.aiyagari_beta, 0.88..=0.97).text("Discount β"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.aiyagari_sigma, 1.0..=4.0).text("CRRA σ"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.aiyagari_alpha, 0.20..=0.50).text("Capital α"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.aiyagari_delta, 0.04..=0.16).text("Deprec δ"))
            .changed();
        c
    }

    fn show_social_choice_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut c = false;
        ui.strong("Social Choice Parameters");
        c |= ui
            .add(egui::Slider::new(&mut self.state.voter_count, 9..=81).text("Voters"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.polarization, 0.0..=1.0).text("Polarization"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.shapley_players, 2..=6).text("Shapley n (≤20)"))
            .accessible_hover_text("Exact Shapley values support up to 20 players")
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.matching_pairs, 2..=8).text("Matching n"))
            .changed();
        c
    }

    fn show_time_series_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut c = false;
        ui.strong("Time Series Parameters");
        c |= ui
            .add(egui::Slider::new(&mut self.state.ts_length, 50..=180).text("Series T"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.var_lag, 1..=3).text("VAR Lag p"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.irf_horizon, 6..=20).text("IRF Horizon"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.var_persistence, 0.2..=0.88).text("VAR φ"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.garch_alpha, 0.03..=0.25).text("GARCH α"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.garch_beta, 0.30..=0.72).text("GARCH β"))
            .changed();
        c
    }

    fn show_preset_and_actions(&mut self, ui: &mut egui::Ui, dirty: &mut bool) {
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        let presets = [
            (
                "Econometrics: OLS, 2SLS/GMM & DiD",
                PRESET_ECON_ECONOMETRICS,
            ),
            ("Macro: DSGE, Aiyagari & Kalman", PRESET_ECON_MACRO),
            ("Social Choice: Voting & Shapley", PRESET_ECON_SOCIAL_CHOICE),
            (
                "Time Series: SVAR IRF & GARCH(1,1)",
                PRESET_ECON_TIME_SERIES,
            ),
        ];
        let current_label = match self.state.view {
            EconomicsView::Econometrics => presets[0].0,
            EconomicsView::Macroeconomics => presets[1].0,
            EconomicsView::SocialChoice => presets[2].0,
            EconomicsView::TimeSeries => presets[3].0,
        };
        labeled_combo_box(
            ui,
            "Preset",
            egui::ComboBox::from_id_salt("econ_preset_combo").selected_text(current_label),
            |ui| {
                for (name, json) in presets {
                    if ui.selectable_label(current_label == name, name).clicked() {
                        if let Err(err) = self.import_preset_json(json) {
                            self.status_msg = Some((err, true));
                        } else {
                            self.status_msg = Some((format!("Loaded preset: {name}"), false));
                        }
                    }
                }
            },
        );
        ui.add_space(4.0);
        if ui.button("Solve & Update").clicked() {
            *dirty = true;
            self.status_msg = Some(("Recomputed active Economics model".into(), false));
        }
        if ui.button("Export CSV").clicked() {
            let csv = format_econ_csv(
                &self.state,
                self.econ_cache.as_ref(),
                self.macro_cache.as_ref(),
                self.social_cache.as_ref(),
                self.ts_cache.as_ref(),
            );
            ui.ctx().copy_text(csv);
            self.status_msg = Some(("Copied Economics summary CSV to clipboard".into(), false));
        }
        if let Some((ref msg, is_err)) = self.status_msg {
            ui.colored_label(if is_err { palette.error } else { palette.info }, msg);
        }
    }
}

// [cite:economics]
