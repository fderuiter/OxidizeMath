//! Immediate-mode controls and plot rendering for [`super::BankrollGrowthTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::super::bankroll_ensemble::BankrollLabMode;
use super::state::{is_default_stake_multiplier, BankrollWagerModel};
use super::BankrollGrowthTool;
use crate::accessibility::{
    announce_live_status, paint_canvas_focus_ring, register_canvas_accessibility,
    AccessibleHoverText,
};
use crate::app::SemanticPalette;
use eframe::egui;
use egui_plot::{Legend, Line, Plot};

impl BankrollGrowthTool {
    pub(super) fn render_workspace(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show_inside(ui, |ui| {
            let scroll_out = egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("Parameters");
                let mut changed = self.render_parameter_sliders(ui);
                changed |= self.render_model_and_drawdown_sliders(ui);
                self.render_action_bar(ui, &mut changed);
                if changed {
                    self.recalculate();
                }
                ui.separator();

                let palette = SemanticPalette::from_visuals(ui.visuals());
                match self.mode {
                    BankrollLabMode::KellyStrategies => self.render_kelly_plot(ui, &palette),
                    BankrollLabMode::VolatilityDrag => {
                        let lab_changed = self.ensemble_lab.show_lab_ui(
                            ui,
                            &mut self.initial_bankroll,
                            &mut self.probability,
                            &mut self.odds,
                            &mut self.num_bets,
                        );
                        if lab_changed {
                            self.recalculate();
                        }
                    }
                }
            });
            crate::accessibility::labeled_controls::register_scroll_area_a11y(
                ui.ctx(),
                scroll_out.id,
                "Bankroll growth workspace",
                true,
                false,
            );
        });
    }

    fn render_parameter_sliders(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        changed |= ui
            .add(
                egui::Slider::new(&mut self.initial_bankroll, 100.0..=10_000.0)
                    .text("Initial Bankroll ($)"),
            )
            .accessible_hover_text("Starting capital before the first wager")
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.probability, 0.01..=0.99).text("Win Probability (p)"))
            .accessible_hover_text("Estimated true win probability for each independent bet")
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.odds, 0.1..=10.0).text("Net Odds (b)"))
            .accessible_hover_text(
                "Net profit multiplier per unit staked. For even money (+100 / decimal 2.0), b = 1.0.",
            )
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.num_bets, 10..=1000).text("Number of Bets"))
            .accessible_hover_text("Number of sequential wagers in the simulated path")
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut self.stake_multiplier, 0.0..=3.0)
                    .text("Stake Multiplier (× f*)"),
            )
            .accessible_hover_text(
                "Multiple of Kelly optimal stake f*. Above 2.0f*, expected log-growth turns negative.",
            )
            .changed();
        changed
    }

    fn render_model_and_drawdown_sliders(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            ui.label("Settlement Model:");
            for model in BankrollWagerModel::ALL {
                changed |= ui
                    .radio_value(&mut self.wager_model, model, model.label())
                    .changed();
            }
        });

        changed |= ui
            .add(
                egui::Slider::new(&mut self.push_probability, 0.0..=0.50)
                    .text("Push Probability (p_push)"),
            )
            .accessible_hover_text("Stake-refund push probability for integer spreads / totals")
            .changed();

        if self.wager_model == BankrollWagerModel::QuarterLine {
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.half_win_probability, 0.0..=0.40)
                        .text("Half-Win Probability (+b/2)"),
                )
                .changed();
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.half_loss_probability, 0.0..=0.40)
                        .text("Half-Loss Probability (-1/2)"),
                )
                .changed();
        } else if self.wager_model == BankrollWagerModel::SimultaneousSlate {
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.slate_size, 2..=32)
                        .text("Simultaneous Games per Round (K)"),
                )
                .changed();
        }

        ui.horizontal_wrapped(|ui| {
            ui.label("Drawdown Risk Bound:");
            changed |= ui
                .add(egui::Slider::new(&mut self.drawdown_alpha, 0.20..=0.95).text("Floor α"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.drawdown_beta, 0.01..=0.50).text("Tail Prob β"))
                .changed();
        });
        changed
    }

    fn render_action_bar(&mut self, ui: &mut egui::Ui, changed: &mut bool) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Lab Mode:");
            *changed |= ui
                .radio_value(
                    &mut self.mode,
                    BankrollLabMode::KellyStrategies,
                    "Kelly Fractions",
                )
                .changed();
            *changed |= ui
                .radio_value(
                    &mut self.mode,
                    BankrollLabMode::VolatilityDrag,
                    "Volatility-Drag & Solvency Lab",
                )
                .changed();
            ui.separator();
            if ui
                .button("🎲 Rerun Simulation")
                .accessible_hover_text(
                    "Advance deterministic RNG seed and draw a fresh sample trajectory",
                )
                .clicked()
            {
                self.rerun_simulation();
                announce_live_status(ui.ctx(), "Recomputed Kelly bankroll growth paths");
                *changed = false;
            }
            if ui
                .button("↻ Reset to Defaults")
                .accessible_hover_text(
                    "Reset initial bankroll, win probability, net odds, and bet count to defaults",
                )
                .clicked()
            {
                self.reset_defaults();
                announce_live_status(ui.ctx(), "Reset bankroll growth parameters to defaults");
                *changed = false;
            }
            ui.small(format!(
                "(Seed #{}, {:.2} ms) f* = {:.3} | Active f = {:.3} | EV = {:+.3} | Log-Growth g = {:+.4}",
                self.seed_counter,
                self.last_compute_ms,
                self.kelly_f_star,
                self.active_fraction,
                self.unit_expected_value,
                self.active_growth_rate
            ));
        });
    }

    fn render_kelly_plot(&mut self, ui: &mut egui::Ui, palette: &SemanticPalette) {
        if let Some(ref err) = self.error_msg {
            ui.colored_label(palette.error, err);
            return;
        }
        ui.heading("Bankroll Simulation");
        if let Some([fk_b, hk_b, qk_b]) = self.tier_50pct_drawdown_bounds {
            ui.label(format!(
                "Asymptotic 50%-Drawdown Barrier Bound (W ≤ 0.5 W₀): Full Kelly {:.1}% | Half Kelly {:.1}% | Quarter Kelly {:.2}%",
                fk_b * 100.0,
                hk_b * 100.0,
                qk_b * 100.0
            ));
        }
        let resp = Plot::new("bankroll_growth_plot")
            .view_aspect(2.0)
            .x_axis_label("Allocation Step t")
            .y_axis_label("Capital W(t)")
            .legend(Legend::default())
            .show(ui, |plot_ui| {
                for (name, pts, idx) in [
                    ("Full Kelly", &self.full_kelly_points[..], 3),
                    ("Half Kelly", &self.half_kelly_points[..], 5),
                    ("Quarter Kelly", &self.quarter_kelly_points[..], 2),
                    (
                        "Drawdown-Constrained Kelly",
                        &self.risk_constrained_points[..],
                        1,
                    ),
                ] {
                    plot_ui.line(Line::new(name, pts).color(palette.series_color(idx)));
                }
                if !is_default_stake_multiplier(&self.stake_multiplier) {
                    let label = format!("Active Stake ({:.2}× f*)", self.stake_multiplier);
                    plot_ui.line(
                        Line::new(label, &self.active_stake_points[..])
                            .color(palette.series_color(0))
                            .width(2.2_f32),
                    );
                }
                self.callout_manager.render_on_plot(plot_ui);
            });
        self.register_kelly_plot_a11y(ui, &resp.response);
    }

    fn register_kelly_plot_a11y(&self, ui: &mut egui::Ui, response: &egui::Response) {
        let summary = format!(
            "Full Kelly terminal {:.2}, Half Kelly {:.2}, Quarter Kelly {:.2}, Drawdown-Constrained {:.2}",
            self.full_kelly_points.last().map_or(0.0, |p| p.y),
            self.half_kelly_points.last().map_or(0.0, |p| p.y),
            self.quarter_kelly_points.last().map_or(0.0, |p| p.y),
            self.risk_constrained_points.last().map_or(0.0, |p| p.y)
        );
        register_canvas_accessibility(
            ui,
            response,
            crate::accessibility::CanvasSemanticRole::GraphicsDocument,
            "Fractional and Drawdown-Constrained Kelly Capital Compounding Plot",
            Some(&summary),
        );
        paint_canvas_focus_ring(ui, response);
    }
}

// [cite:clinical_trials_statistics]
