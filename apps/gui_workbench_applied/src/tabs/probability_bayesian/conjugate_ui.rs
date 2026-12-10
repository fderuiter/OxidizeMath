//! UI controls, prior-vs-posterior plot, `TheoryDescribable`, and starter presets for
//! [`super::conjugate_tool::ConjugateUpdaterTool`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:engine_prob]

use super::conjugate_tool::ConjugateUpdaterTool;
use super::render_tool_header;
use crate::accessibility::{register_canvas_accessibility, CanvasSemanticRole};
use crate::app::SemanticPalette;
use crate::framework::{scoped_panel_id, PaneSidePanel, StarterPresetMetadata, ToolMetadata};
use eframe::egui;
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, VLine};

const MODEL_NAMES: [&str; 3] = [
    "Beta-Binomial (Proportion θ)",
    "Gamma-Poisson (Rate λ)",
    "Normal-Normal (Mean μ)",
];

impl ConjugateUpdaterTool {
    pub(super) fn render_conjugate_inside(&mut self, parent_ui: &mut egui::Ui) {
        let mut changed = false;
        let panel_id = scoped_panel_id(parent_ui, "prob_conjugate_controls");
        PaneSidePanel::left(panel_id)
            .default_width(310.0)
            .show_inside(parent_ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    render_tool_header(ui, "Conjugate Bayesian Updater");
                    changed |= self.render_conjugate_controls(ui);
                    ui.separator();
                    self.render_conjugate_readouts(ui);
                });
            });
        if changed {
            self.recompute();
        }
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.render_conjugate_plot(ui);
        });
    }

    fn render_conjugate_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        egui::ComboBox::from_label("Conjugate Pair")
            .selected_text(MODEL_NAMES[usize::from(self.state.model.min(2))])
            .show_ui(ui, |ui| {
                for (idx, name) in MODEL_NAMES.iter().enumerate() {
                    if ui
                        .selectable_value(&mut self.state.model, idx as u8, *name)
                        .clicked()
                    {
                        self.reset_model_defaults(idx as u8);
                        changed = true;
                    }
                }
            });
        changed |= self.render_conjugate_model_sliders(ui);
        changed
    }

    fn render_conjugate_model_sliders(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        match self.state.model {
            0 => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.prior_a, 0.5..=25.0).text("Prior α₀"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.prior_b, 0.5..=25.0).text("Prior β₀"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.obs_n, 1.0..=200.0).text("Trials n"))
                    .changed();
                let max_k = self.state.obs_n;
                self.state.obs_stat = self.state.obs_stat.clamp(0.0, max_k);
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.state.obs_stat, 0.0..=max_k)
                            .text("Successes k"),
                    )
                    .changed();
            }
            1 => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.prior_a, 0.5..=20.0).text("Prior α₀"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.prior_b, 0.2..=10.0).text("Prior β₀"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.obs_stat, 0.0..=120.0).text("Events Σk"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.obs_n, 1.0..=40.0).text("Exposure T"))
                    .changed();
            }
            _ => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.prior_a, -8.0..=8.0).text("Prior μ₀"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.prior_b, 0.3..=6.0).text("Prior σ₀"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.obs_stat, -8.0..=8.0).text("Sample x̄"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.obs_n, 1.0..=80.0).text("Samples n"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.obs_sigma, 0.3..=5.0).text("Obs σ"))
                    .changed();
            }
        }
        changed
    }

    fn reset_model_defaults(&mut self, model: u8) {
        match model {
            0 => {
                self.state.prior_a = 2.0;
                self.state.prior_b = 5.0;
                self.state.obs_stat = 14.0;
                self.state.obs_n = 30.0;
            }
            1 => {
                self.state.prior_a = 2.0;
                self.state.prior_b = 1.0;
                self.state.obs_stat = 24.0;
                self.state.obs_n = 8.0;
            }
            _ => {
                self.state.prior_a = 0.0;
                self.state.prior_b = 2.5;
                self.state.obs_stat = 2.2;
                self.state.obs_n = 12.0;
                self.state.obs_sigma = 1.5;
            }
        }
    }

    fn render_conjugate_readouts(&self, ui: &mut egui::Ui) {
        let m = &self.metrics;
        ui.strong("Posterior Summary");
        ui.label(format!("Prior Mean:      {:.4}", m.prior_mean));
        ui.label(format!("Posterior Mean:  {:.4}", m.posterior_mean));
        ui.label(format!("Posterior Std:   {:.4}", m.posterior_std));
        ui.label(format!(
            "95% Credible CI: [{:.4}, {:.4}]",
            m.ci95[0], m.ci95[1]
        ));
        ui.label(format!("Log Evidence:    {:.4}", m.log_evidence));
        ui.label(format!("Predictive Mean: {:.4}", m.predictive_mean));
    }

    fn render_conjugate_plot(&self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let m = &self.metrics;
        let plot_resp = Plot::new("prob_conjugate_plot")
            .legend(Legend::default())
            .x_axis_label("Parameter")
            .y_axis_label("Density")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new("Prior p(θ)", PlotPoints::from(m.prior_curve.clone()))
                        .color(p.series_color(1))
                        .style(LineStyle::Dashed { length: 6.0_f32 })
                        .width(2.0_f32),
                );
                plot_ui.line(
                    Line::new(
                        "Posterior p(θ|D)",
                        PlotPoints::from(m.posterior_curve.clone()),
                    )
                    .color(p.series_color(0))
                    .width(2.8_f32),
                );
                plot_ui.vline(
                    VLine::new("95% CI Lower", m.ci95[0])
                        .color(p.accent)
                        .style(LineStyle::Dotted { spacing: 4.0_f32 })
                        .width(1.6_f32),
                );
                plot_ui.vline(
                    VLine::new("95% CI Upper", m.ci95[1])
                        .color(p.accent)
                        .style(LineStyle::Dotted { spacing: 4.0_f32 })
                        .width(1.6_f32),
                );
            });
        let summary = format!(
            "{} posterior mean {:.3} with 95% credible interval [{:.3}, {:.3}]",
            MODEL_NAMES[usize::from(self.state.model.min(2))],
            m.posterior_mean,
            m.ci95[0],
            m.ci95[1]
        );
        register_canvas_accessibility(
            ui,
            &plot_resp.response,
            CanvasSemanticRole::GraphicsDocument,
            "Conjugate Bayesian Prior vs Posterior Plot",
            Some(&summary),
        );
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for ConjugateUpdaterTool {
    fn theory_description(&self) -> String {
        "Closed-form conjugate Bayesian inference ($p(\\theta\\mid D) \\propto p(D\\mid\\theta)p(\\theta)$) for Beta-Binomial, Gamma-Poisson, and Normal-Normal models with exact 95% equal-tailed credible intervals and log marginal likelihood $\\ln p(D)$.".into()
    }
    fn phonetic_description(&self) -> String {
        "Conjugate Bayesian updater comparing prior and posterior densities with ninety five percent credible intervals and log marginal evidence".into()
    }
    fn theory_citation(&self) -> String {
        "Gelman et al. (2013), Bayesian Data Analysis (3rd ed.), Chapter 2".into()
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
            "obs_n".to_string(),
            ParameterConstraint {
                min: 1.0,
                max: 200.0,
                step: 1.0,
            },
        )])
    }
}

pub const PRESET_CONJ_AB_TEST: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Beta-Binomial Conversion Rate Update",
    "domain": "probability_bayesian",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "model": 0,
    "prior_a": 2.0,
    "prior_b": 5.0,
    "obs_stat": 14.0,
    "obs_n": 30.0,
    "obs_sigma": 1.5
  }
}"#;

pub const PRESET_CONJ_POISSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Gamma-Poisson Event Rate Inference",
    "domain": "probability_bayesian",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "model": 1,
    "prior_a": 2.0,
    "prior_b": 1.0,
    "obs_stat": 24.0,
    "obs_n": 8.0,
    "obs_sigma": 1.5
  }
}"#;

inventory::submit! {
    ToolMetadata {
        id: "ConjugateUpdaterTool",
        display_name: "Conjugate Bayesian Updater",
        domain: "probability_bayesian",
        tags: &["bayesian", "conjugate", "posterior", "credible_interval"],
        legacy_aliases: &[],
        module_tokens: &["engine_prob"],
        paper_tokens: &[],
        default_priority: 2,
        build: || Box::new(ConjugateUpdaterTool::default()),
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "prob_conj_ab_starter",
        title: "Beta-Binomial Conversion Update",
        description: "Updates a Beta(2, 5) prior with 14/30 observed conversions and computes the 95% credible interval.",
        category: "Probability & Bayesian",
        icon: "🎯",
        domain: "probability_bayesian",
        tool_name: Some("ConjugateUpdaterTool"),
        preset_generator: || PRESET_CONJ_AB_TEST,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "prob_conj_poisson_starter",
        title: "Gamma-Poisson Rate Inference",
        description: "Updates a Gamma(2, 1) rate prior with 24 observed arrivals over 8 exposure intervals.",
        category: "Probability & Bayesian",
        icon: "⏱",
        domain: "probability_bayesian",
        tool_name: Some("ConjugateUpdaterTool"),
        preset_generator: || PRESET_CONJ_POISSON,
    }
}
