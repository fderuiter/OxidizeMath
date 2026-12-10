//! UI controls, trace & posterior density plots, `TheoryDescribable`, and starter presets for
//! [`super::mcmc_tool::McmcDiagnosticsTool`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:engine_prob]

use super::mcmc_tool::McmcDiagnosticsTool;
use super::render_tool_header;
use crate::accessibility::{register_canvas_accessibility, CanvasSemanticRole};
use crate::app::SemanticPalette;
use crate::framework::{scoped_panel_id, PaneSidePanel, StarterPresetMetadata, ToolMetadata};
use eframe::egui::{self, RichText};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};

const SAMPLER_NAMES: [&str; 4] = [
    "Random-Walk Metropolis-Hastings",
    "Hamiltonian Monte Carlo (HMC)",
    "No-U-Turn Sampler (NUTS)",
    "Mean-Field ADVI (Variational)",
];

impl McmcDiagnosticsTool {
    pub(super) fn render_mcmc_inside(&mut self, parent_ui: &mut egui::Ui) {
        let mut changed = false;
        let panel_id = scoped_panel_id(parent_ui, "prob_mcmc_controls");
        PaneSidePanel::left(panel_id)
            .default_width(310.0)
            .show_inside(parent_ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    render_tool_header(ui, "MCMC & ADVI Diagnostics");
                    changed |= self.render_mcmc_controls(ui);
                    ui.separator();
                    self.render_mcmc_readouts(ui);
                });
            });
        if changed {
            self.recompute();
        }
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            let avail_h = ui.available_height().max(260.0);
            let half_h = (avail_h * 0.48).max(120.0);
            self.render_posterior_plot(ui, half_h);
            ui.add_space(6.0);
            self.render_trace_plot(ui, half_h);
        });
    }

    fn render_mcmc_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        egui::ComboBox::from_label("Inference Engine")
            .selected_text(SAMPLER_NAMES[usize::from(self.state.sampler.min(3))])
            .show_ui(ui, |ui| {
                for (idx, name) in SAMPLER_NAMES.iter().enumerate() {
                    if ui
                        .selectable_value(&mut self.state.sampler, idx as u8, *name)
                        .clicked()
                    {
                        self.state.step_size = if idx == 3 { 0.08 } else { 0.25 };
                        changed = true;
                    }
                }
            });
        changed |= ui
            .add(egui::Slider::new(&mut self.state.target_mean, -5.0..=5.0).text("Target μ"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.target_std, 0.2..=3.0).text("Target σ"))
            .changed();
        let step_label = if self.state.sampler == 3 {
            "Learning Rate"
        } else {
            "Step Size ε"
        };
        let step_range = if self.state.sampler == 3 {
            0.01..=0.25
        } else {
            0.05..=1.5
        };
        changed |= ui
            .add(egui::Slider::new(&mut self.state.step_size, step_range).text(step_label))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.n_draws, 60..=400).text("Draws / Iters"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.seed, 1..=9999).text("RNG Seed"))
            .changed();
        changed
    }

    fn render_mcmc_readouts(&self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let m = &self.metrics;
        ui.strong("Convergence Diagnostics");
        ui.label(format!("Estimated Mean: {:.4}", m.est_mean));
        ui.label(format!("Estimated Std:  {:.4}", m.est_std));
        ui.label(format!("{}: {:.4}", m.metric_label, m.metric_value));
        let rhat_color = if m.split_r_hat <= 1.05 {
            p.success
        } else if m.split_r_hat <= 1.15 {
            p.warning
        } else {
            p.error
        };
        ui.horizontal(|ui| {
            ui.label("Split-R̂:");
            ui.label(
                RichText::new(format!("{:.4}", m.split_r_hat))
                    .strong()
                    .color(rhat_color),
            );
        });
        ui.label(format!("Effective Sample Size (ESS): {:.1}", m.ess));
    }

    fn render_posterior_plot(&self, ui: &mut egui::Ui, height: f32) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let m = &self.metrics;
        let approx_label = if self.state.sampler == 3 {
            "ADVI Variational q(θ)"
        } else {
            "MCMC Posterior Histogram"
        };
        let resp = Plot::new("prob_mcmc_posterior_plot")
            .height(height)
            .legend(Legend::default())
            .x_axis_label("θ")
            .y_axis_label("Density")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(approx_label, PlotPoints::from(m.approx_curve.clone()))
                        .color(p.series_color(1))
                        .width(2.0_f32),
                );
                plot_ui.line(
                    Line::new(
                        "Exact Posterior p(θ|D)",
                        PlotPoints::from(m.exact_pdf.clone()),
                    )
                    .color(p.series_color(0))
                    .style(LineStyle::Dashed { length: 6.0_f32 })
                    .width(2.4_f32),
                );
            });
        let summary = format!(
            "{} estimated mean {:.3} vs target {:.3}",
            SAMPLER_NAMES[usize::from(self.state.sampler.min(3))],
            m.est_mean,
            self.state.target_mean
        );
        register_canvas_accessibility(
            ui,
            &resp.response,
            CanvasSemanticRole::GraphicsDocument,
            "Posterior Density Comparison Plot",
            Some(&summary),
        );
    }

    fn render_trace_plot(&self, ui: &mut egui::Ui, height: f32) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let m = &self.metrics;
        let resp = Plot::new("prob_mcmc_trace_plot")
            .height(height)
            .legend(Legend::default())
            .x_axis_label("Draw Index")
            .y_axis_label("θ")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new("Chain 1", PlotPoints::from(m.chain1_trace.clone()))
                        .color(p.series_color(0))
                        .width(1.6_f32),
                );
                if !m.chain2_trace.is_empty() {
                    plot_ui.line(
                        Line::new("Chain 2", PlotPoints::from(m.chain2_trace.clone()))
                            .color(p.accent)
                            .width(1.6_f32),
                    );
                }
            });
        let summary = format!("Split-Rhat {:.3}, ESS {:.1}", m.split_r_hat, m.ess);
        register_canvas_accessibility(
            ui,
            &resp.response,
            CanvasSemanticRole::GraphicsDocument,
            "MCMC Chain Trace Plot",
            Some(&summary),
        );
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for McmcDiagnosticsTool {
    fn theory_description(&self) -> String {
        "Zero-allocation Tier 2 `oxidizemath::engine_prob::mcmc` samplers (Random-Walk MH, leapfrog HMC, Hoffman & Gelman NUTS, and reparameterized Mean-Field ADVI) with Vehtari split-$\\hat{R}$ and autocorrelation Effective Sample Size diagnostics.".into()
    }
    fn phonetic_description(&self) -> String {
        "Markov chain Monte Carlo and variational inference diagnostics workbench with trace plots, split R hat, and effective sample size".into()
    }
    fn theory_citation(&self) -> String {
        "Hoffman & Gelman (2014), JMLR 15; Kucukelbir et al. (2017), JMLR 18; Vehtari et al. (2021), Bayesian Analysis 16(2)".into()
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
            "step_size".to_string(),
            ParameterConstraint {
                min: 0.05,
                max: 1.5,
                step: 0.05,
            },
        )])
    }
}

pub const PRESET_MCMC_NUTS: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "NUTS Dual-Chain Posterior & Split-Rhat",
    "domain": "probability_bayesian",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "sampler": 2,
    "target_mean": 1.5,
    "target_std": 0.8,
    "step_size": 0.25,
    "n_draws": 180,
    "seed": 42
  }
}"#;

pub const PRESET_MCMC_ADVI: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Mean-Field ADVI Variational Posterior Fit",
    "domain": "probability_bayesian",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "sampler": 3,
    "target_mean": -1.2,
    "target_std": 0.65,
    "step_size": 0.08,
    "n_draws": 220,
    "seed": 19
  }
}"#;

inventory::submit! {
    ToolMetadata {
        id: "McmcDiagnosticsTool",
        display_name: "MCMC & ADVI Diagnostics",
        domain: "probability_bayesian",
        tags: &["mcmc", "hmc", "nuts", "advi", "bayesian", "diagnostics"],
        legacy_aliases: &[],
        module_tokens: &["engine_prob"],
        paper_tokens: &[],
        default_priority: 3,
        build: || Box::new(McmcDiagnosticsTool::default()),
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "prob_mcmc_nuts_starter",
        title: "NUTS Dual-Chain Diagnostics",
        description: "Runs two preallocated NUTS chains and computes split-Rhat and Effective Sample Size.",
        category: "Probability & Bayesian",
        icon: "🔗",
        domain: "probability_bayesian",
        tool_name: Some("McmcDiagnosticsTool"),
        preset_generator: || PRESET_MCMC_NUTS,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "prob_mcmc_advi_starter",
        title: "Mean-Field ADVI Variational Fit",
        description: "Optimizes a diagonal Gaussian variational posterior via reparameterized ELBO ascent.",
        category: "Probability & Bayesian",
        icon: "⚡",
        domain: "probability_bayesian",
        tool_name: Some("McmcDiagnosticsTool"),
        preset_generator: || PRESET_MCMC_ADVI,
    }
}
