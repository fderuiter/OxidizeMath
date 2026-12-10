//! UI controls, `egui_plot` rendering, `TheoryDescribable`, and starter presets for
//! [`super::dist_tool::DistributionExplorerTool`].
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:engine_prob]

use super::dist_tool::DistributionExplorerTool;
use super::render_tool_header;
use crate::accessibility::{register_canvas_accessibility, CanvasSemanticRole};
use crate::app::SemanticPalette;
use crate::framework::{scoped_panel_id, PaneSidePanel, StarterPresetMetadata, ToolMetadata};
use eframe::egui;
use egui_plot::{Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points};

const FAMILY_NAMES: [&str; 8] = [
    "Normal (μ, σ)",
    "Beta (α, β)",
    "Gamma (α, β)",
    "Student-t (ν)",
    "Weibull (k, λ)",
    "GPD (σ, ξ)",
    "Poisson (λ)",
    "Binomial (n, p)",
];

impl DistributionExplorerTool {
    pub(super) fn render_dist_inside(&mut self, parent_ui: &mut egui::Ui) {
        let mut changed = false;
        let panel_id = scoped_panel_id(parent_ui, "prob_dist_controls");
        PaneSidePanel::left(panel_id)
            .default_width(310.0)
            .show_inside(parent_ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    render_tool_header(ui, "Distribution Explorer");
                    changed |= self.render_dist_controls(ui);
                    ui.separator();
                    self.render_dist_readouts(ui);
                });
            });
        if changed {
            self.recompute();
        }
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.render_dist_plot(ui);
        });
    }

    fn render_dist_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        egui::ComboBox::from_label("Family")
            .selected_text(FAMILY_NAMES[usize::from(self.state.family.min(7))])
            .show_ui(ui, |ui| {
                for (idx, name) in FAMILY_NAMES.iter().enumerate() {
                    if ui
                        .selectable_value(&mut self.state.family, idx as u8, *name)
                        .clicked()
                    {
                        self.reset_family_defaults(idx as u8);
                        changed = true;
                    }
                }
            });
        changed |= self.render_family_sliders(ui);
        changed |= ui
            .add(egui::Slider::new(&mut self.state.quantile_p, 0.01..=0.99).text("Quantile p"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.n_samples, 100..=2500).text("MC Samples"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut self.state.seed, 1..=9999).text("RNG Seed"))
            .changed();
        changed |= ui
            .checkbox(&mut self.state.show_cdf, "Overlay CDF F(x)")
            .changed();
        changed
    }

    fn reset_family_defaults(&mut self, family: u8) {
        let (p1, p2) = match family {
            0 => (0.0, 1.2),
            1 => (2.5, 5.0),
            2 => (3.0, 1.5),
            3 => (4.0, 1.0),
            4 => (2.0, 1.5),
            5 => (1.0, 0.2),
            6 => (5.0, 1.0),
            _ => (15.0, 0.35),
        };
        self.state.param1 = p1;
        self.state.param2 = p2;
    }

    fn render_family_sliders(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        match self.state.family {
            0 => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param1, -5.0..=5.0).text("Mean μ"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param2, 0.2..=4.0).text("Std σ"))
                    .changed();
            }
            1 | 2 => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param1, 0.3..=12.0).text("Shape α"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param2, 0.3..=12.0).text("Rate/Shape β"))
                    .changed();
            }
            3 => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param1, 1.5..=30.0).text("DoF ν"))
                    .changed();
            }
            4 => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param1, 0.5..=6.0).text("Shape k"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param2, 0.3..=5.0).text("Scale λ"))
                    .changed();
            }
            5 => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param1, 0.2..=5.0).text("Scale σ"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param2, -0.25..=0.45).text("Tail ξ"))
                    .changed();
            }
            6 => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param1, 0.5..=20.0).text("Rate λ"))
                    .changed();
            }
            _ => {
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param1, 1.0..=40.0).text("Trials n"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut self.state.param2, 0.05..=0.95).text("Prob p"))
                    .changed();
            }
        }
        changed
    }

    fn render_dist_readouts(&self, ui: &mut egui::Ui) {
        let m = &self.metrics;
        ui.strong("Analytical vs Empirical Moments");
        ui.label(format!(
            "Quantile Q({:.2}) = {:.4}",
            self.state.quantile_p, m.quantile_x
        ));
        if let Some(mu) = m.analytical_mean {
            ui.label(format!("Analytical Mean: {mu:.4}"));
        }
        if let Some(sd) = m.analytical_std {
            ui.label(format!("Analytical Std:  {sd:.4}"));
        }
        ui.label(format!("Sample Mean:     {:.4}", m.sample_mean));
        ui.label(format!("Sample Std:      {:.4}", m.sample_std));
    }

    fn render_dist_plot(&self, ui: &mut egui::Ui) {
        let p = SemanticPalette::from_visuals(ui.visuals());
        let m = &self.metrics;
        let plot_resp = Plot::new("prob_dist_explorer_plot")
            .legend(Legend::default())
            .x_axis_label("x")
            .y_axis_label("Density / Probability")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "Empirical Histogram",
                        PlotPoints::from(m.hist_curve.clone()),
                    )
                    .color(p.series_color(1))
                    .width(1.6_f32),
                );
                let pdf_label = if m.is_discrete {
                    "PMF P(X=k)"
                } else {
                    "PDF f(x)"
                };
                plot_ui.line(
                    Line::new(pdf_label, PlotPoints::from(m.pdf_curve.clone()))
                        .color(p.series_color(0))
                        .width(2.6_f32),
                );
                if self.state.show_cdf {
                    plot_ui.line(
                        Line::new("CDF F(x)", PlotPoints::from(m.cdf_curve.clone()))
                            .color(p.accent)
                            .style(LineStyle::Dashed { length: 6.0_f32 })
                            .width(2.0_f32),
                    );
                    plot_ui.points(
                        Points::new(
                            "Quantile (Q(p), p)",
                            vec![[m.quantile_x, self.state.quantile_p]],
                        )
                        .color(p.warning)
                        .shape(MarkerShape::Diamond)
                        .radius(6.5_f32),
                    );
                }
            });
        let summary = format!(
            "{} with quantile {:.3} and sample mean {:.3}",
            FAMILY_NAMES[usize::from(self.state.family.min(7))],
            m.quantile_x,
            m.sample_mean
        );
        register_canvas_accessibility(
            ui,
            &plot_resp.response,
            CanvasSemanticRole::GraphicsDocument,
            "Distribution Explorer Plot",
            Some(&summary),
        );
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for DistributionExplorerTool {
    fn theory_description(&self) -> String {
        "Evaluates `#![no_std]` Tier 2 `engine_prob` univariate continuous and discrete distributions with exact log-densities, regularized incomplete Gamma/Beta CDFs, inverse-CDF quantiles, and deterministic `OxidizeRng` sampling.".into()
    }
    fn phonetic_description(&self) -> String {
        "Probability distribution explorer for continuous and discrete families with quantile and Monte Carlo histogram overlays".into()
    }
    fn theory_citation(&self) -> String {
        "Marsaglia & Tsang (2000), ACM TOMS 26(3); Pickands (1975), Ann. Stat. 3(1)".into()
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
            "quantile_p".to_string(),
            ParameterConstraint {
                min: 0.01,
                max: 0.99,
                step: 0.01,
            },
        )])
    }
}

pub const PRESET_DIST_NORMAL: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Gaussian Density, CDF & 95% Quantile",
    "domain": "probability_bayesian",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "family": 0,
    "param1": 0.0,
    "param2": 1.0,
    "quantile_p": 0.95,
    "seed": 42,
    "n_samples": 800,
    "show_cdf": true
  }
}"#;

pub const PRESET_DIST_BETA: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Beta(2.5, 5.0) Prior Shape & Histogram",
    "domain": "probability_bayesian",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "family": 1,
    "param1": 2.5,
    "param2": 5.0,
    "quantile_p": 0.90,
    "seed": 7,
    "n_samples": 800,
    "show_cdf": true
  }
}"#;

inventory::submit! {
    ToolMetadata {
        id: "DistributionExplorerTool",
        display_name: "Distribution Explorer",
        domain: "probability_bayesian",
        tags: &["probability", "distributions", "quantile", "monte_carlo"],
        legacy_aliases: &[],
        module_tokens: &["engine_prob"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(DistributionExplorerTool::default()),
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "prob_dist_normal_starter",
        title: "Gaussian Density & 95% Quantile",
        description: "Compares analytical Normal PDF/CDF and 95% quantile against seeded OxidizeRng draws.",
        category: "Probability & Bayesian",
        icon: "📊",
        domain: "probability_bayesian",
        tool_name: Some("DistributionExplorerTool"),
        preset_generator: || PRESET_DIST_NORMAL,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "prob_dist_beta_starter",
        title: "Beta(2.5, 5.0) Prior Shape",
        description: "Explores skewed Beta density, incomplete-Beta CDF, and empirical sample histogram.",
        category: "Probability & Bayesian",
        icon: "📈",
        domain: "probability_bayesian",
        tool_name: Some("DistributionExplorerTool"),
        preset_generator: || PRESET_DIST_BETA,
    }
}
