//! Interactive Probability & Bayesian Inference tab hosting Distribution Explorer,
//! Conjugate Bayesian Updater, and MCMC/ADVI Diagnostics workbenches powered by `engine_prob`.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:engine_prob]

use crate::accessibility::AccessibleHoverText;
use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

pub mod conjugate_tool;
mod conjugate_ui;
pub mod dist_tool;
mod dist_ui;
pub mod mcmc_tool;
mod mcmc_ui;

/// Interactive Probability & Bayesian Inference tab (`#tab=probability_bayesian`).
pub struct ProbabilityBayesianTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for ProbabilityBayesianTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("probability_bayesian"),
        }
    }
}

pub(super) fn render_tool_header(ui: &mut egui::Ui, tool_name: &str) {
    ui.horizontal(|ui| {
        ui.heading(tool_name);
        let help_btn = ui
            .add(egui::Button::new("❓").min_size(egui::vec2(24.0, 24.0)))
            .accessible_hover_text(format!("Toggle Theory Context Portal for {tool_name}"));
        if help_btn.clicked() {
            let ctx = ui.ctx();
            let next = !ctx.data(|d| {
                d.get_temp::<bool>(egui::Id::new("SHOW_THEORY_PORTAL"))
                    .unwrap_or(false)
            });
            crate::framework::record_theory_portal_toggle(ctx, help_btn.id, next);
        }
    });
    ui.separator();
}

impl ExplorerTab for ProbabilityBayesianTab {
    fn name(&self) -> &'static str {
        "Probability & Bayesian"
    }

    fn academic_domain(&self) -> &'static str {
        "Applied Math"
    }

    fn url_slug(&self) -> &'static str {
        "probability_bayesian"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "probability_bayesian");
    }

    fn state_revision(&self) -> u64 {
        self.framework.state_revision()
    }

    fn save_state(&self) -> Option<String> {
        self.framework.save_state()
    }

    fn load_state(&mut self, state: &str) {
        self.framework.load_state(state);
    }

    fn select_tool_by_name(&mut self, name: &str) -> bool {
        self.framework.select_tool_by_name(name)
    }

    fn framework(&self) -> Option<&crate::framework::SimulationFramework> {
        Some(&self.framework)
    }

    fn framework_mut(&mut self) -> Option<&mut crate::framework::SimulationFramework> {
        Some(&mut self.framework)
    }
}

inventory::submit! {
    TabDescriptor {
        id: "probability_bayesian",
        display_name: "Probability & Bayesian",
        academic_domain: crate::app::AcademicDomain::AppliedMath,
        legacy_aliases: &["bayesian", "probability"],
        module_tokens: &["engine_prob"],
        paper_tokens: &[],
        order: 33,
        build: || Box::new(ProbabilityBayesianTab::default()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{MathExplorerApp, ThemeMode};

    #[test]
    fn test_probability_bayesian_tab_autodiscovery_and_all_three_tools() {
        crate::test_isolation::reset_thread_local_gui_mocks();
        let app = MathExplorerApp::default();
        let tab = app
            .tabs
            .iter()
            .find(|t| t.url_slug() == "probability_bayesian")
            .expect("ProbabilityBayesianTab must be auto-discovered");
        assert_eq!(tab.name(), "Probability & Bayesian");
        assert_eq!(tab.academic_domain(), "Applied Math");

        let mut local = ProbabilityBayesianTab::default();
        for tool_id in [
            "DistributionExplorerTool",
            "ConjugateUpdaterTool",
            "McmcDiagnosticsTool",
        ] {
            assert!(local.select_tool_by_name(tool_id), "missing {tool_id}");
            assert_eq!(local.active_tool_id(), Some(tool_id));
            let saved = local.save_state().expect("tool must serialize state");
            local.load_state(&saved);
        }
    }

    #[test]
    fn test_probability_bayesian_solvers_and_three_theme_rendering() {
        crate::test_isolation::reset_thread_local_gui_mocks();
        let dist = dist_tool::DistributionExplorerTool::default();
        assert!(!dist.metrics().pdf_curve.is_empty());

        let conj = conjugate_tool::ConjugateUpdaterTool::default();
        assert!(conj.metrics().ci95[0] < conj.metrics().posterior_mean);
        assert!(conj.metrics().posterior_mean < conj.metrics().ci95[1]);

        let mcmc = mcmc_tool::McmcDiagnosticsTool::default();
        assert!(mcmc.metrics().split_r_hat.is_finite());
        assert!(mcmc.metrics().ess > 5.0);

        let ctx = egui::Context::default();
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = MathExplorerApp::default();
        let idx = app
            .tabs
            .iter()
            .position(|t| t.url_slug() == "probability_bayesian")
            .unwrap();
        app.select_tab(&ctx, idx);
        for tool_id in [
            "DistributionExplorerTool",
            "ConjugateUpdaterTool",
            "McmcDiagnosticsTool",
        ] {
            assert!(app.tabs[idx].select_tool_by_name(tool_id));
            for theme in [ThemeMode::Dark, ThemeMode::Light, ThemeMode::HighContrast] {
                app.theme = theme;
                let _ = ctx.run(egui::RawInput::default(), |ctx| {
                    eframe::App::update(&mut app, ctx, &mut frame);
                });
            }
        }
    }
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn wasm_probability_bayesian_tab_and_all_three_tools() {
        let mut tab = ProbabilityBayesianTab::default();
        assert_eq!(tab.url_slug(), "probability_bayesian");
        for id in [
            "DistributionExplorerTool",
            "ConjugateUpdaterTool",
            "McmcDiagnosticsTool",
        ] {
            assert!(tab.select_tool_by_name(id));
        }
    }
}
