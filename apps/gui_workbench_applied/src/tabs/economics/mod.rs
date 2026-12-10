#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::{ExportCapabilities, InteractiveTool};
use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

/// `engine_econ_macro` (a module).
pub mod engine_econ_macro;
/// `engine_social_ts` (a module).
pub mod engine_social_ts;
/// `presets` (a module).
pub mod presets;
/// `state` (a module).
pub mod state;
mod ui;
mod ui_controls;

use engine_econ_macro::{
    compute_econometrics, compute_macroeconomics, EconometricsCache, MacroeconomicsCache,
};
use engine_social_ts::{
    compute_social_choice, compute_time_series, SocialChoiceCache, TimeSeriesCache,
};
use state::{EconomicsState, EconomicsView};

/// `EconomicsTab` (a struct).
pub struct EconomicsTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for EconomicsTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("economics"),
        }
    }
}

impl ExplorerTab for EconomicsTab {
    fn name(&self) -> &'static str {
        "Economics"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "economics");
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
        id: "economics",
        display_name: "Economics",
        academic_domain: crate::app::AcademicDomain::AppliedMath,
        legacy_aliases: &[],
        module_tokens: &["economics"],
        paper_tokens: &[],
        order: 36,
        build: || Box::new(EconomicsTab::default()),
    }
}

/// `EconomicsWorkbenchTool` (a struct).
pub struct EconomicsWorkbenchTool {
    pub(crate) state: EconomicsState,
    pub(crate) econ_cache: Option<EconometricsCache>,
    pub(crate) macro_cache: Option<MacroeconomicsCache>,
    pub(crate) social_cache: Option<SocialChoiceCache>,
    pub(crate) ts_cache: Option<TimeSeriesCache>,
    pub(crate) status_msg: Option<(String, bool)>,
}

impl Default for EconomicsWorkbenchTool {
    fn default() -> Self {
        let mut tool = Self {
            state: EconomicsState::default(),
            econ_cache: None,
            macro_cache: None,
            social_cache: None,
            ts_cache: None,
            status_msg: None,
        };
        tool.recompute_active_view();
        tool
    }
}

impl EconomicsWorkbenchTool {
    pub(crate) fn recompute_active_view(&mut self) {
        match self.state.view {
            EconomicsView::Econometrics => {
                self.econ_cache = Some(compute_econometrics(&self.state));
            }
            EconomicsView::Macroeconomics => {
                self.macro_cache = Some(compute_macroeconomics(&self.state));
            }
            EconomicsView::SocialChoice => {
                self.social_cache = Some(compute_social_choice(&self.state));
            }
            EconomicsView::TimeSeries => {
                self.ts_cache = Some(compute_time_series(&self.state));
            }
        }
    }
}

impl InteractiveTool for EconomicsWorkbenchTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Economics Workbench"
    }

    fn domain(&self) -> &'static str {
        "economics"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let panel_id = crate::framework::scoped_panel_id(parent_ui, "econ_workbench_side_panel");
        crate::framework::PaneSidePanel::left(panel_id).show_inside(parent_ui, |ui| {
            self.show_controls_panel(ui);
        });
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.show_main_workbench(ui);
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for EconomicsWorkbenchTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for EconomicsWorkbenchTool {
    fn has_finite_parameters(&self) -> bool {
        self.state.has_finite_parameters()
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&self.state)
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&self.state).ok()
    }

    fn save_url_state(&self) -> Option<String> {
        serde_json::to_string(&self.state).ok()
    }

    fn try_load_state(&mut self, state_json: &str) -> Result<(), crate::GuiError> {
        let parsed: EconomicsState = serde_json::from_str(state_json)
            .map_err(|e| format!("Invalid EconomicsWorkbenchTool state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.econ_cache = None;
        self.macro_cache = None;
        self.social_cache = None;
        self.ts_cache = None;
        self.recompute_active_view();
        Ok(())
    }
}

impl crate::framework::ToolExporter for EconomicsWorkbenchTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        match self.state.view {
            EconomicsView::Econometrics => self
                .econ_cache
                .as_ref()
                .map(|c| {
                    vec![
                        ("OLS Fitted Line".into(), c.ols_fit_line.clone()),
                        ("2SLS Fitted Line".into(), c.tsls_fit_line.clone()),
                    ]
                })
                .unwrap_or_default(),
            EconomicsView::Macroeconomics => self
                .macro_cache
                .as_ref()
                .map(|c| {
                    vec![
                        ("Aiyagari Wealth Distribution".into(), c.wealth_dist.clone()),
                        ("Kalman Filtered State".into(), c.kalman_states.clone()),
                    ]
                })
                .unwrap_or_default(),
            EconomicsView::SocialChoice => self
                .social_cache
                .as_ref()
                .map(|c| {
                    vec![
                        ("Borda Scores".into(), c.borda_bars.clone()),
                        ("Shapley Values".into(), c.shapley_bars.clone()),
                    ]
                })
                .unwrap_or_default(),
            EconomicsView::TimeSeries => self
                .ts_cache
                .as_ref()
                .map(|c| {
                    vec![
                        ("SVAR Own IRF".into(), c.irf_own.clone()),
                        ("GARCH(1,1) Volatility".into(), c.garch_vol_curve.clone()),
                    ]
                })
                .unwrap_or_default(),
        }
    }
}

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "EconomicsWorkbenchTool",
        display_name: "Economics Workbench",
        domain: "economics",
        tags: &["economics", "econometrics", "ols", "2sls", "gmm", "did", "dsge", "aiyagari", "hank", "voting", "shapley", "var", "garch"],
        legacy_aliases: &[],
        module_tokens: &["economics"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(EconomicsWorkbenchTool::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for EconomicsWorkbenchTool {
    fn theory_description(&self) -> String {
        "Computational Economics workbench covering Econometrics (OLS HC0-HC3/HAC, 2SLS, two-step GMM, TWFE DiD, ZIP count EM), Macroeconomics (Blanchard-Kahn QZ DSGE, Aiyagari HANK equilibrium, Kalman state filtering), Social Choice (Condorcet, Schulze, Borda, IRV, Gale-Shapley, Shapley values), and Time Series (VAR(p), Cholesky SVAR IRF, FEVD, ARCH, GARCH(1,1)).".into()
    }

    fn phonetic_description(&self) -> String {
        "Economics workbench for econometrics, macroeconomics, social choice, and multivariate time series".into()
    }

    fn theory_citation(&self) -> String {
        "Blanchard & Kahn (1980); Aiyagari (1994); Bollerslev (1986); Sims (1980); Gale & Shapley (1962); Shapley (1953)".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        let mut map = std::collections::HashMap::new();
        map.insert(
            "Econometrics".into(),
            "OLS (HC0-HC3/HAC), 2SLS, two-step GMM, TWFE DiD, and ZIP count inference".into(),
        );
        map.insert(
            "Macroeconomics".into(),
            "Blanchard-Kahn DSGE, Aiyagari HANK stationary equilibrium, and Kalman filtering"
                .into(),
        );
        map.insert(
            "Social Choice".into(),
            "Condorcet, Schulze, Borda, IRV, Gale-Shapley matching, and Shapley values".into(),
        );
        map.insert(
            "Time Series".into(),
            "VAR(p), Cholesky SVAR impulse responses, FEVD, ARCH, and GARCH(1,1)".into(),
        );
        map
    }
}

// [cite:economics]

#[cfg(test)]
mod tests;
