#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::{ExportCapabilities, InteractiveTool};
use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;
use math_explorer::actuarial::reserving::LossTriangle;

pub mod engine;
pub mod io;
pub mod state;
mod ui;
mod ui_controls;

use engine::{recompute_all, ActuarialCache};
use state::{ActuarialState, ActuarialView};

pub struct ActuarialTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for ActuarialTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("actuarial"),
        }
    }
}

impl ExplorerTab for ActuarialTab {
    fn name(&self) -> &'static str {
        "Actuarial Science"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "actuarial");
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
        id: "actuarial",
        display_name: "Actuarial Science",
        academic_domain: crate::app::AcademicDomain::AppliedMath,
        legacy_aliases: &["actuarial_science"],
        module_tokens: &["actuarial"],
        paper_tokens: &[],
        order: 30,
        build: || Box::new(ActuarialTab::default()),
    }
}

pub struct ActuarialWorkbenchTool {
    pub(crate) state: ActuarialState,
    pub(crate) cache: ActuarialCache,
    pub(crate) custom_triangle: Option<LossTriangle>,
    pub(crate) status_msg: Option<(String, bool)>,
}

impl Default for ActuarialWorkbenchTool {
    fn default() -> Self {
        let state = ActuarialState::default();
        let cache = recompute_all(&state, None);
        Self {
            state,
            cache,
            custom_triangle: None,
            status_msg: None,
        }
    }
}

impl ActuarialWorkbenchTool {
    pub(crate) fn recalculate(&mut self) {
        self.cache = recompute_all(&self.state, self.custom_triangle.as_ref());
    }
}

fn named_points(label: &str, pts: &[egui_plot::PlotPoint]) -> (String, Vec<[f64; 2]>) {
    (
        String::from(label),
        pts.iter().map(|p| [p.x, p.y]).collect(),
    )
}

impl InteractiveTool for ActuarialWorkbenchTool {
    fn theory(&self) -> &dyn scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Actuarial Science Workbench"
    }

    fn domain(&self) -> &'static str {
        "actuarial"
    }

    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        match self.state.view {
            ActuarialView::LifeAndThiele => vec![
                named_points("Thiele Continuous V(t)", &self.cache.life.thiele_curve),
                named_points("Discrete Reserve tVx", &self.cache.life.discrete_curve),
            ],
            ActuarialView::PanjerAndRuin => vec![
                named_points(
                    "Pareto Ruin Probability",
                    &self.cache.ruin.pareto_ruin_curve,
                ),
                named_points(
                    "Exponential Ruin Probability",
                    &self.cache.ruin.exp_ruin_curve,
                ),
            ],
            ActuarialView::ChainLadderCredibility => vec![
                named_points("Latest Paid", &self.cache.reserving.paid_bars),
                named_points("Projected IBNR", &self.cache.reserving.ibnr_bars),
            ],
            ActuarialView::GpdAndTailCopulas => vec![
                named_points("Clayton Tail Crash", &self.cache.evt.clayton_curve),
                named_points("Student-t Tail Crash", &self.cache.evt.student_t_curve),
                named_points("Gaussian Tail Crash", &self.cache.evt.gaussian_curve),
            ],
        }
    }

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

    fn try_load_state(&mut self, state_json: &str) -> Result<(), String> {
        let parsed: ActuarialState = serde_json::from_str(state_json)
            .map_err(|e| format!("Invalid ActuarialWorkbenchTool state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.recalculate();
        Ok(())
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let panel_id =
            crate::framework::scoped_panel_id(parent_ui, "actuarial_workbench_side_panel");
        crate::framework::PaneSidePanel::left(panel_id).show_inside(parent_ui, |ui| {
            self.show_controls_panel(ui);
        });
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.show_main_workbench(ui);
        });
    }
}

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "ActuarialWorkbenchTool",
        display_name: "Actuarial Science Workbench",
        domain: "actuarial",
        tags: &["actuarial", "mortality", "thiele", "panjer", "ruin", "chain-ladder", "gpd", "copula"],
        legacy_aliases: &[],
        module_tokens: &["actuarial"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(ActuarialWorkbenchTool::default()),
    }
}

impl scientific_metadata::theory::TheoryDescribable for ActuarialWorkbenchTool {
    fn theory_description(&self) -> String {
        "Gompertz-Makeham SOA SULT life contingencies, continuous RK4 Thiele reserve ODE, Panjer (a,b,0) aggregate loss recursion, Pollaczek-Khinchine heavy-tailed Pareto ruin, Mack (1993) Chain-Ladder IBNR, Bühlmann-Straub empirical Bayes credibility, Solvency II GPD 99.5% SCR / 99.6% PML, and Clayton/Gumbel/Student-t tail copulas.".into()
    }

    fn phonetic_description(&self) -> String {
        "Actuarial science workbench for life reserves, heavy-tailed ruin, Mack chain-ladder reserving, and Solvency II extreme value capital".into()
    }

    fn theory_citation(&self) -> String {
        "Dickson, Hardy & Waters (2020) Actuarial Mathematics for Life Contingent Risks; Mack (1993, https://doi.org/10.2143/AST.23.2.2005092); Panjer (1981); McNeil, Frey & Embrechts (2015)".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        let mut map = std::collections::HashMap::new();
        map.insert(
            "Life & Thiele".into(),
            "SOA SULT Gompertz-Makeham pricing and RK4 Thiele continuous reserve ODE".into(),
        );
        map.insert(
            "Panjer & Ruin".into(),
            "Panjer (a,b,0) aggregate loss distribution and Pollaczek-Khinchine Pareto ruin".into(),
        );
        map.insert(
            "Chain-Ladder & Credibility".into(),
            "Mack (1993) IBNR with standard errors and Bühlmann-Straub credibility".into(),
        );
        map.insert(
            "GPD & Tail Copulas".into(),
            "Solvency II 99.5% SCR / 99.6% PML and Clayton/Student-t crash amplification".into(),
        );
        map
    }
}

// [cite:actuarial_mathematics]

#[cfg(test)]
mod tests;
