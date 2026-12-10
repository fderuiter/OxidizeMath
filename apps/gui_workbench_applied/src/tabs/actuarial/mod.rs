#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::{ExportCapabilities, InteractiveTool};
use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;
use oxidizemath::actuarial::reserving::LossTriangle;

/// `engine` (a module).
pub mod engine;
/// `io` (a module).
pub mod io;
/// `state` (a module).
pub mod state;
mod ui;
mod ui_controls;

use engine::{recompute_all, ActuarialCache};
use state::{ActuarialState, ActuarialView};

/// `ActuarialTab` (a struct).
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

/// `ActuarialWorkbenchTool` (a struct).
pub struct ActuarialWorkbenchTool {
    pub(crate) state: ActuarialState,
    pub(crate) cache: ActuarialCache,
    pub(crate) custom_triangle: Option<LossTriangle>,
    pub(crate) status_msg: Option<(String, bool)>,
    pub(crate) triangle_import_rx:
        crate::web_io::FileDialogChannel<Result<(String, String), String>>,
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
            triangle_import_rx: crate::web_io::FileDialogChannel::new(),
        }
    }
}

impl ActuarialWorkbenchTool {
    pub(crate) fn recalculate(&mut self) {
        self.cache = recompute_all(&self.state, self.custom_triangle.as_ref());
    }

    pub(crate) fn trigger_triangle_import(&mut self) {
        crate::web_io::spawn_open_file_dialog(
            self.triangle_import_rx.start(),
            crate::web_io::OpenDialogConfig {
                filter_name: "Loss Triangle (CSV / JSON)",
                extensions: &["csv", "json"],
                accept: ".csv,.json,text/csv,application/json",
                read_error_prefix: "Failed to read loss triangle file",
            },
            |path| {
                crate::web_io::sanitize_download_filename(&path.to_string_lossy(), "triangle.csv")
            },
        );
    }

    pub(crate) fn poll_triangle_import(&mut self) -> bool {
        let Some(outcome) = self.triangle_import_rx.poll() else {
            return false;
        };
        match outcome {
            Ok((filename, payload)) => match io::parse_loss_triangle_payload(&filename, &payload) {
                Ok(tri) => {
                    let size = tri.size;
                    self.custom_triangle = Some(tri);
                    self.recalculate();
                    self.status_msg = Some((
                        format!("Imported {size}x{size} loss triangle from {filename}"),
                        false,
                    ));
                    true
                }
                Err(err) => {
                    self.status_msg = Some((format!("Import failed ({filename}): {err}"), true));
                    false
                }
            },
            Err(err) => {
                self.status_msg = Some((err, true));
                false
            }
        }
    }
}

fn named_points(label: &str, pts: &[egui_plot::PlotPoint]) -> (String, Vec<[f64; 2]>) {
    (
        String::from(label),
        pts.iter().map(|p| [p.x, p.y]).collect(),
    )
}

impl InteractiveTool for ActuarialWorkbenchTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Actuarial Science Workbench"
    }

    fn domain(&self) -> &'static str {
        "actuarial"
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

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for ActuarialWorkbenchTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn challenge_mut(&mut self) -> Option<&mut dyn crate::framework::ToolChallengeHost> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for ActuarialWorkbenchTool {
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
        self.state_bounds().validate_json(state_json)?;
        let parsed: ActuarialState = serde_json::from_str(state_json)
            .map_err(|e| format!("Invalid ActuarialWorkbenchTool state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.recalculate();
        Ok(())
    }
}

impl crate::framework::ToolChallengeHost for ActuarialWorkbenchTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("a_x", self.cache.life.a_x),
            ("discrete_reserve_t", self.cache.life.discrete_reserve_t),
            ("thiele_reserve_t", self.cache.life.thiele_reserve_t),
            ("pareto_ruin_at_u", self.cache.ruin.pareto_ruin_at_u),
            ("total_ibnr", self.cache.reserving.total_ibnr),
            ("scr_995", self.cache.evt.scr_995),
            ("pml_996", self.cache.evt.pml_996),
        ]
    }
}

impl crate::framework::ToolExporter for ActuarialWorkbenchTool {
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
}

const ACTUARIAL_STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "SOA SULT Life Reserves & Solvency II Tail Capital",
    "domain": "actuarial",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "view": "LifeAndThiele",
    "issue_age": 40,
    "duration": 25,
    "face_benefit": 1000000.0,
    "interest_rate": 0.05,
    "gm_a": 0.00022,
    "gm_b": 2.7e-6,
    "gm_c": 1.124,
    "poisson_lambda": 2.0,
    "pareto_alpha": 3.0,
    "pareto_scale": 2.0,
    "safety_loading": 0.25,
    "initial_surplus": 76.0,
    "xl_deductible": 2.0,
    "xl_limit": 4.0,
    "triangle_scale": 1.0,
    "cred_exposure": 20.0,
    "cred_class_mean": 2500.0,
    "cred_collective_mean": 500.0,
    "cred_k": 100.0,
    "gpd_threshold": 10.0,
    "gpd_xi": 0.4,
    "gpd_beta": 8.0,
    "gpd_exceedance_rate": 0.2,
    "copula_rho": 0.45,
    "copula_dim": 4,
    "copula_q": 0.005,
    "copula_t_nu": 4.0
  }
}"#;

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

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "actuarial_sult_solvency_starter",
        title: "SOA SULT Life Reserves & Solvency II Tail Capital",
        description: "Gompertz-Makeham Thiele reserve ODE, heavy-tailed Pareto ruin, Mack (1993) Chain-Ladder IBNR, and Solvency II 99.5% SCR tail copulas.",
        category: "Actuarial Science",
        icon: "📊",
        domain: "actuarial",
        tool_name: Some("ActuarialWorkbenchTool"),
        preset_generator: || ACTUARIAL_STARTER_PRESET_JSON,
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for ActuarialWorkbenchTool {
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
