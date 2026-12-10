#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

/// `chladni_wave_tank` (a module).
pub mod chladni_wave_tank;
/// `complex_mapping` (a module).
pub mod complex_mapping;
/// `ode` (a module).
pub mod ode;
/// `riemann` (a module).
pub mod riemann;

/// `AnalysisTab` (a struct).
pub struct AnalysisTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for AnalysisTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("analysis"),
        }
    }
}

impl ExplorerTab for AnalysisTab {
    fn name(&self) -> &'static str {
        "Analysis & Calculus"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "analysis");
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
        id: "analysis",
        display_name: "Analysis & Calculus",
        academic_domain: crate::app::AcademicDomain::PureMath,
        legacy_aliases: &[],
        module_tokens: &["pure_math", "math_commons"],
        paper_tokens: &[],
        order: 20,
        build: || Box::new(AnalysisTab::default()),
    }
}

// [cite:graph_parameters_rust]
