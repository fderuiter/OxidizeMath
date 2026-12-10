#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

/// `cera` (a module).
pub mod cera;
/// `co2_projections` (a module).
pub mod co2_projections;
/// `temperature` (a module).
pub mod temperature;

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

/// `ClimateTab` (a struct).
pub struct ClimateTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for ClimateTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("climate"),
        }
    }
}

impl ExplorerTab for ClimateTab {
    fn name(&self) -> &'static str {
        "Climate"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "climate");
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
        id: "climate",
        display_name: "Climate",
        academic_domain: crate::app::AcademicDomain::Climate,
        legacy_aliases: &[],
        module_tokens: &["climate"],
        paper_tokens: &[],
        order: 50,
        build: || Box::new(ClimateTab::default()),
    }
}

// [cite:graph_parameters_rust]
