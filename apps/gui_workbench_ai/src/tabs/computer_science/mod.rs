#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

/// `coding_lab` (a module).
pub mod coding_lab;
/// `cryptography_lab` (a module).
pub mod cryptography_lab;
/// `dsp_lab` (a module).
pub mod dsp_lab;
/// `formal_verification` (a module).
pub mod formal_verification;
/// `streaming_sketches` (a module).
pub mod streaming_sketches;
/// `systems_queueing` (a module).
pub mod systems_queueing;
/// `vision_registration` (a module).
pub mod vision_registration;

#[cfg(test)]
mod tests;

/// Unified Computer Science workbench tab backed by [`crate::framework::SimulationFramework`].
pub struct ComputerScienceTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for ComputerScienceTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("cs"),
        }
    }
}

impl ExplorerTab for ComputerScienceTab {
    fn name(&self) -> &'static str {
        "Computer Science"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "cs");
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
        id: "cs",
        display_name: "Computer Science",
        academic_domain: crate::app::AcademicDomain::ComputerScience,
        legacy_aliases: &["computer_science"],
        module_tokens: &["cs"],
        paper_tokens: &[],
        order: 70,
        build: || Box::new(ComputerScienceTab::default()),
    }
}

// [cite:cs]
