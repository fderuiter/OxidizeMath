#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

#[cfg(feature = "medicine")]
pub mod cortical_morphometry;
/// `hodgkin_huxley` (a module).
pub mod hodgkin_huxley;
/// `neural_network_viz` (a module).
pub mod neural_network_viz;
/// `spike_analysis` (a module).
pub mod spike_analysis;

/// `NeuroscienceTab` (a struct).
pub struct NeuroscienceTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for NeuroscienceTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("neuroscience"),
        }
    }
}

impl ExplorerTab for NeuroscienceTab {
    fn name(&self) -> &'static str {
        "Neuroscience"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "neuroscience");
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
        id: "neuroscience",
        display_name: "Neuroscience",
        academic_domain: crate::app::AcademicDomain::Biology,
        legacy_aliases: &[],
        module_tokens: &[],
        paper_tokens: &["computational_biology"],
        order: 41,
        build: || Box::new(NeuroscienceTab::default()),
    }
}

// [cite:biology]
