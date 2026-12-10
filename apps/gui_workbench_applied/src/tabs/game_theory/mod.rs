#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

#[cfg(feature = "economics")]
pub mod auction;
#[cfg(feature = "analytics")]
pub mod glicko2;
pub mod markov;
#[cfg(feature = "economics")]
/// `replicator` (a module).
pub mod replicator;

/// `GameTheoryTab` (a struct).
pub struct GameTheoryTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for GameTheoryTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("game_theory"),
        }
    }
}

impl ExplorerTab for GameTheoryTab {
    fn name(&self) -> &'static str {
        "Game Theory"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "game_theory");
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
        id: "game_theory",
        display_name: "Game Theory",
        academic_domain: crate::app::AcademicDomain::AppliedMath,
        legacy_aliases: &[],
        module_tokens: &["game_theory"],
        paper_tokens: &[],
        order: 30,
        build: || Box::new(GameTheoryTab::default()),
    }
}

// [cite:graph_parameters_rust]
