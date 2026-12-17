#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

#[cfg(feature = "quantum")]
pub mod band_structure;
#[cfg(feature = "quantum")]
pub mod bcs;
/// `crystal_viewer` (a module).
#[cfg(feature = "quantum")]
pub mod crystal_viewer;
#[cfg(feature = "quantum")]
pub mod datasheet;
/// `ising` (a module).
#[cfg(all(feature = "physics", feature = "quantum"))]
pub mod ising;
#[cfg(all(feature = "physics", feature = "quantum"))]
pub mod quantum_stats;
#[cfg(feature = "physics")]
pub mod sandpile;

/// Explorer tab hosting solid-state band theory, crystal lattices, Ising spins, BCS superconductivity, quantum statistics, and Abelian sandpiles.
pub struct SolidStateTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for SolidStateTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("solid_state"),
        }
    }
}

impl ExplorerTab for SolidStateTab {
    fn name(&self) -> &'static str {
        "Solid State Physics"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "solid_state");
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
        id: "solid_state",
        display_name: "Solid State Physics",
        academic_domain: crate::app::AcademicDomain::Physics,
        legacy_aliases: &[],
        module_tokens: &["solid_state", "stat_mech"],
        paper_tokens: &[],
        order: 14,
        build: || Box::new(SolidStateTab::default()),
    }
}

// [cite:graph_parameters_rust]
