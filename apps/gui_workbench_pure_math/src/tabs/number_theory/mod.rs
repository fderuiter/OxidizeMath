#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

pub mod elliptic_curve_audio;
pub mod elliptic_curve_canvas;
pub mod elliptic_curve_hasse;
pub mod elliptic_curve_playground;
#[cfg(test)]
mod elliptic_curve_tests;
/// `factorization` (a module).
pub mod factorization;
pub mod fractran_machine;
/// `partitions_widget` (a module).
pub mod partitions_widget;
pub mod prime_spiral;
/// `ualbf_widget` (a module).
pub mod ualbf_widget;

/// `NumberTheoryTab` (a struct).
pub struct NumberTheoryTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for NumberTheoryTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("number_theory"),
        }
    }
}

impl ExplorerTab for NumberTheoryTab {
    fn name(&self) -> &'static str {
        "Number Theory"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "number_theory");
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
        id: "number_theory",
        display_name: "Number Theory",
        academic_domain: crate::app::AcademicDomain::PureMath,
        legacy_aliases: &[],
        module_tokens: &["pure_math", "math_commons"],
        paper_tokens: &[],
        order: 21,
        build: || Box::new(NumberTheoryTab::default()),
    }
}

// [cite:graph_parameters_rust]
