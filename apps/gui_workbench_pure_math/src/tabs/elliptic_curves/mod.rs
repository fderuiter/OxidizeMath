#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

// [cite:modular_polynomials_review]
// [cite:hurwitz_kronecker]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

pub mod atlas;
mod chord_tangent_canvas;
mod chord_tangent_scene;
/// `chord_tangent_tool` (a module).
pub mod chord_tangent_tool;
mod chord_tangent_ui;
pub mod handoff;
/// `modular_invariants_tool` (a module).
pub mod modular_invariants_tool;
mod modular_invariants_ui;
pub mod observables;
pub(crate) mod singular_scene;
mod starter_packs;
pub use observables::CHALLENGE_HASSE_WEIL_BOUNDARY_P23;

#[cfg(test)]
mod atlas_challenge_tests;
#[cfg(test)]
mod tests;

/// Pure Math tab for short-Weierstrass elliptic curve geometry and modular invariants.
pub struct EllipticCurvesTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for EllipticCurvesTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("elliptic_curves"),
        }
    }
}

impl ExplorerTab for EllipticCurvesTab {
    fn name(&self) -> &'static str {
        "Elliptic Curves"
    }

    fn academic_domain(&self) -> &'static str {
        "Pure Math"
    }

    fn url_slug(&self) -> &'static str {
        "elliptic_curves"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "elliptic_curves");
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
        id: "elliptic_curves",
        display_name: "Elliptic Curves",
        academic_domain: crate::app::AcademicDomain::PureMath,
        legacy_aliases: &[],
        module_tokens: &["modular_polynomials_review", "hurwitz_kronecker"],
        paper_tokens: &[],
        order: 26,
        build: || Box::new(EllipticCurvesTab::default()),
    }
}
