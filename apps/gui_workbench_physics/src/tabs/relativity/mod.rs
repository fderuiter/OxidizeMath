//! Interactive General Relativity tab exposing 3D geodesic integration, Flamm/wormhole
//! embeddings, radial effective potentials, twin clocks, and Christoffel tensor inspection.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

pub mod inspector;
pub mod playground;
pub mod presets;

#[cfg(test)]
pub use inspector::{ChristoffelInspectorTool, InspectorManifold};
#[cfg(test)]
pub use playground::{
    GeodesicInteractionMode, GeodesicMode, GeodesicPlaygroundTool, LensingBackgroundKind,
    SpacetimePreset, ViewportViewMode, MAX_BUNDLE_RAYS,
};

/// Explorer tab grouping curved-spacetime geodesic and tensor inspection tools.
pub struct RelativityTab {
    /// Underlying tool-switching and export simulation framework.
    pub framework: crate::framework::SimulationFramework,
}

impl Default for RelativityTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("relativity"),
        }
    }
}

impl ExplorerTab for RelativityTab {
    fn name(&self) -> &'static str {
        "General Relativity"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "relativity");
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

    fn focused_canvas_id(&self) -> Option<egui::Id> {
        self.framework.focused_canvas_id()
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
        id: "relativity",
        display_name: "General Relativity",
        academic_domain: crate::app::AcademicDomain::Physics,
        legacy_aliases: &[],
        module_tokens: &["general_relativity_geodesics", "general_relativity"],
        paper_tokens: &[],
        order: 17,
        build: || Box::new(RelativityTab::default()),
    }
}

// [cite:general_relativity_geodesics]

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_atlas;
#[cfg(test)]
mod tests_lensing;

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn wasm_relativity_tab_constructs_with_default_tools() {
        let tab = RelativityTab::default();
        assert_eq!(tab.url_slug(), "relativity");
    }
}
