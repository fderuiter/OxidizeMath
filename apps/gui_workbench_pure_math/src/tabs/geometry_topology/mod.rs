#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

/// `curvature_heatmap` (a module).
pub mod curvature_heatmap;
pub mod custom_surface;
/// `export_utils` (a module).
pub mod export_utils;
/// `hyperbolic_geometry` (a module).
pub mod hyperbolic_geometry;
pub mod knot_braid_studio;
#[cfg(all(feature = "applied", feature = "biology"))]
pub mod riemannian_studio;
#[cfg(all(feature = "applied", feature = "biology"))]
pub mod surface_brush;
#[cfg(all(feature = "applied", feature = "biology"))]
pub mod surface_brush_kernel;
#[cfg(feature = "biology")]
pub mod surface_morphogenesis;
/// `surface_viewer` (a module).
pub mod surface_viewer;
pub mod vietoris_rips;

/// `GeometryTopologyTab` (a struct).
pub struct GeometryTopologyTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for GeometryTopologyTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("geometry_topology"),
        }
    }
}

impl ExplorerTab for GeometryTopologyTab {
    fn name(&self) -> &'static str {
        "Geometry & Topology"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "geometry_topology");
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
        id: "geometry_topology",
        display_name: "Geometry & Topology",
        academic_domain: crate::app::AcademicDomain::PureMath,
        legacy_aliases: &[],
        module_tokens: &["pure_math", "math_commons"],
        paper_tokens: &[],
        order: 22,
        build: || Box::new(GeometryTopologyTab::default()),
    }
}

// [cite:graph_parameters_rust]
// [cite:knot_braid_topology]
