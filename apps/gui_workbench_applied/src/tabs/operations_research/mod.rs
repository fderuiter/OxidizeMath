#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::{ExportCapabilities, InteractiveTool};
use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;
use oxidizemath::or::OrScratch;

/// `engine_inv_net` (a module).
pub mod engine_inv_net;
/// `engine_route_sched` (a module).
pub mod engine_route_sched;
/// `presets` (a module).
pub mod presets;
/// `state` (a module).
pub mod state;
mod ui;
mod ui_controls;

use engine_inv_net::{compute_inventory, compute_network, InventoryCache, NetworkCache};
use engine_route_sched::{compute_routing, compute_scheduling, RoutingCache, SchedulingCache};
use state::{OrState, OrView};

/// `OperationsResearchTab` (a struct).
pub struct OperationsResearchTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for OperationsResearchTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("operations_research"),
        }
    }
}

impl ExplorerTab for OperationsResearchTab {
    fn name(&self) -> &'static str {
        "Operations Research"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "operations_research");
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
        id: "operations_research",
        display_name: "Operations Research",
        academic_domain: crate::app::AcademicDomain::AppliedMath,
        legacy_aliases: &["or"],
        module_tokens: &["or"],
        paper_tokens: &[],
        order: 35,
        build: || Box::new(OperationsResearchTab::default()),
    }
}

/// `OrWorkbenchTool` (a struct).
pub struct OrWorkbenchTool {
    pub(crate) state: OrState,
    pub(crate) scratch: OrScratch,
    pub(crate) inventory_cache: Option<InventoryCache>,
    pub(crate) network_cache: Option<NetworkCache>,
    pub(crate) routing_cache: Option<RoutingCache>,
    pub(crate) scheduling_cache: Option<SchedulingCache>,
    pub(crate) status_msg: Option<(String, bool)>,
}

impl Default for OrWorkbenchTool {
    fn default() -> Self {
        let mut tool = Self {
            state: OrState::default(),
            scratch: OrScratch::with_capacity(128 * 1024),
            inventory_cache: None,
            network_cache: None,
            routing_cache: None,
            scheduling_cache: None,
            status_msg: None,
        };
        tool.recompute_active_view();
        tool
    }
}

impl OrWorkbenchTool {
    pub(crate) fn recompute_active_view(&mut self) {
        match self.state.view {
            OrView::Inventory => {
                self.inventory_cache = Some(compute_inventory(&self.state, &mut self.scratch));
            }
            OrView::Network => {
                self.network_cache = Some(compute_network(&self.state, &mut self.scratch));
            }
            OrView::Routing => {
                self.routing_cache = Some(compute_routing(&self.state, &mut self.scratch));
            }
            OrView::Scheduling => {
                self.scheduling_cache = Some(compute_scheduling(&self.state, &mut self.scratch));
            }
        }
    }
}

impl InteractiveTool for OrWorkbenchTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Operations Research Workbench"
    }

    fn domain(&self) -> &'static str {
        "operations_research"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let panel_id = crate::framework::scoped_panel_id(parent_ui, "or_workbench_side_panel");
        crate::framework::PaneSidePanel::left(panel_id).show_inside(parent_ui, |ui| {
            self.show_controls_panel(ui);
        });
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            self.show_main_workbench(ui);
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for OrWorkbenchTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for OrWorkbenchTool {
    fn has_finite_parameters(&self) -> bool {
        self.state.has_finite_parameters()
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&self.state)
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&self.state).ok()
    }

    fn save_url_state(&self) -> Option<String> {
        serde_json::to_string(&self.state).ok()
    }

    fn try_load_state(&mut self, state_json: &str) -> Result<(), crate::GuiError> {
        let parsed: OrState = serde_json::from_str(state_json)
            .map_err(|e| format!("Invalid OrWorkbenchTool state: {e}"))?;
        parsed.validate()?;
        self.state = parsed;
        self.inventory_cache = None;
        self.network_cache = None;
        self.routing_cache = None;
        self.scheduling_cache = None;
        self.recompute_active_view();
        Ok(())
    }
}

impl crate::framework::ToolExporter for OrWorkbenchTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        match self.state.view {
            OrView::Inventory => self
                .inventory_cache
                .as_ref()
                .map(|c| {
                    vec![
                        ("EOQ Total Cost".into(), c.eoq_curve.clone()),
                        ("Wagner-Whitin Orders".into(), c.ww_curve.clone()),
                    ]
                })
                .unwrap_or_default(),
            OrView::Network => self
                .network_cache
                .as_ref()
                .map(|c| vec![("Min-Cost Arc Flows".into(), c.flow_bars.clone())])
                .unwrap_or_default(),
            OrView::Routing => self
                .routing_cache
                .as_ref()
                .map(|c| vec![("Held-Karp TSP Tour".into(), c.tsp_polyline.clone())])
                .unwrap_or_default(),
            OrView::Scheduling => self
                .scheduling_cache
                .as_ref()
                .map(|c| vec![("CPM Task Windows (ES, EF)".into(), c.gantt_points.clone())])
                .unwrap_or_default(),
        }
    }
}

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "OrWorkbenchTool",
        display_name: "Operations Research Workbench",
        domain: "operations_research",
        tags: &["or", "inventory", "eoq", "network", "flow", "tsp", "cvrp", "vrptw", "cpm", "scheduling", "rcpsp"],
        legacy_aliases: &[],
        module_tokens: &["or"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(OrWorkbenchTool::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for OrWorkbenchTool {
    fn theory_description(&self) -> String {
        "Operations Research workbench uniting inventory control (EOQ, (Q,R), Wagner-Whitin, Howard (s,S) MDP, newsvendor, bullwhip), network optimization (Hungarian assignment, min-cost flow, 0-1 knapsack, 1-swap facility location), vehicle routing (Held-Karp TSP, 2-opt, Clarke-Wright CVRP, Solomon VRPTW), and project/shop scheduling (CPM, Johnson flow-shop, job-shop, serial RCPSP) over a reused OrScratch arena.".into()
    }

    fn phonetic_description(&self) -> String {
        "Operations research workbench for inventory control, network flows, vehicle routing, and critical path scheduling".into()
    }

    fn theory_citation(&self) -> String {
        "Hillier & Lieberman (2021) Introduction to Operations Research; Held & Karp (1962); Clarke & Wright (1964); Wagner & Whitin (1958); Johnson (1954)".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        let mut map = std::collections::HashMap::new();
        map.insert(
            "Inventory".into(),
            "EOQ, (Q,R) safety stock, Wagner-Whitin, (s,S) MDP, newsvendor, and bullwhip".into(),
        );
        map.insert("Network".into(), "Hungarian assignment, successive shortest-path min-cost flow, 0-1 knapsack, and facility location".into());
        map.insert(
            "Routing".into(),
            "Exact Held-Karp TSP, 2-opt improvement, Clarke-Wright CVRP, and Solomon VRPTW".into(),
        );
        map.insert(
            "Scheduling".into(),
            "Critical Path Method Gantt, Johnson 2-machine flow-shop, job-shop, and serial RCPSP"
                .into(),
        );
        map
    }
}

// [cite:or]

#[cfg(test)]
mod tests;
