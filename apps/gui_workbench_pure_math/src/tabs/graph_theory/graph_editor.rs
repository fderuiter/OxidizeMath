#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::accessibility::AccessibleHoverText;
use crate::framework::{InteractionContext, InteractiveTool};
use eframe::egui;
use eframe::egui::Pos2;
use oxidizemath::pure_math::graph_theory::{
    graph::Graph,
    layout::{circular_layout, force_directed_layout, grid_layout},
};
use petgraph::graph::NodeIndex;
use std::collections::{BTreeMap, HashMap};

pub mod braess;
mod braess_host;
mod brushes;
mod bus_adapter;
mod canvas;
mod io_export;
mod keyboard;
mod snapshot;

pub use braess::{AffineLatency, BraessCongestionConfig, BraessCongestionLab};
pub use io_export::editor_state_json_from_shared;
#[allow(unused_imports)]
pub use keyboard::{TRANSLATE_STEP_NORMAL, TRANSLATE_STEP_SHIFT};
#[allow(unused_imports)]
pub use snapshot::{
    GraphSnapshot, SerializedGraphState, MAX_GRAPH_EDGES, MAX_GRAPH_NODES, MAX_SNAPSHOTS,
};

#[derive(PartialEq, Eq, Clone, Copy, Debug, Default)]
/// `EditorMode` (an enum).
pub enum EditorMode {
    #[default]
    /// `AddNode` (a variant).
    AddNode,
    /// `AddEdge` (a variant).
    AddEdge,
    /// `ExcitatoryBrush` (a variant).
    ExcitatoryBrush,
    /// `InhibitoryBrush` (a variant).
    InhibitoryBrush,
    /// `HubStamp` (a variant).
    HubStamp,
    /// `SeverStroke` (a variant).
    SeverStroke,
    /// `Remove` (a variant).
    Remove,
}

/// Interactive graph editor with tactile signed brushes and Braess congestion routing laboratory.
pub struct GraphEditorTool {
    graph: Graph<Pos2, f64>,
    node_indices: HashMap<usize, NodeIndex>,
    node_positions: BTreeMap<usize, Pos2>,
    selected_node: Option<usize>,
    pub(crate) edge_anchor: Option<usize>,
    pub(crate) selected_edge: Option<usize>,
    pub(crate) focused_canvas_id: Option<egui::Id>,
    next_node_id: usize,
    pub(crate) edges: Vec<(usize, usize, f64)>,
    dragged_node: Option<usize>,
    mode: EditorMode,
    brush_weight: f64,
    hub_spokes: usize,
    hub_inhibitory: bool,
    brush_trail: Vec<Pos2>,
    last_brushed_node: Option<usize>,
    brush_stroke_undo_pushed: bool,
    hovered_node: Option<usize>,
    hovered_edge: Option<usize>,
    undo_stack: Vec<GraphSnapshot>,
    redo_stack: Vec<GraphSnapshot>,
    pub(crate) revision: u64,
    pub(crate) last_published_revision: u64,
    /// Publishes edges as directed `u -> v` connections on `SharedSimulationBus`.
    pub directed_edges: bool,
    /// Hosted Braess's paradox congestion routing laboratory.
    pub braess: BraessCongestionLab,
    pub(crate) file_io: super::io_helpers::GraphFileIoState,
}

impl Default for GraphEditorTool {
    fn default() -> Self {
        Self {
            graph: Graph::new(),
            node_indices: HashMap::new(),
            node_positions: BTreeMap::new(),
            selected_node: None,
            edge_anchor: None,
            selected_edge: None,
            focused_canvas_id: None,
            next_node_id: 0,
            edges: Vec::new(),
            dragged_node: None,
            mode: EditorMode::AddNode,
            brush_weight: 1.0,
            hub_spokes: 5,
            hub_inhibitory: false,
            brush_trail: Vec::new(),
            last_brushed_node: None,
            brush_stroke_undo_pushed: false,
            hovered_node: None,
            hovered_edge: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            revision: 0,
            last_published_revision: 0,
            directed_edges: false,
            braess: BraessCongestionLab::default(),
            file_io: super::io_helpers::GraphFileIoState::default(),
        }
    }
}

impl InteractiveTool for GraphEditorTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Graph Editor"
    }
    fn domain(&self) -> &'static str {
        "graph_theory"
    }

    fn show_ui(&mut self, ui: &mut egui::Ui) {
        self.sync_workspace_bus(ui.ctx());
        ui.heading("Graph Editor");
        ui.separator();

        canvas::render_mode_and_brush_controls(self, ui);

        ui.separator();
        self.show_undo_redo_toolbar(ui);
        canvas::render_mode_instructions(self, ui);
        ui.separator();
        self.show_clear_button(ui);
        ui.separator();
        self.show_layout_toolbar(ui);
        ui.separator();
        ui.label(format!("Nodes: {}", self.node_positions.len()));
        ui.label(format!("Edges: {}", self.edges.len()));
        self.show_bus_bridge_controls(ui);
        ui.separator();
        self.render_interchange_and_handoff_ui(ui);
        ui.separator();

        let action = self.braess.show_sidebar(ui, &mut self.edges);
        self.apply_braess_action(action);
        self.sync_workspace_bus(ui.ctx());
    }

    fn draw(&mut self, ui: &mut egui::Ui, response: &egui::Response, painter: &egui::Painter) {
        canvas::draw_graph_canvas(self, ui, response, painter);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            input: Some(self),
            persistence: Some(self),
            exporter: Some(self),
            any: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for GraphEditorTool {
    fn input_mut(&mut self) -> Option<&mut dyn crate::framework::ToolInputTarget> {
        Some(self)
    }
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

impl crate::framework::ToolInputTarget for GraphEditorTool {
    fn focused_canvas_id(&self) -> Option<egui::Id> {
        self.focused_canvas_id
    }

    fn on_keyboard(&mut self, ctx: &InteractionContext) {
        keyboard::handle_keyboard(self, ctx);
    }

    fn on_hover(&mut self, ctx: &InteractionContext) {
        self.hovered_node = None;
        self.hovered_edge = None;
        if let Some(pos) = ctx.pointer_pos {
            self.hovered_node = canvas::node_at_pos(self, pos, 15.0);
            if self.hovered_node.is_none() {
                self.hovered_edge = canvas::edge_at_pos(self, pos, 5.0);
            }
        }
    }

    fn on_drag(&mut self, ctx: &InteractionContext) {
        match self.mode {
            EditorMode::AddNode => {
                if ctx.response.drag_started() {
                    if let Some(id) = self.hovered_node {
                        self.push_undo_snapshot();
                        self.dragged_node = Some(id);
                    }
                }
                if ctx.response.dragged() {
                    if let Some(dragged_id) = self.dragged_node {
                        if let Some(node_pos) = self.node_positions.get_mut(&dragged_id) {
                            *node_pos += ctx.delta;
                            self.bump_revision();
                        }
                    }
                }
                if ctx.response.drag_stopped() {
                    self.dragged_node = None;
                }
            }
            EditorMode::ExcitatoryBrush | EditorMode::InhibitoryBrush | EditorMode::SeverStroke => {
                self.dragged_node = None;
                self.handle_brush_or_sever_drag(ctx);
            }
            _ => {
                self.dragged_node = None;
            }
        }
    }

    fn on_click(&mut self, ctx: &InteractionContext) {
        if !ctx.is_clicked
            || self.dragged_node.is_some()
            || ctx.keys_down.contains(&egui::Key::Space)
            || ctx.keys_down.contains(&egui::Key::Enter)
        {
            return;
        }
        let Some(pos) = ctx.pointer_pos else {
            return;
        };
        match self.mode {
            EditorMode::AddNode => {
                self.click_add_node(pos);
            }
            EditorMode::AddEdge if self.braess.config.enabled => {
                self.click_add_edge();
            }
            EditorMode::AddEdge | EditorMode::ExcitatoryBrush | EditorMode::InhibitoryBrush => {
                self.handle_edge_click_selection();
            }
            EditorMode::HubStamp => {
                self.stamp_hub_at(pos);
            }
            EditorMode::Remove | EditorMode::SeverStroke => {
                self.click_remove();
            }
        }
    }
}

impl crate::framework::ToolPersistence for GraphEditorTool {
    fn state_revision(&self) -> u64 {
        self.compute_state_revision()
    }

    fn has_finite_parameters(&self) -> bool {
        self.check_finite_graph() && self.brush_weight.is_finite()
    }

    fn save_state(&self) -> Option<String> {
        self.serialize_borrowed_state()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        (self.load_serialized_state(state)).map_err(crate::GuiError::from)
    }
}

impl crate::framework::ToolExporter for GraphEditorTool {
    fn export_capabilities(&self) -> crate::framework::ExportCapabilities {
        crate::framework::ExportCapabilities::plot()
    }

    fn export_plot_primitives(&self) -> Vec<egui_plot::ExportPrimitive> {
        self.build_editor_plot_primitives()
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        self.build_editor_datasets()
    }
}

impl GraphEditorTool {
    /// Returns true if an undo snapshot is available.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }
    /// Returns true if a redo snapshot is available.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    fn click_add_node(&mut self, pos: Pos2) {
        if self.hovered_node.is_none() {
            if self.node_positions.len() >= MAX_GRAPH_NODES {
                crate::accessibility::announce_status(
                    "Cannot add node: maximum graph node limit reached",
                );
                return;
            }
            let Some(next_id) = self
                .next_node_id
                .checked_add(1)
                .filter(|_| self.next_node_id < u32::MAX as usize)
            else {
                crate::accessibility::announce_status(
                    "Cannot add node: node identifier limit reached",
                );
                return;
            };
            self.push_undo_snapshot();
            let node_id = self.next_node_id;
            let node_index = self.graph.add_node(pos);
            self.node_indices.insert(node_id, node_index);
            self.node_positions.insert(node_id, pos);
            self.next_node_id = next_id;
            self.bump_revision();
        }
    }

    fn handle_edge_click_selection(&mut self) {
        let Some(clicked_id) = self.hovered_node else {
            self.selected_node = None;
            return;
        };
        let Some(selected_id) = self.selected_node else {
            self.selected_node = Some(clicked_id);
            return;
        };
        if selected_id != clicked_id {
            let weight = self.active_signed_weight();
            let existing = self.edges.iter().find(|&&(u, v, _)| {
                (u == selected_id && v == clicked_id) || (v == selected_id && u == clicked_id)
            });
            let same_weight = existing.is_some_and(|&(_, _, w)| (w - weight).abs() < 1e-9);
            if !same_weight {
                if existing.is_none() && self.edges.len() >= MAX_GRAPH_EDGES {
                    crate::accessibility::announce_status(
                        "Cannot add edge: maximum graph edge limit reached",
                    );
                } else {
                    self.push_undo_snapshot();
                    let _ = self.upsert_signed_edge(selected_id, clicked_id, weight);
                }
            }
        }
        self.selected_node = None;
    }

    fn show_undo_redo_toolbar(&mut self, ui: &mut egui::Ui) {
        let m = keyboard::register_keyboard_commands(ui.ctx());
        if crate::app::session::shortcuts::is_workspace_history_active(ui.ctx()) {
            return;
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(self.can_undo(), egui::Button::new("↩ Undo"))
                .accessible_hover_text("Undo the last graph modification (Ctrl+Z / Cmd+Z)")
                .clicked()
            {
                self.undo();
            }
            if ui
                .add_enabled(self.can_redo(), egui::Button::new("↪ Redo"))
                .accessible_hover_text(
                    "Redo the last undone graph modification (Ctrl+Y / Cmd+Shift+Z)",
                )
                .clicked()
            {
                self.redo();
            }
        });
        ui.separator();
        keyboard::consume_toolbar_undo_redo(self, ui, m);
    }

    fn show_clear_button(&mut self, ui: &mut egui::Ui) {
        if ui
            .button("🔄 Clear Graph")
            .accessible_hover_text("Remove all nodes and edges and start with a fresh graph")
            .clicked()
            && (!self.node_positions.is_empty() || !self.edges.is_empty())
        {
            self.push_undo_snapshot();
            self.graph = Graph::new();
            self.node_indices.clear();
            self.node_positions.clear();
            self.edges.clear();
            self.braess.edge_latencies.clear();
            self.selected_node = None;
            self.edge_anchor = None;
            self.selected_edge = None;
            self.next_node_id = 0;
            self.bump_revision();
            if self.braess.config.enabled {
                self.recompute_braess();
            }
        }
    }

    fn show_layout_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.label("Auto Layout:");
        ui.horizontal(|ui| {
            let bounds = (100.0, 100.0, 700.0, 500.0);
            if ui
                .button("⭕ Circular")
                .accessible_hover_text("Arrange nodes in a circle")
                .clicked()
                && !self.node_positions.is_empty()
            {
                self.push_undo_snapshot();
                let layout = circular_layout(&self.graph, bounds);
                self.apply_layout(&layout);
            }
            if ui
                .button("▦ Grid")
                .accessible_hover_text("Arrange nodes in a grid layout")
                .clicked()
                && !self.node_positions.is_empty()
            {
                self.push_undo_snapshot();
                let layout = grid_layout(&self.graph, bounds);
                self.apply_layout(&layout);
            }
            if ui
                .button("🧲 Force-Directed")
                .accessible_hover_text("Arrange nodes using force-directed physics")
                .clicked()
                && !self.node_positions.is_empty()
            {
                self.push_undo_snapshot();
                let layout = force_directed_layout(&self.graph, bounds, 100);
                self.apply_layout(&layout);
            }
        });
    }

    fn apply_layout(&mut self, layout: &HashMap<NodeIndex, (f32, f32)>) {
        for (&id, &node_idx) in &self.node_indices {
            if let Some(&(x, y)) = layout.get(&node_idx) {
                self.node_positions.insert(id, Pos2::new(x, y));
            }
        }
        self.rebuild_graph();
        self.bump_revision();
    }

    pub(crate) fn rebuild_graph(&mut self) {
        self.graph = Graph::new();
        self.node_indices.clear();
        for (&id, &pos) in &self.node_positions {
            let idx = self.graph.add_node(pos);
            self.node_indices.insert(id, idx);
        }
        for &(u, v, weight) in &self.edges {
            if let (Some(&u_idx), Some(&v_idx)) =
                (self.node_indices.get(&u), self.node_indices.get(&v))
            {
                self.graph.add_edge(u_idx, v_idx, weight);
            }
        }
    }
}

// [cite:graph_parameters_rust]

#[cfg(test)]
mod bounds_tests;
#[cfg(test)]
mod brush_tests;
#[cfg(test)]
mod keyboard_tests;
#[cfg(test)]
mod tests;
