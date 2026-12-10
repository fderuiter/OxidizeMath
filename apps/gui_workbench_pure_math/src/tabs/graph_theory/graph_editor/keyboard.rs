#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::GraphEditorTool;
use crate::accessibility::announce_status;
use crate::framework::InteractionContext;
use eframe::egui::{self, Key, Pos2};
use egui_plot::commands::{CommandRegistryData, CommandTrigger};

/// Default translation step (in canvas points) for unmodified arrow key presses.
pub const TRANSLATE_STEP_NORMAL: f32 = 10.0;

/// Coarse translation step (in canvas points) when `Shift` is held with an arrow key.
pub const TRANSLATE_STEP_SHIFT: f32 = 50.0;

const NODE_OVERLAP_DISTANCE: f32 = 15.0;
const NODE_OFFSET_STEP: f32 = 30.0;
const MAX_OFFSET_ATTEMPTS: usize = 32;
const FALLBACK_VIEWPORT_CENTER: Pos2 = Pos2::new(400.0, 300.0);

const GRAPH_KEY_COMMANDS: &[(Key, &str, &str)] = &[
    (Key::OpenBracket, "Select Next Node", "Next node"),
    (Key::CloseBracket, "Select Previous Node", "Prev node"),
    (Key::N, "Add Node", "Insert node at center"),
    (Key::Space, "Pin Edge Anchor", "Pin edge anchor"),
    (Key::E, "Connect Edge", "Connect edge"),
    (Key::Escape, "Clear Edge Anchor", "Clear anchor"),
    (Key::X, "Select Next Edge", "Select next edge"),
    (Key::Delete, "Delete Selection", "Delete item"),
    (Key::ArrowLeft, "Move Node Left", "Move node left"),
    (Key::ArrowRight, "Move Node Right", "Move node right"),
    (Key::ArrowUp, "Move Node Up", "Move node up"),
    (Key::ArrowDown, "Move Node Down", "Move node down"),
];

fn is_key_triggered(ctx: &InteractionContext, key: egui::Key) -> bool {
    if ctx.response.ctx.input(|i| i.key_pressed(key)) {
        return true;
    }
    ctx.keys_down.contains(&key) && !ctx.response.ctx.input(|i| i.keys_down.contains(&key))
}

impl GraphEditorTool {
    pub(super) fn register_keyboard_commands(&self, ctx: &egui::Context) -> egui::Modifiers {
        for &(key, name, desc) in GRAPH_KEY_COMMANDS {
            CommandRegistryData::register(
                ctx,
                name,
                desc,
                CommandTrigger::Key(key),
                false,
                "Graph Editor",
            );
        }
        let m = if cfg!(target_os = "macos") {
            egui::Modifiers::MAC_CMD
        } else {
            egui::Modifiers::CTRL
        };
        let redo_desc = "Redo the last undone graph modification";
        for (mods, key, name, desc) in [
            (m, egui::Key::Z, "Undo", "Undo the last graph modification"),
            (m | egui::Modifiers::SHIFT, egui::Key::Z, "Redo", redo_desc),
        ] {
            CommandRegistryData::register(
                ctx,
                name,
                desc,
                CommandTrigger::Shortcut(mods, key),
                true,
                "Graph Editor",
            );
        }
        if !cfg!(target_os = "macos") {
            CommandRegistryData::register(
                ctx,
                "Redo",
                redo_desc,
                CommandTrigger::Shortcut(m, egui::Key::Y),
                true,
                "Graph Editor",
            );
        }
        m
    }

    pub(super) fn configure_canvas_focus(&mut self, ui: &mut egui::Ui, response: &egui::Response) {
        self.apply_dispatched_graph_commands(ui.ctx(), response.rect);
        if response.clicked() || response.drag_started() {
            response.request_focus();
        }
        self.focused_canvas_id = response.has_focus().then_some(response.id);
        if response.has_focus() {
            if response.gained_focus() {
                ui.ctx().request_repaint();
            }
            ui.memory_mut(|m| {
                m.set_focus_lock_filter(
                    response.id,
                    egui::EventFilter {
                        tab: false,
                        horizontal_arrows: true,
                        vertical_arrows: true,
                        escape: false,
                    },
                );
            });
        }
    }

    fn apply_dispatched_graph_commands(&mut self, ctx: &egui::Context, viewport: egui::Rect) {
        if !CommandRegistryData::has_pending_dispatch(ctx, "Graph Editor") {
            return;
        }
        if CommandRegistryData::take_dispatched(ctx, "Add Node", "Graph Editor") {
            self.insert_node_from_keyboard(viewport);
        } else if CommandRegistryData::take_dispatched(ctx, "Pin Edge Anchor", "Graph Editor") {
            self.pin_edge_anchor();
        } else if CommandRegistryData::take_dispatched(ctx, "Connect Edge", "Graph Editor") {
            self.connect_selected_node_to_next();
        } else if CommandRegistryData::take_dispatched(ctx, "Clear Edge Anchor", "Graph Editor") {
            self.clear_keyboard_anchors();
        } else if CommandRegistryData::take_dispatched(ctx, "Select Next Edge", "Graph Editor") {
            self.cycle_edge_selection();
        } else if CommandRegistryData::take_dispatched(ctx, "Delete Selection", "Graph Editor") {
            self.delete_selected_item();
        } else if CommandRegistryData::take_dispatched(ctx, "Select Next Node", "Graph Editor") {
            self.cycle_node_selection(true);
        } else if CommandRegistryData::take_dispatched(ctx, "Select Previous Node", "Graph Editor")
        {
            self.cycle_node_selection(false);
        } else {
            self.apply_dispatched_move_or_history(ctx);
        }
    }

    fn apply_dispatched_move_or_history(&mut self, ctx: &egui::Context) {
        if CommandRegistryData::take_dispatched(ctx, "Move Node Left", "Graph Editor") {
            self.translate_selected_node(egui::vec2(-TRANSLATE_STEP_NORMAL, 0.0));
        } else if CommandRegistryData::take_dispatched(ctx, "Move Node Right", "Graph Editor") {
            self.translate_selected_node(egui::vec2(TRANSLATE_STEP_NORMAL, 0.0));
        } else if CommandRegistryData::take_dispatched(ctx, "Move Node Up", "Graph Editor") {
            self.translate_selected_node(egui::vec2(0.0, -TRANSLATE_STEP_NORMAL));
        } else if CommandRegistryData::take_dispatched(ctx, "Move Node Down", "Graph Editor") {
            self.translate_selected_node(egui::vec2(0.0, TRANSLATE_STEP_NORMAL));
        } else if CommandRegistryData::take_dispatched(ctx, "Undo", "Graph Editor")
            && self.can_undo()
        {
            self.undo();
            announce_status("Undid graph modification");
        } else if CommandRegistryData::take_dispatched(ctx, "Redo", "Graph Editor")
            && self.can_redo()
        {
            self.redo();
            announce_status("Redid graph modification");
        }
    }

    pub(super) fn consume_toolbar_undo_redo(&mut self, ui: &mut egui::Ui, m: egui::Modifiers) {
        if !crate::framework::is_pane_shortcut_allowed(ui) {
            return;
        }
        let sm = m | egui::Modifiers::SHIFT;
        let (undo, redo) = ui.input_mut(|i| {
            let redo_shift = i.consume_shortcut(&egui::KeyboardShortcut::new(sm, egui::Key::Z));
            let redo_y = !cfg!(target_os = "macos")
                && i.consume_shortcut(&egui::KeyboardShortcut::new(m, egui::Key::Y));
            let redo = redo_shift || redo_y;
            let undo = !redo && i.consume_shortcut(&egui::KeyboardShortcut::new(m, egui::Key::Z));
            (undo, redo)
        });
        if redo && self.can_redo() {
            self.redo();
            announce_status("Redid graph modification");
        } else if undo && self.can_undo() {
            self.undo();
            announce_status("Undid graph modification");
        }
    }

    pub(super) fn handle_keyboard(&mut self, ctx: &InteractionContext) {
        if ctx.modifiers.command || ctx.modifiers.ctrl || ctx.modifiers.mac_cmd {
            if !crate::app::session::shortcuts::is_workspace_history_active(&ctx.response.ctx) {
                self.handle_undo_redo_keys(ctx);
            }
            return;
        }
        if !ctx.modifiers.alt {
            self.handle_selection_keys(ctx);
            self.handle_edit_keys(ctx);
            self.handle_translation_keys(ctx);
        }
    }

    fn handle_undo_redo_keys(&mut self, ctx: &InteractionContext) {
        if is_key_triggered(ctx, Key::Z) && ctx.modifiers.shift && self.can_redo()
            || is_key_triggered(ctx, Key::Y) && self.can_redo()
        {
            self.redo();
            announce_status("Redid graph modification");
        } else if is_key_triggered(ctx, Key::Z) && !ctx.modifiers.shift && self.can_undo() {
            self.undo();
            announce_status("Undid graph modification");
        }
    }

    fn sorted_node_ids(&self) -> Vec<usize> {
        self.node_positions.keys().copied().collect()
    }

    fn handle_selection_keys(&mut self, ctx: &InteractionContext) {
        if is_key_triggered(ctx, egui::Key::OpenBracket) {
            self.cycle_node_selection(true);
        } else if is_key_triggered(ctx, egui::Key::CloseBracket) {
            self.cycle_node_selection(false);
        } else if is_key_triggered(ctx, egui::Key::X) {
            self.cycle_edge_selection();
        } else if is_key_triggered(ctx, egui::Key::Escape) {
            self.clear_keyboard_anchors();
        }
    }

    pub(crate) fn cycle_node_selection(&mut self, forward: bool) {
        let sorted_ids = self.sorted_node_ids();
        if sorted_ids.is_empty() {
            self.selected_node = None;
            self.selected_edge = None;
            return;
        }
        let had_selected_edge = self.selected_edge.take().is_some();
        let next_id = match self.selected_node {
            Some(current) => match sorted_ids.binary_search(&current) {
                Ok(idx) if forward => sorted_ids[(idx + 1) % sorted_ids.len()],
                Ok(idx) => sorted_ids[idx.checked_sub(1).unwrap_or(sorted_ids.len() - 1)],
                Err(insert_idx) if forward => sorted_ids[insert_idx % sorted_ids.len()],
                Err(_) => sorted_ids[sorted_ids.len() - 1],
            },
            None if forward => sorted_ids[0],
            None => sorted_ids[sorted_ids.len() - 1],
        };
        if self.selected_node != Some(next_id) || had_selected_edge {
            self.selected_node = Some(next_id);
            announce_status(&format!("Selected node {next_id}"));
        }
    }

    pub(crate) fn cycle_edge_selection(&mut self) {
        if self.edges.is_empty() {
            self.selected_edge = None;
            announce_status("No edges to select");
            return;
        }
        let next_idx = self
            .selected_edge
            .map_or(0, |idx| (idx + 1) % self.edges.len());
        self.selected_edge = Some(next_idx);
        let (u, v, weight) = self.edges[next_idx];
        announce_status(&format!(
            "Selected edge {next_idx} between node {u} and node {v} (weight {weight:.1})"
        ));
    }

    pub(crate) fn pin_edge_anchor(&mut self) {
        if self.node_positions.is_empty() {
            self.edge_anchor = None;
            announce_status("Cannot pin edge anchor: graph is empty");
            return;
        }
        let Some(selected_id) = self
            .selected_node
            .filter(|id| self.node_positions.contains_key(id))
        else {
            announce_status("No node selected to pin as edge anchor");
            return;
        };
        self.edge_anchor = Some(selected_id);
        self.selected_edge = None;
        announce_status(&format!("Pinned node {selected_id} as edge anchor"));
    }

    pub(crate) fn clear_keyboard_anchors(&mut self) {
        let cleared_anchor = self.edge_anchor.take();
        let cleared_edge = self.selected_edge.take();
        if let Some(anchor_id) = cleared_anchor {
            announce_status(&format!("Cleared edge anchor on node {anchor_id}"));
        } else if cleared_edge.is_some() {
            announce_status("Cleared edge selection");
        } else {
            announce_status("No active anchor or edge selection to clear");
        }
    }

    fn handle_edit_keys(&mut self, ctx: &InteractionContext) {
        if is_key_triggered(ctx, Key::N) || is_key_triggered(ctx, Key::Enter) {
            self.insert_node_from_keyboard(ctx.response.rect);
        } else if is_key_triggered(ctx, Key::Space) {
            self.pin_edge_anchor();
        } else if is_key_triggered(ctx, Key::E) {
            self.connect_selected_node_to_next();
        } else if is_key_triggered(ctx, Key::Delete) || is_key_triggered(ctx, Key::Backspace) {
            self.delete_selected_item();
        }
    }

    pub(crate) fn delete_selected_item(&mut self) {
        if let Some(edge_idx) = self.selected_edge.filter(|&idx| idx < self.edges.len()) {
            self.push_undo_snapshot();
            if let Some((u, v, _)) = self.remove_edge_at_index(edge_idx) {
                announce_status(&format!("Deleted edge between node {u} and node {v}"));
            }
            return;
        }
        if let Some(node_id) = self
            .selected_node
            .filter(|id| self.node_positions.contains_key(id))
        {
            self.push_undo_snapshot();
            let pruned = self.remove_node_by_id(node_id);
            let remaining = self.sorted_node_ids();
            self.selected_node = (!remaining.is_empty()).then(|| {
                let idx = remaining.partition_point(|&id| id < node_id);
                remaining[idx % remaining.len()]
            });
            let suffix = self.selected_node.map_or_else(
                || "graph is now empty".into(),
                |n| format!("selected node {n}"),
            );
            announce_status(&format!(
                "Deleted node {node_id} and {pruned} incident edges; {suffix}"
            ));
            return;
        }
        self.selected_edge = None;
        let msg = if self.node_positions.is_empty() && self.edges.is_empty() {
            "Nothing to delete: graph is empty"
        } else {
            "No node or edge selected to delete"
        };
        announce_status(msg);
    }

    fn resolve_insertion_position(&self, viewport: egui::Rect) -> Pos2 {
        let c = viewport.center();
        let base = if viewport.is_positive() && c.x.is_finite() && c.y.is_finite() {
            c
        } else {
            FALLBACK_VIEWPORT_CENTER
        };
        for step in 0..MAX_OFFSET_ATTEMPTS {
            let candidate = base + egui::Vec2::splat(step as f32 * NODE_OFFSET_STEP);
            if self
                .node_positions
                .values()
                .all(|&p| (p - candidate).length() >= NODE_OVERLAP_DISTANCE)
            {
                return candidate;
            }
        }
        let wrap = (self.next_node_id % MAX_OFFSET_ATTEMPTS) as f32 * NODE_OFFSET_STEP;
        base + egui::vec2(wrap, NODE_OFFSET_STEP)
    }

    /// `insert_node_from_keyboard` (a method).
    pub fn insert_node_from_keyboard(&mut self, viewport: egui::Rect) {
        if self.node_positions.len() >= super::MAX_GRAPH_NODES {
            announce_status("Cannot add node: maximum graph node limit reached");
            return;
        }
        let Some(next_id) = self
            .next_node_id
            .checked_add(1)
            .filter(|_| self.next_node_id < u32::MAX as usize)
        else {
            announce_status("Cannot add node: node identifier limit reached");
            return;
        };
        let pos = self.resolve_insertion_position(viewport);
        self.push_undo_snapshot();
        let node_id = self.next_node_id;
        let node_index = self.graph.add_node(pos);
        self.node_indices.insert(node_id, node_index);
        self.node_positions.insert(node_id, pos);
        self.next_node_id = next_id;
        self.selected_node = Some(node_id);
        self.selected_edge = None;
        self.bump_revision();
        announce_status(&format!(
            "Added node {node_id} at ({:.1}, {:.1})",
            pos.x, pos.y
        ));
    }

    fn handle_translation_keys(&mut self, ctx: &InteractionContext) {
        let step = if ctx.modifiers.shift {
            TRANSLATE_STEP_SHIFT
        } else {
            TRANSLATE_STEP_NORMAL
        };
        let mut delta = egui::Vec2::ZERO;
        if is_key_triggered(ctx, egui::Key::ArrowLeft) {
            delta.x -= step;
        }
        if is_key_triggered(ctx, egui::Key::ArrowRight) {
            delta.x += step;
        }
        if is_key_triggered(ctx, egui::Key::ArrowUp) {
            delta.y -= step;
        }
        if is_key_triggered(ctx, egui::Key::ArrowDown) {
            delta.y += step;
        }
        if delta != egui::Vec2::ZERO {
            self.translate_selected_node(delta);
        }
    }

    pub(crate) fn translate_selected_node(&mut self, delta: egui::Vec2) {
        let Some(selected_id) = self
            .selected_node
            .filter(|id| self.node_positions.contains_key(id))
        else {
            return;
        };
        self.push_undo_snapshot();
        let Some(pos) = self.node_positions.get_mut(&selected_id) else {
            return;
        };
        *pos += delta;
        let updated = *pos;
        if let Some(w) = self
            .node_indices
            .get(&selected_id)
            .and_then(|&i| self.graph.graph.node_weight_mut(i))
        {
            *w = updated;
        }
        self.bump_revision();
        announce_status(&format!(
            "Moved node {selected_id} to ({:.1}, {:.1})",
            updated.x, updated.y
        ));
    }

    pub(crate) fn connect_selected_node_to_next(&mut self) {
        let Some(selected_id) = self
            .selected_node
            .filter(|id| self.node_positions.contains_key(id))
        else {
            announce_status("No node selected to connect");
            return;
        };
        let (source_id, target_id) = if let Some(anchor_id) = self
            .edge_anchor
            .filter(|id| self.node_positions.contains_key(id))
        {
            (anchor_id, selected_id)
        } else {
            let sorted_ids = self.sorted_node_ids();
            let Ok(idx) = sorted_ids.binary_search(&selected_id) else {
                announce_status("No node selected to connect");
                return;
            };
            (selected_id, sorted_ids[(idx + 1) % sorted_ids.len()])
        };
        if source_id == target_id {
            announce_status(&format!("Cannot create self-loop on node {source_id}"));
            return;
        }
        let directed = self.braess.config.enabled || self.directed_edges;
        let edge_exists = self.edges.iter().any(|&(u, v, _)| {
            (u == source_id && v == target_id) || (!directed && v == source_id && u == target_id)
        });
        if edge_exists {
            announce_status(&format!(
                "Duplicate edge between node {source_id} and node {target_id} already exists"
            ));
            return;
        }
        if self.edges.len() >= super::MAX_GRAPH_EDGES {
            announce_status("Cannot add edge: maximum graph edge limit reached");
            return;
        }
        self.push_undo_snapshot();
        self.selected_edge = None;
        self.insert_new_edge(source_id, target_id);
        announce_status(&format!("Connected node {source_id} to node {target_id}"));
    }
}
