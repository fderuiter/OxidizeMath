#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::braess::{AffineLatency, BraessCongestionLab, BraessUiAction, WardropError};
use super::{EditorMode, GraphEditorTool, MAX_GRAPH_EDGES};
use eframe::egui::{self, Pos2};

pub(super) fn recompute_braess(tool: &mut GraphEditorTool) {
    tool.braess.directed = tool.directed_edges;
    tool.braess.recompute(&tool.node_positions, &tool.edges);
}

pub(super) fn load_braess_preset(tool: &mut GraphEditorTool, shortcut_enabled: bool) {
    tool.push_undo_snapshot();
    tool.directed_edges = true;
    tool.node_positions.clear();
    tool.node_positions.insert(0, Pos2::new(140.0, 260.0));
    tool.node_positions.insert(1, Pos2::new(360.0, 120.0));
    tool.node_positions.insert(2, Pos2::new(360.0, 400.0));
    tool.node_positions.insert(3, Pos2::new(580.0, 260.0));
    tool.selected_node = None;
    tool.edge_anchor = None;
    tool.selected_edge = None;
    tool.next_node_id = 4;

    tool.edges = vec![(0, 1, 0.0), (1, 3, 1.0), (0, 2, 1.0), (2, 3, 0.0)];
    tool.braess.edge_latencies = vec![
        AffineLatency { a: 1.0, b: 0.0 },
        AffineLatency { a: 0.0, b: 1.0 },
        AffineLatency { a: 0.0, b: 1.0 },
        AffineLatency { a: 1.0, b: 0.0 },
    ];
    if shortcut_enabled {
        tool.edges.push((1, 2, 0.0));
        tool.braess
            .edge_latencies
            .push(AffineLatency { a: 0.0, b: 0.0 });
    }
    tool.braess.config.enabled = true;
    tool.braess.config.source_node = 0;
    tool.braess.config.sink_node = 3;
    tool.braess.config.total_demand = 1.0;
    tool.braess.config.shortcut_enabled = shortcut_enabled;
    tool.rebuild_graph();
    recompute_braess(tool);
    tool.bump_revision();
}

pub(super) fn set_braess_shortcut(tool: &mut GraphEditorTool, enabled: bool) {
    let exists = tool.edges.iter().any(|&(u, v, _)| u == 1 && v == 2);
    let needs_insert = enabled
        && !exists
        && tool.node_positions.contains_key(&1)
        && tool.node_positions.contains_key(&2);
    if needs_insert && tool.edges.len() >= MAX_GRAPH_EDGES {
        crate::accessibility::announce_status("Cannot add edge: maximum graph edge limit reached");
        return;
    }
    tool.push_undo_snapshot();
    tool.braess.sync_with_edges(&tool.edges);
    if enabled {
        if needs_insert {
            tool.edges.push((1, 2, 0.0));
            tool.braess
                .edge_latencies
                .push(AffineLatency { a: 0.0, b: 0.0 });
        }
    } else {
        let mut i = 0;
        while i < tool.edges.len() {
            if tool.edges[i].0 == 1 && tool.edges[i].1 == 2 {
                tool.edges.remove(i);
                tool.braess.edge_latencies.remove(i);
            } else {
                i += 1;
            }
        }
    }
    tool.braess.config.shortcut_enabled = enabled;
    tool.selected_edge = None;
    tool.rebuild_graph();
    recompute_braess(tool);
    tool.bump_revision();
}

pub(super) fn insert_new_edge(tool: &mut GraphEditorTool, u: usize, v: usize) {
    if tool.edges.len() >= MAX_GRAPH_EDGES {
        crate::accessibility::announce_status("Cannot add edge: maximum graph edge limit reached");
        return;
    }
    tool.braess.sync_with_edges(&tool.edges);
    let lat = AffineLatency::clamped(tool.braess.new_edge_a, tool.braess.new_edge_b);
    let weight = lat.b;
    tool.edges.push((u, v, weight));
    tool.braess.edge_latencies.push(lat);
    if let (Some(&u_idx), Some(&v_idx)) = (tool.node_indices.get(&u), tool.node_indices.get(&v)) {
        tool.graph.add_edge(u_idx, v_idx, weight);
    } else {
        tool.rebuild_graph();
    }
    if tool.braess.config.enabled {
        recompute_braess(tool);
    }
    tool.bump_revision();
}

pub(super) fn apply_braess_action(tool: &mut GraphEditorTool, action: BraessUiAction) {
    match action {
        BraessUiAction::None => {}
        BraessUiAction::LoadPreset => load_braess_preset(tool, false),
        BraessUiAction::ToggleShortcut(on) => set_braess_shortcut(tool, on),
        BraessUiAction::Recompute => {
            tool.bump_revision();
            tool.rebuild_graph();
            recompute_braess(tool);
        }
    }
}

pub(super) fn click_add_edge(tool: &mut GraphEditorTool) {
    let Some(clicked_id) = tool.hovered_node else {
        tool.selected_node = None;
        return;
    };
    let Some(selected_id) = tool.selected_node else {
        tool.selected_node = Some(clicked_id);
        return;
    };
    if selected_id != clicked_id {
        let edge_exists = tool.edges.iter().any(|&(u, v, _)| {
            if tool.directed_edges {
                u == selected_id && v == clicked_id
            } else {
                (u == selected_id && v == clicked_id) || (v == selected_id && u == clicked_id)
            }
        });
        if !edge_exists {
            if tool.edges.len() >= MAX_GRAPH_EDGES {
                crate::accessibility::announce_status(
                    "Cannot add edge: maximum graph edge limit reached",
                );
            } else {
                tool.push_undo_snapshot();
                insert_new_edge(tool, selected_id, clicked_id);
            }
        }
    }
    tool.selected_node = None;
}

pub(super) fn remove_node_by_id(tool: &mut GraphEditorTool, node_id: usize) -> usize {
    tool.braess.sync_with_edges(&tool.edges);
    tool.node_positions.remove(&node_id);
    tool.node_indices.remove(&node_id);
    let mut i = 0;
    let mut pruned = 0;
    while i < tool.edges.len() {
        if tool.edges[i].0 == node_id || tool.edges[i].1 == node_id {
            tool.edges.remove(i);
            if i < tool.braess.edge_latencies.len() {
                tool.braess.edge_latencies.remove(i);
            }
            pruned += 1;
        } else {
            i += 1;
        }
    }
    tool.edge_anchor = None;
    tool.selected_edge = None;
    if tool.selected_node == Some(node_id) {
        tool.selected_node = None;
    }
    tool.rebuild_graph();
    if tool.braess.config.enabled {
        recompute_braess(tool);
    }
    tool.bump_revision();
    pruned
}

pub(super) fn remove_edge_at_index(
    tool: &mut GraphEditorTool,
    edge_idx: usize,
) -> Option<(usize, usize, f64)> {
    if edge_idx >= tool.edges.len() {
        return None;
    }
    tool.braess.sync_with_edges(&tool.edges);
    let removed = tool.edges.remove(edge_idx);
    if edge_idx < tool.braess.edge_latencies.len() {
        tool.braess.edge_latencies.remove(edge_idx);
    }
    tool.selected_edge = None;
    tool.rebuild_graph();
    if tool.braess.config.enabled {
        recompute_braess(tool);
    }
    tool.bump_revision();
    Some(removed)
}

pub(super) fn click_remove(tool: &mut GraphEditorTool) {
    if let Some(clicked_id) = tool.hovered_node {
        tool.push_undo_snapshot();
        let _ = remove_node_by_id(tool, clicked_id);
    } else if let Some(edge_idx) = tool.hovered_edge {
        tool.push_undo_snapshot();
        let _ = remove_edge_at_index(tool, edge_idx);
    }
}

impl BraessCongestionLab {
    /// Draws flow-weighted directed edges, arrowheads, and latency badges on the canvas.
    pub fn draw_congestion_edge(
        &self,
        painter: &egui::Painter,
        palette: &crate::app::SemanticPalette,
        text_color: egui::Color32,
        idx: usize,
        pos_u: Pos2,
        pos_v: Pos2,
    ) {
        let f = self.equilibrium_flows.get(idx).copied().unwrap_or(0.0);
        let lat_fn = self
            .edge_latencies
            .get(idx)
            .copied()
            .unwrap_or(AffineLatency { a: 0.0, b: 1.0 });
        let lat_val = self
            .equilibrium_latencies
            .get(idx)
            .copied()
            .unwrap_or_else(|| lat_fn.eval(f));
        let ratio = (f / self.config.total_demand.max(0.1)).clamp(0.0, 1.5);
        let width = 2.0 + 3.5 * ratio as f32;
        let color = if f > 1e-3 {
            palette.series_color(3)
        } else {
            palette.graph_edge
        };
        painter.line_segment([pos_u, pos_v], (width, color));
        draw_arrowhead(painter, pos_u, pos_v, width, color);

        let mid = pos_u + (pos_v - pos_u) * 0.5;
        let label = format!("l={lat_val:.2} (f={f:.2})");
        painter.text(
            mid + egui::vec2(0.0, -10.0),
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(11.5),
            text_color,
        );
    }

    /// Draws a canvas banner summarizing Wardrop latency or unreachable status.
    pub fn draw_canvas_banner(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        palette: &crate::app::SemanticPalette,
    ) {
        let (msg, col) = match self.status {
            Ok(s) => {
                if let Some(base) = self
                    .without_shortcut_latency
                    .filter(|&b| s.commuter_latency > b + 1e-6)
                {
                    (
                        format!(
                            "Braess Nash Trap Active: Commuter Latency {:.2} -> {:.2} (u->v shortcut slows all drivers!)",
                            base, s.commuter_latency
                        ),
                        palette.error,
                    )
                } else {
                    (
                        format!(
                            "Wardrop Equilibrium Latency: {:.2} (Demand D = {:.2})",
                            s.commuter_latency, self.config.total_demand
                        ),
                        palette.success,
                    )
                }
            }
            Err(WardropError::Unreachable) => (
                format!(
                    "Unreachable s->t Pair ({} -> {}): No directed path available",
                    self.config.source_node, self.config.sink_node
                ),
                palette.error,
            ),
            Err(WardropError::MissingTerminal) => (
                "Select existing Source s and Sink t node IDs".to_string(),
                palette.warning,
            ),
            Err(WardropError::InvalidDemand) => (
                "Demand D must be finite and non-negative".to_string(),
                palette.error,
            ),
            Err(WardropError::OutputSliceTooSmall) => (
                "Wardrop output slice smaller than edge count".to_string(),
                palette.error,
            ),
        };
        painter.text(
            rect.min + egui::vec2(14.0, 18.0),
            egui::Align2::LEFT_CENTER,
            msg,
            egui::FontId::proportional(13.5),
            col,
        );
    }
}

pub(crate) fn should_draw_congestion_edge(
    enabled: bool,
    mode: &EditorMode,
    hovered_edge: Option<usize>,
    selected_edge: Option<usize>,
    idx: usize,
) -> bool {
    enabled
        && selected_edge != Some(idx)
        && !(matches!(mode, EditorMode::Remove | EditorMode::SeverStroke)
            && hovered_edge == Some(idx))
}

fn draw_arrowhead(
    painter: &egui::Painter,
    pos_u: Pos2,
    pos_v: Pos2,
    width: f32,
    color: egui::Color32,
) {
    let dir = pos_v - pos_u;
    let len = dir.length();
    if len <= 34.0 {
        return;
    }
    let unit = dir / len;
    let tip = pos_v - unit * 16.0;
    let perp = egui::vec2(-unit.y, unit.x);
    let left = tip - unit * 9.0 + perp * 5.0;
    let right = tip - unit * 9.0 - perp * 5.0;
    painter.line_segment([tip, left], (width, color));
    painter.line_segment([tip, right], (width, color));
}

// [cite:dijkstra]
