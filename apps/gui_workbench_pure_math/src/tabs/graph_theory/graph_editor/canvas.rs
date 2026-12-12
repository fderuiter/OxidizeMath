//! WCAG 2.2 AA canvas and sidebar rendering for [`super::GraphEditorTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{EditorMode, GraphEditorTool};
use eframe::egui::{self, Pos2};

pub(super) fn render_mode_and_brush_controls(tool: &mut GraphEditorTool, ui: &mut egui::Ui) {
    ui.label("Interaction & Tactile Brushes:");
    ui.horizontal_wrapped(|ui| {
        ui.radio_value(&mut tool.mode, EditorMode::AddNode, "Add/Move");
        ui.radio_value(&mut tool.mode, EditorMode::AddEdge, "Add Edge");
        ui.radio_value(&mut tool.mode, EditorMode::ExcitatoryBrush, "+w Brush");
        ui.radio_value(&mut tool.mode, EditorMode::InhibitoryBrush, "-w Brush");
        ui.radio_value(&mut tool.mode, EditorMode::HubStamp, "Hub Stamp");
        ui.radio_value(&mut tool.mode, EditorMode::SeverStroke, "Sever Stroke");
        ui.radio_value(&mut tool.mode, EditorMode::Remove, "Remove");
    });

    ui.horizontal_wrapped(|ui| {
        let _ = crate::accessibility::labeled_controls::labeled_bounded_drag_value(
            ui,
            "Weight |w|:",
            &mut tool.brush_weight,
            0.1..=10.0,
            0.1,
        );
        if tool.mode == EditorMode::HubStamp {
            ui.separator();
            ui.add(egui::Slider::new(&mut tool.hub_spokes, 3..=8).text("Spokes"));
            ui.checkbox(&mut tool.hub_inhibitory, "Inhibitory (-w)");
        }
    });
}

pub(super) fn render_mode_instructions(tool: &mut GraphEditorTool, ui: &mut egui::Ui) {
    match tool.mode {
        EditorMode::AddNode => {
            ui.label("Click empty space to add a node. Drag nodes to move them.");
        }
        EditorMode::AddEdge => {
            if tool.braess.config.enabled {
                ui.label("Click a node to select it, then another to add a directed edge.");
                ui.horizontal(|ui| {
                    ui.label("New edge:");
                    ui.add(
                        egui::DragValue::new(&mut tool.braess.new_edge_a)
                            .speed(0.1)
                            .range(0.0..=20.0)
                            .prefix("a="),
                    );
                    ui.add(
                        egui::DragValue::new(&mut tool.braess.new_edge_b)
                            .speed(0.1)
                            .range(0.0..=20.0)
                            .prefix("b="),
                    );
                });
            } else {
                ui.label("Click two nodes to connect them with weight +|w|.");
            }
        }
        EditorMode::ExcitatoryBrush => {
            ui.label("Drag across nodes or edges to paint excitatory (+w) couplings.");
        }
        EditorMode::InhibitoryBrush => {
            ui.label("Drag across nodes or edges to paint inhibitory (-w) couplings.");
        }
        EditorMode::HubStamp => {
            ui.label("Click canvas to stamp a central hub linked to radial spokes.");
        }
        EditorMode::SeverStroke => {
            ui.label("Drag a cut stroke across edges to sever intersecting connections.");
        }
        EditorMode::Remove => {
            ui.label("Click a node or an edge to remove it.");
        }
    }
    ui.small(
        "Keyboard (focused canvas): Tab/Shift+Tab exit focus · [ / ] cycle nodes · \
         N/Enter add node · Space pin anchor, E connect, Esc clear · \
         X cycle edges · Arrows (+Shift) move · Delete/Backspace remove · Ctrl/Cmd+Z undo.",
    );
}

fn draw_graph_edges(
    tool: &GraphEditorTool,
    painter: &egui::Painter,
    palette: &crate::app::SemanticPalette,
    text_color: egui::Color32,
) {
    for (i, &(u, v, weight)) in tool.edges.iter().enumerate() {
        if let (Some(&pos_u), Some(&pos_v)) =
            (tool.node_positions.get(&u), tool.node_positions.get(&v))
        {
            if super::braess_host::should_draw_congestion_edge(
                tool.braess.config.enabled,
                &tool.mode,
                tool.hovered_edge,
                tool.selected_edge,
                i,
            ) {
                tool.braess
                    .draw_congestion_edge(painter, palette, text_color, i, pos_u, pos_v);
                continue;
            }
            let is_selected_edge = tool.selected_edge == Some(i);
            let is_cut_hover = matches!(tool.mode, EditorMode::Remove | EditorMode::SeverStroke)
                && tool.hovered_edge == Some(i);
            let color = if is_selected_edge {
                palette.accent
            } else if is_cut_hover || weight < 0.0 {
                palette.error
            } else {
                palette.graph_edge
            };
            let base_width = (2.0_f32
                + (weight.abs() as f32 - 1.0_f32).clamp(0.0_f32, 2.0_f32) * 0.4_f32)
                .max(2.0_f32);
            let stroke_width = if is_selected_edge {
                base_width + 1.5_f32
            } else {
                base_width
            };
            painter.line_segment([pos_u, pos_v], (stroke_width, color));

            let mid_point = pos_u + (pos_v - pos_u) * 0.5_f32;
            painter.text(
                mid_point,
                egui::Align2::CENTER_CENTER,
                format!("{weight:.1}"),
                egui::FontId::proportional(12.0_f32),
                text_color,
            );
        }
    }
}

fn draw_graph_nodes(
    tool: &GraphEditorTool,
    painter: &egui::Painter,
    palette: &crate::app::SemanticPalette,
    window_stroke: egui::Stroke,
) {
    let node_radius = 15.0_f32;
    for (&id, &pos) in &tool.node_positions {
        let is_selected = tool.selected_node == Some(id) || tool.last_brushed_node == Some(id);
        let is_hovered = tool.hovered_node == Some(id);

        let fill_color = if tool.mode == EditorMode::Remove && is_hovered {
            palette.error
        } else if is_selected {
            palette.success
        } else {
            palette.series_color(0)
        };

        let stroke = if tool.edge_anchor == Some(id) {
            egui::Stroke::new(2.5_f32, palette.accent)
        } else {
            window_stroke
        };
        painter.circle(pos, node_radius, fill_color, stroke);
        let label = if tool.braess.config.enabled && id == tool.braess.config.source_node {
            format!("{id}:s")
        } else if tool.braess.config.enabled && id == tool.braess.config.sink_node {
            format!("{id}:t")
        } else {
            id.to_string()
        };
        painter.text(
            pos,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(14.0_f32),
            crate::app::contrasting_text_color(fill_color),
        );
    }
}

fn canvas_accessibility_summary(tool: &GraphEditorTool) -> String {
    let node_sel = tool
        .selected_node
        .map_or_else(|| "none".to_string(), |id| id.to_string());
    let anchor_sel = tool
        .edge_anchor
        .map_or_else(|| "none".to_string(), |id| id.to_string());
    format!(
        "{} nodes, {} edges, selected node {node_sel}, anchor {anchor_sel}",
        tool.node_positions.len(),
        tool.edges.len()
    )
}

pub(super) fn draw_graph_canvas(
    tool: &mut GraphEditorTool,
    ui: &mut egui::Ui,
    response: &egui::Response,
    painter: &egui::Painter,
) {
    tool.sync_workspace_bus(ui.ctx());
    super::keyboard::configure_canvas_focus(tool, ui, response);
    tool.sync_workspace_bus(ui.ctx());
    let summary = canvas_accessibility_summary(tool);
    crate::accessibility::register_canvas_accessibility(
        ui,
        response,
        crate::accessibility::CanvasSemanticRole::GraphicsDocument,
        "Graph Editor Canvas",
        Some(&summary),
    );
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    let text_color = ui.visuals().text_color();
    let window_stroke = ui.visuals().window_stroke();

    draw_graph_edges(tool, painter, &palette, text_color);

    if tool.brush_trail.len() >= 2 {
        let trail_color = match tool.mode {
            EditorMode::InhibitoryBrush | EditorMode::SeverStroke => palette.error,
            _ => palette.success,
        };
        painter.add(egui::Shape::line(
            tool.brush_trail.clone(),
            egui::Stroke::new(2.5_f32, trail_color),
        ));
    }

    draw_graph_nodes(tool, painter, &palette, window_stroke);
    if tool.braess.config.enabled {
        tool.braess
            .draw_canvas_banner(painter, response.rect, &palette);
    }
    if response.has_focus() {
        crate::app::paint_focus_outline(painter, ui.visuals(), response.rect);
    }
    tool.sync_workspace_bus(ui.ctx());
}

#[must_use]
pub(super) fn node_at_pos(tool: &GraphEditorTool, pos: Pos2, radius: f32) -> Option<usize> {
    tool.node_positions
        .iter()
        .find_map(|(&id, &node_pos)| ((pos - node_pos).length() <= radius).then_some(id))
}

#[must_use]
pub(super) fn edge_at_pos(tool: &GraphEditorTool, pos: Pos2, radius: f32) -> Option<usize> {
    for (i, &(u, v, _)) in tool.edges.iter().enumerate() {
        if let (Some(&pos_u), Some(&pos_v)) =
            (tool.node_positions.get(&u), tool.node_positions.get(&v))
        {
            let dir = pos_v - pos_u;
            let len_sq = dir.length_sq();
            if len_sq > 0.0 {
                let t = ((pos - pos_u).dot(dir) / len_sq).clamp(0.0, 1.0);
                let proj = pos_u + dir * t;
                if (pos - proj).length() <= radius {
                    return Some(i);
                }
            }
        }
    }
    None
}
