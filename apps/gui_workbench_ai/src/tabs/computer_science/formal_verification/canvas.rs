#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::VerificationOutcome;
use crate::accessibility::{
    paint_canvas_focus_ring, register_canvas_accessibility, CanvasSemanticRole,
};
use crate::app::SemanticPalette;
use eframe::egui;
use egui_plot::ExportPrimitive;

pub(super) fn render_two_column_canvas(
    ui: &mut egui::Ui,
    palette: &SemanticPalette,
    outcome: &VerificationOutcome,
) {
    ui.columns(2, |cols| {
        render_implication_graph(&mut cols[0], palette, outcome);
        render_assignment_panel(&mut cols[1], palette, outcome);
    });
}

fn render_implication_graph(
    ui: &mut egui::Ui,
    palette: &SemanticPalette,
    outcome: &VerificationOutcome,
) {
    ui.horizontal(|ui| {
        ui.strong("Implication Graph & Watched Literals");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.colored_label(palette.accent, "Watched");
            ui.colored_label(palette.success, "Implied");
            ui.colored_label(palette.info, "Decision");
        });
    });
    ui.separator();

    let avail = ui.available_size();
    let desired = egui::vec2(avail.x.max(240.0_f32), (avail.y - 44.0_f32).max(200.0_f32));
    let (rect, response) = ui.allocate_exact_size(
        desired,
        egui::Sense::click() | egui::Sense::focusable_noninteractive(),
    );
    paint_implication_nodes(ui, rect, palette, outcome);
    register_canvas_accessibility(
        ui,
        &response,
        CanvasSemanticRole::GraphicsDocument,
        "Formal Verification Implication Graph",
        Some(&outcome.status_banner),
    );
    paint_canvas_focus_ring(ui, &response);

    ui.add_space(4.0_f32);
    let watched: Vec<String> = outcome
        .clauses
        .iter()
        .take(4)
        .enumerate()
        .map(|(i, c)| {
            let w: Vec<String> = c.iter().take(2).map(|l| format!("{l}")).collect();
            format!("c{}: [{}]", i + 1, w.join(", "))
        })
        .collect();
    ui.monospace(format!("WATCHED LITERALS: {}", watched.join(" · ")));
}

fn paint_implication_nodes(
    ui: &egui::Ui,
    rect: egui::Rect,
    palette: &SemanticPalette,
    outcome: &VerificationOutcome,
) {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0_f32, palette.surface_fill);

    let count = outcome.assignments.len().clamp(1, 6);
    let centers: Vec<egui::Pos2> = (0..count)
        .map(|i| {
            let frac = (i as f32 + 0.5_f32) / (count as f32);
            let x = rect.left() + frac * rect.width();
            let y = rect.center().y + if i % 2 == 0 { -28.0_f32 } else { 28.0_f32 };
            egui::pos2(x, y)
        })
        .collect();

    for (i, pair) in centers.windows(2).enumerate() {
        let color = if i % 2 == 0 {
            palette.info
        } else {
            palette.success
        };
        painter.line_segment([pair[0], pair[1]], egui::Stroke::new(1.5_f32, color));
    }

    for (i, &center) in centers.iter().enumerate() {
        let node_rect = egui::Rect::from_center_size(center, egui::vec2(78.0_f32, 42.0_f32));
        let border = if i == 0 {
            palette.info
        } else {
            palette.success
        };
        painter.rect_filled(node_rect, 4.0_f32, ui.visuals().panel_fill);
        painter.rect_stroke(
            node_rect,
            4.0_f32,
            egui::Stroke::new(1.5_f32, border),
            egui::StrokeKind::Middle,
        );
        let (var_name, _, level) = &outcome.assignments[i];
        painter.text(
            center - egui::vec2(0.0_f32, 6.0_f32),
            egui::Align2::CENTER_CENTER,
            format!("{var_name}{level}"),
            egui::FontId::monospace(12.0_f32),
            border,
        );
        let role = if i == 0 { "decision" } else { "implied" };
        painter.text(
            center + egui::vec2(0.0_f32, 10.0_f32),
            egui::Align2::CENTER_CENTER,
            role,
            egui::FontId::monospace(10.0_f32),
            palette.muted_text,
        );
    }
    record_implication_exports(ui.visuals().panel_fill, palette, outcome, count);
}

fn record_implication_exports(
    panel_fill: egui::Color32,
    palette: &SemanticPalette,
    outcome: &VerificationOutcome,
    count: usize,
) {
    let mut primitives = Vec::with_capacity(count * 2);
    let mut node_points = Vec::with_capacity(count);
    for i in 0..count.saturating_sub(1) {
        let color = if i % 2 == 0 {
            palette.info
        } else {
            palette.success
        };
        primitives.push(ExportPrimitive::Arrow {
            name: format!("Implication {}", i + 1),
            origin: [f64::from(i as u32), if i % 2 == 0 { 1.0 } else { -1.0 }],
            tip: [
                f64::from((i + 1) as u32),
                if (i + 1) % 2 == 0 { 1.0 } else { -1.0 },
            ],
            tip_length: Some(8.0),
            color,
        });
    }
    for i in 0..count {
        let border = if i == 0 {
            palette.info
        } else {
            palette.success
        };
        let (var_name, _, level) = &outcome.assignments[i];
        let x = f64::from(i as u32);
        let y = if i % 2 == 0 { 1.0 } else { -1.0 };
        node_points.push([x, y]);
        primitives.push(ExportPrimitive::Bar {
            name: format!("{var_name}{level}"),
            min: [x - 0.35, y - 0.35],
            max: [x + 0.35, y + 0.35],
            fill: panel_fill,
            stroke_color: border,
            stroke_width: 1.5,
        });
    }
    egui_plot::append_last_plot_primitives(&primitives);
    egui_plot::append_last_plot_datasets(&[("Implication Graph Nodes".to_string(), node_points)]);
}

fn render_assignment_panel(
    ui: &mut egui::Ui,
    palette: &SemanticPalette,
    outcome: &VerificationOutcome,
) {
    ui.horizontal(|ui| {
        ui.strong("Variable Assignments");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.monospace(format!("{} entries", outcome.assignments.len()));
        });
    });
    ui.separator();

    egui::Grid::new("cs_fv_assignments")
        .striped(true)
        .num_columns(3)
        .show(ui, |ui| {
            ui.strong("Variable");
            ui.strong("Assignment");
            ui.strong("Level");
            ui.end_row();
            for (var, val, lvl) in &outcome.assignments {
                ui.monospace(var);
                let val_color = if val.contains("False") || val.contains("REJECT") {
                    palette.error
                } else {
                    palette.success
                };
                ui.colored_label(val_color, egui::RichText::new(val).monospace());
                ui.monospace(lvl);
                ui.end_row();
            }
        });

    ui.add_space(10.0_f32);
    let banner_color = if outcome.sat_ok {
        palette.success
    } else {
        palette.error
    };
    egui::Frame::NONE
        .fill(palette.surface_fill)
        .stroke(egui::Stroke::new(1.0_f32, banner_color))
        .corner_radius(4.0_f32)
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.colored_label(
                banner_color,
                egui::RichText::new(&outcome.status_banner)
                    .monospace()
                    .strong(),
            );
        });
}

// [cite:cs]
