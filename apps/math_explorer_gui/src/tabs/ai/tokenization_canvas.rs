#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{embedding_cell_color, TokenData};
use crate::accessibility::{
    announce_live_status, lock_canvas_arrow_keys, paint_canvas_focus_ring,
    register_canvas_accessibility, CanvasSemanticRole,
};
use crate::app::{contrasting_text_color, SemanticPalette};
use eframe::egui::{self, Align2, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};

const TOKEN_COL_WIDTH: f32 = 112.0;
const CELL_WIDTH: f32 = 64.0;
const HEADER_HEIGHT: f32 = 28.0;
const ROW_HEIGHT: f32 = 30.0;

pub(super) fn render_embedding_heatmap_canvas(
    ui: &mut egui::Ui,
    tokens: &[TokenData],
    d_model: usize,
    selected_row: &mut usize,
    selected_col: &mut usize,
) {
    let palette = SemanticPalette::from_visuals(ui.visuals());
    render_heatmap_header(ui, &palette);

    let n_rows = tokens.len();
    let n_cols = d_model.max(1);
    if n_rows > 0 {
        *selected_row = (*selected_row).min(n_rows - 1);
        *selected_col = (*selected_col).min(n_cols - 1);
    } else {
        *selected_row = 0;
        *selected_col = 0;
    }

    let status_text = format_selected_cell_summary(tokens, *selected_row, *selected_col);
    render_status_bar(ui, &status_text, &palette);

    egui::ScrollArea::both()
        .id_salt("embeddings_scroll")
        .show(ui, |ui| {
            let canvas_w = TOKEN_COL_WIDTH + (n_cols as f32) * CELL_WIDTH;
            let canvas_h = HEADER_HEIGHT + (n_rows.max(1) as f32) * ROW_HEIGHT + 4.0;
            let sense = Sense::click().union(Sense::focusable_noninteractive());
            let (rect, response) = ui.allocate_exact_size(Vec2::new(canvas_w, canvas_h), sense);
            if response.clicked() {
                response.request_focus();
            }
            lock_canvas_arrow_keys(ui, &response);

            let moved = handle_heatmap_input(
                ui,
                &response,
                rect,
                n_rows,
                n_cols,
                selected_row,
                selected_col,
            );
            let updated_summary =
                format_selected_cell_summary(tokens, *selected_row, *selected_col);
            if moved {
                announce_live_status(ui.ctx(), updated_summary.clone());
            }

            paint_heatmap_body(
                ui,
                rect,
                tokens,
                n_cols,
                *selected_row,
                *selected_col,
                &palette,
            );
            register_canvas_accessibility(
                ui,
                &response,
                CanvasSemanticRole::GraphicsDocument,
                "Token Embedding Matrix Heatmap",
                Some(&updated_summary),
            );
            paint_canvas_focus_ring(ui, &response);
        });
}

fn render_heatmap_header(ui: &mut egui::Ui, palette: &SemanticPalette) {
    ui.horizontal(|ui| {
        ui.heading("Embedding Matrix");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            paint_legend_swatch(ui, palette.success, "+1.0");
            paint_legend_swatch(ui, palette.surface_fill, "0.0");
            paint_legend_swatch(ui, palette.error, "-1.0");
        });
    });
}

fn paint_legend_swatch(ui: &mut egui::Ui, fill: egui::Color32, label: &str) {
    ui.label(egui::RichText::new(label).monospace().small());
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
    ui.painter().rect_filled(rect, 2.0, fill);
}

fn render_status_bar(ui: &mut egui::Ui, text: &str, palette: &SemanticPalette) {
    egui::Frame::NONE
        .fill(ui.visuals().extreme_bg_color)
        .stroke(Stroke::new(1.0_f32, palette.graph_edge))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(format!(
                    "{text} · Use Arrow keys to inspect cells, Tab to exit"
                ))
                .monospace()
                .small()
                .color(palette.muted_text),
            );
        });
    ui.add_space(4.0);
}

fn format_selected_cell_summary(tokens: &[TokenData], row: usize, col: usize) -> String {
    if let Some(tok) = tokens.get(row) {
        let val = tok.embedding.get(col).copied().unwrap_or(0.0);
        format!("Focused cell: token '{}', Dim {col} = {val:+.2}", tok.text)
    } else {
        "Embedding matrix empty (enter text above to generate tokens)".to_string()
    }
}

fn handle_heatmap_input(
    ui: &egui::Ui,
    response: &egui::Response,
    rect: Rect,
    n_rows: usize,
    n_cols: usize,
    selected_row: &mut usize,
    selected_col: &mut usize,
) -> bool {
    if n_rows == 0 || n_cols == 0 {
        return false;
    }
    let mut moved = false;
    if response.clicked() {
        if let Some(pos) = response.interact_pointer_pos() {
            let rel_x = pos.x - rect.left() - TOKEN_COL_WIDTH;
            let rel_y = pos.y - rect.top() - HEADER_HEIGHT;
            if rel_x >= 0.0 && rel_y >= 0.0 {
                let col = ((rel_x / CELL_WIDTH).floor() as usize).min(n_cols - 1);
                let row = ((rel_y / ROW_HEIGHT).floor() as usize).min(n_rows - 1);
                *selected_row = row;
                *selected_col = col;
                moved = true;
            }
        }
    }
    if response.has_focus() {
        moved |= apply_arrow_step(ui, n_rows, n_cols, selected_row, selected_col);
    }
    moved
}

fn apply_arrow_step(
    ui: &egui::Ui,
    n_rows: usize,
    n_cols: usize,
    selected_row: &mut usize,
    selected_col: &mut usize,
) -> bool {
    let mut moved = false;
    ui.input(|i| {
        if i.key_pressed(Key::ArrowRight) {
            *selected_col = (*selected_col + 1) % n_cols;
            moved = true;
        }
        if i.key_pressed(Key::ArrowLeft) {
            *selected_col = (*selected_col + n_cols - 1) % n_cols;
            moved = true;
        }
        if i.key_pressed(Key::ArrowDown) {
            *selected_row = (*selected_row + 1) % n_rows;
            moved = true;
        }
        if i.key_pressed(Key::ArrowUp) {
            *selected_row = (*selected_row + n_rows - 1) % n_rows;
            moved = true;
        }
    });
    moved
}

fn paint_heatmap_body(
    ui: &egui::Ui,
    rect: Rect,
    tokens: &[TokenData],
    n_cols: usize,
    selected_row: usize,
    selected_col: usize,
    palette: &SemanticPalette,
) {
    let painter = ui.painter_at(rect);
    let bg = ui.visuals().extreme_bg_color;
    painter.rect_filled(rect, 4.0, bg);
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0_f32, palette.graph_edge),
        StrokeKind::Inside,
    );

    paint_column_headers(&painter, rect, n_cols, palette);

    if tokens.is_empty() {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "No tokens to display",
            FontId::proportional(13.0),
            palette.muted_text,
        );
        return;
    }

    for (r, token) in tokens.iter().enumerate() {
        paint_token_row(
            &painter,
            rect,
            r,
            token,
            n_cols,
            r == selected_row,
            selected_col,
            palette,
        );
    }
}

fn paint_column_headers(
    painter: &egui::Painter,
    rect: Rect,
    n_cols: usize,
    palette: &SemanticPalette,
) {
    let header_rect = Rect::from_min_size(rect.min, Vec2::new(rect.width(), HEADER_HEIGHT));
    painter.rect_filled(header_rect, 0.0, palette.surface_fill);
    painter.text(
        Pos2::new(rect.left() + 8.0, rect.top() + HEADER_HEIGHT * 0.5),
        Align2::LEFT_CENTER,
        "TOKEN",
        FontId::monospace(11.0),
        palette.node_stroke,
    );
    for c in 0..n_cols {
        let cx = rect.left() + TOKEN_COL_WIDTH + (c as f32 + 0.5) * CELL_WIDTH;
        painter.text(
            Pos2::new(cx, rect.top() + HEADER_HEIGHT * 0.5),
            Align2::CENTER_CENTER,
            format!("Dim {c}"),
            FontId::monospace(11.0),
            palette.muted_text,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_token_row(
    painter: &egui::Painter,
    rect: Rect,
    row_idx: usize,
    token: &TokenData,
    n_cols: usize,
    is_selected_row: bool,
    selected_col: usize,
    palette: &SemanticPalette,
) {
    let y = rect.top() + HEADER_HEIGHT + (row_idx as f32) * ROW_HEIGHT;
    let label_rect = Rect::from_min_size(
        Pos2::new(rect.left(), y),
        Vec2::new(TOKEN_COL_WIDTH, ROW_HEIGHT),
    );
    painter.rect_stroke(
        label_rect,
        0.0,
        Stroke::new(0.5_f32, palette.graph_edge),
        StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(label_rect.left() + 8.0, label_rect.center().y),
        Align2::LEFT_CENTER,
        &token.text,
        FontId::monospace(12.0),
        palette.node_stroke,
    );

    for c in 0..n_cols {
        let val = token.embedding.get(c).copied().unwrap_or(0.0);
        let cell_rect = Rect::from_min_size(
            Pos2::new(rect.left() + TOKEN_COL_WIDTH + (c as f32) * CELL_WIDTH, y),
            Vec2::new(CELL_WIDTH, ROW_HEIGHT),
        );
        let fill = embedding_cell_color(val, palette);
        let text_col = contrasting_text_color(fill);
        painter.rect_filled(cell_rect.shrink(1.0), 2.0, fill);
        painter.text(
            cell_rect.center(),
            Align2::CENTER_CENTER,
            format!("{val:+.2}"),
            FontId::monospace(11.0),
            text_col,
        );
        if is_selected_row && c == selected_col {
            painter.rect_stroke(
                cell_rect.shrink(1.0),
                2.0,
                Stroke::new(2.0_f32, palette.accent),
                StrokeKind::Inside,
            );
        }
    }
}
