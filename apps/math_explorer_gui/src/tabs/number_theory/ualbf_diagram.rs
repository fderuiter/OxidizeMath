#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::accessibility::{
    announce_live_status, lock_canvas_arrow_keys, paint_canvas_focus_ring,
    register_canvas_accessibility, CanvasSemanticRole,
};
use crate::app::{contrasting_text_color, SemanticPalette};
use eframe::egui::{self, Align2, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use math_explorer::pure_math::number_theory::ualbf::UalbfSearchResult;

const DIAGRAM_HEIGHT: f32 = 164.0;
const PHASE_COUNT: usize = 4;

pub(super) fn render_ualbf_bounds_diagram(
    ui: &mut egui::Ui,
    limit_p: u64,
    max_exponent: u32,
    stop_threshold_log: f64,
    result: Option<&UalbfSearchResult>,
    selected_phase: &mut usize,
) {
    let palette = SemanticPalette::from_visuals(ui.visuals());
    *selected_phase = (*selected_phase).min(PHASE_COUNT - 1);

    let avail_w = ui.available_width().clamp(340.0, 860.0);
    let sense = Sense::click().union(Sense::focusable_noninteractive());
    let (rect, response) = ui.allocate_exact_size(Vec2::new(avail_w, DIAGRAM_HEIGHT), sense);
    if response.clicked() {
        response.request_focus();
    }
    lock_canvas_arrow_keys(ui, &response);

    let moved = handle_phase_input(ui, &response, rect, selected_phase);
    let summary = format_phase_summary(
        limit_p,
        max_exponent,
        stop_threshold_log,
        result,
        *selected_phase,
    );
    if moved {
        announce_live_status(ui.ctx(), summary.clone());
    }

    paint_ualbf_diagram(
        ui,
        rect,
        limit_p,
        max_exponent,
        stop_threshold_log,
        result,
        *selected_phase,
        &palette,
    );
    register_canvas_accessibility(
        ui,
        &response,
        CanvasSemanticRole::GraphicsDocument,
        "UALBF Search Bounds & Phase Pipeline Diagram",
        Some(&summary),
    );
    paint_canvas_focus_ring(ui, &response);
}

fn phase_label_and_count(
    result: Option<&UalbfSearchResult>,
    phase: usize,
) -> (&'static str, String) {
    match (phase, result) {
        (0, Some(r)) => (
            "Phase 1: Components",
            format!(
                "{} valid / {} pruned",
                r.valid_components, r.pruned_components
            ),
        ),
        (1, Some(r)) => ("Phase 2: Prefixes", format!("{} prefixes", r.prefix_count)),
        (2, Some(r)) => (
            "Phase 3: Lattice Oracle",
            format!("{} rejected", r.rejected_by_lattice),
        ),
        (3, Some(r)) => (
            "Phase 4: Candidates",
            format!("{} checked", r.candidates_checked),
        ),
        (0, None) => ("Phase 1: Components", "Ready (awaiting run)".to_string()),
        (1, None) => ("Phase 2: Prefixes", "Ready (awaiting run)".to_string()),
        (2, None) => (
            "Phase 3: Lattice Oracle",
            "Ready (awaiting run)".to_string(),
        ),
        _ => ("Phase 4: Candidates", "Ready (awaiting run)".to_string()),
    }
}

fn format_phase_summary(
    limit_p: u64,
    max_exponent: u32,
    stop_threshold_log: f64,
    result: Option<&UalbfSearchResult>,
    selected_phase: usize,
) -> String {
    let (phase_name, value) = phase_label_and_count(result, selected_phase);
    format!(
        "Bound 10^{stop_threshold_log:.1} (p <= {limit_p}, e <= {max_exponent}); {phase_name}: {value}"
    )
}

fn handle_phase_input(
    ui: &egui::Ui,
    response: &egui::Response,
    rect: Rect,
    selected_phase: &mut usize,
) -> bool {
    let mut moved = false;
    if response.clicked() {
        if let Some(pos) = response.interact_pointer_pos() {
            let inner_w = (rect.width() - 28.0).max(1.0);
            let frac = ((pos.x - (rect.left() + 14.0)) / inner_w).clamp(0.0, 0.999);
            *selected_phase = (frac * (PHASE_COUNT as f32)).floor() as usize;
            moved = true;
        }
    }
    if response.has_focus() {
        ui.input(|i| {
            if i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::ArrowDown) {
                *selected_phase = (*selected_phase + 1) % PHASE_COUNT;
                moved = true;
            }
            if i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::ArrowUp) {
                *selected_phase = (*selected_phase + PHASE_COUNT - 1) % PHASE_COUNT;
                moved = true;
            }
        });
    }
    moved
}

#[allow(clippy::too_many_arguments)]
fn paint_ualbf_diagram(
    ui: &egui::Ui,
    rect: Rect,
    limit_p: u64,
    max_exponent: u32,
    stop_threshold_log: f64,
    result: Option<&UalbfSearchResult>,
    selected_phase: usize,
    palette: &SemanticPalette,
) {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, ui.visuals().extreme_bg_color);
    painter.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0_f32, palette.graph_edge),
        StrokeKind::Inside,
    );

    paint_bound_scale(
        &painter,
        rect,
        limit_p,
        max_exponent,
        stop_threshold_log,
        palette,
    );
    paint_phase_cards(&painter, rect, result, selected_phase, palette);

    let (phase_name, value) = phase_label_and_count(result, selected_phase);
    painter.text(
        Pos2::new(rect.left() + 12.0, rect.bottom() - 11.0),
        Align2::LEFT_CENTER,
        format!("{phase_name}: {value} · Arrow keys to inspect phases, Tab to exit"),
        FontId::monospace(11.0),
        palette.muted_text,
    );
}

fn paint_bound_scale(
    painter: &egui::Painter,
    rect: Rect,
    limit_p: u64,
    max_exponent: u32,
    stop_threshold_log: f64,
    palette: &SemanticPalette,
) {
    painter.text(
        Pos2::new(rect.left() + 12.0, rect.top() + 14.0),
        Align2::LEFT_CENTER,
        format!("Quasiperfect Lower-Bound Scale (10^{stop_threshold_log:.1} | p <= {limit_p}, e <= {max_exponent})"),
        FontId::monospace(11.5),
        palette.node_stroke,
    );
    let track = Rect::from_min_max(
        Pos2::new(rect.left() + 14.0, rect.top() + 28.0),
        Pos2::new(rect.right() - 14.0, rect.top() + 42.0),
    );
    painter.rect_filled(track, 3.0, palette.surface_fill);
    let frac = ((stop_threshold_log - 10.0) / 5.0).clamp(0.0, 1.0) as f32;
    let fill_rect = Rect::from_min_max(
        track.min,
        Pos2::new(
            track.left() + track.width() * frac.max(0.04),
            track.bottom(),
        ),
    );
    painter.rect_filled(fill_rect, 3.0, palette.info);
    let marker_x = track.left() + track.width() * frac;
    painter.line_segment(
        [
            Pos2::new(marker_x, track.top() - 2.0),
            Pos2::new(marker_x, track.bottom() + 2.0),
        ],
        Stroke::new(2.5_f32, palette.accent),
    );
}

fn paint_phase_cards(
    painter: &egui::Painter,
    rect: Rect,
    result: Option<&UalbfSearchResult>,
    selected_phase: usize,
    palette: &SemanticPalette,
) {
    let cards_rect = Rect::from_min_max(
        Pos2::new(rect.left() + 14.0, rect.top() + 56.0),
        Pos2::new(rect.right() - 14.0, rect.bottom() - 24.0),
    );
    let card_w = cards_rect.width() / (PHASE_COUNT as f32);
    for idx in 0..PHASE_COUNT {
        let x0 = cards_rect.left() + (idx as f32) * card_w + 4.0;
        let x1 = (cards_rect.left() + ((idx + 1) as f32) * card_w - 4.0).max(x0 + 24.0);
        let card = Rect::from_min_max(
            Pos2::new(x0, cards_rect.top()),
            Pos2::new(x1, cards_rect.bottom()),
        );
        let fill = if result.is_some() {
            palette.series[idx % palette.series.len()]
        } else {
            palette.surface_fill
        };
        let fg = if result.is_some() {
            contrasting_text_color(fill)
        } else {
            palette.node_stroke
        };
        painter.rect_filled(card, 4.0, fill);
        let stroke = if idx == selected_phase {
            Stroke::new(2.5_f32, palette.accent)
        } else {
            Stroke::new(1.0_f32, palette.graph_edge)
        };
        painter.rect_stroke(card, 4.0, stroke, StrokeKind::Inside);

        let (title, value) = phase_label_and_count(result, idx);
        painter.text(
            Pos2::new(card.center().x, card.top() + 18.0),
            Align2::CENTER_CENTER,
            title,
            FontId::monospace(10.5),
            fg,
        );
        painter.text(
            Pos2::new(card.center().x, card.center().y + 10.0),
            Align2::CENTER_CENTER,
            value,
            FontId::monospace(11.0),
            fg,
        );
    }
}
