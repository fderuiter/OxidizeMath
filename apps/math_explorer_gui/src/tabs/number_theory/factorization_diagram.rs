#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::accessibility::{
    announce_live_status, lock_canvas_arrow_keys, paint_canvas_focus_ring,
    register_canvas_accessibility, CanvasSemanticRole,
};
use crate::app::{contrasting_text_color, SemanticPalette};
use eframe::egui::{self, Align2, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};

const DIAGRAM_HEIGHT: f32 = 148.0;

pub(super) struct PrimeDiagramData {
    pub(super) num: u64,
    pub(super) is_prime: bool,
    pub(super) factors: Vec<(u64, u32)>,
    pub(super) seeded_preview: bool,
}

pub(super) fn render_prime_power_diagram(
    ui: &mut egui::Ui,
    data: &PrimeDiagramData,
    selected_idx: &mut usize,
) {
    let palette = SemanticPalette::from_visuals(ui.visuals());
    if !data.factors.is_empty() {
        *selected_idx = (*selected_idx).min(data.factors.len() - 1);
    } else {
        *selected_idx = 0;
    }

    let avail_w = ui.available_width().clamp(320.0, 860.0);
    let sense = Sense::click().union(Sense::focusable_noninteractive());
    let (rect, response) = ui.allocate_exact_size(Vec2::new(avail_w, DIAGRAM_HEIGHT), sense);
    if response.clicked() {
        response.request_focus();
    }
    lock_canvas_arrow_keys(ui, &response);

    let moved = handle_diagram_input(ui, &response, rect, data.factors.len(), selected_idx);
    let summary = format_factor_summary(data, *selected_idx);
    if moved {
        announce_live_status(ui.ctx(), summary.clone());
    }

    paint_diagram(ui, rect, data, *selected_idx, &palette);
    register_canvas_accessibility(
        ui,
        &response,
        CanvasSemanticRole::GraphicsDocument,
        "Prime Factorization Power Diagram",
        Some(&summary),
    );
    paint_canvas_focus_ring(ui, &response);
}

fn format_factor_summary(data: &PrimeDiagramData, selected_idx: usize) -> String {
    let kind = if data.is_prime { "prime" } else { "composite" };
    if let Some(&(p, exp)) = data.factors.get(selected_idx) {
        let power = p.saturating_pow(exp);
        let ratio = crate::audio::mappings::just_intonation_ratio(p);
        format!(
            "n = {} ({kind}); selected factor {p}^{exp} = {power} (ratio {ratio:.3}x, {}/{})",
            data.num,
            selected_idx + 1,
            data.factors.len()
        )
    } else {
        format!("n = {} ({kind}); no prime factors", data.num)
    }
}

fn handle_diagram_input(
    ui: &egui::Ui,
    response: &egui::Response,
    rect: Rect,
    count: usize,
    selected_idx: &mut usize,
) -> bool {
    if count == 0 {
        return false;
    }
    let mut moved = false;
    if response.clicked() {
        if let Some(pos) = response.interact_pointer_pos() {
            let inner = rect.shrink2(Vec2::new(16.0, 28.0));
            if inner.width() > 1.0 {
                let frac = ((pos.x - inner.left()) / inner.width()).clamp(0.0, 0.999);
                *selected_idx = (frac * (count as f32)).floor() as usize;
                moved = true;
            }
        }
    }
    if response.has_focus() {
        ui.input(|i| {
            if i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::ArrowDown) {
                *selected_idx = (*selected_idx + 1) % count;
                moved = true;
            }
            if i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::ArrowUp) {
                *selected_idx = (*selected_idx + count - 1) % count;
                moved = true;
            }
        });
    }
    moved
}

fn paint_diagram(
    ui: &egui::Ui,
    rect: Rect,
    data: &PrimeDiagramData,
    selected_idx: usize,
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

    let title_suffix = if data.seeded_preview {
        " (Starter Preview)"
    } else if data.is_prime {
        " (Prime)"
    } else {
        " (Composite)"
    };
    painter.text(
        Pos2::new(rect.left() + 12.0, rect.top() + 14.0),
        Align2::LEFT_CENTER,
        format!("Prime-Power Decomposition: n = {}{title_suffix}", data.num),
        FontId::monospace(12.0),
        palette.node_stroke,
    );

    if data.factors.is_empty() {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Enter an integer >= 2 to visualize prime factors",
            FontId::proportional(13.0),
            palette.muted_text,
        );
        return;
    }

    paint_factor_bars(
        &painter,
        rect,
        data.num,
        &data.factors,
        selected_idx,
        palette,
    );
}

fn paint_factor_bars(
    painter: &egui::Painter,
    rect: Rect,
    num: u64,
    factors: &[(u64, u32)],
    selected_idx: usize,
    palette: &SemanticPalette,
) {
    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + 14.0, rect.top() + 30.0),
        Pos2::new(rect.right() - 14.0, rect.bottom() - 24.0),
    );
    let total_log = (num.max(2) as f64).ln().max(1.0e-6);
    let slot_w = inner.width() / (factors.len() as f32);

    for (idx, &(p, exp)) in factors.iter().enumerate() {
        let log_share = ((f64::from(exp) * (p.max(2) as f64).ln()) / total_log).clamp(0.15, 1.0);
        let bar_h = (inner.height() * (log_share as f32)).max(24.0);
        let x0 = inner.left() + (idx as f32) * slot_w + 4.0;
        let x1 = (inner.left() + ((idx + 1) as f32) * slot_w - 4.0).max(x0 + 16.0);
        let bar_rect = Rect::from_min_max(
            Pos2::new(x0, inner.bottom() - bar_h),
            Pos2::new(x1, inner.bottom()),
        );
        let fill = palette.series[idx % palette.series.len()];
        painter.rect_filled(bar_rect, 4.0, fill);
        if idx == selected_idx {
            painter.rect_stroke(
                bar_rect,
                4.0,
                Stroke::new(2.5_f32, palette.accent),
                StrokeKind::Inside,
            );
        }
        let label = if exp == 1 {
            format!("{p}")
        } else {
            format!("{p}^{exp}")
        };
        painter.text(
            bar_rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::monospace(12.0),
            contrasting_text_color(fill),
        );
    }

    if let Some(&(p, exp)) = factors.get(selected_idx) {
        let ratio = crate::audio::mappings::just_intonation_ratio(p);
        painter.text(
            Pos2::new(rect.left() + 12.0, rect.bottom() - 11.0),
            Align2::LEFT_CENTER,
            format!(
                "Selected: {p}^{exp} = {} | Just-Intonation {ratio:.3}x · Arrow keys to inspect, Tab to exit",
                p.saturating_pow(exp)
            ),
            FontId::monospace(11.0),
            palette.muted_text,
        );
    }
}
