//! Pure viewport focus constants and border/widget-response helpers.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use eframe::egui;

/// Temp context key storing a requested pane index (`0..pane_count`) to focus on this frame.
pub const PENDING_PANE_FOCUS_KEY: &str = "PENDING_PANE_FOCUS";

/// Temp context key storing the authoritative active `focused_pane` index during rendering.
pub const ACTIVE_FOCUSED_PANE_KEY: &str = "ACTIVE_FOCUSED_PANE";

/// Temp context key storing the pane index currently rendering its child UI.
pub const CURRENT_RENDERING_PANE_KEY: &str = "CURRENT_RENDERING_PANE";

/// Temp context key indicating a shell menu, modal, popup, or split sash holds focus.
pub const SHELL_MODAL_OR_SASH_FOCUSED_KEY: &str = "SHELL_MODAL_OR_SASH_FOCUSED";

/// Returns the WCAG 2.2 SC 2.4.7 / Technique G195 high-contrast border color for the focused pane.
#[inline]
pub fn pane_focus_border_color(visuals: &egui::Visuals) -> egui::Color32 {
    crate::app::SemanticPalette::from_visuals(visuals).accent
}

/// Paints either the two-tone high-contrast focus border (WCAG G195) or the subtle unfocused border.
pub fn paint_pane_border(
    painter: &egui::Painter,
    pane_rect: egui::Rect,
    is_focused: bool,
    visuals: &egui::Visuals,
) {
    if is_focused {
        let focus_width = visuals.selection.stroke.width.max(2.0_f32);
        painter.rect_stroke(
            pane_rect.shrink(focus_width),
            0.0,
            egui::Stroke::new(1.0_f32, visuals.panel_fill),
            egui::StrokeKind::Inside,
        );
        painter.rect_stroke(
            pane_rect,
            0.0,
            egui::Stroke::new(focus_width, pane_focus_border_color(visuals)),
            egui::StrokeKind::Inside,
        );
    } else {
        painter.rect_stroke(
            pane_rect,
            0.0,
            visuals.widgets.noninteractive.bg_stroke,
            egui::StrokeKind::Inside,
        );
    }
}

/// Reads a widget's [`egui::Response`] without letting `egui`'s click-elsewhere check surrender its focus.
pub fn inspect_widget_response(ctx: &egui::Context, id: egui::Id) -> Option<egui::Response> {
    let had_focus = ctx.memory(|m| m.has_focus(id));
    let resp = ctx.read_response(id);
    if had_focus && !ctx.memory(|m| m.has_focus(id)) {
        ctx.memory_mut(|m| m.request_focus(id));
    }
    resp
}

/// Returns `true` when `resp` lies inside `pane_rect`.
pub fn response_belongs_to_pane(resp: &egui::Response, pane_rect: egui::Rect) -> bool {
    if resp.interact_rect.is_positive() {
        pane_rect.expand(0.5).contains(resp.interact_rect.center())
    } else {
        pane_rect.contains(resp.rect.center())
    }
}
