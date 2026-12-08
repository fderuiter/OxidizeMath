#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::sash::{
    apply_accesskit_actions, apply_keyboard_adjustments, is_sash_modal_open,
    quad_horizontal_sash_id, quad_vertical_sash_id, register_axis_splitter_accessibility,
    resolve_sash_hit_rect, SashFrameState, MAX_SPLIT_RATIO, MIN_SPLIT_RATIO,
};
use crate::app::MathExplorerApp;
use eframe::egui;

/// Combined per-frame interaction outcome for the 2D `QuadGrid` vertical and horizontal sashes.
#[derive(Debug, Clone, Copy)]
pub(super) struct QuadSashFrameState {
    pub vertical: SashFrameState,
    pub horizontal: SashFrameState,
}

impl QuadSashFrameState {
    pub fn any_focused(&self) -> bool {
        self.vertical.has_focus || self.horizontal.has_focus
    }
}

fn announce_quad_axis_ratio(ctx: &egui::Context, axis_label: &str, ratio: f32) {
    let clamped = ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
    let pct = (clamped * 100.0).round() as i32;
    crate::accessibility::announce_live_status(ctx, format!("{axis_label} {pct}%"));
}

struct QuadAxisSpec {
    grip_rect: egui::Rect,
    label: &'static str,
    announce_prefix: &'static str,
    orientation: egui::accesskit::Orientation,
    modal_open: bool,
    drag_changed: bool,
}

/// Minimum WCAG 2.5.8 interactive grip diameter for viewport split sashes.
pub(super) const SASH_GRIP_SIZE: f32 = 24.0;

/// Computes the 24.0x24.0px interactive grip handle rect for a dual split sash without
/// overlapping neighboring pane header controls.
pub(super) fn sash_grip_rect(
    divider_rect: egui::Rect,
    total_rect: egui::Rect,
    is_vertical_bar: bool,
) -> egui::Rect {
    let center = if is_vertical_bar {
        divider_rect.center()
    } else {
        egui::pos2(divider_rect.center().x, divider_rect.center().y - 6.0)
    };
    egui::Rect::from_center_size(center, egui::vec2(SASH_GRIP_SIZE, SASH_GRIP_SIZE))
        .intersect(total_rect)
}

/// Paints a 24.0x24.0px rounded pill grip handle with three subtle orientation dots.
pub(super) fn paint_sash_grip_pill(
    painter: &egui::Painter,
    grip_rect: egui::Rect,
    is_vertical_bar: bool,
    fill: egui::Color32,
    stroke_color: egui::Color32,
    dot_color: egui::Color32,
) {
    let radius = (grip_rect.width().min(grip_rect.height()) * 0.5).max(4.0);
    painter.rect(
        grip_rect,
        egui::CornerRadius::same(radius.round() as u8),
        fill,
        egui::Stroke::new(1.0_f32, stroke_color),
        egui::StrokeKind::Inside,
    );
    let c = grip_rect.center();
    for offset in [-4.0_f32, 0.0, 4.0] {
        let pos = if is_vertical_bar {
            c + egui::vec2(0.0, offset)
        } else {
            c + egui::vec2(offset, 0.0)
        };
        painter.circle_filled(pos, 1.3_f32, dot_color);
    }
}

/// Computes non-overlapping 24.0x24.0px interactive grip rects for the `QuadGrid` vertical and
/// horizontal split sashes.
pub(super) fn quad_sash_grip_rects(
    vert_rect: egui::Rect,
    horiz_rect: egui::Rect,
    total_rect: egui::Rect,
) -> (egui::Rect, egui::Rect) {
    let hub = vert_rect.intersect(horiz_rect).center();
    let vert_center = egui::pos2(vert_rect.center().x, vert_rect.min.y + 12.0);
    let horiz_center = egui::pos2(
        (hub.x + horiz_rect.max.x) * 0.5,
        horiz_rect.center().y - 6.0,
    );
    let grip_size = egui::vec2(SASH_GRIP_SIZE, SASH_GRIP_SIZE);
    (
        egui::Rect::from_center_size(vert_center, grip_size).intersect(total_rect),
        egui::Rect::from_center_size(horiz_center, grip_size).intersect(total_rect),
    )
}

fn begin_or_end_quad_drag(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    vert_resp: &egui::Response,
    horiz_resp: &egui::Response,
    tracks: (egui::Rect, egui::Rect),
    grips: (egui::Rect, egui::Rect),
    modal_open: bool,
) -> ((bool, bool), (bool, bool)) {
    let (vert_rect, horiz_rect) = tracks;
    let (vert_grip, horiz_grip) = grips;
    let hover_pos = (!modal_open)
        .then(|| ctx.input(|i| i.pointer.hover_pos()))
        .flatten();
    let intersection = vert_rect.intersect(horiz_rect).expand(9.0);
    let in_intersection = hover_pos.is_some_and(|p| intersection.contains(p));
    let vert_hovered = !modal_open
        && (in_intersection
            || vert_resp.hovered()
            || hover_pos.is_some_and(|p| vert_rect.contains(p) || vert_grip.contains(p)));
    let horiz_hovered = !modal_open
        && (in_intersection
            || horiz_resp.hovered()
            || hover_pos.is_some_and(|p| horiz_rect.contains(p) || horiz_grip.contains(p)));

    let was_dragging = app.layout.dragging_quad_axes;
    let start_key = vert_resp.id.with("quad_drag_start");
    if (vert_hovered || horiz_hovered) && ctx.input(|i| i.pointer.any_pressed()) {
        if app.layout.dragging_quad_axes == (false, false) {
            ctx.data_mut(|d| d.insert_temp(start_key, app.layout.quad_split_ratios));
        }
        app.layout.dragging_quad_axes = if in_intersection || (vert_hovered && horiz_hovered) {
            vert_resp.request_focus();
            (true, true)
        } else if vert_hovered {
            vert_resp.request_focus();
            (true, false)
        } else {
            horiz_resp.request_focus();
            (false, true)
        };
    }
    if !ctx.input(|i| i.pointer.primary_down()) {
        app.layout.dragging_quad_axes = (false, false);
    }
    ((vert_hovered, horiz_hovered), was_dragging)
}

fn apply_quad_drag_delta_and_cursor(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    start_key: egui::Id,
    total_rect: egui::Rect,
    hovered: (bool, bool),
    was_dragging: (bool, bool),
) -> (bool, bool) {
    let mut changed = (false, false);
    let delta = ctx.input(|i| i.pointer.delta());
    if app.layout.dragging_quad_axes.0 && total_rect.width() > 0.0 {
        let prev = app.layout.quad_split_ratios.0;
        app.layout.quad_split_ratios.0 =
            (prev + delta.x / total_rect.width()).clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
        changed.0 = (app.layout.quad_split_ratios.0 - prev).abs() > 1e-6;
    }
    if app.layout.dragging_quad_axes.1 && total_rect.height() > 0.0 {
        let prev = app.layout.quad_split_ratios.1;
        app.layout.quad_split_ratios.1 =
            (prev + delta.y / total_rect.height()).clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
        changed.1 = (app.layout.quad_split_ratios.1 - prev).abs() > 1e-6;
    }

    if app.layout.dragging_quad_axes == (false, false) && was_dragging != (false, false) {
        let start = ctx.data_mut(|d| {
            let val = d.get_temp::<(f32, f32)>(start_key);
            d.remove::<(f32, f32)>(start_key);
            val
        });
        if let Some((sx, sy)) = start {
            if was_dragging.0 && (app.layout.quad_split_ratios.0 - sx).abs() > 1e-4 {
                announce_quad_axis_ratio(
                    ctx,
                    "Quad vertical split ratio",
                    app.layout.quad_split_ratios.0,
                );
            }
            if was_dragging.1 && (app.layout.quad_split_ratios.1 - sy).abs() > 1e-4 {
                announce_quad_axis_ratio(
                    ctx,
                    "Quad horizontal split ratio",
                    app.layout.quad_split_ratios.1,
                );
            }
        }
    }

    let active = app.layout.dragging_quad_axes;
    if active == (true, true) || (hovered.0 && hovered.1) {
        ctx.set_cursor_icon(egui::CursorIcon::Move);
    } else if active.0 || hovered.0 {
        ctx.set_cursor_icon(egui::CursorIcon::ResizeColumn);
    } else if active.1 || hovered.1 {
        ctx.set_cursor_icon(egui::CursorIcon::ResizeRow);
    }
    changed
}

fn process_axis_keyboard_and_a11y(
    ctx: &egui::Context,
    ui: &egui::Ui,
    sash_resp: &mut egui::Response,
    ratio: &mut f32,
    spec: QuadAxisSpec,
) {
    let mut changed = spec.drag_changed;
    let sash_id = sash_resp.id;
    if sash_resp.has_focus() {
        ctx.memory_mut(|m| {
            m.set_focus_lock_filter(
                sash_id,
                egui::EventFilter {
                    tab: false,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: false,
                },
            );
        });
        if !spec.modal_open {
            let (kb_changed, _consumed, arrow_pressed) = apply_keyboard_adjustments(ctx, ratio);
            if arrow_pressed {
                ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
            }
            if kb_changed {
                changed = true;
                announce_quad_axis_ratio(ctx, spec.announce_prefix, *ratio);
            }
        }
    }

    if apply_accesskit_actions(ctx, sash_id, ratio) {
        changed = true;
        announce_quad_axis_ratio(ctx, spec.announce_prefix, *ratio);
    }

    if changed {
        sash_resp.mark_changed();
        ctx.request_repaint();
    }

    register_axis_splitter_accessibility(
        ui,
        sash_resp,
        spec.grip_rect,
        spec.label,
        *ratio,
        spec.orientation,
    );
}

/// Allocates and processes pointer, keyboard, and AccessKit interactions for both `QuadGrid` sashes.
pub(super) fn interact_quad_sashes(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    total_rect: egui::Rect,
    vert_rect: egui::Rect,
    horiz_rect: egui::Rect,
) -> QuadSashFrameState {
    let sense = egui::Sense::click_and_drag();
    let (vert_grip, horiz_grip) = quad_sash_grip_rects(vert_rect, horiz_rect, total_rect);
    let v_hit = resolve_sash_hit_rect(ctx, vert_rect, vert_grip);
    let h_hit = resolve_sash_hit_rect(ctx, horiz_rect, horiz_grip);
    let mut vert_resp = ui.interact(v_hit, quad_vertical_sash_id(), sense);
    let mut horiz_resp = ui.interact(h_hit, quad_horizontal_sash_id(), sense);
    let modal_open = is_sash_modal_open(app, ctx);

    let (hovered, was_dragging) = begin_or_end_quad_drag(
        app,
        ctx,
        &vert_resp,
        &horiz_resp,
        (vert_rect, horiz_rect),
        (vert_grip, horiz_grip),
        modal_open,
    );
    let start_key = vert_resp.id.with("quad_drag_start");
    let (drag_x, drag_y) =
        apply_quad_drag_delta_and_cursor(app, ctx, start_key, total_rect, hovered, was_dragging);

    let v_spec = QuadAxisSpec {
        grip_rect: vert_grip,
        label: "Quad grid vertical split divider",
        announce_prefix: "Quad vertical split ratio",
        orientation: egui::accesskit::Orientation::Vertical,
        modal_open,
        drag_changed: drag_x,
    };
    process_axis_keyboard_and_a11y(
        ctx,
        ui,
        &mut vert_resp,
        &mut app.layout.quad_split_ratios.0,
        v_spec,
    );

    let h_spec = QuadAxisSpec {
        grip_rect: horiz_grip,
        label: "Quad grid horizontal split divider",
        announce_prefix: "Quad horizontal split ratio",
        orientation: egui::accesskit::Orientation::Horizontal,
        modal_open,
        drag_changed: drag_y,
    };
    process_axis_keyboard_and_a11y(
        ctx,
        ui,
        &mut horiz_resp,
        &mut app.layout.quad_split_ratios.1,
        h_spec,
    );

    QuadSashFrameState {
        vertical: SashFrameState {
            is_hovered: hovered.0,
            has_focus: vert_resp.has_focus(),
        },
        horizontal: SashFrameState {
            is_hovered: hovered.1,
            has_focus: horiz_resp.has_focus(),
        },
    }
}

fn paint_single_quad_bar(
    ui: &mut egui::Ui,
    total_rect: egui::Rect,
    bar_rect: egui::Rect,
    grip_rect: egui::Rect,
    is_vertical_bar: bool,
    is_dragging: bool,
    state: &SashFrameState,
) {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    let fill = if is_dragging {
        palette.accent
    } else if state.is_hovered || state.has_focus {
        palette.graph_edge
    } else {
        palette.surface_fill
    };
    ui.painter().rect_filled(bar_rect, 0.0, fill);

    let grip_fill = if is_dragging {
        palette.accent
    } else if state.is_hovered || state.has_focus {
        palette.graph_edge
    } else {
        ui.visuals().widgets.inactive.bg_fill
    };
    let handle_color = if is_dragging || state.is_hovered || state.has_focus {
        crate::app::contrasting_text_color(grip_fill)
    } else {
        palette.muted_text
    };
    paint_sash_grip_pill(
        ui.painter(),
        grip_rect,
        is_vertical_bar,
        grip_fill,
        palette.graph_edge,
        handle_color,
    );

    if state.has_focus {
        let focus_rect = grip_rect.expand(1.5).intersect(total_rect);
        crate::app::paint_focus_outline(ui.painter(), ui.visuals(), focus_rect);
    }
}

/// Paints both `QuadGrid` split sashes, center grip handles, and high-contrast focus outlines.
pub(super) fn paint_quad_sashes(
    ui: &mut egui::Ui,
    total_rect: egui::Rect,
    vert_rect: egui::Rect,
    horiz_rect: egui::Rect,
    dragging_axes: (bool, bool),
    state: &QuadSashFrameState,
) {
    let (vert_grip, horiz_grip) = quad_sash_grip_rects(vert_rect, horiz_rect, total_rect);
    paint_single_quad_bar(
        ui,
        total_rect,
        vert_rect,
        vert_grip,
        true,
        dragging_axes.0,
        &state.vertical,
    );
    paint_single_quad_bar(
        ui,
        total_rect,
        horiz_rect,
        horiz_grip,
        false,
        dragging_axes.1,
        &state.horizontal,
    );
    let hub = vert_rect.intersect(horiz_rect);
    if hub.is_positive() {
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        let hub_color = if dragging_axes != (false, false) {
            palette.accent
        } else {
            palette.graph_edge
        };
        ui.painter().circle_filled(hub.center(), 3.0, hub_color);
    }
}
