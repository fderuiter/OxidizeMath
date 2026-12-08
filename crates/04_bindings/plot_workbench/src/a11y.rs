//! Internal WCAG 2.2 AA accessibility helpers for `egui_plot`.
//!
//! Provides high-contrast focus strokes (SC 2.4.7 / SC 1.4.11), focusable
//! `aria-disabled` action buttons (SC 2.1.1 / SC 4.1.2), and focus-triggered,
//! hover-persistent, `Escape`-dismissible tooltips (SC 1.4.13 / SCR39).

pub(crate) mod point_tooltip;
pub mod tooltip;

use egui::{
    Button, Color32, Context, EventFilter, FocusDirection, Id, Key, Modifiers, Rect, Response,
    Sense, Stroke, StrokeKind, Ui, UiBuilder, WidgetInfo, WidgetType,
};

pub(crate) use self::point_tooltip::{
    SnappedTooltipArgs, format_critical_point_live_summary, preprocess_point_tooltip_frame,
    show_critical_point_tooltip, show_snapped_point_tooltip,
};
pub use self::tooltip::{
    ACTION_ANNOUNCED_KEY, AccessibleTooltipExt, TOOLTIP_ANNOUNCED_KEY, TOOLTIP_DISMISSED_KEY,
    TOOLTIP_HOVER_MARGIN, dismiss_widget_tooltip, is_action_announcement_active,
    is_tooltip_dismissed, layer_may_handle_escape, mark_tooltip_announced,
    set_action_announcement_active, show_accessible_widget_tooltip,
};

fn srgb_channel_to_linear(channel: u8) -> f32 {
    let normalized = f32::from(channel) / 255.0;
    if normalized <= 0.04045 {
        normalized / 12.92
    } else {
        ((normalized + 0.055) / 1.055).powf(2.4)
    }
}

fn relative_luminance(color: Color32) -> f32 {
    let [r, g, b, _] = color.to_srgba_unmultiplied();
    0.2126 * srgb_channel_to_linear(r)
        + 0.7152 * srgb_channel_to_linear(g)
        + 0.0722 * srgb_channel_to_linear(b)
}

/// Computes the WCAG 2.2 relative luminance contrast ratio between two colors.
#[must_use]
pub fn contrast_ratio(fg: Color32, bg: Color32) -> f32 {
    let lum_a = relative_luminance(fg);
    let lum_b = relative_luminance(bg);
    let lighter = lum_a.max(lum_b);
    let darker = lum_a.min(lum_b);
    (lighter + 0.05) / (darker + 0.05)
}

/// Composites a premultiplied `fg` color (including additive fills) over an opaque `bg` color.
#[must_use]
pub(crate) fn composite_over(fg: Color32, bg: Color32) -> Color32 {
    if fg == Color32::TRANSPARENT {
        return bg;
    }
    if fg.a() == u8::MAX {
        return fg;
    }
    let inv_a = 1.0 - f32::from(fg.a()) / 255.0;
    let r = (f32::from(fg.r()) + f32::from(bg.r()) * inv_a)
        .round()
        .clamp(0.0, 255.0) as u8;
    let g = (f32::from(fg.g()) + f32::from(bg.g()) * inv_a)
        .round()
        .clamp(0.0, 255.0) as u8;
    let b = (f32::from(fg.b()) + f32::from(bg.b()) * inv_a)
        .round()
        .clamp(0.0, 255.0) as u8;
    Color32::from_rgb(r, g, b)
}

/// Returns a focus border stroke derived from `visuals.selection.stroke`
/// guaranteed to achieve at least 3:1 contrast against `bg`.
#[must_use]
pub fn focus_ring_stroke(visuals: &egui::Visuals, bg: Color32) -> Stroke {
    let resolved_bg = composite_over(bg, visuals.window_fill);
    let mut stroke = visuals.selection.stroke;
    stroke.width = stroke.width.max(2.0);
    if contrast_ratio(stroke.color, resolved_bg) < 3.0 {
        let white_contrast = contrast_ratio(Color32::WHITE, resolved_bg);
        let black_contrast = contrast_ratio(Color32::BLACK, resolved_bg);
        stroke.color = if white_contrast >= black_contrast {
            Color32::WHITE
        } else {
            Color32::BLACK
        };
    }
    stroke
}

/// Returns `preferred` when it achieves at least 3:1 contrast against `bg`,
/// falling back to [`focus_ring_stroke`]'s guaranteed `>= 3:1` color otherwise.
#[must_use]
pub(crate) fn accessible_marker_color(
    visuals: &egui::Visuals,
    preferred: Color32,
    bg: Color32,
) -> Color32 {
    if preferred == Color32::TRANSPARENT {
        return Color32::TRANSPARENT;
    }
    let resolved_bg = composite_over(bg, visuals.window_fill);
    if contrast_ratio(preferred, resolved_bg) >= 3.0 {
        preferred
    } else {
        focus_ring_stroke(visuals, resolved_bg).color
    }
}

fn attach_button_semantics(response: &Response, enabled: bool, a11y_label: Option<&str>) {
    if let Some(label) = a11y_label {
        let owned = label.to_owned();
        response.widget_info({
            let info_label = owned.clone();
            move || WidgetInfo::labeled(WidgetType::Button, enabled, info_label.clone())
        });
        response.ctx.accesskit_node_builder(response.id, |builder| {
            builder.set_role(egui::accesskit::Role::Button);
            builder.set_label(owned);
            if !enabled {
                builder.set_disabled();
            }
        });
    } else if !enabled {
        response.ctx.accesskit_node_builder(response.id, |builder| {
            builder.set_disabled();
        });
    }
}

/// Renders an action button that remains keyboard-focusable (`aria-disabled`)
/// when `enabled` is `false` and `ui.is_enabled()` is `true`, allowing keyboard
/// users to inspect and `Escape`-dismiss disabled-reason tooltips.
pub(crate) fn focusable_action_button(
    ui: &mut Ui,
    enabled: bool,
    button: Button<'_>,
    a11y_label: Option<&str>,
) -> Response {
    let response = if enabled || !ui.is_enabled() {
        ui.add_enabled(enabled, button)
    } else {
        ui.scope(|ui| {
            let noninteractive = ui.visuals().widgets.noninteractive;
            ui.visuals_mut().widgets.inactive = noninteractive;
            ui.visuals_mut().widgets.hovered = noninteractive;
            ui.add(button.sense(Sense::focusable_noninteractive()))
        })
        .inner
    };
    let effective_enabled = enabled && ui.is_enabled();
    attach_button_semantics(&response, effective_enabled, a11y_label);
    if response.has_focus() {
        let ring = focus_ring_stroke(ui.visuals(), ui.visuals().window_fill);
        ui.painter()
            .rect_stroke(response.rect, 2.0, ring, StrokeKind::Inside);
    }
    response
}

pub(crate) fn lock_horizontal_arrows_for_tab(ctx: &Context, id: Id) {
    ctx.memory_mut(|m| {
        m.set_focus_lock_filter(
            id,
            EventFilter {
                tab: false,
                horizontal_arrows: true,
                vertical_arrows: false,
                escape: false,
            },
        );
    });
}

/// Renders a keyboard-focusable `Role::Tab` button with `aria-selected` state,
/// horizontal arrow key locking for `TabList` roving, and a `>= 3:1` focus ring.
pub(crate) fn focusable_tab_button(ui: &mut Ui, selected: bool, label: &str) -> Response {
    let response = focusable_action_button(ui, true, Button::selectable(selected, label), None);
    let enabled = ui.is_enabled();
    let owned = label.to_owned();
    response.widget_info({
        let info_label = owned.clone();
        move || {
            WidgetInfo::selected(
                WidgetType::SelectableLabel,
                enabled,
                selected,
                info_label.clone(),
            )
        }
    });
    response.ctx.accesskit_node_builder(response.id, |builder| {
        builder.set_role(egui::accesskit::Role::Tab);
        builder.set_label(owned);
        builder.set_selected(selected);
        builder.clear_toggled();
    });
    if response.has_focus() {
        lock_horizontal_arrows_for_tab(&response.ctx, response.id);
        let bg = if selected {
            ui.visuals().selection.bg_fill
        } else {
            ui.visuals().window_fill
        };
        let ring = focus_ring_stroke(ui.visuals(), bg);
        ui.painter()
            .rect_stroke(response.rect, 2.0, ring, StrokeKind::Inside);
    }
    response
}

/// Renders a modal action button that stays keyboard-focusable as `aria-disabled`
/// when `!enabled`, exposing `disabled_reason` via an `Escape`-dismissible tooltip.
pub(crate) fn modal_action_button(
    ui: &mut Ui,
    enabled: bool,
    label: &str,
    disabled_reason: &str,
) -> Response {
    let mut response = focusable_action_button(ui, enabled, Button::new(label), Some(label));
    if !enabled && !disabled_reason.is_empty() {
        response = response.accessible_tooltip(disabled_reason);
    }
    response
}

/// Renders a modal status message label tagged with `Role::Status` and polite/assertive live metadata.
pub(crate) fn status_message_label(ui: &mut Ui, msg: &str, is_err: bool) -> Response {
    let base = if is_err {
        ui.visuals().error_fg_color
    } else {
        ui.visuals().selection.stroke.color
    };
    let fg = accessible_marker_color(ui.visuals(), base, ui.visuals().window_fill);
    let response = ui.colored_label(fg, msg);
    let owned = msg.to_owned();
    response.ctx.accesskit_node_builder(response.id, |builder| {
        builder.set_role(egui::accesskit::Role::Status);
        builder.set_label(owned.clone());
        builder.set_value(owned);
        builder.set_live(if is_err {
            egui::accesskit::Live::Assertive
        } else {
            egui::accesskit::Live::Polite
        });
        builder.set_live_atomic();
    });
    response
}

/// Handles `ArrowLeft`/`ArrowRight` roving selection across a rendered `Role::TabList`.
pub(crate) fn step_tablist_on_arrow_keys(ui: &Ui, tab_responses: &[Response]) -> Option<usize> {
    let n = tab_responses.len();
    if n < 2 {
        return None;
    }
    let cur = tab_responses.iter().position(Response::has_focus)?;
    let next = if ui
        .ctx()
        .input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowRight))
    {
        (cur + 1) % n
    } else if ui
        .ctx()
        .input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowLeft))
    {
        (cur + n - 1) % n
    } else {
        return None;
    };
    let target_id = tab_responses[next].id;
    ui.ctx().memory_mut(|m| {
        m.move_focus(FocusDirection::None);
        m.request_focus(target_id);
    });
    lock_horizontal_arrows_for_tab(ui.ctx(), target_id);
    ui.ctx().request_repaint();
    Some(next)
}

pub(crate) fn set_accesskit_bounds(ctx: &Context, id: Id, rect: Rect) {
    ctx.accesskit_node_builder(id, |builder| {
        builder.set_bounds(egui::accesskit::Rect {
            x0: f64::from(rect.min.x),
            y0: f64::from(rect.min.y),
            x1: f64::from(rect.max.x),
            y1: f64::from(rect.max.y),
        });
    });
}

pub(crate) fn register_table_node(
    ctx: &Context,
    table_id: Id,
    label: &str,
    row_count: usize,
    column_count: usize,
) {
    let owned = label.to_owned();
    ctx.accesskit_node_builder(table_id, |builder| {
        builder.set_role(egui::accesskit::Role::Table);
        builder.set_label(owned);
        builder.set_row_count(row_count);
        builder.set_column_count(column_count);
    });
}

pub(crate) fn register_row_node(
    ui: &mut Ui,
    resp: &Response,
    label: String,
    row_index: usize,
    selected: Option<bool>,
) {
    let enabled = ui.is_enabled();
    resp.widget_info({
        let info_label = label.clone();
        move || match selected {
            Some(sel) => WidgetInfo::selected(WidgetType::Other, enabled, sel, info_label.clone()),
            None => WidgetInfo::labeled(WidgetType::Other, enabled, info_label.clone()),
        }
    });
    ui.ctx().accesskit_node_builder(resp.id, |builder| {
        builder.set_role(egui::accesskit::Role::Row);
        builder.set_label(label);
        builder.set_row_index(row_index);
        builder.clear_toggled();
        if let Some(sel) = selected {
            builder.set_selected(sel);
        }
    });
    if resp.has_focus() {
        ui.memory_mut(|m| {
            m.set_focus_lock_filter(
                resp.id,
                EventFilter {
                    tab: false,
                    horizontal_arrows: false,
                    vertical_arrows: true,
                    escape: false,
                },
            );
        });
    }
}

pub(crate) fn scope_table_row(
    ui: &mut Ui,
    table_id: Id,
    row_salt: impl std::hash::Hash,
    size: egui::Vec2,
    sense: Sense,
    row_index: usize,
    add_cells: impl FnOnce(&mut Ui, Rect, &Response) -> (String, Option<bool>),
) -> Response {
    let mut row_meta: Option<(String, Option<bool>)> = None;
    let ir = ui.scope_builder(
        UiBuilder::new()
            .id_salt(row_salt)
            .sense(sense)
            .accessibility_parent(table_id),
        |row_ui| {
            let (_, rect) = row_ui.allocate_space(size);
            let pre_resp = row_ui.response();
            row_meta = Some(add_cells(row_ui, rect, &pre_resp));
        },
    );
    let (label, selected) = row_meta.unwrap_or_default();
    register_row_node(ui, &ir.response, label, row_index, selected);
    ir.response
}

/// Accessibility metadata for a table cell node.
pub(crate) struct CellNodeSpec {
    pub(crate) role: egui::accesskit::Role,
    pub(crate) col_index: usize,
    pub(crate) label: String,
    pub(crate) focusable: bool,
    pub(crate) row_bg: Color32,
}

pub(crate) fn register_cell_node(
    row_ui: &Ui,
    cell_id: Id,
    cell_rect: Rect,
    spec: CellNodeSpec,
) -> Response {
    let sense = if spec.focusable {
        Sense::focusable_noninteractive()
    } else {
        Sense::hover()
    };
    let resp = row_ui.interact(cell_rect, cell_id, sense);
    let enabled = row_ui.is_enabled();
    resp.widget_info({
        let info_label = spec.label.clone();
        move || WidgetInfo::labeled(WidgetType::Label, enabled, info_label.clone())
    });
    row_ui.ctx().accesskit_node_builder(resp.id, |builder| {
        builder.set_role(spec.role);
        builder.set_label(spec.label);
        builder.clear_value();
        builder.set_column_index(spec.col_index);
    });
    if spec.focusable && resp.has_focus() {
        let ring = focus_ring_stroke(row_ui.visuals(), spec.row_bg);
        row_ui
            .painter()
            .rect_stroke(cell_rect, 2.0, ring, StrokeKind::Inside);
    }
    resp
}

#[cfg(test)]
#[path = "a11y_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "a11y_viewport_tests.rs"]
mod viewport_tests;
