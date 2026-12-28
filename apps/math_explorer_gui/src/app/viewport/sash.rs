#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::quad_sash::{paint_sash_grip_pill, sash_grip_rect};
use super::ViewportLayout;
use crate::app::MathExplorerApp;
use eframe::egui;

/// Minimum allowed split ratio (`20%`).
pub const MIN_SPLIT_RATIO: f32 = 0.20;

/// Maximum allowed split ratio (`80%`).
pub const MAX_SPLIT_RATIO: f32 = 0.80;

/// Default equal-halves split ratio (`50%`).
pub const DEFAULT_SPLIT_RATIO: f32 = 0.50;

/// Coarse keyboard adjustment step (`5%`).
const COARSE_STEP: f64 = 0.05;

/// Fine Shift+Arrow keyboard adjustment step (`1%`).
const FINE_STEP: f64 = 0.01;

/// Returns the deterministic widget [`egui::Id`] for the dual-pane viewport split sash.
///
/// # Example
///
/// ```ignore
/// let id = split_sash_id();
/// ```
pub fn split_sash_id() -> egui::Id {
    egui::Id::unique("viewport_split_sash")
}

/// Returns the deterministic widget [`egui::Id`] for the `QuadGrid` vertical split sash (`x` axis).
pub fn quad_vertical_sash_id() -> egui::Id {
    egui::Id::unique("viewport_quad_vertical_sash")
}

/// Returns the deterministic widget [`egui::Id`] for the `QuadGrid` horizontal split sash (`y` axis).
pub fn quad_horizontal_sash_id() -> egui::Id {
    egui::Id::unique("viewport_quad_horizontal_sash")
}

/// Returns `true` if `id` is any dual-pane or quad-grid viewport split sash widget [`egui::Id`].
pub(crate) fn is_any_sash_id(id: egui::Id) -> bool {
    id == split_sash_id() || id == quad_vertical_sash_id() || id == quad_horizontal_sash_id()
}

/// Per-frame interaction outcome for the dual-pane split sash widget.
#[derive(Debug, Clone, Copy)]
pub(super) struct SashFrameState {
    pub is_hovered: bool,
    pub has_focus: bool,
}

/// Returns `true` when `event` is a sash keyboard resize or reset key press.
pub(super) fn is_sash_adjustment_event(event: &egui::Event) -> bool {
    let egui::Event::Key {
        key,
        pressed: true,
        modifiers,
        ..
    } = event
    else {
        return false;
    };
    if modifiers.ctrl || modifiers.mac_cmd || modifiers.command || modifiers.alt {
        return false;
    }
    match key {
        egui::Key::ArrowLeft
        | egui::Key::ArrowRight
        | egui::Key::ArrowUp
        | egui::Key::ArrowDown => true,
        egui::Key::Home | egui::Key::Enter => !modifiers.shift,
        _ => false,
    }
}

fn clamp_ratio_f64(ratio: f64) -> f32 {
    const { assert!(MIN_SPLIT_RATIO < MAX_SPLIT_RATIO) };
    debug_assert!(ratio.is_finite());
    let clamped = ratio.clamp(f64::from(MIN_SPLIT_RATIO), f64::from(MAX_SPLIT_RATIO));
    let rounded_bp = (clamped * 10_000.0).round() / 10_000.0;
    (rounded_bp as f32).clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO)
}

fn sash_accessible_label(layout: ViewportLayout) -> &'static str {
    match layout {
        ViewportLayout::SplitHorizontal => "Horizontal viewport split divider",
        ViewportLayout::SplitVertical => "Vertical viewport split divider",
        ViewportLayout::Single | ViewportLayout::QuadGrid => "Viewport split divider",
    }
}

fn announce_split_ratio(ctx: &egui::Context, split_ratio: f32) {
    let clamped = split_ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
    let pct = (clamped * 100.0).round() as i32;
    debug_assert!((20..=80).contains(&pct));
    crate::accessibility::announce_live_status(ctx, format!("Split ratio {pct}%"));
}

pub(super) fn apply_keyboard_adjustments(
    ctx: &egui::Context,
    split_ratio: &mut f32,
) -> (bool, bool, bool) {
    let start_ratio = (*split_ratio).clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
    let mut current = f64::from(start_ratio);
    let mut consumed_any = false;
    let mut arrow_pressed = false;

    ctx.input_mut(|input| {
        input.events.retain(|event| {
            if !is_sash_adjustment_event(event) {
                return true;
            }
            let egui::Event::Key { key, modifiers, .. } = event else {
                return true;
            };
            let step = if modifiers.shift {
                FINE_STEP
            } else {
                COARSE_STEP
            };
            match key {
                egui::Key::ArrowLeft | egui::Key::ArrowUp => {
                    current = (current - step)
                        .clamp(f64::from(MIN_SPLIT_RATIO), f64::from(MAX_SPLIT_RATIO));
                    arrow_pressed = true;
                }
                egui::Key::ArrowRight | egui::Key::ArrowDown => {
                    current = (current + step)
                        .clamp(f64::from(MIN_SPLIT_RATIO), f64::from(MAX_SPLIT_RATIO));
                    arrow_pressed = true;
                }
                egui::Key::Home | egui::Key::Enter => {
                    current = f64::from(DEFAULT_SPLIT_RATIO);
                }
                _ => return true,
            }
            consumed_any = true;
            false
        });
    });

    if !consumed_any {
        return (false, false, false);
    }

    let updated = clamp_ratio_f64(current);
    let changed = (updated - start_ratio).abs() > 1e-6;
    *split_ratio = updated;
    (changed, true, arrow_pressed)
}

pub(super) fn apply_accesskit_actions(
    ctx: &egui::Context,
    sash_id: egui::Id,
    split_ratio: &mut f32,
) -> bool {
    use egui::accesskit::{Action, ActionData};

    let start_ratio = (*split_ratio).clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
    let mut current = f64::from(start_ratio);
    let mut requested = false;

    ctx.input(|input| {
        let inc = input.num_accesskit_action_requests(sash_id, Action::Increment);
        let dec = input.num_accesskit_action_requests(sash_id, Action::Decrement);
        if inc > 0 || dec > 0 {
            let net = inc as f64 - dec as f64;
            current = (current + net * COARSE_STEP)
                .clamp(f64::from(MIN_SPLIT_RATIO), f64::from(MAX_SPLIT_RATIO));
            requested = true;
        }
        for data in input.accesskit_action_requests(sash_id, Action::SetValue) {
            if let Some(ActionData::NumericValue(val)) = &data.data {
                let normalized = if *val > 1.0 { *val / 100.0 } else { *val };
                current = normalized.clamp(f64::from(MIN_SPLIT_RATIO), f64::from(MAX_SPLIT_RATIO));
                requested = true;
            }
        }
    });

    if !requested {
        return false;
    }

    let updated = clamp_ratio_f64(current);
    let changed = (updated - start_ratio).abs() > 1e-6;
    *split_ratio = updated;
    changed
}

fn handle_pointer_drag(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    sash_resp: &egui::Response,
    total_rect: egui::Rect,
    divider_rect: egui::Rect,
    grip_rect: egui::Rect,
    modal_open: bool,
) -> (bool, bool) {
    let hover_pos = (!modal_open)
        .then(|| ctx.input(|i| i.pointer.hover_pos()))
        .flatten();
    let is_hovered = !modal_open
        && (sash_resp.hovered()
            || hover_pos.is_some_and(|pos| divider_rect.contains(pos) || grip_rect.contains(pos)));
    let is_down = ctx.input(|i| i.pointer.primary_down());
    let was_dragging = app.layout.is_dragging_divider;
    let drag_start_key = sash_resp.id.with("drag_start_ratio");

    if is_hovered && ctx.input(|i| i.pointer.any_pressed()) {
        if !app.layout.is_dragging_divider {
            ctx.data_mut(|d| d.insert_temp(drag_start_key, app.split_ratio));
        }
        app.layout.is_dragging_divider = true;
        sash_resp.request_focus();
    }
    if !is_down {
        app.layout.is_dragging_divider = false;
    }

    let mut changed = false;
    if app.layout.is_dragging_divider {
        let prev = app.split_ratio;
        let delta = ctx.input(|i| i.pointer.delta());
        let ratio_delta = match app.viewport_layout {
            ViewportLayout::SplitHorizontal if total_rect.width() > 0.0 => {
                delta.x / total_rect.width()
            }
            ViewportLayout::SplitVertical if total_rect.height() > 0.0 => {
                delta.y / total_rect.height()
            }
            _ => 0.0,
        };
        app.split_ratio = (app.split_ratio + ratio_delta).clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
        changed = (app.split_ratio - prev).abs() > 1e-6;
    } else if was_dragging {
        sash_resp.request_focus();
        let start_ratio = ctx.data_mut(|d| {
            let val = d.get_temp::<f32>(drag_start_key);
            d.remove::<f32>(drag_start_key);
            val
        });
        if start_ratio.is_some_and(|r| (app.split_ratio - r).abs() > 1e-4) {
            announce_split_ratio(ctx, app.split_ratio);
        }
    }

    if is_hovered || app.layout.is_dragging_divider {
        ctx.set_cursor_icon(match app.viewport_layout {
            ViewportLayout::SplitHorizontal => egui::CursorIcon::ResizeColumn,
            ViewportLayout::SplitVertical => egui::CursorIcon::ResizeRow,
            _ => egui::CursorIcon::Default,
        });
    }

    (is_hovered, changed)
}

pub(super) fn register_axis_splitter_accessibility(
    ui: &egui::Ui,
    sash_resp: &egui::Response,
    grip_rect: egui::Rect,
    label: &'static str,
    split_ratio: f32,
    orientation: egui::accesskit::Orientation,
) {
    let clamped = split_ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
    let pct_f64 = (f64::from(clamped) * 100.0).round();
    let value_text = format!("{}%", pct_f64 as i32);

    let mut info = egui::WidgetInfo::labeled(egui::Role::Unknown, ui.is_enabled(), label);
    info.value = Some(pct_f64);
    info.current_text_value = Some(value_text.clone());

    sash_resp.widget_info({
        let info = info.clone();
        move || info.clone()
    });
    ui.ctx().data_mut(|d| {
        d.insert_temp(sash_resp.id.with("sash_widget_info"), info);
    });

    let ppp = f64::from(ui.ctx().pixels_per_point());
    let ak_bounds = egui::accesskit::Rect {
        x0: f64::from(grip_rect.min.x) * ppp,
        y0: f64::from(grip_rect.min.y) * ppp,
        x1: f64::from(grip_rect.max.x) * ppp,
        y1: f64::from(grip_rect.max.y) * ppp,
    };
    ui.ctx().accesskit_node_builder(sash_resp.id, |builder| {
        use egui::accesskit::{Action, Role};

        builder.set_role(Role::Splitter);
        builder.set_bounds(ak_bounds);
        builder.set_label(label);
        builder.set_value(value_text);
        builder.set_numeric_value(pct_f64);
        builder.set_min_numeric_value(20.0);
        builder.set_max_numeric_value(80.0);
        builder.set_numeric_value_step(5.0);
        builder.set_orientation(orientation);
        builder.add_action(Action::SetValue);
        if pct_f64 < 80.0 {
            builder.add_action(Action::Increment);
        }
        if pct_f64 > 20.0 {
            builder.add_action(Action::Decrement);
        }
    });
}

fn register_sash_accessibility(
    ui: &egui::Ui,
    sash_resp: &egui::Response,
    grip_rect: egui::Rect,
    layout: ViewportLayout,
    split_ratio: f32,
) {
    let orientation = match layout {
        ViewportLayout::SplitHorizontal => egui::accesskit::Orientation::Vertical,
        ViewportLayout::SplitVertical => egui::accesskit::Orientation::Horizontal,
        ViewportLayout::Single | ViewportLayout::QuadGrid => egui::accesskit::Orientation::Vertical,
    };
    register_axis_splitter_accessibility(
        ui,
        sash_resp,
        grip_rect,
        sash_accessible_label(layout),
        split_ratio,
        orientation,
    );
}

pub(super) fn resolve_sash_hit_rect(
    ctx: &egui::Context,
    track_rect: egui::Rect,
    grip_rect: egui::Rect,
) -> egui::Rect {
    let on_track = ctx.input(|i| {
        i.pointer
            .interact_pos()
            .or_else(|| i.pointer.hover_pos())
            .is_some_and(|p| track_rect.contains(p) && !grip_rect.contains(p))
    });
    if on_track {
        track_rect
    } else {
        grip_rect
    }
}

pub(super) fn is_sash_modal_open(app: &MathExplorerApp, ctx: &egui::Context) -> bool {
    app.chrome.command_palette.is_open
        || app.show_starter_gallery
        || app.chrome.show_help_menu
        || egui::Popup::is_any_open(ctx)
        || ctx.memory(|m| m.top_modal_layer().is_some())
}

/// Allocates and processes pointer, keyboard, and AccessKit interactions for the split sash.
pub(super) fn interact_split_sash(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    total_rect: egui::Rect,
    divider_rect: egui::Rect,
) -> SashFrameState {
    let sash_id = split_sash_id();
    let is_vert = app.viewport_layout == ViewportLayout::SplitHorizontal;
    let grip_rect = sash_grip_rect(divider_rect, total_rect, is_vert);
    let hit_rect = resolve_sash_hit_rect(ctx, divider_rect, grip_rect);
    let mut sash_resp = ui.interact(hit_rect, sash_id, egui::Sense::click_and_drag());
    let modal_open = is_sash_modal_open(app, ctx);
    let (is_hovered, drag_changed) = handle_pointer_drag(
        app,
        ctx,
        &sash_resp,
        total_rect,
        divider_rect,
        grip_rect,
        modal_open,
    );
    let mut ratio_changed = drag_changed;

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

        if !modal_open {
            let (kb_changed, _kb_consumed, arrow_pressed) =
                apply_keyboard_adjustments(ctx, &mut app.split_ratio);
            if arrow_pressed {
                ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
            }
            if kb_changed {
                ratio_changed = true;
                announce_split_ratio(ctx, app.split_ratio);
            }
        }
    }

    if apply_accesskit_actions(ctx, sash_id, &mut app.split_ratio) {
        ratio_changed = true;
        announce_split_ratio(ctx, app.split_ratio);
    }

    if ratio_changed {
        sash_resp.mark_changed();
        ctx.request_repaint();
    }

    register_sash_accessibility(
        ui,
        &sash_resp,
        grip_rect,
        app.viewport_layout,
        app.split_ratio,
    );

    SashFrameState {
        is_hovered,
        has_focus: sash_resp.has_focus(),
    }
}

/// Paints the split divider bar, center handle grip, and high-contrast keyboard focus outline.
pub(super) fn paint_split_sash(
    ui: &mut egui::Ui,
    total_rect: egui::Rect,
    divider_rect: egui::Rect,
    layout: ViewportLayout,
    is_dragging: bool,
    state: &SashFrameState,
) {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    let divider_color = if is_dragging {
        palette.accent
    } else if state.is_hovered || state.has_focus {
        palette.graph_edge
    } else {
        palette.surface_fill
    };
    ui.painter().rect_filled(divider_rect, 0.0, divider_color);

    let is_vertical_bar = layout == ViewportLayout::SplitHorizontal;
    let grip_rect = sash_grip_rect(divider_rect, total_rect, is_vertical_bar);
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
