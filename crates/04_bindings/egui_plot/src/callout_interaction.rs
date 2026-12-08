//! Keyboard callout management, badge geometry, and active callout focus-ring rendering.

use egui::{Align2, Color32, CornerRadius, Key, Rect, StrokeKind, TextStyle, Ui, Vec2};

use crate::{
    AccessState, a11y,
    commands::CommandRegistryData,
    emit_plot_live_message, format,
    items::{PlotPoint, SavedCallout, SharedPoints},
    memory::PlotMemory,
    poi::CriticalPoint,
    poi_interaction,
    transform::PlotTransform,
};

/// Returns the non-empty display label for a [`SavedCallout`].
#[must_use]
pub(crate) fn callout_display_label(callout: &SavedCallout) -> String {
    if callout.label.trim().is_empty() {
        let x_str = format::format_readout_value(callout.point[0], 2, 4);
        let y_str = format::format_readout_value(callout.point[1], 2, 4);
        format!("({x_str}, {y_str})")
    } else {
        callout.label.clone()
    }
}

/// Computes the screen-space frame rectangle of a [`SavedCallout`] badge.
#[must_use]
pub(crate) fn callout_badge_rect(
    ui: &Ui,
    transform: &PlotTransform,
    callout: &SavedCallout,
) -> Rect {
    let label = callout_display_label(callout);
    let galley =
        ui.painter()
            .layout_no_wrap(label, TextStyle::Small.resolve(ui.style()), Color32::WHITE);
    let padding = Vec2::new(6.0, 4.0);
    let frame_size = galley.size() + 2.0 * padding;
    let target_pos =
        transform.position_from_point(&PlotPoint::new(callout.point[0], callout.point[1]));
    let anchor_pos = target_pos + Vec2::new(callout.offset[0], callout.offset[1]);
    Align2::CENTER_CENTER.anchor_size(anchor_pos, frame_size)
}

/// Paints a high-contrast WCAG focus ring around the keyboard-focused callout badge.
pub(crate) fn paint_focused_callout_highlight(
    ui: &Ui,
    plot_rect: Rect,
    transform: &PlotTransform,
    callout: &SavedCallout,
) {
    let frame_rect = callout_badge_rect(ui, transform, callout);
    if !frame_rect.min.is_finite() || !frame_rect.max.is_finite() {
        return;
    }
    let focus_stroke = a11y::focus_ring_stroke(ui.visuals(), ui.visuals().extreme_bg_color);
    ui.painter()
        .with_clip_rect(plot_rect)
        .add(egui::epaint::RectShape::stroke(
            frame_rect.expand(2.0_f32),
            CornerRadius::same(5),
            focus_stroke,
            StrokeKind::Outside,
        ));
}

/// Resolves default target coordinates for `Add Callout`:
/// 1. focused critical point,
/// 2. focused dataset point,
/// 3. last context click position,
/// 4. viewport center.
#[must_use]
pub(crate) fn default_add_callout_point(
    access_state: &AccessState,
    critical_points: &[CriticalPoint],
    accessible_datasets: Option<&[(String, SharedPoints, Color32)]>,
    mem: &PlotMemory,
) -> [f64; 2] {
    if let Some(poi) = access_state
        .focused_poi
        .and_then(|idx| critical_points.get(idx))
    {
        return poi.point;
    }
    if let Some(pt) = accessible_datasets
        .and_then(|ds| ds.get(access_state.focused_item))
        .and_then(|(_, pts, _)| pts.get(access_state.focused_point).copied())
    {
        return pt;
    }
    if let Some(pt) = access_state
        .last_context_plot_pos
        .or(mem.last_right_click_coord)
    {
        return pt;
    }
    let center = mem.transform.bounds().center();
    [center.x, center.y]
}

/// Keeps `access_state.focused_callout` in bounds after callout list mutations.
pub(crate) fn clamp_focused_callout(access_state: &mut AccessState, callout_count: usize) {
    if callout_count == 0 {
        access_state.focused_callout = None;
    } else if let Some(idx) = access_state.focused_callout
        && idx >= callout_count
    {
        access_state.focused_callout = Some(callout_count - 1);
    }
}

/// Removes a callout by index, updates focus/edit state, and emits a polite live announcement.
pub(crate) fn remove_callout_at(
    ctx: &egui::Context,
    idx: usize,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    if idx >= mem.callouts.len() {
        return;
    }
    let removed = mem.callouts.remove(idx);
    let label = callout_display_label(&removed);
    if access_state.editing_callout_idx == Some(idx) {
        access_state.show_edit_callout_modal = false;
        access_state.editing_callout_idx = None;
    } else if let Some(edit_idx) = access_state.editing_callout_idx
        && edit_idx > idx
    {
        access_state.editing_callout_idx = Some(edit_idx - 1);
    }
    clamp_focused_callout(access_state, mem.callouts.len());
    emit_plot_live_message(ctx, format!("Deleted callout: {label}"), false);
    ctx.request_repaint();
}

/// Clears all saved callouts, resets focus/edit state, and emits a polite live announcement.
pub(crate) fn clear_all_callouts(
    ctx: &egui::Context,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let count = mem.callouts.len();
    if count == 0 {
        return;
    }
    mem.callouts.clear();
    access_state.focused_callout = None;
    access_state.show_edit_callout_modal = false;
    access_state.editing_callout_idx = None;
    let suffix = if count == 1 { "" } else { "s" };
    emit_plot_live_message(ctx, format!("Cleared {count} callout{suffix}"), false);
    ctx.request_repaint();
}

/// Handles keyboard shortcuts and Command Palette dispatches for 2D plot callouts.
pub(crate) fn handle_focused_plot_callout_keys(
    ui: &Ui,
    critical_points: &[CriticalPoint],
    accessible_datasets: Option<&[(String, SharedPoints, Color32)]>,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let ctx = ui.ctx();
    clamp_focused_callout(access_state, mem.callouts.len());

    if let Some(poi_idx) = access_state.focused_poi
        && CommandRegistryData::check_unmodified_a11y_key(ctx, ui, "Pin Critical Point", Key::Enter)
        && let Some(pinned_idx) =
            poi_interaction::pin_poi_by_index(ui, poi_idx, critical_points, mem)
    {
        access_state.focused_callout = Some(pinned_idx);
        return;
    }

    if CommandRegistryData::check_unmodified_a11y_key(ctx, ui, "Add Callout", Key::C) {
        open_add_callout_modal(ctx, critical_points, accessible_datasets, mem, access_state);
        return;
    }

    if mem.callouts.is_empty() {
        return;
    }

    if let Some(step) = CommandRegistryData::check_callout_navigation_step(ctx, ui) {
        cycle_focused_callout(ctx, step, mem, access_state);
        return;
    }

    if CommandRegistryData::check_unmodified_a11y_key(ctx, ui, "Edit Callout", Key::E) {
        open_edit_active_callout_modal(ctx, mem, access_state);
        return;
    }

    if CommandRegistryData::check_clear_all_callouts(ctx, ui) {
        clear_all_callouts(ctx, mem, access_state);
        return;
    }

    if CommandRegistryData::check_unmodified_a11y_key(ctx, ui, "Delete Callout", Key::Delete) {
        let target_idx = access_state.focused_callout.unwrap_or(0);
        remove_callout_at(ctx, target_idx, mem, access_state);
    }
}

fn open_add_callout_modal(
    ctx: &egui::Context,
    critical_points: &[CriticalPoint],
    accessible_datasets: Option<&[(String, SharedPoints, Color32)]>,
    mem: &PlotMemory,
    access_state: &mut AccessState,
) {
    let pt = default_add_callout_point(access_state, critical_points, accessible_datasets, mem);
    access_state.new_callout_point = pt;
    access_state.new_callout_text = String::new();
    access_state.new_callout_offset = [30.0, -30.0];
    access_state.show_add_callout_modal = true;
    let x_str = format::format_readout_value(pt[0], 4, 4);
    let y_str = format::format_readout_value(pt[1], 4, 4);
    emit_plot_live_message(ctx, format!("Add callout at X: {x_str}, Y: {y_str}"), false);
    ctx.request_repaint();
}

fn cycle_focused_callout(
    ctx: &egui::Context,
    step: isize,
    mem: &PlotMemory,
    access_state: &mut AccessState,
) {
    let total = mem.callouts.len();
    let next_idx = match access_state.focused_callout {
        Some(cur) if cur < total => ((cur as isize + step).rem_euclid(total as isize)) as usize,
        _ if step >= 0 => 0,
        _ => total - 1,
    };
    access_state.focused_callout = Some(next_idx);
    access_state.focused_poi = None;
    let callout = &mem.callouts[next_idx];
    let label = callout_display_label(callout);
    let x_str = format::format_readout_value(callout.point[0], 4, 4);
    let y_str = format::format_readout_value(callout.point[1], 4, 4);
    emit_plot_live_message(
        ctx,
        format!(
            "Callout {} of {}: {}, X: {x_str}, Y: {y_str}",
            next_idx + 1,
            total,
            label
        ),
        false,
    );
    ctx.request_repaint();
}

fn open_edit_active_callout_modal(
    ctx: &egui::Context,
    mem: &PlotMemory,
    access_state: &mut AccessState,
) {
    let idx = access_state
        .focused_callout
        .filter(|&i| i < mem.callouts.len())
        .unwrap_or(0);
    access_state.focused_callout = Some(idx);
    access_state.editing_callout_idx = Some(idx);
    access_state.edit_callout_text = mem.callouts[idx].label.clone();
    access_state.edit_callout_offset = mem.callouts[idx].offset;
    access_state.show_edit_callout_modal = true;
    let label = callout_display_label(&mem.callouts[idx]);
    emit_plot_live_message(ctx, format!("Editing callout: {label}"), false);
    ctx.request_repaint();
}
