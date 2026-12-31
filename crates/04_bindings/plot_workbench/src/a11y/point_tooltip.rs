//! Snapped point-ruler tooltip state and Escape-dismissible anchored popup rendering.

use egui::{Key, Modifiers, PopupAnchor, Pos2, Response, Tooltip};

use super::{
    emit_plot_tooltip_message,
    tooltip::{is_action_announcement_active, is_tooltip_area_hovered, layer_may_handle_escape},
};

/// Cached snapped-point tooltip state stored in [`egui::Context`] temporary memory.
#[derive(Clone, Default)]
pub struct PointTooltipState {
    /// Screen-space anchor position for the popup.
    pub anchor_pos: Pos2,
    /// Snapped 2D data coordinates.
    pub point: [f64; 2],
    /// Optional snapped 3D world coordinates.
    pub world_point: Option<[f64; 3]>,
    /// Whether ruler crosshairs should be suppressed for this readout.
    pub suppress_rulers: bool,
    /// Tooltip title (may contain TeX math).
    pub title: String,
    /// Tooltip body lines paired with a `monospace` flag.
    pub body_lines: Vec<(String, bool)>,
    /// Whether the tooltip was active on the previous frame.
    pub active_last_frame: bool,
    /// Whether the user dismissed the tooltip with `Key::Escape`.
    pub dismissed: bool,
    /// Anchor position at the time of `Escape` dismissal.
    pub dismissed_anchor: Option<Pos2>,
    /// 2D point at the time of `Escape` dismissal.
    pub dismissed_point: Option<[f64; 2]>,
    /// Optional 3D world point at the time of `Escape` dismissal.
    pub dismissed_world_point: Option<[f64; 3]>,
    /// Last spoken summary announced to the live region.
    pub announced_text: Option<String>,
}

/// Arguments for rendering an anchored snapped-point tooltip.
pub struct SnappedTooltipArgs<'a> {
    /// Screen-space anchor position for the popup.
    pub anchor_pos: Pos2,
    /// Snapped 2D data coordinates.
    pub point: [f64; 2],
    /// Optional snapped 3D world coordinates.
    pub world_point: Option<[f64; 3]>,
    /// Whether ruler crosshairs should be suppressed for this readout.
    pub suppress_rulers: bool,
    /// Tooltip title (may contain TeX math).
    pub title: &'a str,
    /// Tooltip body lines paired with a `monospace` flag.
    pub body_lines: &'a [(String, bool)],
    /// Whether opening/changing the tooltip should emit a live-region announcement.
    pub announce_on_open: bool,
}

/// Checks whether the point ruler tooltip is currently kept alive by pointer
/// hover over the popup or dismissed via `Key::Escape` on the current frame.
pub fn preprocess_point_tooltip_frame(
    plot_area_response: &Response,
    plot_hovered_or_focused: bool,
) -> Option<PointTooltipState> {
    let state_id = plot_area_response.id.with("a11y_point_tooltip_state");
    let mut state = plot_area_response
        .ctx
        .data(|d| d.get_temp::<PointTooltipState>(state_id))
        .unwrap_or_default();
    let popup_hovered =
        is_tooltip_area_hovered(&plot_area_response.ctx, plot_area_response.id, 10.0);
    let lost_focus_on_escape = state.active_last_frame
        && !state.dismissed
        && plot_area_response.lost_focus()
        && plot_area_response.ctx.input(|i| i.key_pressed(Key::Escape));

    if state.active_last_frame
        && !state.dismissed
        && (plot_hovered_or_focused || popup_hovered || lost_focus_on_escape)
        && layer_may_handle_escape(&plot_area_response.ctx, plot_area_response.layer_id)
        && plot_area_response
            .ctx
            .input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape))
    {
        if plot_area_response.lost_focus() {
            plot_area_response.request_focus();
        }
        state.dismissed = true;
        state.dismissed_anchor = Some(state.anchor_pos);
        state.dismissed_point = Some(state.point);
        state.dismissed_world_point = state.world_point;
        state.active_last_frame = false;
        state.announced_text = None;
        plot_area_response
            .ctx
            .data_mut(|d| d.insert_temp(state_id, state));
        return None;
    }

    if !plot_hovered_or_focused && !popup_hovered {
        state.dismissed = false;
        state.dismissed_anchor = None;
        state.dismissed_point = None;
        state.dismissed_world_point = None;
        state.active_last_frame = false;
        state.announced_text = None;
        plot_area_response
            .ctx
            .data_mut(|d| d.insert_temp(state_id, state));
        return None;
    }

    (popup_hovered && !state.dismissed && state.active_last_frame).then_some(state)
}

fn world_point_changed(prev: Option<[f64; 3]>, curr: Option<[f64; 3]>) -> bool {
    match (prev, curr) {
        (Some(a), Some(b)) => {
            (a[0] - b[0]).abs() > 1e-12
                || (a[1] - b[1]).abs() > 1e-12
                || (a[2] - b[2]).abs() > 1e-12
        }
        (None, None) => false,
        _ => true,
    }
}

/// Renders a point tooltip anchored at `anchor_pos` (snapped data point screen
/// coordinates) unless dismissed by `Escape`, updating hover-persistence state.
pub fn show_snapped_point_tooltip(plot_area_response: &Response, args: SnappedTooltipArgs<'_>) {
    let state_id = plot_area_response.id.with("a11y_point_tooltip_state");
    let mut state = plot_area_response
        .ctx
        .data(|d| d.get_temp::<PointTooltipState>(state_id))
        .unwrap_or_default();

    let anchor_moved = state
        .dismissed_anchor
        .is_some_and(|prev| prev.distance(args.anchor_pos) > 2.5);
    let point_changed = state.dismissed_point.is_some_and(|prev| {
        (prev[0] - args.point[0]).abs() > 1e-12
            || (prev[1] - args.point[1]).abs() > 1e-12
            || world_point_changed(state.dismissed_world_point, args.world_point)
    });
    if anchor_moved || point_changed {
        state.dismissed = false;
        state.dismissed_anchor = None;
        state.dismissed_point = None;
        state.dismissed_world_point = None;
    }
    if state.dismissed {
        state.active_last_frame = false;
        plot_area_response
            .ctx
            .data_mut(|d| d.insert_temp(state_id, state));
        return;
    }

    state.anchor_pos = args.anchor_pos;
    state.point = args.point;
    state.world_point = args.world_point;
    state.suppress_rulers = args.suppress_rulers;
    state.title = args.title.to_owned();
    state.body_lines = args.body_lines.to_vec();
    state.active_last_frame = true;

    let summary = format_point_tooltip_summary(args.title, args.body_lines);
    if args.announce_on_open && state.announced_text.as_deref() != Some(summary.as_str()) {
        if !summary.is_empty() && !is_action_announcement_active(&plot_area_response.ctx) {
            emit_plot_tooltip_message(&plot_area_response.ctx, summary.clone());
        }
        state.announced_text = Some(summary);
    }

    plot_area_response
        .ctx
        .data_mut(|d| d.insert_temp(state_id, state));
    paint_anchored_point_popup(
        plot_area_response,
        args.anchor_pos,
        args.title,
        args.body_lines,
    );
}

fn format_point_tooltip_summary(title: &str, body_lines: &[(String, bool)]) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(body_lines.len() + 1);
    if !title.is_empty() {
        parts.push(crate::latex::format_math_for_speech(title));
    }
    for (line, _) in body_lines {
        if !line.is_empty() {
            parts.push(crate::latex::format_math_for_speech(line));
        }
    }
    parts.join(", ")
}

fn paint_anchored_point_popup(
    plot_area_response: &Response,
    anchor_pos: Pos2,
    title: &str,
    body_lines: &[(String, bool)],
) {
    if egui::Popup::is_any_open(&plot_area_response.ctx) {
        return;
    }
    let tooltip_width = plot_area_response.ctx.global_style().spacing.tooltip_width;
    let mut tooltip = Tooltip::always_open(
        plot_area_response.ctx.clone(),
        plot_area_response.layer_id,
        plot_area_response.id,
        PopupAnchor::Position(anchor_pos),
    );
    tooltip.popup = tooltip.popup.width(tooltip_width);
    tooltip.gap(12.0).show(|ui| {
        ui.set_max_width(tooltip_width);
        let text_color = ui.visuals().text_color();
        let strong_color = ui.visuals().strong_text_color();
        if !title.is_empty() {
            let title_job = crate::latex::parse_plot_label_to_layout_job(
                title,
                egui::TextStyle::Body,
                ui,
                strong_color,
            );
            ui.label(title_job);
            if !body_lines.is_empty() {
                ui.add_space(2.0);
            }
        }
        for (line, monospace) in body_lines {
            let style = if *monospace {
                egui::TextStyle::Monospace
            } else {
                egui::TextStyle::Body
            };
            let line_job = crate::latex::parse_prose_with_inline_math(line, style, ui, text_color);
            ui.label(line_job);
        }
    });
}
