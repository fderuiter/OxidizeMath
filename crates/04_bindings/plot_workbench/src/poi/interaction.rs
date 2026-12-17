//! Canvas critical point marker rendering, hover snapping, callout pinning, and keyboard cycling.

use egui::{Color32, Pos2, Response, Shape, Stroke, Ui};
use egui_plot::{Cursor, PlotPoint, PlotTransform, SavedCallout};
use emath::Float as _;

use crate::a11y::{
    self,
    point_tooltip::{SnappedTooltipArgs, show_snapped_point_tooltip},
};

use super::CriticalPoint;

/// Formats a polite ARIA live announcement for a focused or snapped critical point.
#[must_use]
pub fn format_critical_point_live_summary(
    poi: &CriticalPoint,
    index: usize,
    total: usize,
) -> String {
    let x_str = egui_plot::format::format_readout_value(poi.point[0], 4, 4);
    let y_str = egui_plot::format::format_readout_value(poi.point[1], 4, 4);
    format!(
        "Critical point {} of {}: {} ({}), X: {x_str}, Y: {y_str}",
        index + 1,
        total,
        poi.kind.label(),
        crate::latex::format_math_for_speech(&poi.series_summary()),
    )
}

/// Renders an Escape-dismissible tooltip anchored at a critical point marker and optionally announces it.
pub fn show_critical_point_tooltip(
    plot_area_response: &Response,
    anchor_pos: Pos2,
    poi: &CriticalPoint,
    announce_on_open: bool,
    keyboard_focused: bool,
) {
    let x_str = egui_plot::format::format_readout_value(poi.point[0], 6, 4);
    let y_str = egui_plot::format::format_readout_value(poi.point[1], 6, 4);
    let pin_hint = if keyboard_focused {
        "Press Enter to pin callout"
    } else {
        "Click marker to pin callout"
    };
    let body_lines = vec![
        (format!("x = {x_str}"), true),
        (format!("y = {y_str}"), true),
        (pin_hint.to_owned(), false),
    ];
    show_snapped_point_tooltip(
        plot_area_response,
        SnappedTooltipArgs {
            anchor_pos,
            point: poi.point,
            world_point: None,
            suppress_rulers: false,
            title: &poi.tooltip_title(),
            body_lines: &body_lines,
            announce_on_open,
        },
    );
}

/// Paints subtle high-contrast Desmos-style gray dots on all visible critical points.
pub fn paint_critical_point_markers(
    ui: &Ui,
    transform: &PlotTransform,
    critical_points: &[CriticalPoint],
    shapes: &mut Vec<Shape>,
) {
    if critical_points.is_empty() {
        return;
    }
    let (fill, ring) = if ui.visuals().dark_mode {
        (
            Color32::from_rgb(148, 154, 166),
            Color32::from_rgb(28, 30, 36),
        )
    } else {
        (
            Color32::from_rgb(108, 114, 126),
            Color32::from_rgb(248, 249, 252),
        )
    };
    for poi in critical_points {
        let pt = PlotPoint::new(poi.point[0], poi.point[1]);
        if !transform.is_point_valid_for_scale(&pt) {
            continue;
        }
        let pos = transform.position_from_point(&pt);
        if pos.is_finite() {
            shapes.push(Shape::circle_filled(pos, 3.6_f32, fill));
            shapes.push(Shape::circle_stroke(
                pos,
                3.6_f32,
                Stroke::new(1.2_f32, ring),
            ));
        }
    }
}

/// Finds the nearest critical point marker within `snap_dist_sq` screen pixels squared.
#[must_use]
pub fn find_closest_poi(
    critical_points: &[CriticalPoint],
    pointer: Pos2,
    transform: &PlotTransform,
    snap_dist_sq: f32,
) -> Option<(usize, Pos2)> {
    critical_points
        .iter()
        .enumerate()
        .filter_map(|(idx, poi)| {
            let pt = PlotPoint::new(poi.point[0], poi.point[1]);
            if !transform.is_point_valid_for_scale(&pt) {
                return None;
            }
            let pos = transform.position_from_point(&pt);
            let dist_sq = pointer.distance_sq(pos);
            (pos.is_finite() && dist_sq <= snap_dist_sq).then_some((idx, pos, dist_sq))
        })
        .min_by_key(|&(_, _, d)| d.ord())
        .map(|(idx, pos, _)| (idx, pos))
}

/// Rendering options for an active hovered or keyboard-focused critical point.
pub struct ActivePoiRenderOptions<'a> {
    /// Active plot coordinate transform.
    pub transform: &'a PlotTransform,
    /// Whether to emit a vertical cursor at the critical point's X coordinate.
    pub show_x: bool,
    /// Whether to emit a horizontal cursor at the critical point's Y coordinate.
    pub show_y: bool,
    /// Whether the critical point is currently keyboard-focused (vs. pointer-hovered).
    pub keyboard_focused: bool,
}

/// Renders an active hovered or keyboard-focused critical point marker, crosshairs, and tooltip.
pub fn render_active_poi(
    ui: &Ui,
    plot_area_response: &Response,
    poi: &CriticalPoint,
    options: &ActivePoiRenderOptions<'_>,
    shapes: &mut Vec<Shape>,
) -> (Vec<Cursor>, PlotPoint) {
    let plot_pt = PlotPoint::new(poi.point[0], poi.point[1]);
    let screen_pos = options.transform.position_from_point(&plot_pt);
    let fill = if ui.visuals().dark_mode {
        Color32::from_rgb(185, 192, 205)
    } else {
        Color32::from_rgb(82, 88, 100)
    };
    let outline = if options.keyboard_focused {
        a11y::focus_ring_stroke(ui.visuals(), ui.visuals().extreme_bg_color)
    } else {
        Stroke::new(2.0_f32, ui.visuals().strong_text_color())
    };
    shapes.push(Shape::circle_filled(screen_pos, 5.2_f32, fill));
    shapes.push(Shape::circle_stroke(screen_pos, 7.2_f32, outline));

    let mut cursors = Vec::new();
    if options.show_x {
        cursors.push(Cursor::Vertical { x: poi.point[0] });
    }
    if options.show_y {
        cursors.push(Cursor::Horizontal { y: poi.point[1] });
    }
    show_critical_point_tooltip(
        plot_area_response,
        screen_pos,
        poi,
        !options.keyboard_focused,
        options.keyboard_focused,
    );
    (cursors, plot_pt)
}

/// Handles `Alt+ArrowLeft` and `Alt+ArrowRight` critical point cycling on a focused plot.
pub fn handle_focused_plot_poi_keys(
    ui: &Ui,
    critical_points: &[CriticalPoint],
    focused_poi: &mut Option<usize>,
    step: Option<isize>,
) {
    let total = critical_points.len();
    if total == 0 {
        *focused_poi = None;
        return;
    }
    let Some(step) = step else {
        if focused_poi.is_some_and(|idx| idx >= total) {
            *focused_poi = Some(total - 1);
        }
        return;
    };
    let next_idx = match *focused_poi {
        Some(cur) if cur < total => ((cur as isize + step).rem_euclid(total as isize)) as usize,
        _ if step >= 0 => 0,
        _ => total - 1,
    };
    *focused_poi = Some(next_idx);
    let poi = &critical_points[next_idx];
    let msg = format_critical_point_live_summary(poi, next_idx, total);
    a11y::emit_plot_live_message(ui.ctx(), msg, false);
}

/// Pins the critical point at `poi_idx` into `callouts` if not already pinned.
///
/// Returns the callout index in `callouts` when `poi_idx` is valid.
pub fn pin_poi_by_index(
    ui: &Ui,
    poi_idx: usize,
    critical_points: &[CriticalPoint],
    callouts: &mut Vec<SavedCallout>,
) -> Option<usize> {
    let poi = critical_points.get(poi_idx)?;
    if let Some(existing_idx) = callouts.iter().position(|c| {
        (c.point[0] - poi.point[0]).abs() <= 1e-9 && (c.point[1] - poi.point[1]).abs() <= 1e-9
    }) {
        return Some(existing_idx);
    }
    let label = poi.callout_label();
    callouts.push(SavedCallout {
        point: poi.point,
        label: label.clone(),
        offset: [30.0, -30.0],
    });
    let new_idx = callouts.len() - 1;
    a11y::emit_plot_live_message(ui.ctx(), format!("Pinned callout: {label}"), false);
    ui.ctx().request_repaint();
    Some(new_idx)
}

/// Pins a persistent [`SavedCallout`] into `callouts` when clicking a critical point.
pub fn try_pin_clicked_poi(
    ui: &Ui,
    click_pos: Pos2,
    hovered_poi_idx: Option<usize>,
    critical_points: &[CriticalPoint],
    transform: &PlotTransform,
    snap_distance: f32,
    callouts: &mut Vec<SavedCallout>,
) -> bool {
    let idx = hovered_poi_idx.or_else(|| {
        find_closest_poi(critical_points, click_pos, transform, snap_distance.powi(2))
            .map(|(i, _)| i)
    });
    idx.and_then(|i| pin_poi_by_index(ui, i, critical_points, callouts))
        .is_some()
}
