//! CSV overlay rendering, `Overlays` toolbar/menu controls, `Zoom Fit` framing,
//! narrow-pane toolbar overflow compaction, clipboard paste, and drag-and-drop handling.

mod inputs;
mod toolbar;

pub(crate) use inputs::handle_plot_csv_inputs;
pub(crate) use toolbar::{render_overlays_menu_contents, render_plot_top_toolbar};

use egui::{Id, Rect, Ui, Vec2b};
use egui_plot::{
    Line, MarkerShape, PlotBounds, PlotItem, PlotMemory, PlotUi, Points, SharedPoints,
    apply_aspect_and_sync_linked,
};

use crate::{
    a11y::emit_plot_live_message, csv_import::MAX_CSV_IMPORT_SERIES, export::ImportedDataset,
    fit_overlay, runtime_cache::CachedItemSeries, sidecar_3d::Plot3DSeriesSidecar,
};

/// Plot width below which secondary toolbar controls collapse into a `⋯ More` overflow menu.
pub(crate) const NARROW_PLOT_TOOLBAR_WIDTH: f32 = 520.0;

pub(crate) struct OverlayViewportSync<'a> {
    pub data_aspect: Option<f32>,
    pub linked_axes: &'a Option<(Id, Vec2b)>,
    pub default_auto_bounds: Vec2b,
}

pub(crate) struct PlotToolbarConfig<'a, 'b> {
    pub plot_id: Id,
    pub header_rect: Rect,
    pub allow_csv_import: bool,
    pub allow_2d_analysis: bool,
    pub scene_3d_mode: bool,
    pub has_table_content: bool,
    pub has_fit_candidates: bool,
    pub items: &'a [Box<dyn PlotItem + 'b>],
    pub item_shared_points: &'a [SharedPoints],
    pub base_series_for_menu: &'a [CachedItemSeries],
    pub sidecar_3d: Option<&'a Plot3DSeriesSidecar>,
    pub fit_status: &'a fit_overlay::FitOverlayStatus,
    pub viewport_sync: OverlayViewportSync<'a>,
}

/// Collects exportable 2D series `(name, points)` from rendered plot items.
pub(crate) fn collect_export_datasets(
    items: &[Box<dyn PlotItem + '_>],
    cached_points: &[SharedPoints],
) -> Vec<(String, Vec<[f64; 2]>)> {
    items
        .iter()
        .enumerate()
        .filter(|(_, item)| !item.is_companion_visual_only())
        .filter_map(|(idx, item)| {
            let pts = match cached_points.get(idx).filter(|p| !p.is_empty()) {
                Some(shared) => shared.to_vec(),
                None => item.extract_points(),
            };
            (!pts.is_empty()).then(|| (item.name().to_owned(), pts))
        })
        .collect()
}

/// Merges newly imported CSV/TSV datasets into `existing`, preserving per-series style toggles.
pub(crate) fn merge_imported_datasets(
    existing: &mut Vec<ImportedDataset>,
    incoming: Vec<ImportedDataset>,
) {
    for new_ds in incoming {
        if let Some(slot) = existing.iter_mut().find(|d| d.name == new_ds.name) {
            slot.points = new_ds.points;
            slot.visible = true;
            if !slot.show_points && !slot.show_lines {
                slot.show_points = true;
            }
        } else if existing.len() < MAX_CSV_IMPORT_SERIES {
            existing.push(new_ds);
        }
    }
}

/// Renders active [`ImportedDataset`] overlays into `plot_ui` according to `show_points`/`show_lines`.
pub(crate) fn render_imported_overlays(plot_ui: &mut PlotUi<'_>, datasets: &[ImportedDataset]) {
    for dataset in datasets {
        if !dataset.visible
            || dataset.points.is_empty()
            || (!dataset.show_points && !dataset.show_lines)
        {
            continue;
        }
        let color = plot_ui.auto_color();
        if dataset.show_lines {
            plot_ui.line(
                Line::new(&dataset.name, dataset.points.clone())
                    .color(color)
                    .companion_visual_only(dataset.show_points),
            );
        }
        if dataset.show_points {
            plot_ui.points(
                Points::new(&dataset.name, dataset.points.clone())
                    .color(color)
                    .radius(3.0_f32)
                    .shape(MarkerShape::Circle),
            );
        }
    }
}

fn pad_axis_range(min_v: f64, max_v: f64, is_log: bool) -> (f64, f64) {
    if (max_v - min_v).abs() < f64::EPSILON {
        if is_log {
            ((min_v * 0.85).max(f64::MIN_POSITIVE), max_v * 1.15)
        } else {
            let span = (min_v.abs() * 0.1).max(1.0);
            (min_v - span, max_v + span)
        }
    } else if is_log {
        ((min_v * 0.92).max(f64::MIN_POSITIVE), max_v * 1.08)
    } else {
        let pad = (max_v - min_v) * 0.05;
        (min_v - pad, max_v + pad)
    }
}

/// Computes padded finite `[x, y]` bounds framing `datasets`, respecting logarithmic axes.
pub(crate) fn compute_overlay_fit_bounds(
    datasets: &[&ImportedDataset],
    log_x: bool,
    log_y: bool,
) -> Option<PlotBounds> {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut found = false;

    for ds in datasets {
        for &[x, y] in &ds.points {
            let valid_x = x.is_finite() && (!log_x || x > 0.0);
            let valid_y = y.is_finite() && (!log_y || y > 0.0);
            if valid_x && valid_y {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                found = true;
            }
        }
    }
    if !found {
        return None;
    }
    let (x0, x1) = pad_axis_range(min_x, max_x, log_x);
    let (y0, y1) = pad_axis_range(min_y, max_y, log_y);
    Some(PlotBounds::from_min_max([x0, y0], [x1, y1]))
}

/// Snaps `mem` bounds to `bounds` even when `mem.auto_bounds` is `false`.
pub(crate) fn apply_computed_fit_bounds(
    ui: &mut Ui,
    mem: &mut PlotMemory,
    bounds: PlotBounds,
    target_label: &str,
    sync: &OverlayViewportSync<'_>,
) {
    mem.auto_bounds = false.into();
    mem.set_bounds(bounds);
    apply_aspect_and_sync_linked(
        ui,
        mem,
        sync.data_aspect,
        sync.linked_axes,
        sync.default_auto_bounds,
    );
    emit_plot_live_message(
        ui.ctx(),
        format!("Zoomed plot bounds to fit {target_label}"),
        false,
    );
}
