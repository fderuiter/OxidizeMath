//! CSV overlay rendering, `Overlays` toolbar/menu controls, `Zoom Fit` framing,
//! narrow-pane toolbar overflow compaction, clipboard paste, and drag-and-drop handling.

use egui::{Id, Rect, Response, Ui, Vec2b};
use egui_plot::{
    Line, MarkerShape, PlotBounds, PlotItem, PlotMemory, PlotUi, Points, SharedPoints,
    apply_aspect_and_sync_linked, emit_plot_live_message,
};

use crate::{
    AccessState,
    commands::CommandRegistryData,
    csv_import::{MAX_CSV_IMPORT_BYTES, MAX_CSV_IMPORT_SERIES},
    export::{self, ImportedDataset},
    file_io::parse_immediate_csv_overlay,
    fit_overlay,
    runtime_cache::CachedItemSeries,
};

/// Plot width below which secondary toolbar controls collapse into a `⋯ More` overflow menu.
#[path = "plot_overlays_toolbar.rs"]
mod toolbar;

pub(crate) use toolbar::{render_overlays_menu_contents, render_plot_top_toolbar};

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
    pub sidecar_3d: Option<&'a crate::Plot3DSeriesSidecar>,
    pub fit_status: &'a fit_overlay::FitOverlayStatus,
    pub viewport_sync: OverlayViewportSync<'a>,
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

/// Snaps `mem.transform` bounds to `bounds` even when `mem.auto_bounds` is `false`.
pub(crate) fn apply_computed_fit_bounds(
    ui: &mut Ui,
    mem: &mut PlotMemory,
    bounds: PlotBounds,
    target_label: &str,
    sync: &OverlayViewportSync<'_>,
) {
    mem.auto_bounds = false.into();
    mem.transform_mut().set_bounds(bounds);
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

fn is_supported_csv_extension(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.ends_with(".csv") || lower.ends_with(".tsv") || lower.ends_with(".txt")
}

fn dropped_file_display_name(dropped: &egui::DroppedFile) -> Option<String> {
    if !dropped.name.trim().is_empty() && is_supported_csv_extension(&dropped.name) {
        return Some(export::sanitize_download_filename(
            &dropped.name,
            "dropped.csv",
        ));
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(ref path) = dropped.path {
        let s = path.to_string_lossy();
        if is_supported_csv_extension(&s) {
            return Some(export::sanitize_download_filename(&s, "dropped.csv"));
        }
    }
    None
}

fn read_dropped_csv_payload(
    dropped: &egui::DroppedFile,
    name: &str,
) -> Result<(String, String), String> {
    if let Some(ref bytes) = dropped.bytes {
        if bytes.len() > MAX_CSV_IMPORT_BYTES {
            return Err(format!(
                "Dropped file {name} ({:.2} MiB) exceeds maximum allowed size of 2.0 MiB.",
                bytes.len() as f64 / (1024.0 * 1024.0)
            ));
        }
        let text = std::str::from_utf8(bytes)
            .map_err(|_| format!("Dropped file {name} is not valid UTF-8 text."))?;
        return Ok((name.to_owned(), text.to_owned()));
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(ref path) = dropped.path {
        return crate::file_io::read_bounded_csv_path(path, name);
    }
    Err(format!("Dropped file {name} contained no readable bytes."))
}

/// Registers CSV shortcuts and handles `Ctrl+Shift+I`, focused `Event::Paste`, and hovered drops.
pub(crate) fn handle_plot_csv_inputs(
    ui: &mut Ui,
    response: &Response,
    plot_rect: Rect,
    plot_id: Id,
    allow_csv_import: bool,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    if !allow_csv_import || !ui.is_enabled() {
        return;
    }
    CommandRegistryData::register_csv_import_commands(ui.ctx());

    let modal_open = access_state.show_table
        || access_state.export_modal.open
        || access_state.show_settings_modal
        || access_state.show_add_callout_modal
        || access_state.show_edit_callout_modal;
    if modal_open {
        return;
    }

    let can_trigger_shortcut = response.has_focus()
        || (!ui.ctx().wants_keyboard_input()
            && (response.hovered() || ui.memory(|m| m.focused().is_none())));
    if can_trigger_shortcut && CommandRegistryData::check_import_csv_shortcut(ui.ctx(), ui) {
        export::trigger_import_csv_for_plot(ui.ctx(), plot_id);
    }

    if response.has_focus() {
        handle_focused_plot_paste(ui, mem, access_state);
    }
    let pointer_inside = ui.input(|i| {
        i.pointer
            .latest_pos()
            .is_some_and(|p| plot_rect.contains(p))
    });
    if response.hovered() || response.contains_pointer() || pointer_inside {
        handle_hovered_plot_drops(ui, mem, access_state);
    }
}

fn handle_focused_plot_paste(ui: &mut Ui, mem: &mut PlotMemory, access_state: &mut AccessState) {
    let pasted: Vec<String> = ui.ctx().input_mut(|i| {
        let mut out = Vec::new();
        i.events.retain(|evt| {
            if let egui::Event::Paste(text) = evt {
                out.push(text.clone());
                false
            } else {
                true
            }
        });
        out
    });
    for text in pasted {
        match parse_immediate_csv_overlay(ui.ctx(), "clipboard", &text) {
            Ok((datasets, msg)) => {
                merge_imported_datasets(&mut mem.imported_datasets, datasets);
                access_state.import_toast = Some((msg, false));
            }
            Err(err) => {
                access_state.import_toast = Some((err, true));
            }
        }
    }
}

fn handle_hovered_plot_drops(ui: &mut Ui, mem: &mut PlotMemory, access_state: &mut AccessState) {
    let matched_drops: Vec<(egui::DroppedFile, String)> = ui.ctx().input_mut(|i| {
        let mut matched = Vec::new();
        i.raw.dropped_files.retain(|f| {
            if let Some(name) = dropped_file_display_name(f) {
                matched.push((f.clone(), name));
                false
            } else {
                true
            }
        });
        matched
    });
    for (dropped, name) in matched_drops {
        match read_dropped_csv_payload(&dropped, &name) {
            Ok((src, content)) => match parse_immediate_csv_overlay(ui.ctx(), &src, &content) {
                Ok((datasets, msg)) => {
                    merge_imported_datasets(&mut mem.imported_datasets, datasets);
                    access_state.import_toast = Some((msg, false));
                }
                Err(err) => {
                    access_state.import_toast = Some((err, true));
                }
            },
            Err(err) => {
                emit_plot_live_message(ui.ctx(), err.clone(), true);
                access_state.import_toast = Some((err, true));
                ui.ctx().request_repaint();
            }
        }
    }
}

#[cfg(test)]
#[path = "plot_overlays_tests.rs"]
mod tests;
