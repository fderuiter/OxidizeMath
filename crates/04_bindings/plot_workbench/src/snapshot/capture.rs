//! Capture of [`PlotOverlaySnapshot`] from live [`PlotMemory`] and [`AccessState`].

use egui::Vec2b;
use egui_plot::{PlotBounds, PlotMemory};

use crate::{AccessState, ImportedDataset, SavedCallout};

use super::{MAX_SNAPSHOT_CALLOUTS, OrderedId, PlotOverlaySnapshot, cap_datasets_in_place};

fn capture_sanitized_datasets(mem: &PlotMemory) -> Vec<ImportedDataset> {
    let mut datasets: Vec<ImportedDataset> = mem
        .imported_datasets
        .iter()
        .filter(|d| {
            d.points
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite())
        })
        .cloned()
        .collect();
    cap_datasets_in_place(&mut datasets);
    datasets
}

fn capture_sanitized_callouts(mem: &PlotMemory, allow_2d_analysis: bool) -> Vec<SavedCallout> {
    let mut callouts: Vec<SavedCallout> = if allow_2d_analysis {
        mem.callouts
            .iter()
            .filter(|c| {
                c.point[0].is_finite()
                    && c.point[1].is_finite()
                    && c.offset[0].is_finite()
                    && c.offset[1].is_finite()
            })
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    if callouts.len() > MAX_SNAPSHOT_CALLOUTS {
        let drop_count = callouts.len() - MAX_SNAPSHOT_CALLOUTS;
        callouts.drain(0..drop_count);
    }
    callouts
}

impl PlotOverlaySnapshot {
    pub(crate) fn capture(
        mem: &PlotMemory,
        access: &AccessState,
        default_auto_bounds: Vec2b,
        min_auto_bounds: PlotBounds,
        has_data_aspect: bool,
        allow_bounds_persist: bool,
        allow_2d_analysis: bool,
    ) -> Self {
        let (auto_bounds, bounds) = if allow_bounds_persist {
            capture_bounds(mem, default_auto_bounds, min_auto_bounds, has_data_aspect)
        } else {
            (None, None)
        };
        let datasets = capture_sanitized_datasets(mem);
        let callouts = capture_sanitized_callouts(mem, allow_2d_analysis);

        let mut snap = Self {
            auto_bounds,
            bounds,
            hidden_items: mem.hidden_items.iter().copied().map(OrderedId).collect(),
            imported_datasets: datasets,
            callouts,
            log_x: mem.log_x,
            log_y: mem.log_y,
            grid_density: mem.grid_density.clamp(4.0, 100.0),
            show_x_labels: mem.show_x_labels,
            show_y_labels: mem.show_y_labels,
            clamp_grid: mem.clamp_grid,
            show_grid: [mem.show_grid.x, mem.show_grid.y],
            show_table: access.show_table,
            fit_model: if allow_2d_analysis {
                access.fit_model
            } else {
                None
            },
            fit_degree: None,
            fit_log_mode: access.fit_log_mode,
            show_fit_residuals: access.show_fit_residuals,
            fit_dataset_idx: access.fit_dataset_idx,
            show_fit_overlay: access.show_fit_overlay,
            custom_fit_formula: access.custom_fit_formula.clone(),
            custom_fit_seeds_text: access.custom_fit_seeds_text.clone(),
        };
        let _ = snap.sanitize_and_validate();
        snap
    }
}

fn capture_bounds(
    mem: &PlotMemory,
    default_auto_bounds: Vec2b,
    min_auto_bounds: PlotBounds,
    has_data_aspect: bool,
) -> (Option<[bool; 2]>, Option<PlotBounds>) {
    let b = *mem.bounds();
    if !b.is_valid() || !b.is_finite() {
        return (None, None);
    }
    let modified_axis = (0..2).any(|d| {
        if default_auto_bounds[d] {
            !mem.auto_bounds[d]
        } else if !has_data_aspect
            && min_auto_bounds.min()[d].is_finite()
            && min_auto_bounds.max()[d].is_finite()
        {
            !mem.auto_bounds[d]
                && ((b.min()[d] - min_auto_bounds.min()[d]).abs() > 1e-6
                    || (b.max()[d] - min_auto_bounds.max()[d]).abs() > 1e-6)
        } else {
            false
        }
    });
    if modified_axis {
        (Some([mem.auto_bounds.x, mem.auto_bounds.y]), Some(b))
    } else {
        (None, None)
    }
}
