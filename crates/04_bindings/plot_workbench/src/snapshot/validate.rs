//! Validation, sanitization, downsampling, and capture helpers for [`PlotOverlaySnapshot`].

use egui::Vec2b;
use egui_plot::{PlotBounds, PlotMemory, SavedCallout};

use crate::{export::ImportedDataset, fit::FitType, state::AccessState};

use super::{
    AfterShowSyncParams, MAX_SNAPSHOT_CALLOUTS, MAX_SNAPSHOT_DATASETS, MAX_SNAPSHOT_FORMULA_BYTES,
    MAX_SNAPSHOT_LABEL_CHARS, MAX_SNAPSHOT_TOTAL_POINTS, OrderedId, PlotOverlaySnapshot,
};

fn truncate_chars(s: &mut String, max_chars: usize) {
    if s.chars().count() > max_chars {
        *s = s.chars().take(max_chars).collect();
    }
}

fn truncate_utf8_bytes(s: &mut String, max_bytes: usize) {
    if s.len() <= max_bytes {
        return;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
}

fn downsample_points(points: &[[f64; 2]], cap: usize) -> Vec<[f64; 2]> {
    if cap == 0 || points.is_empty() {
        return Vec::new();
    }
    if points.len() <= cap {
        return points.to_vec();
    }
    if cap == 1 {
        return vec![points[0]];
    }
    let last = points.len() - 1;
    (0..cap).map(|i| points[(i * last) / (cap - 1)]).collect()
}

fn cap_datasets_in_place(datasets: &mut Vec<ImportedDataset>) {
    if datasets.len() > MAX_SNAPSHOT_DATASETS {
        datasets.truncate(MAX_SNAPSHOT_DATASETS);
    }
    let total_pts: usize = datasets.iter().map(|d| d.points.len()).sum();
    if total_pts <= MAX_SNAPSHOT_TOTAL_POINTS {
        return;
    }
    let count = datasets.len().max(1);
    let per_ds_cap = (MAX_SNAPSHOT_TOTAL_POINTS / count).max(2);
    let mut remaining = MAX_SNAPSHOT_TOTAL_POINTS;
    for ds in datasets.iter_mut() {
        let budget = per_ds_cap.min(remaining);
        ds.points = downsample_points(&ds.points, budget);
        remaining = remaining.saturating_sub(ds.points.len());
    }
}

impl PlotOverlaySnapshot {
    /// Validates finiteness of all coordinates/bounds/offsets, clamps `fit_degree` to `1..=4`,
    /// and enforces dataset/point/callout count caps.
    ///
    /// # Errors
    /// Returns an error if any persisted coordinate, bound, offset, or grid density is non-finite.
    pub fn sanitize_and_validate(&mut self) -> Result<(), String> {
        if !self.grid_density.is_finite() {
            return Err("PlotOverlaySnapshot grid_density must be finite".to_owned());
        }
        self.grid_density = self.grid_density.clamp(4.0, 100.0);

        if let Some(b) = self.bounds {
            if !b.is_finite() || b.min()[0] > b.max()[0] || b.min()[1] > b.max()[1] {
                return Err("PlotOverlaySnapshot bounds must be finite with min <= max".to_owned());
            }
            if self.auto_bounds == Some([true, true]) {
                self.bounds = None;
                self.auto_bounds = None;
            } else if self.auto_bounds.is_none() {
                self.auto_bounds = Some([false, false]);
            }
        } else {
            self.auto_bounds = None;
        }

        if let Some(deg) = self.fit_degree.take()
            && self.fit_model.is_none()
        {
            self.fit_model = Some(match deg.clamp(1, 4) {
                1 => FitType::Linear,
                2 => FitType::Quadratic,
                3 => FitType::Cubic,
                _ => FitType::Quartic,
            });
        }

        truncate_utf8_bytes(&mut self.custom_fit_formula, MAX_SNAPSHOT_FORMULA_BYTES);
        truncate_utf8_bytes(&mut self.custom_fit_seeds_text, MAX_SNAPSHOT_FORMULA_BYTES);
        self.validate_overlays()
    }

    fn validate_overlays(&mut self) -> Result<(), String> {
        for callout in &mut self.callouts {
            if !callout.point[0].is_finite()
                || !callout.point[1].is_finite()
                || !callout.offset[0].is_finite()
                || !callout.offset[1].is_finite()
            {
                return Err(
                    "PlotOverlaySnapshot callout coordinates and offsets must be finite".to_owned(),
                );
            }
            truncate_chars(&mut callout.label, MAX_SNAPSHOT_LABEL_CHARS);
            if callout.label.trim().is_empty() {
                callout.label = format!("({:.2}, {:.2})", callout.point[0], callout.point[1]);
            }
        }
        if self.callouts.len() > MAX_SNAPSHOT_CALLOUTS {
            let drop_count = self.callouts.len() - MAX_SNAPSHOT_CALLOUTS;
            self.callouts.drain(0..drop_count);
        }

        for ds in &mut self.imported_datasets {
            if ds
                .points
                .iter()
                .any(|p| !p[0].is_finite() || !p[1].is_finite())
            {
                return Err(
                    "PlotOverlaySnapshot imported_datasets points must be finite".to_owned(),
                );
            }
            truncate_chars(&mut ds.name, MAX_SNAPSHOT_LABEL_CHARS);
        }
        cap_datasets_in_place(&mut self.imported_datasets);
        Ok(())
    }

    pub(crate) fn capture(
        mem: &PlotMemory,
        access: &AccessState,
        params: &AfterShowSyncParams<'_>,
    ) -> Self {
        let (auto_bounds, bounds) = if params.allow_bounds_persist {
            capture_bounds(
                mem,
                params.default_auto_bounds,
                params.min_auto_bounds,
                params.has_data_aspect,
            )
        } else {
            (None, None)
        };
        let datasets = capture_datasets(mem);
        let callouts = capture_callouts(mem, params.allow_2d_analysis);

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
            fit_model: if params.allow_2d_analysis {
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

fn capture_datasets(mem: &PlotMemory) -> Vec<ImportedDataset> {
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

fn capture_callouts(mem: &PlotMemory, allow_2d_analysis: bool) -> Vec<SavedCallout> {
    if !allow_2d_analysis {
        return Vec::new();
    }
    let mut callouts: Vec<SavedCallout> = mem
        .callouts
        .iter()
        .filter(|c| {
            c.point[0].is_finite()
                && c.point[1].is_finite()
                && c.offset[0].is_finite()
                && c.offset[1].is_finite()
        })
        .cloned()
        .collect();
    if callouts.len() > MAX_SNAPSHOT_CALLOUTS {
        let drop_count = callouts.len() - MAX_SNAPSHOT_CALLOUTS;
        callouts.drain(0..drop_count);
    }
    callouts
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
