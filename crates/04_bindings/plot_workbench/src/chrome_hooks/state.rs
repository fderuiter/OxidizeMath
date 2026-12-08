//! Per-plot interactive workbench UI state stored in [`egui::Context`] temporary memory.

use std::sync::Arc;

use egui::Color32;
use egui_plot::SharedPoints;

use crate::{
    data_table::DataTableState,
    export_modal::ExportModalState,
    fit::FitType,
    fit_overlay::FitOverlayStatus,
    poi,
    runtime_cache::{CachedItemSeries, PlotRuntimeCache},
};

#[derive(Clone)]
pub(crate) struct AccessState {
    pub(crate) show_table: bool,
    pub(crate) data_table: DataTableState,
    pub(crate) export_modal: ExportModalState,
    pub(crate) focused_item: usize,
    pub(crate) focused_point: usize,
    pub(crate) focused_poi: Option<usize>,
    pub(crate) fit_model: Option<FitType>,
    pub(crate) fit_log_mode: bool,
    pub(crate) show_fit_residuals: bool,
    pub(crate) fit_dataset_idx: usize,
    pub(crate) show_fit_overlay: bool,
    pub(crate) custom_fit_formula: String,
    pub(crate) custom_fit_seeds_text: String,
    pub(crate) custom_fit_error: Option<String>,
    pub(crate) show_settings_modal: bool,
    pub(crate) log_x: bool,
    pub(crate) log_y: bool,
    pub(crate) grid_density: f32,
    pub(crate) show_x_labels: bool,
    pub(crate) show_y_labels: bool,
    pub(crate) show_hover: bool,
    pub(crate) clamp_grid: bool,
    pub(crate) show_add_callout_modal: bool,
    pub(crate) new_callout_point: [f64; 2],
    pub(crate) new_callout_text: String,
    pub(crate) new_callout_offset: [f32; 2],
    pub(crate) last_context_plot_pos: Option<[f64; 2]>,
    pub(crate) show_edit_callout_modal: bool,
    pub(crate) editing_callout_idx: Option<usize>,
    pub(crate) edit_callout_text: String,
    pub(crate) edit_callout_offset: [f32; 2],
    pub(crate) import_toast: Option<(String, bool)>,
    pub(crate) last_fit_error_announced: Option<(FitType, usize, String)>,
}

impl Default for AccessState {
    fn default() -> Self {
        Self {
            show_table: false,
            data_table: DataTableState::default(),
            export_modal: ExportModalState::default(),
            focused_item: 0,
            focused_point: 0,
            focused_poi: None,
            fit_model: None,
            fit_log_mode: false,
            show_fit_residuals: false,
            fit_dataset_idx: 0,
            show_fit_overlay: true,
            custom_fit_formula: "a * exp(-b * x) + c".to_owned(),
            custom_fit_seeds_text: String::new(),
            custom_fit_error: None,
            show_settings_modal: false,
            log_x: false,
            log_y: false,
            grid_density: 8.0,
            show_x_labels: true,
            show_y_labels: true,
            show_hover: true,
            clamp_grid: false,
            show_add_callout_modal: false,
            new_callout_point: [0.0, 0.0],
            new_callout_text: String::new(),
            new_callout_offset: [30.0, -30.0],
            last_context_plot_pos: None,
            show_edit_callout_modal: false,
            editing_callout_idx: None,
            edit_callout_text: String::new(),
            edit_callout_offset: [30.0, -30.0],
            import_toast: None,
            last_fit_error_announced: None,
        }
    }
}

pub(crate) struct WorkbenchFrameState {
    pub(super) access_state: AccessState,
    pub(super) runtime_cache: PlotRuntimeCache,
    pub(super) base_series_for_menu: Vec<CachedItemSeries>,
    pub(super) fit_status: FitOverlayStatus,
    pub(super) critical_points: Arc<[poi::CriticalPoint]>,
    pub(super) lazy_accessible_datasets: Option<Vec<(String, SharedPoints, Color32)>>,
}
