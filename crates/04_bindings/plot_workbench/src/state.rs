//! Per-plot transient workbench UI state stored in `egui::Context` memory.

use crate::{data_table::DataTableState, export_modal::ExportModalState, fit::FitType};

/// Per-plot transient accessibility, modal, curve-fitting, and callout UI state.
#[derive(Clone)]
pub struct AccessState {
    /// Whether the Data Table modal is currently open.
    pub show_table: bool,
    /// Persistent selection and scroll state for the Data Table modal.
    pub data_table: DataTableState,
    /// Persistent state for the high-resolution Export modal.
    pub export_modal: ExportModalState,
    /// Currently keyboard-focused series index.
    pub focused_item: usize,
    /// Currently keyboard-focused point index within `focused_item`.
    pub focused_point: usize,
    /// Currently keyboard-focused critical point index, if any.
    pub focused_poi: Option<usize>,
    /// Currently keyboard-focused saved callout index, if any.
    pub focused_callout: Option<usize>,
    /// Active curve-fitting model selected by the user.
    pub fit_model: Option<FitType>,
    /// Whether curve fitting evaluates in log-transformed space.
    pub fit_log_mode: bool,
    /// Whether vertical residual stem markers are shown for the active fit.
    pub show_fit_residuals: bool,
    /// Target series index for curve fitting.
    pub fit_dataset_idx: usize,
    /// Whether the active curve-fit line and formula badge are visible.
    pub show_fit_overlay: bool,
    /// Custom Levenberg-Marquardt fit formula string.
    pub custom_fit_formula: String,
    /// Optional CSV list of initial parameter seeds for custom regression.
    pub custom_fit_seeds_text: String,
    /// Last error reported while compiling or solving a custom regression.
    pub custom_fit_error: Option<String>,
    /// Whether the Plot Settings modal is currently open.
    pub show_settings_modal: bool,
    /// Cached logarithmic X-axis toggle for modal editing.
    pub log_x: bool,
    /// Cached logarithmic Y-axis toggle for modal editing.
    pub log_y: bool,
    /// Cached minimum grid line spacing in pixels.
    pub grid_density: f32,
    /// Cached X-axis tick label visibility.
    pub show_x_labels: bool,
    /// Cached Y-axis tick label visibility.
    pub show_y_labels: bool,
    /// Cached hover readout visibility.
    pub show_hover: bool,
    /// Cached grid clamping toggle.
    pub clamp_grid: bool,
    /// Whether the Add Callout modal is currently open.
    pub show_add_callout_modal: bool,
    /// Target `[x, y]` coordinate for a new callout being added.
    pub new_callout_point: [f64; 2],
    /// Draft label text for a new callout.
    pub new_callout_text: String,
    /// Draft screen-space pixel offset for a new callout badge.
    pub new_callout_offset: [f32; 2],
    /// Last plot coordinate captured from a right-click context menu.
    pub last_context_plot_pos: Option<[f64; 2]>,
    /// Whether the Edit Callout modal is currently open.
    pub show_edit_callout_modal: bool,
    /// Index of the saved callout currently being edited.
    pub editing_callout_idx: Option<usize>,
    /// Draft label text while editing an existing callout.
    pub edit_callout_text: String,
    /// Draft screen-space offset while editing an existing callout.
    pub edit_callout_offset: [f32; 2],
    /// Transient `(message, is_error)` toast notification displayed in the toolbar.
    pub import_toast: Option<(String, bool)>,
    /// Deduplication key for announcing failed curve fits once via live region.
    pub last_fit_error_announced: Option<(FitType, usize, String)>,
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
            focused_callout: None,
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
