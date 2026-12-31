#![doc = include_str!("../README.md")]

//! First-party plotting workbench extensions for `egui_plot`.

/// WCAG 2.2 AA accessibility helpers, focus rings, tooltips, and axis zoom controls.
pub mod a11y;
mod callout_interaction;
/// `egui::Context`-scoped workbench frame capture and host services.
pub mod context_state;
/// Bounded, quote-aware CSV/TSV parser for plot dataset imports.
pub mod csv_import;
/// Accessible keyboard-navigable tabular view for 2D/3D datasets and critical points.
pub mod data_table;
/// Typed domain error enum for fallible plotting workbench operations.
pub mod error;
/// Cross-platform dataset and canvas snapshot export utilities.
pub mod export;
/// Shared high-resolution plot and animation export modal UI.
pub mod export_modal;
/// Offscreen plot primitive representation, capture, and rendering for PNG, SVG, and GIF exports.
pub mod export_primitives;
/// Native and WASM file save/open dialogs and asynchronous CSV import queues.
pub mod file_io;
/// Curve fitting models and custom nonlinear regression adapters.
pub mod fit;
/// LaTeX, Rust, and Python code exporters for fitted curve models.
pub mod fit_export;
/// Curve-fitting overlay series injection, badges, menus, and command dispatches.
pub mod fit_overlay;
/// Streaming animated GIF encoder and animation inspection helpers.
pub mod gif_stream;
/// Headless `egui` pass execution for offscreen probes, exporters, and tests.
pub mod headless;
mod hooks_impl;
/// LaTeX mathematical layout, prose inline-math rendering, and screen-reader speech formatting.
pub mod latex;
/// Accessible modal dialog lifecycle controller with focus containment and restoration.
pub mod modal_lifecycle;
mod plot_overlays;
/// Critical points (Points of Interest) detection and interactive canvas markers.
pub mod poi;
mod runtime_cache;
/// World-coordinate 3D series sidecar for camera-invariant tooltips, tables, and exports.
pub mod sidecar_3d;
/// Serializable per-plot overlay snapshots and scoped persistence synchronization.
pub mod snapshot;
mod state;

pub use a11y::{
    AccessibleTooltipExt, PlotLiveRegionAnnouncer, contrast_ratio, emit_plot_live_message,
    focus_ring_stroke, focusable_tab_button, labeled_combo_box, labeled_drag_value,
    labeled_text_edit, set_accesskit_bounds, set_live_region_announcer, step_tablist_on_arrow_keys,
};
pub use context_state::{PlotFrameCapture, PlotHostServices};
pub use data_table::DataTableState;
pub use error::PlotWorkbenchError;
pub use export::{
    AspectRatioOption, DatasetFrame, EXPORT_PALETTE, ExportDataset, ExportOptions, ImportedDataset,
    MAX_EXPORT_DIMENSION, StreamingGifEncoder, color32_image_to_png,
};
pub use export_modal::{
    CallbackExportSource, ExportDataSource, ExportModalAction, ExportModalBindings,
    ExportModalConfig, ExportModalState, ModalGifJobHandle, clipboard_status_id, show_export_modal,
};
pub use export_primitives::{
    DeferredPlotPrimitive, ExportPrimitive, LazyPlotPrimitives, append_last_plot_primitives,
    clear_last_plot_primitives, compute_primitive_bounds, compute_primitive_bounds_for_options,
    datasets_to_primitives, decode_png_rgba, encode_base64, export_primitives_png,
    export_primitives_svg, export_raster_gif, export_raster_svg, get_last_plot_primitives,
    has_drawable_primitives, has_finite_dataset_points, has_finite_shared_dataset_points,
    render_primitives_image, render_primitives_image_with_bounds, scale_color_image,
    shared_datasets_to_primitives,
};
pub use file_io::save_file_dialog;
pub use fit::{
    CustomEvaluatorHandle, CustomFitCallback, CustomFitEvaluator, FitError, FitResult, FitType,
    MAX_FIT_PARAMS, fit_custom_evaluator, fit_model_with_axes,
};
pub use fit_overlay::{
    DispatchedPlotUiAction, dispatch_plot_ui_action, fit_custom_with_registered_callback,
    has_custom_fit_callback, register_custom_fit_callback,
};
pub use hooks_impl::{WorkbenchPlotChromeHooks, install_plot_chrome_hooks};
pub use latex::{
    format_math_for_speech, parse_latex_with_font, parse_prose_with_font,
    parse_prose_with_inline_math, render_math_label,
};
pub use modal_lifecycle::{
    ModalFrameContext, ModalLifecycle, active_top_modal_layer, with_masked_pane_input,
};
pub use poi::{
    CriticalPoint, CriticalPointKind, MAX_CRITICAL_POINTS, MAX_PAIRWISE_INTERSECTION_SERIES,
    detect_critical_points, detect_critical_points_call_count,
    reset_detect_critical_points_call_count,
};
pub use sidecar_3d::{
    Plot3DSeries, Plot3DSeriesSidecar, PlotUi3DExt, append_last_plot_datasets_3d,
    append_last_plot_sidecar_3d, clear_last_plot_datasets_3d, format_world_coord,
    get_last_plot_datasets_3d,
};
pub use snapshot::{
    DEFAULT_CUSTOM_FIT_FORMULA, DEFAULT_GRID_DENSITY, MAX_SNAPSHOT_CALLOUTS, MAX_SNAPSHOT_DATASETS,
    MAX_SNAPSHOT_FORMULA_BYTES, MAX_SNAPSHOT_LABEL_CHARS, MAX_SNAPSHOT_TOTAL_POINTS, OrderedId,
    PlotOverlaySnapshot, begin_plot_persistence_scope, end_plot_persistence_scope,
};
