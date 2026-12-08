//! First-party plotting workbench built on top of [`egui_plot`].
//!
//! Provides high-resolution figure/dataset export, CSV/TSV import overlays,
//! curve fitting, critical-point detection, accessible data tables, LaTeX math
//! label rendering, interactive callouts, and workspace snapshot persistence.

pub mod a11y;
/// Interactive callout annotations and leader-line rendering.
pub mod callout;
pub mod chrome_hooks;
/// Keyboard shortcut and command-palette registration helpers.
pub mod commands;
pub mod csv_import;
pub mod data_table;
pub mod export;
pub mod export_modal;
pub mod export_primitives;
pub mod file_io;
pub mod fit;
pub mod fit_export;
pub mod fit_overlay;
pub mod format;
pub mod gif_stream;
/// LaTeX-to-egui math typesetting and inline prose parser.
pub mod latex;
/// Modal dialog focus, Escape dismissal, and layer isolation lifecycle.
pub mod modal_lifecycle;
pub mod plot_overlays;
pub mod poi;
pub mod poi_interaction;
pub mod runtime_cache;
pub mod sidecar_3d;
pub mod snapshot;

pub use crate::{
    a11y::{contrast_ratio, focus_ring_stroke},
    callout::{Callout, PlotUiCalloutExt},
    chrome_hooks::{WorkbenchChromeHooks, install_plot_workbench},
    data_table::{
        MAX_INLINE_SERIES_TABS,
        format::{TableSeriesRef, format_tsv, series_share_x},
    },
    export::{
        AspectRatioOption, DEFAULT_GIF_SPEED, ExportOptions, MAX_EXPORT_DIMENSION,
        StreamingGifEncoder, color32_image_to_png, color32_images_to_gif,
        color32_images_to_gif_with_speed, copy_image_to_clipboard,
        copy_image_to_clipboard_with_callback, copy_text_to_clipboard,
        copy_text_to_clipboard_with_callback, export_csv, export_csv_3d, export_custom_gif,
        export_custom_image, export_custom_png, export_custom_svg, export_json, export_json_3d,
        parse_csv, save_file_dialog, trigger_import_csv_for_plot,
    },
    export_modal::{
        CallbackExportSource, ExportDataSource, ExportModalAction, ExportModalBindings,
        ExportModalConfig, ExportModalState, ModalGifJobHandle, clipboard_status_id,
        show_export_modal,
    },
    export_primitives::{
        append_last_plot_primitives, clear_last_plot_primitives, export_primitives_svg,
        export_raster_gif, export_raster_svg, get_last_plot_primitives,
        has_finite_shared_dataset_points, render_primitives_image, shared_datasets_to_primitives,
    },
    fit::{
        CustomEvaluatorHandle, CustomFitCallback, CustomFitEvaluator, FitError, FitResult, FitType,
        MAX_FIT_PARAMS, fit_custom_evaluator, fit_model_with_axes,
    },
    fit_overlay::{
        DispatchedPlotUiAction, dispatch_plot_ui_action, fit_custom_with_registered_callback,
        has_custom_fit_callback, register_custom_fit_callback,
    },
    latex::{
        parse_latex_to_layout_job, parse_plot_label_to_layout_job, parse_prose_with_inline_math,
        render_math_label,
    },
    modal_lifecycle::{
        ModalFrameContext, ModalLifecycle, active_top_modal_layer, with_masked_pane_input,
    },
    poi::{CriticalPoint, CriticalPointKind, MAX_CRITICAL_POINTS, detect_critical_points},
    sidecar_3d::{
        append_last_plot_datasets_3d, append_last_plot_sidecar_3d, clear_last_plot_datasets_3d,
        get_last_plot_datasets_3d,
    },
    snapshot::{
        OrderedId, PlotOverlaySnapshot, begin_plot_persistence_scope, end_plot_persistence_scope,
    },
};

pub use egui_plot::{
    AmbientPlotLinkConfig, CanvasCallout, DeferredDatasetEntry, DeferredPlotPrimitive,
    ExportPrimitive, FocusedPlotPoint, ImportedDataset, LazyPlotPrimitives, Plot3DSeries,
    Plot3DSeriesSidecar, PlotChromeHooks, PlotFrameCapture, PlotHostServices,
    PlotLiveRegionAnnouncer, SavedCallout, SharedPoints, ambient_plot_link_config,
    emit_plot_live_message, emit_plot_tooltip_message, format_world_coord,
    set_ambient_plot_link_config, set_live_region_announcer,
};

#[cfg(any(test, feature = "test-instrumentation"))]
pub use crate::poi::{detect_critical_points_call_count, reset_detect_critical_points_call_count};

pub(crate) use chrome_hooks::AccessState;

#[cfg(test)]
mod ambient_link_tests;
#[cfg(test)]
mod docked_header_and_fit_tests;
#[cfg(test)]
mod memo_tests;
#[cfg(test)]
mod modal_lifecycle_tests;
#[cfg(test)]
mod snapshot_tests;
