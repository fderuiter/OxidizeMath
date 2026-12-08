pub mod atlas_host;
mod audio_sync;
pub mod brush_codec;
pub mod brush_dispatch;
/// Submodule providing `callout_overlay` functionality.
pub mod callout_overlay;
pub mod challenge;
mod challenge_hud;
/// Submodule providing `clamp` functionality.
pub mod clamp;
pub mod code_export;
pub mod code_export_modal;
pub mod counterfactual;
pub mod decimate;
mod export_3d;
mod export_audio;
mod export_dataset;
mod export_figure;
mod export_gif_job;
mod export_modal_host;
mod export_persistence;
mod export_preset_ui;
mod export_queue;
pub mod export_shader;
pub mod export_tables;
pub mod export_types;
mod export_ui;
pub mod fit_bridge;
mod history_ui;
pub mod math_input;
pub mod maturity_badge;
#[cfg(test)]
mod maturity_badge_tests;
mod methods;
mod overlay_sync;
mod pane_scope;
mod persistence;
pub mod playback;
pub mod plot_persistence;
#[cfg(test)]
mod plot_persistence_tests;
/// Submodule providing `raster_brush` functionality.
pub mod raster_brush;
/// Submodule providing `recovery` functionality.
pub mod recovery;
pub mod shader_foundry;
mod shader_params;
/// Submodule providing `side_panel` functionality.
pub mod side_panel;
pub mod spatial_brush;
/// Submodule providing `state_bounds` functionality.
pub mod state_bounds;
/// Submodule providing `state_guard` functionality.
pub mod state_guard;
pub mod story_hud;
mod substates;
/// Submodule providing `theory_links` functionality.
pub mod theory_links;
mod theory_portal;
/// Submodule providing `trace_overlay` functionality.
pub mod trace_overlay;
mod ui;
mod url_share;

pub use brush_codec::*;
pub use brush_dispatch::{PlotBrushController, PlotBrushFrame};
pub use callout_overlay::*;
pub use challenge::ChallengeEvaluation;
pub use clamp::*;
pub use code_export::*;
pub use code_export_modal::CodeExportTab;
pub use counterfactual::*;
pub use decimate::*;
pub use egui_plot::{ModalFrameContext, ModalLifecycle};
pub use export_queue::*;
pub use export_tables::*;
pub use export_types::*;
pub use fit_bridge::ensure_custom_fit_bridge;
pub use history_ui::render_workspace_history_buttons;
pub use math_input::*;
pub use overlay_sync::record_theory_portal_toggle;
pub use pane_scope::{
    is_button_activation_focused, is_pane_activation_shortcut_allowed, is_pane_shortcut_allowed,
    is_text_edit_focused, record_focused_widget_type_from_output, scoped_panel_id, InputMode,
    InteractionContext,
};
pub use persistence::framework_json_semantically_eq;
pub use playback::*;
pub use raster_brush::*;
pub use recovery::*;
pub use side_panel::{
    clear_pane_side_panel_records, pane_side_panel_records, PaneSidePanel, PaneSidePanelRecord,
    MAX_PANE_SIDE_PANEL_WIDTH_RATIO,
};
pub use spatial_brush::*;
pub use state_bounds::*;
pub use state_guard::*;
pub use story_hud::*;
pub use trace_overlay::*;

pub(super) use crate::accessibility::AccessibleHoverText;
pub use crate::starter_gallery::{ChallengeMetadata, StarterPresetMetadata};
use eframe::egui;
pub use overlay_sync::ToolMetadata;
pub(super) use overlay_sync::{
    FrameworkRevisionCache, FrameworkSyncState, UntrackedUrlDigestCache,
};

pub mod mock_tool;
pub mod traits;
pub use traits::{
    InteractiveTool, ToolAtlasProvider, ToolChallengeHost, ToolExporter, ToolInputTarget,
    ToolPersistence, ToolSonifier, ToolStepping,
};

/// Struct representing `SimulationFramework`.
pub struct SimulationFramework {
    /// Struct representing `ToolMetadata`.
    pub available_tools: Vec<&'static ToolMetadata>,
    /// `active_tool` field.
    pub active_tool: Option<Box<dyn InteractiveTool>>,
    /// `domain` field.
    pub domain: String,
    /// `show_theory_portal` field.
    pub show_theory_portal: bool,
    /// `show_starter_gallery` field.
    pub show_starter_gallery: bool,
    /// `show_export_modal` field.
    pub show_export_modal: bool,
    /// `export_options` field.
    pub export_options: egui_plot::export::ExportOptions,
    /// `export_gif_frames` field.
    pub export_gif_frames: u32,
    /// `export_status_message` field.
    pub export_status_message: Option<String>,
    /// `export_status_severity` field.
    pub export_status_severity: ExportStatusSeverity,
    /// `export_queue` field.
    pub export_queue: ExportQueue,
    /// `is_diverged` field.
    pub is_diverged: bool,
    export: substates::FrameworkExportState,
    persistence: substates::FrameworkPersistenceState,
    recovery: substates::FrameworkRecoveryState,
    challenge: substates::FrameworkChallengeState,
    session: substates::FrameworkSessionState,
}

pub use crate::camera::{
    Camera3D, Plot3DViewport, ProjectionMode, Scene3DBuilder, CAMERA_3D_HELPER_TEXT,
    CAMERA_3D_MAX_PAN, CAMERA_3D_PERSPECTIVE_DISTANCE, CAMERA_3D_ZOOM_MAX, CAMERA_3D_ZOOM_MIN,
};
