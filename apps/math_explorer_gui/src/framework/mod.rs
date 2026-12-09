#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
pub mod atlas_host;
mod audio_sync;
pub mod bottom_panel;
pub mod brush_codec;
pub mod brush_dispatch;
#[cfg(all(test, feature = "physics", feature = "biology"))]
mod brush_dispatch_tests;
pub mod callout_overlay;
pub mod capabilities;
pub mod capabilities_ext;
pub mod challenge;
mod challenge_hud;
#[cfg(test)]
mod challenge_hud_tests;
pub mod clamp;
#[cfg(all(test, feature = "climate", feature = "physics", feature = "pure_math"))]
mod clamp_tests;
pub mod code_export;
pub mod code_export_modal;
#[cfg(all(
    test,
    feature = "pure_math",
    feature = "physics",
    feature = "applied",
    feature = "engineering",
    feature = "epidemiology"
))]
mod code_export_tests;
pub mod counterfactual;
pub mod decimate;
#[cfg(all(test, feature = "ai", feature = "physics", feature = "pure_math"))]
mod drag_bounds_and_rollback_tests;
mod export_3d;
mod export_audio;
mod export_dataset;
mod export_figure;
mod export_gif_job;
mod export_modal_host;
mod export_persistence;
mod export_preset_ui;
mod export_queue;
#[cfg(test)]
mod persistence_extras_tests;
#[cfg(test)]
mod state_revision_audit_tests;
mod substates;
#[cfg(test)]
mod workbench_contract_tests;
#[cfg(all(test, feature = "physics"))]
pub(crate) use export_queue::deferred_export_tests;
#[cfg(test)]
mod export_queue_tests;
pub(crate) mod export_shader;
#[cfg(all(
    test,
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
mod export_shader_tests;
pub mod export_tables;
pub mod export_types;
mod export_ui;
#[cfg(test)]
mod export_ui_tests;
pub mod fit_bridge;
mod history_ui;
pub mod math_input;
pub mod maturity_badge;
#[cfg(test)]
mod maturity_badge_tests;
#[cfg(all(
    test,
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
mod metadata_label_tests;
mod overlay_sync;
mod pane_scope;
pub mod panel_splitter;
mod panel_splitter_nudge;
#[cfg(test)]
mod panel_splitter_tests;
#[cfg(all(
    test,
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
mod perf_guard_tests;
mod persistence;
mod persistence_extras;
pub mod playback;
#[cfg(test)]
mod playback_tests;
#[cfg(test)]
mod playback_time_travel_tests;
pub mod plot_persistence;
#[cfg(test)]
mod plot_persistence_session_tests;
#[cfg(test)]
mod plot_persistence_tests;
pub mod raster_brush;
pub mod recovery;
mod recovery_alerts;
#[cfg(test)]
mod recovery_alerts_tests;
#[cfg(all(test, feature = "physics", feature = "biology", feature = "ai"))]
mod recovery_centralization_tests;
#[cfg(test)]
mod recovery_tests;
#[cfg(test)]
mod rollback_tests;
#[cfg(any(feature = "physics", feature = "pure_math"))]
pub mod shader_foundry;
#[cfg(any(feature = "physics", feature = "pure_math"))]
mod shader_params;
#[cfg(all(test, any(feature = "epidemiology", feature = "pure_math")))]
mod shared_points_perf_tests;
pub mod side_panel;
pub mod spatial_brush;
#[cfg(all(test, feature = "physics", feature = "biology"))]
mod spatial_brush_integration_tests;
#[cfg(test)]
mod spatial_brush_tests;
pub mod state_bounds;
#[cfg(test)]
mod state_bounds_tests;
pub mod state_guard;
#[cfg(test)]
mod state_guard_tests;
pub mod state_hash;
pub mod story_hud;
pub(crate) mod theory_links;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod theory_links_coverage_tests;
#[cfg(test)]
mod theory_links_tests;
mod theory_portal;
pub mod trace_overlay;
mod ui;
mod url_share;

pub use bottom_panel::PaneBottomPanel;
pub use brush_codec::*;
pub use brush_dispatch::{PlotBrushController, PlotBrushFrame};
pub use callout_overlay::*;
pub use capabilities::*;
pub use capabilities_ext::InteractiveToolExt;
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
#[cfg(any(feature = "pure_math", feature = "applied"))]
pub(crate) use overlay_sync::record_theory_portal_toggle;
pub use pane_scope::{
    is_button_activation_focused, is_pane_activation_shortcut_allowed, is_pane_shortcut_allowed,
    is_text_edit_focused, record_focused_widget_type_from_output, scoped_panel_id, InputMode,
    InteractionContext,
};
pub use panel_splitter::{
    panel_splitter_id, show_panel_splitter, show_root_panel_splitter, PanelSplitterConfig,
    PanelSplitterEdge, PANEL_SPLITTER_COARSE_STEP, PANEL_SPLITTER_FINE_STEP,
};
pub(crate) use persistence::framework_json_semantically_eq;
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
pub use state_hash::hash_state_revision;
pub use story_hud::*;
pub use substates::{ChallengeController, ExportController, RecoveryController, UrlSyncController};
pub use trace_overlay::*;

pub(super) use crate::accessibility::AccessibleHoverText;
pub use crate::starter_gallery::{ChallengeMetadata, StarterPresetMetadata};
use eframe::egui;
pub use overlay_sync::ToolMetadata;
pub(super) use overlay_sync::{
    FrameworkRevisionCache, FrameworkSyncState, UntrackedUrlDigestCache,
};
use scientific_metadata::theory::TheoryDescribable;

/// Minimal rendering trait (`<= 8` methods) implemented by every interactive simulation tool.
///
/// Optional behavioral capabilities (input handling, persistence/recovery, regime atlas
/// cartography, inverse challenges, figure/dataset export, stepping, and audio sonification)
/// are exposed through [`InteractiveTool::capabilities`] and
/// [`InteractiveTool::capabilities_mut`].
pub trait InteractiveTool {
    /// Human-readable display name of the tool.
    fn name(&self) -> &'static str;

    /// Domain category of the tool (e.g. `"analysis"`, `"biology"`, `"game_theory"`).
    fn domain(&self) -> &'static str {
        ""
    }

    /// Provides theoretical context and LaTeX/phonetic descriptions.
    fn theory(&self) -> &dyn TheoryDescribable;

    /// Shows the tool inside a scoped parent `egui::Ui` (supporting multi-pane layouts on a single root `Context`).
    /// Custom overrides must allocate focusable senses (`Sense::focusable_noninteractive`/`click`/`click_and_drag`),
    /// attach `alt_text` + `register_canvas_accessibility` with focus rings, and guard `set_focus_lock_filter` (`tab: false`).
    fn show_inside(&mut self, ui: &mut egui::Ui) {
        pane_scope::render_default_tool_inside(self, ui);
    }

    /// Optional UI rendering for the tool's specific side-panel controls.
    fn show_ui(&mut self, _ui: &mut egui::Ui) {}

    /// Optional context-based drawing inside the default central canvas.
    fn draw(&mut self, _ui: &mut egui::Ui, _response: &egui::Response, _painter: &egui::Painter) {}

    /// Exposes optional read-only capability trait objects implemented by this tool.
    fn capabilities(&self) -> ToolCapabilities<'_> {
        ToolCapabilities::default()
    }

    /// Exposes optional mutable capability provider implemented by this tool.
    fn capabilities_mut(&mut self) -> Option<&mut dyn ToolCapabilitiesMut> {
        None
    }
}

#[allow(missing_docs)]
pub struct SimulationFramework {
    pub available_tools: Vec<&'static ToolMetadata>,
    pub active_tool: Option<Box<dyn InteractiveTool>>,
    pub domain: String,
    pub show_theory_portal: bool,
    pub show_starter_gallery: bool,
    pub export: ExportController,
    pub recovery: RecoveryController,
    pub challenge: ChallengeController,
    pub url_sync: UrlSyncController,
    persistence: substates::FrameworkPersistenceState,
    session: substates::FrameworkSessionState,
}

pub use crate::camera::{
    Camera3D, Plot3DViewport, ProjectionMode, Scene3DBuilder, CAMERA_3D_HELPER_TEXT,
    CAMERA_3D_MAX_PAN, CAMERA_3D_PERSPECTIVE_DISTANCE, CAMERA_3D_ZOOM_MAX, CAMERA_3D_ZOOM_MIN,
};
