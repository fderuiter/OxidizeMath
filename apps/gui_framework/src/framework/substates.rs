//! Encapsulated sub-controller structs owned by [`super::SimulationFramework`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use super::atlas_host::FrameworkAtlasHost;
use super::counterfactual::CounterfactualBranchEngine;
use super::export_gif_job::FrameworkGifJob;
use super::plot_persistence::SavedPlotStatesMap;
use super::recovery::DiagnosticReport;
use super::{
    ChallengeHudState, ChallengeMetadata, CodeExportTab, ExportQueue, ExportStatusSeverity,
    FrameworkRevisionCache, FrameworkSyncState, InputMode, StateSnapshot,
};
use eframe::egui;

/// Dedicated export sub-controller owning modal visibility, export options, status, queue, and GIF jobs.
pub struct ExportController {
    /// Whether the figure/dataset export modal is open.
    pub show_modal: bool,
    /// Figure export dimensions, DPI, and formatting options.
    pub options: plot_workbench::export::ExportOptions,
    /// Number of deterministic frames sampled for animated GIF exports.
    pub gif_frames: u32,
    /// Last export status banner message, if any.
    pub status_message: Option<String>,
    /// Severity of [`Self::status_message`].
    pub status_severity: ExportStatusSeverity,
    /// Deferred export queue drained after frame rendering completes.
    pub queue: ExportQueue,
    #[doc(hidden)]
    pub show_code_export_modal: bool,
    #[doc(hidden)]
    pub code_export_tab: CodeExportTab,
    pub(in crate::framework) export_bg_dark: bool,
    #[doc(hidden)]
    pub export_gif_fps: u32,
    pub(in crate::framework) gif_job: Option<FrameworkGifJob>,
}

impl Default for ExportController {
    fn default() -> Self {
        Self {
            show_modal: false,
            options: plot_workbench::export::ExportOptions::default(),
            gif_frames: 20,
            status_message: None,
            status_severity: ExportStatusSeverity::Success,
            queue: ExportQueue::default(),
            show_code_export_modal: false,
            code_export_tab: CodeExportTab::default(),
            export_bg_dark: true,
            export_gif_fps: 15,
            gif_job: None,
        }
    }
}

/// Saved tool/plot states, preset dialog, and baseline state for [`super::SimulationFramework`].
#[doc(hidden)]
pub struct FrameworkPersistenceState {
    #[doc(hidden)]
    pub saved_tool_states: std::collections::HashMap<String, String>,
    #[doc(hidden)]
    pub saved_plot_states: SavedPlotStatesMap,
    pub(in crate::framework) plot_sync_generation: u64,
    #[doc(hidden)]
    pub preset_dialog: crate::presets::PresetDialogState,
    #[doc(hidden)]
    pub baseline_tool_state: Option<String>,
}

impl Default for FrameworkPersistenceState {
    fn default() -> Self {
        Self {
            saved_tool_states: std::collections::HashMap::new(),
            saved_plot_states: SavedPlotStatesMap::default(),
            plot_sync_generation: 1,
            preset_dialog: crate::presets::PresetDialogState::default(),
            baseline_tool_state: None,
        }
    }
}

/// Dedicated recovery sub-controller owning divergence flag, valid snapshots, diagnostics, and branching.
#[derive(Default)]
pub struct RecoveryController {
    /// Whether the active tool is currently in a diverged or invalid numerical state.
    pub is_diverged: bool,
    #[doc(hidden)]
    pub last_valid_snapshot: Option<StateSnapshot>,
    #[doc(hidden)]
    pub current_valid_plot_datasets: Vec<(String, egui_plot::SharedPoints)>,
    pub(in crate::framework) current_valid_plot_datasets_3d: Vec<(String, Vec<[f64; 3]>)>,
    #[doc(hidden)]
    pub diagnostic_report: Option<DiagnosticReport>,
    pub(in crate::framework) last_announced_fault: Option<String>,
    pub(in crate::framework) step_counter: usize,
    pub(in crate::framework) branch_engine: CounterfactualBranchEngine,
}

/// Dedicated challenge HUD sub-controller owning active inverse challenge and completion state.
#[derive(Default)]
pub struct ChallengeController {
    #[doc(hidden)]
    pub challenge_hud: ChallengeHudState,
    #[doc(hidden)]
    pub active_challenge: Option<&'static ChallengeMetadata>,
    #[doc(hidden)]
    pub challenge_was_passed: bool,
}

/// Dedicated URL and frame-sync sub-controller owning revision caches and overlay sync state.
#[derive(Default)]
pub struct UrlSyncController {
    #[doc(hidden)]
    pub sync_state: FrameworkSyncState,
    pub(in crate::framework) rev_cache: FrameworkRevisionCache,
}

/// Tool-selection search, audio, atlas host, and suspension state for [`super::SimulationFramework`].
#[doc(hidden)]
pub struct FrameworkSessionState {
    #[doc(hidden)]
    pub selected_tool_index: Option<usize>,
    pub(in crate::framework) input_mode: InputMode,
    #[doc(hidden)]
    pub search_query: String,
    pub(in crate::framework) last_announced_count: Option<usize>,
    pub(in crate::framework) last_announced_query: String,
    pub(in crate::framework) start_time: crate::web_io::PlatformInstant,
    pub(in crate::framework) audio_controller: crate::audio::AudioEngineController,
    pub(in crate::framework) instance_id: u64,
    #[doc(hidden)]
    pub atlas_host: FrameworkAtlasHost,
    pub(in crate::framework) suspended: bool,
    pub(in crate::framework) last_ctx: Option<egui::Context>,
}

impl FrameworkSessionState {
    pub(in crate::framework) fn new(instance_id: u64) -> Self {
        let _ = egui::Id::unique("framework_session_state");
        Self {
            selected_tool_index: None,
            input_mode: InputMode::Mouse,
            search_query: String::new(),
            last_announced_count: None,
            last_announced_query: String::new(),
            start_time: crate::web_io::PlatformInstant::now(),
            audio_controller: crate::audio::AudioEngineController::new(),
            instance_id,
            atlas_host: FrameworkAtlasHost::default(),
            suspended: false,
            last_ctx: None,
        }
    }
}
