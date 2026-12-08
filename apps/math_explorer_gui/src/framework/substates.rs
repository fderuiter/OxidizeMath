//! Encapsulated sub-component structs owned by [`super::SimulationFramework`].

use super::atlas_host::FrameworkAtlasHost;
use super::counterfactual::CounterfactualBranchEngine;
use super::export_gif_job::FrameworkGifJob;
use super::plot_persistence::SavedPlotStatesMap;
use super::recovery::DiagnosticReport;
use super::{
    ChallengeHudState, ChallengeMetadata, CodeExportTab, FrameworkRevisionCache,
    FrameworkSyncState, InputMode, StateSnapshot,
};
use eframe::egui;

/// Code-export modal, background, and animated GIF job state for [`super::SimulationFramework`].
pub(in crate::framework) struct FrameworkExportState {
    pub(in crate::framework) show_code_export_modal: bool,
    pub(in crate::framework) code_export_tab: CodeExportTab,
    pub(in crate::framework) export_bg_dark: bool,
    pub(in crate::framework) export_gif_fps: u32,
    pub(in crate::framework) gif_job: Option<FrameworkGifJob>,
}

impl Default for FrameworkExportState {
    fn default() -> Self {
        Self {
            show_code_export_modal: false,
            code_export_tab: CodeExportTab::default(),
            export_bg_dark: true,
            export_gif_fps: 15,
            gif_job: None,
        }
    }
}

/// Saved tool/plot states, preset dialog, and baseline state for [`super::SimulationFramework`].
pub(in crate::framework) struct FrameworkPersistenceState {
    pub(in crate::framework) saved_tool_states: std::collections::HashMap<String, String>,
    pub(in crate::framework) saved_plot_states: SavedPlotStatesMap,
    pub(in crate::framework) plot_sync_generation: u64,
    pub(in crate::framework) preset_dialog: crate::presets::PresetDialogState,
    pub(in crate::framework) baseline_tool_state: Option<String>,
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

/// Numerical recovery snapshots, cached valid datasets, and counterfactual branching state.
pub(in crate::framework) struct FrameworkRecoveryState {
    pub(in crate::framework) last_valid_snapshot: Option<StateSnapshot>,
    pub(in crate::framework) current_valid_plot_datasets: Vec<(String, egui_plot::SharedPoints)>,
    pub(in crate::framework) current_valid_plot_datasets_3d: Vec<(String, Vec<[f64; 3]>)>,
    pub(in crate::framework) diagnostic_report: Option<DiagnosticReport>,
    pub(in crate::framework) step_counter: usize,
    pub(in crate::framework) branch_engine: CounterfactualBranchEngine,
}

impl Default for FrameworkRecoveryState {
    fn default() -> Self {
        Self {
            last_valid_snapshot: None,
            current_valid_plot_datasets: Vec::new(),
            current_valid_plot_datasets_3d: Vec::new(),
            diagnostic_report: None,
            step_counter: 0,
            branch_engine: CounterfactualBranchEngine::default(),
        }
    }
}

/// Interactive challenge HUD and completion tracking for [`super::SimulationFramework`].
pub(in crate::framework) struct FrameworkChallengeState {
    pub(in crate::framework) challenge_hud: ChallengeHudState,
    pub(in crate::framework) active_challenge: Option<&'static ChallengeMetadata>,
    pub(in crate::framework) challenge_was_passed: bool,
}

impl Default for FrameworkChallengeState {
    fn default() -> Self {
        Self {
            challenge_hud: ChallengeHudState::default(),
            active_challenge: None,
            challenge_was_passed: false,
        }
    }
}

/// Tool-selection search, audio, atlas host, and frame-sync state for [`super::SimulationFramework`].
pub(in crate::framework) struct FrameworkSessionState {
    pub(in crate::framework) selected_tool_index: Option<usize>,
    pub(in crate::framework) input_mode: InputMode,
    pub(in crate::framework) search_query: String,
    pub(in crate::framework) last_announced_count: Option<usize>,
    pub(in crate::framework) last_announced_query: String,
    pub(in crate::framework) start_time: crate::web_io::PlatformInstant,
    pub(in crate::framework) audio_controller: crate::audio::AudioEngineController,
    pub(in crate::framework) instance_id: u64,
    pub(in crate::framework) sync_state: FrameworkSyncState,
    pub(in crate::framework) rev_cache: FrameworkRevisionCache,
    pub(in crate::framework) atlas_host: FrameworkAtlasHost,
    pub(in crate::framework) suspended: bool,
}

impl FrameworkSessionState {
    pub(in crate::framework) fn new(instance_id: u64) -> Self {
        let _ = egui::Id::new("framework_session_state");
        Self {
            selected_tool_index: None,
            input_mode: InputMode::Mouse,
            search_query: String::new(),
            last_announced_count: None,
            last_announced_query: String::new(),
            start_time: crate::web_io::PlatformInstant::now(),
            audio_controller: crate::audio::AudioEngineController::new(),
            instance_id,
            sync_state: FrameworkSyncState::default(),
            rev_cache: FrameworkRevisionCache::default(),
            atlas_host: FrameworkAtlasHost::default(),
            suspended: false,
        }
    }
}
