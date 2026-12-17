#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::recovery::*;
use super::SimulationFramework;
use crate::framework::InteractiveToolExt;

#[path = "state_guard/rollback.rs"]
pub(super) mod rollback;

/// Maximum permitted memory footprint (2 MiB) for a cached recovery snapshot.
pub const MAX_SNAPSHOT_BYTES: usize = 2 * 1024 * 1024;

/// Pre-divergence state snapshot cached before each simulation step.
#[derive(Clone, Debug)]
pub struct StateSnapshot {
    /// Serialized parameter-only recovery state from `tool.save_recovery_state()`.
    pub tool_state: Option<String>,
    /// Visual plot datasets captured prior to divergence.
    pub plot_datasets: Vec<(String, egui_plot::SharedPoints)>,
    /// Step or frame index when this snapshot was captured.
    pub step_index: usize,
    /// Instant when this snapshot was created.
    pub timestamp: crate::web_io::PlatformInstant,
}

pub(super) fn shared_datasets_ptr_eq(
    a: &[(String, egui_plot::SharedPoints)],
    b: &[(String, egui_plot::SharedPoints)],
) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|((na, pa), (nb, pb))| na == nb && pa.ptr_eq(pb))
}

impl StateSnapshot {
    /// Calculates the approximate memory footprint of this snapshot in bytes.
    pub fn memory_size(&self) -> usize {
        let state_bytes = self.tool_state.as_ref().map_or(0, String::len);
        let plot_bytes: usize = self
            .plot_datasets
            .iter()
            .map(|(name, pts)| name.len() + pts.len() * std::mem::size_of::<[f64; 2]>())
            .sum();
        std::mem::size_of::<Self>() + state_bytes + plot_bytes
    }

    pub(super) fn enforce_memory_budget(&mut self) {
        if self.memory_size() > MAX_SNAPSHOT_BYTES {
            let mut target_lens: Vec<usize> = self
                .plot_datasets
                .iter()
                .map(|(_, pts)| pts.len())
                .collect();
            let state_bytes = self.tool_state.as_ref().map_or(0, String::len);
            let name_bytes: usize = self.plot_datasets.iter().map(|(n, _)| n.len()).sum();
            let fixed = std::mem::size_of::<Self>() + state_bytes + name_bytes;
            while fixed
                + target_lens
                    .iter()
                    .map(|len| len * std::mem::size_of::<[f64; 2]>())
                    .sum::<usize>()
                > MAX_SNAPSHOT_BYTES
            {
                let mut pruned = false;
                for len in &mut target_lens {
                    if *len > 100 {
                        *len /= 2;
                        pruned = true;
                    }
                }
                if !pruned {
                    break;
                }
            }
            for ((_, pts), keep) in self.plot_datasets.iter_mut().zip(target_lens) {
                if keep < pts.len() {
                    *pts = pts.tail(keep);
                }
            }
        }
        if self.memory_size() > MAX_SNAPSHOT_BYTES {
            self.plot_datasets.clear();
        }
        if self.memory_size() > MAX_SNAPSHOT_BYTES {
            self.tool_state = None;
        }
    }
}

impl SimulationFramework {
    fn refresh_snapshot_datasets_only(&mut self) {
        let Some(snap) = &mut self.recovery.last_valid_snapshot else {
            return;
        };
        if !self.recovery.current_valid_plot_datasets.is_empty()
            && !shared_datasets_ptr_eq(
                &self.url_sync.rev_cache.last_snapshot_source_datasets,
                &self.recovery.current_valid_plot_datasets,
            )
            && inspect_shared_datasets_for_divergence(
                &self.recovery.current_valid_plot_datasets,
                &[],
            )
            .is_ok()
        {
            self.url_sync.rev_cache.last_snapshot_source_datasets =
                self.recovery.current_valid_plot_datasets.clone();
            snap.plot_datasets = self.recovery.current_valid_plot_datasets.clone();
            snap.enforce_memory_budget();
        }
    }

    /// Caches a valid parameter-only state snapshot before each simulation step/frame.
    /// Memory footprint is strictly bounded to remain at or below 2 megabytes per tool.
    pub fn cache_valid_snapshot(&mut self) {
        if self.recovery.is_diverged {
            return;
        }
        let Some(tool) = &self.active_tool else {
            return;
        };
        if !tool.has_finite_parameters() {
            self.refresh_snapshot_datasets_only();
            return;
        }
        let (name, rev) = (tool.name(), tool.state_revision());
        let reuse_cached_state = rev > 0
            && self
                .url_sync
                .rev_cache
                .last_snapshot_rev
                .is_some_and(|(n, r)| n == name && r == rev)
            && self.recovery.last_valid_snapshot.is_some();

        if reuse_cached_state
            && !self.recovery.current_valid_plot_datasets.is_empty()
            && shared_datasets_ptr_eq(
                &self.url_sync.rev_cache.last_snapshot_source_datasets,
                &self.recovery.current_valid_plot_datasets,
            )
        {
            if let Some(snap) = &mut self.recovery.last_valid_snapshot {
                snap.step_index = self.recovery.step_counter;
                snap.timestamp = crate::web_io::PlatformInstant::now();
            }
            return;
        }

        let tool_state = if reuse_cached_state {
            self.recovery
                .last_valid_snapshot
                .as_ref()
                .and_then(|s| s.tool_state.clone())
        } else {
            let saved = tool.save_recovery_state();
            if rev > 0 {
                self.url_sync.rev_cache.last_snapshot_rev = Some((name, rev));
            }
            saved
        };

        let datasets = self.resolve_snapshot_datasets();
        self.url_sync.rev_cache.last_snapshot_source_datasets = datasets.clone();
        let mut snapshot = StateSnapshot {
            tool_state,
            plot_datasets: datasets,
            step_index: self.recovery.step_counter,
            timestamp: crate::web_io::PlatformInstant::now(),
        };
        snapshot.enforce_memory_budget();
        self.recovery.last_valid_snapshot = Some(snapshot);
    }

    fn resolve_snapshot_datasets(&self) -> Vec<(String, egui_plot::SharedPoints)> {
        if !self.recovery.current_valid_plot_datasets.is_empty() {
            return self.recovery.current_valid_plot_datasets.clone();
        }
        let Some(tool) = &self.active_tool else {
            return Vec::new();
        };
        let exported: Vec<(String, egui_plot::SharedPoints)> = tool
            .export_datasets()
            .into_iter()
            .map(|(n, pts)| (n, egui_plot::SharedPoints::from(pts)))
            .collect();
        if inspect_shared_datasets_for_divergence(&exported, &[]).is_ok() {
            exported
        } else {
            Vec::new()
        }
    }

    fn check_captured_or_tool_divergence(
        &self,
    ) -> Result<(bool, Vec<(String, egui_plot::SharedPoints)>), DiagnosticReport> {
        let has_plot_datasets = if let Some(ctx) = self.recovery.last_plot_ctx.as_ref() {
            match egui_plot::check_last_plot_datasets_finite_skipping(
                ctx,
                &self.recovery.current_valid_plot_datasets,
            ) {
                Ok(present) => present,
                Err((series_name, axis, idx, bad_val)) => {
                    return Err(DiagnosticReport::new(
                        0.0,
                        idx,
                        format!("{series_name}.{axis}"),
                        format!(
                            "Non-finite floating-point value ({bad_val}) encountered in plot dataset '{series_name}' at point index {idx}."
                        ),
                    ));
                }
            }
        } else {
            false
        };
        let mut tool_datasets = Vec::new();
        if let Some(tool) = &self.active_tool {
            if !tool.has_finite_parameters() {
                return Err(DiagnosticReport::new(
                    self.session.start_time.elapsed().as_secs_f64(),
                    self.recovery.step_counter,
                    "state",
                    "Non-finite floating-point state encountered in active tool parameters.",
                ));
            }
            if let Some(report) = tool.runtime_divergence_status() {
                return Err(report);
            }
            if !has_plot_datasets && tool.state_revision() == 0 {
                tool_datasets = tool
                    .export_datasets()
                    .into_iter()
                    .map(|(n, pts)| (n, egui_plot::SharedPoints::from(pts)))
                    .collect();
                if !tool_datasets.is_empty() {
                    inspect_shared_datasets_for_divergence(
                        &tool_datasets,
                        &self.recovery.current_valid_plot_datasets,
                    )?;
                }
            }
        }
        Ok((has_plot_datasets, tool_datasets))
    }

    fn commit_valid_runtime_datasets(
        &mut self,
        has_plot_datasets: bool,
        tool_datasets: Vec<(String, egui_plot::SharedPoints)>,
    ) {
        let active_name = self.active_tool.as_ref().map(|t| t.name());
        let plot_ctx = self.recovery.last_plot_ctx.clone();
        let plot_datasets_3d = plot_ctx
            .as_ref()
            .map(plot_workbench::get_last_plot_datasets_3d)
            .unwrap_or_default();
        if !plot_datasets_3d.is_empty() {
            self.recovery.current_valid_plot_datasets_3d = plot_datasets_3d;
        }
        if has_plot_datasets {
            if let Some(ctx) = plot_ctx.as_ref() {
                let capture_hash = egui_plot::last_plot_capture_hash(ctx);
                let same_capture = active_name.is_some_and(|name| {
                    self.url_sync.rev_cache.last_plot_capture_hash == Some((name, capture_hash))
                }) && !self.recovery.current_valid_plot_datasets.is_empty()
                    && self.url_sync.sync_state.datasets_owner_tool == active_name;
                if !same_capture {
                    let plot_datasets = egui_plot::get_last_plot_shared_datasets(ctx);
                    if !shared_datasets_ptr_eq(
                        &plot_datasets,
                        &self.recovery.current_valid_plot_datasets,
                    ) {
                        self.recovery.current_valid_plot_datasets = plot_datasets;
                    }
                    if let Some(name) = active_name {
                        self.url_sync.rev_cache.last_plot_capture_hash = Some((name, capture_hash));
                    }
                }
            }
            self.url_sync.sync_state.datasets_owner_tool = active_name;
        } else if !tool_datasets.is_empty() {
            self.recovery.current_valid_plot_datasets = tool_datasets;
            self.url_sync.rev_cache.last_plot_capture_hash = None;
            self.url_sync.sync_state.datasets_owner_tool = active_name;
        }
        self.recovery.step_counter += 1;
    }

    /// Inspects active tool parameters via `has_finite_parameters`, runtime fault state via
    /// `runtime_divergence_status`, and output plot datasets for `NaN`/`Inf`.
    /// Enforces latency under 1 millisecond per frame without calling `InteractiveTool::save_state`.
    pub fn inspect_runtime_state(&mut self) -> Result<(), DiagnosticReport> {
        match self.check_captured_or_tool_divergence() {
            Ok((has_plot_datasets, tool_datasets)) => {
                let recovered = self.recovery.is_diverged;
                self.recovery.is_diverged = false;
                self.recovery.diagnostic_report = None;
                self.commit_valid_runtime_datasets(has_plot_datasets, tool_datasets);
                if recovered {
                    self.url_sync.rev_cache.last_snapshot_rev = None;
                    self.cache_valid_snapshot();
                    crate::framework::overlay_sync::sync_counterfactual_snapshot(self);
                }
                Ok(())
            }
            Err(report) => {
                if !self.recovery.is_diverged {
                    let tool_name = self
                        .active_tool
                        .as_ref()
                        .map_or("SimulationFramework", |t| t.name());
                    emit_divergence_telemetry(
                        tool_name,
                        report.t_diverged,
                        report.step_index,
                        &report.variable,
                        &report.message,
                    );
                }
                self.recovery.is_diverged = true;
                self.recovery.diagnostic_report = Some(report.clone());
                Err(report)
            }
        }
    }

    /// Returns true if the framework is currently in a diverged state.
    pub fn is_diverged(&self) -> bool {
        self.recovery.is_diverged
    }

    /// Returns the diagnostic report if diverged.
    pub fn diagnostic_report(&self) -> Option<&DiagnosticReport> {
        self.recovery.diagnostic_report.as_ref()
    }

    /// Returns the cached pre-divergence state snapshot.
    pub fn last_valid_snapshot(&self) -> Option<&StateSnapshot> {
        self.recovery.last_valid_snapshot.as_ref()
    }

    /// Returns saved per-tool JSON state snapshots.
    pub fn saved_tool_states(&self) -> &std::collections::HashMap<String, String> {
        &self.persistence.saved_tool_states
    }

    /// Returns mutable saved per-tool JSON state snapshots.
    pub fn saved_tool_states_mut(&mut self) -> &mut std::collections::HashMap<String, String> {
        &mut self.persistence.saved_tool_states
    }

    /// Saves the active tool's serialized state into `saved_tool_states`.
    pub fn sync_active_tool_saved_state(&mut self) {
        if let Some(active) = &self.active_tool {
            if let Some(saved) = active.save_state() {
                self.persistence
                    .saved_tool_states
                    .insert(active.name().to_string(), saved);
            }
        }
    }

    /// Returns the preset dialog controller state.
    pub fn preset_dialog(&self) -> &crate::presets::PresetDialogState {
        &self.persistence.preset_dialog
    }

    /// Returns mutable access to the preset dialog controller state.
    pub fn preset_dialog_mut(&mut self) -> &mut crate::presets::PresetDialogState {
        &mut self.persistence.preset_dialog
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn baseline_tool_state(&self) -> &Option<String> {
        &self.persistence.baseline_tool_state
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn baseline_tool_state_mut(&mut self) -> &mut Option<String> {
        &mut self.persistence.baseline_tool_state
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn step_counter(&self) -> usize {
        self.recovery.step_counter
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn audio_controller(&self) -> &crate::audio::AudioEngineController {
        &self.session.audio_controller
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn audio_controller_mut(&mut self) -> &mut crate::audio::AudioEngineController {
        &mut self.session.audio_controller
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn search_query(&self) -> &str {
        &self.session.search_query
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn search_query_mut(&mut self) -> &mut String {
        &mut self.session.search_query
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn selected_tool_index(&self) -> Option<usize> {
        self.session.selected_tool_index
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn set_selected_tool_index(&mut self, idx: Option<usize>) {
        self.session.selected_tool_index = idx;
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn challenge_hud(&self) -> &super::ChallengeHudState {
        &self.challenge.challenge_hud
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn branch_engine_mut(&mut self) -> &mut super::CounterfactualBranchEngine {
        &mut self.recovery.branch_engine
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn ensure_active_atlas_controller_mut(
        &mut self,
    ) -> Option<&mut crate::async_sim::atlas::ParameterAtlasController> {
        let tool_ref = self.active_tool.as_deref()?;
        self.session.atlas_host.ensure_controller_for(tool_ref)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn current_valid_plot_datasets_mut(
        &mut self,
    ) -> &mut Vec<(String, egui_plot::SharedPoints)> {
        &mut self.recovery.current_valid_plot_datasets
    }

    pub fn rollback_step_back(&mut self) -> bool {
        rollback::rollback_step_back(self)
    }

    pub fn rollback_auto_scale_step_size(&mut self) -> bool {
        rollback::rollback_auto_scale_step_size(self)
    }

    pub fn clamp_parameters(&mut self) {
        rollback::clamp_parameters(self);
    }

    pub fn reset_parameters(&mut self) {
        rollback::reset_parameters(self);
    }

    pub fn apply_starter_card(
        &mut self,
        card_title: &str,
        tool_name: Option<&str>,
        preset_json: Option<&str>,
    ) -> Result<(), crate::GuiError> {
        (rollback::apply_starter_card(self, card_title, tool_name, preset_json))
            .map_err(crate::GuiError::from)
    }

    pub fn launch_starter_card(
        &mut self,
        card: &crate::starter_gallery::StarterCard,
    ) -> Result<(), crate::GuiError> {
        if let Some(story) = crate::starter_gallery::find_story_by_id(card.id, Some(&self.domain)) {
            return crate::framework::story_hud::launch_story(self, story, 0);
        }
        if let Some(ch) = crate::starter_gallery::find_challenge_by_id(card.id, Some(&self.domain))
        {
            return crate::framework::story_hud::launch_challenge(self, ch);
        }
        crate::framework::story_hud::clear_challenge_hud(self);
        (rollback::apply_starter_card(self, card.title, card.tool_name, card.preset_json))
            .map_err(crate::GuiError::from)
    }

    pub fn handle_state_guard_action(&mut self, action: StateGuardAction) {
        match action {
            StateGuardAction::StepBack => _ = rollback::rollback_step_back(self),
            StateGuardAction::AutoScaleStepSize => {
                _ = rollback::rollback_auto_scale_step_size(self)
            }
            StateGuardAction::ClampParameters => rollback::clamp_parameters(self),
            StateGuardAction::ResetParameters => rollback::reset_parameters(self),
        }
    }
}
