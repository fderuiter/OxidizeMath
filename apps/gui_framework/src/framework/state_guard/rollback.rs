#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::StateSnapshot;
use crate::framework::recovery::*;
use crate::framework::InteractiveToolExt;
use crate::framework::SimulationFramework;

fn tool_is_healthy(tool: &dyn crate::framework::InteractiveTool) -> bool {
    tool.has_finite_parameters() && tool.runtime_divergence_status().is_none()
}

pub(in crate::framework) fn try_restore_snapshot_or_clamped(
    fw: &mut SimulationFramework,
    state_str: &str,
) -> Option<(&'static str, bool)> {
    let base_ref = fw.persistence.baseline_tool_state.as_deref();
    let tool = fw.active_tool.as_mut()?;
    if tool.try_load_recovery_state(state_str).is_ok() && tool_is_healthy(tool.as_ref()) {
        return Some((
            "Restored exact pre-divergence parameter configuration and plot data",
            false,
        ));
    }
    let constraints = tool.theory().theory_parameters();
    let clamped = crate::framework::clamp::clamp_state_json(state_str, base_ref, &constraints)?;
    if tool.try_load_recovery_state(&clamped).is_ok() && tool_is_healthy(tool.as_ref()) {
        return Some((
            "Snapshot validation failed; restored clamped parameter configuration",
            true,
        ));
    }
    None
}

pub(in crate::framework) fn restore_verified_recovery_state(
    fw: &mut SimulationFramework,
    snapshot_state: Option<&str>,
) -> (&'static str, bool) {
    if fw.active_tool.is_none() {
        return (
            "Restored exact pre-divergence parameter configuration and plot data",
            false,
        );
    }
    if let Some(state_str) = snapshot_state {
        if let Some(outcome) = try_restore_snapshot_or_clamped(fw, state_str) {
            return outcome;
        }
    } else if fw.active_tool.as_deref().is_some_and(tool_is_healthy) {
        return (
            "Restored exact pre-divergence parameter configuration and plot data",
            false,
        );
    }

    let base_clone = fw.persistence.baseline_tool_state.clone();
    if let (Some(tool), Some(ref base)) = (&mut fw.active_tool, &base_clone) {
        if tool.try_load_recovery_state(base).is_ok() && tool_is_healthy(tool.as_ref()) {
            return (
                "Snapshot validation failed; restored baseline parameter configuration",
                true,
            );
        }
    }
    if let Some(tool) = &mut fw.active_tool {
        if (tool.apply_runtime_recovery(RecoveryAction::ClampParameters) || tool.clamp_parameters())
            && tool_is_healthy(tool.as_ref())
        {
            return (
                "Snapshot validation failed; clamped active tool parameters",
                true,
            );
        }
        if let Some(&meta) = fw
            .session
            .selected_tool_index
            .and_then(|idx| fw.available_tools.get(idx))
        {
            let fresh = (meta.build)();
            fw.persistence.baseline_tool_state = fresh.save_state();
            *tool = fresh;
        }
    }
    (
        "Snapshot validation failed; rebuilt default baseline tool",
        true,
    )
}

/// Executes the Step-Back action: restores pre-divergence parameters without clobbering pinned baselines.
pub(in crate::framework) fn rollback_step_back(fw: &mut SimulationFramework) -> bool {
    let Some(snapshot) = fw.recovery.last_valid_snapshot.clone() else {
        return false;
    };
    let (details, used_fallback) =
        restore_verified_recovery_state(fw, snapshot.tool_state.as_deref());
    crate::framework::plot_persistence::bump_plot_sync_generation(fw);
    fw.bump_framework_revision();
    let plots = if !used_fallback
        && inspect_shared_datasets_for_divergence(&snapshot.plot_datasets, &[]).is_ok()
    {
        snapshot.plot_datasets
    } else {
        Vec::new()
    };
    restore_snapshot_plots(fw, plots);
    if used_fallback {
        refresh_saved_and_snapshot_after_reset(fw);
    }

    emit_recovery_telemetry("SimulationFramework", "Step Back", details);
    true
}

/// Executes Auto-Scale Step Size: restores snapshot, runs domain hooks first, then JSON scaling.
pub(in crate::framework) fn rollback_auto_scale_step_size(fw: &mut SimulationFramework) -> bool {
    let Some(snapshot) = fw.recovery.last_valid_snapshot.clone() else {
        return false;
    };
    let mut applied_scaled = false;
    let mut details = "No scalable step parameter found; restored unscaled pre-divergence snapshot";

    if let Some(tool) = &mut fw.active_tool {
        if let Some(state_str) = snapshot.tool_state.as_deref() {
            let _ = tool.try_load_recovery_state(state_str);
        }
        if tool.apply_runtime_recovery(RecoveryAction::AutoScaleStepSize)
            && tool_is_healthy(tool.as_ref())
        {
            applied_scaled = true;
            details = "Scaled step size via domain recovery hook from pre-divergence snapshot";
        } else if let Some(halved) = snapshot
            .tool_state
            .as_deref()
            .and_then(auto_scale_state_json)
        {
            if tool.try_load_recovery_state(&halved).is_ok() && tool_is_healthy(tool.as_ref()) {
                applied_scaled = true;
                details =
                    "Halved step size in snapshot JSON and restarted simulation from snapshot";
            }
        }
    }

    let mut used_fallback = false;
    if !applied_scaled {
        let (restore_details, fb) =
            restore_verified_recovery_state(fw, snapshot.tool_state.as_deref());
        used_fallback = fb;
        if fb {
            details = restore_details;
        }
    }
    crate::framework::plot_persistence::bump_plot_sync_generation(fw);
    fw.bump_framework_revision();
    let plots = if !used_fallback
        && inspect_shared_datasets_for_divergence(&snapshot.plot_datasets, &[]).is_ok()
    {
        snapshot.plot_datasets
    } else {
        Vec::new()
    };
    restore_snapshot_plots(fw, plots);
    if used_fallback {
        refresh_saved_and_snapshot_after_reset(fw);
    }

    emit_recovery_telemetry("SimulationFramework", "Auto-scale Step Size (dt)", details);
    true
}

pub(in crate::framework) fn restore_snapshot_plots(
    fw: &mut SimulationFramework,
    plot_datasets: Vec<(String, egui_plot::SharedPoints)>,
) {
    if let Some(ctx) = fw.recovery.last_plot_ctx.as_ref() {
        egui_plot::clear_last_plot_datasets(ctx);
        egui_plot::append_last_plot_shared_datasets(ctx, &plot_datasets);
    }
    fw.url_sync.sync_state.datasets_owner_tool = fw
        .active_tool
        .as_ref()
        .filter(|_| !plot_datasets.is_empty())
        .map(|t| t.name());
    fw.recovery.current_valid_plot_datasets = plot_datasets;
    fw.url_sync.rev_cache.last_plot_capture_hash = None;
    fw.recovery.is_diverged = false;
    fw.recovery.diagnostic_report = None;
    crate::framework::overlay_sync::sync_counterfactual_snapshot(fw);
    crate::framework::story_hud::resync_active_hud_callouts(fw);
}

/// Coordinates parameter clamping on the active tool via domain hooks or JSON bounds fallback.
pub(in crate::framework) fn clamp_parameters(fw: &mut SimulationFramework) {
    fw.bump_framework_revision();
    let Some(snapshot) = fw.recovery.last_valid_snapshot.clone() else {
        clamp_without_snapshot(fw);
        return;
    };

    let mut telemetry_details = "Fallback to baseline parameters: zero snapshot fields changed";
    if let Some(tool) = &mut fw.active_tool {
        let live_diverged = (!tool.has_finite_parameters()
            || tool.runtime_divergence_status().is_some())
        .then(|| tool.save_recovery_state())
        .flatten();
        if tool.clamp_parameters() {
            if tool.runtime_divergence_status().is_some() {
                let _ = tool.apply_runtime_recovery(RecoveryAction::ClampParameters);
            }
            telemetry_details =
                "Clamped instability parameters via domain hook and restored plot datasets";
        } else {
            if let Some(ref state_str) = snapshot.tool_state {
                tool.load_recovery_state(state_str);
            }
            let constraints = tool.theory().theory_parameters();
            let base_ref = fw.persistence.baseline_tool_state.as_deref();
            let clamped = snapshot
                .tool_state
                .as_deref()
                .and_then(|s| crate::framework::clamp::clamp_state_json(s, base_ref, &constraints))
                .or_else(|| {
                    live_diverged.as_deref().and_then(|s| {
                        crate::framework::clamp::clamp_state_json(s, base_ref, &constraints)
                    })
                });
            if let Some(clamped_json) = clamped {
                tool.load_recovery_state(&clamped_json);
                telemetry_details =
                    "Clamped snapshot JSON parameters to stable bounds and restored plot datasets";
            } else if let Some(base) = base_ref {
                tool.load_recovery_state(base);
            }
            if tool.runtime_divergence_status().is_some() {
                let _ = tool.apply_runtime_recovery(RecoveryAction::ClampParameters);
            }
        }
    }

    restore_snapshot_plots(fw, snapshot.plot_datasets);
    emit_recovery_telemetry(
        "SimulationFramework",
        "Clamp Instability Parameters",
        telemetry_details,
    );
}

pub(in crate::framework) fn clamp_without_snapshot(fw: &mut SimulationFramework) {
    if let (Some(tool), Some(ref base)) = (&mut fw.active_tool, &fw.persistence.baseline_tool_state)
    {
        tool.load_recovery_state(base);
    } else if let Some(tool) = &mut fw.active_tool {
        let _ =
            tool.clamp_parameters() || tool.apply_runtime_recovery(RecoveryAction::ClampParameters);
    }
    restore_snapshot_plots(fw, fw.recovery.current_valid_plot_datasets.clone());
    emit_recovery_telemetry(
        "SimulationFramework",
        "Clamp Instability Parameters",
        "Fallback to baseline parameters: missing last_valid_snapshot",
    );
}

/// Coordinates parameter reset to baseline on the active tool.
pub(in crate::framework) fn reset_parameters(fw: &mut SimulationFramework) {
    fw.bump_framework_revision();
    if let Some(baseline_state) = fw.persistence.baseline_tool_state.clone() {
        if let Some(tool) = &mut fw.active_tool {
            tool.load_state(&baseline_state);
            if tool.runtime_divergence_status().is_some() {
                let _ = tool.apply_runtime_recovery(RecoveryAction::ResetParameters);
            }
            tool.set_suspended(fw.session.suspended);
        } else if let Some(&meta) = fw
            .session
            .selected_tool_index
            .and_then(|idx| fw.available_tools.get(idx))
        {
            let mut new_tool = (meta.build)();
            new_tool.set_suspended(fw.session.suspended);
            new_tool.load_state(&baseline_state);
            new_tool.set_suspended(fw.session.suspended);
            fw.active_tool = Some(new_tool);
        }
    } else if let Some(&meta) = fw
        .session
        .selected_tool_index
        .and_then(|idx| fw.available_tools.get(idx))
    {
        let mut new_tool = (meta.build)();
        new_tool.set_suspended(fw.session.suspended);
        fw.persistence.baseline_tool_state = new_tool.save_state();
        fw.active_tool = Some(new_tool);
    }
    if let Some(ctx) = fw.recovery.last_plot_ctx.as_ref() {
        egui_plot::clear_last_plot_datasets(ctx);
    }
    fw.recovery.current_valid_plot_datasets.clear();
    fw.recovery.current_valid_plot_datasets_3d.clear();
    fw.url_sync.rev_cache.last_plot_capture_hash = None;
    fw.url_sync.sync_state.datasets_owner_tool = None;
    fw.recovery.is_diverged = false;
    fw.recovery.diagnostic_report = None;
    fw.recovery.step_counter = 0;
    crate::framework::plot_persistence::reset_active_tool_manual_bounds(fw);
    crate::framework::overlay_sync::sync_counterfactual_snapshot(fw);
    crate::framework::story_hud::on_hud_parameters_reset(fw);
    refresh_saved_and_snapshot_after_reset(fw);
    emit_recovery_telemetry(
        "SimulationFramework",
        "Reset All Parameters",
        "Restored default baseline configuration",
    );
}

pub(in crate::framework) fn refresh_saved_and_snapshot_after_reset(fw: &mut SimulationFramework) {
    let Some(tool) = &fw.active_tool else {
        fw.recovery.last_valid_snapshot = None;
        return;
    };
    let restored_state = tool.save_state();
    let recovery_state = tool.save_recovery_state();
    let rev = tool.state_revision();
    if let Some(&meta) = fw
        .session
        .selected_tool_index
        .and_then(|idx| fw.available_tools.get(idx))
    {
        if meta.id != tool.name() {
            fw.persistence.saved_tool_states.remove(meta.id);
        }
    }
    if let Some(state) = restored_state {
        fw.persistence
            .saved_tool_states
            .insert(tool.name().to_string(), state);
    } else {
        fw.persistence.saved_tool_states.remove(tool.name());
    }
    fw.url_sync.rev_cache.last_snapshot_rev = (rev > 0).then_some((tool.name(), rev));
    fw.url_sync.rev_cache.last_snapshot_source_datasets.clear();
    let mut snap = StateSnapshot {
        tool_state: recovery_state,
        plot_datasets: Vec::new(),
        step_index: 0,
        timestamp: crate::web_io::PlatformInstant::now(),
    };
    snap.enforce_memory_budget();
    fw.recovery.last_valid_snapshot = Some(snap);
}

pub(in crate::framework) fn sync_active_baseline(fw: &mut SimulationFramework) {
    fw.bump_framework_revision();
    fw.recovery.is_diverged = false;
    fw.recovery.diagnostic_report = None;
    fw.recovery.step_counter = 0;
    crate::framework::overlay_sync::sync_counterfactual_snapshot(fw);
    let Some(tool) = &fw.active_tool else {
        return;
    };
    let state = tool.save_state();
    let recovery = tool.save_recovery_state();
    let rev = tool.state_revision();
    fw.persistence.baseline_tool_state = state.clone();
    if let Some(&meta) = fw
        .session
        .selected_tool_index
        .and_then(|idx| fw.available_tools.get(idx))
    {
        if meta.id != tool.name() {
            fw.persistence.saved_tool_states.remove(meta.id);
        }
    }
    if let Some(s) = state {
        fw.persistence
            .saved_tool_states
            .insert(tool.name().to_string(), s);
    } else {
        fw.persistence.saved_tool_states.remove(tool.name());
    }
    let datasets = crate::framework::persistence::capture_isolated_tool_datasets(tool.as_ref());
    let datasets_3d =
        crate::framework::persistence::capture_isolated_tool_datasets_3d(tool.as_ref());
    fw.url_sync.sync_state.datasets_owner_tool = Some(tool.name());
    fw.recovery.current_valid_plot_datasets = datasets.clone();
    fw.recovery.current_valid_plot_datasets_3d = datasets_3d;
    fw.url_sync.rev_cache.last_plot_capture_hash = None;
    fw.url_sync.rev_cache.last_snapshot_rev = (rev > 0).then_some((tool.name(), rev));
    fw.url_sync.rev_cache.last_snapshot_source_datasets = datasets.clone();
    let mut snap = StateSnapshot {
        tool_state: recovery,
        plot_datasets: datasets,
        step_index: 0,
        timestamp: crate::web_io::PlatformInstant::now(),
    };
    snap.enforce_memory_budget();
    fw.recovery.last_valid_snapshot = Some(snap);
}

/// Rebuilds a clean target tool instance for a starter card and synchronizes baseline/reset snapshots.
pub(in crate::framework) fn apply_starter_card(
    fw: &mut SimulationFramework,
    card_title: &str,
    tool_name: Option<&str>,
    preset_json: Option<&str>,
) -> Result<(), String> {
    let target_idx = match tool_name {
        Some(target_name) => {
            let Some(idx) = fw
                .available_tools
                .iter()
                .position(|t| t.id == target_name || t.display_name == target_name)
            else {
                let err = format!(
                    "Starter preset '{card_title}' targets unavailable tool '{target_name}'"
                );
                fw.persistence
                    .preset_dialog
                    .record_import_error(err.clone());
                return Err(err);
            };
            Some(idx)
        }
        None => fw.session.selected_tool_index,
    };

    crate::framework::export_gif_job::cancel_active_gif_export(fw, false);
    if let Some(idx) = target_idx {
        activate_starter_card_tool(fw, idx, card_title, preset_json)?;
    } else if let Some(json_str) = preset_json {
        let Some(tool) = &mut fw.active_tool else {
            let err = format!("No active tool available to launch '{card_title}'");
            fw.persistence
                .preset_dialog
                .record_import_error(err.clone());
            return Err(err);
        };
        if let Err(err) = tool.import_preset_json(json_str) {
            let msg = format!("Failed to launch '{card_title}': {err}");
            fw.persistence
                .preset_dialog
                .record_import_error(msg.clone());
            return Err(msg);
        }
        fw.challenge.active_challenge = None;
        fw.challenge.challenge_was_passed = false;
        let _ = tool.apply_challenge(None);
        fw.persistence.preset_dialog.toast_error = None;
        crate::framework::plot_persistence::reset_active_tool_manual_bounds(fw);
        sync_active_baseline(fw);
    }
    fw.show_starter_gallery = false;
    Ok(())
}

pub(in crate::framework) fn activate_starter_card_tool(
    fw: &mut SimulationFramework,
    idx: usize,
    card_title: &str,
    preset_json: Option<&str>,
) -> Result<(), String> {
    let meta = fw.available_tools[idx];
    let mut new_tool = (meta.build)();
    new_tool.set_suspended(fw.session.suspended);
    if let Some(json_str) = preset_json {
        if let Err(err) = new_tool.import_preset_json(json_str) {
            let msg = format!("Failed to launch '{card_title}': {err}");
            fw.persistence
                .preset_dialog
                .record_import_error(msg.clone());
            return Err(msg);
        }
    }
    if fw.session.selected_tool_index != Some(idx) {
        if let Some((old_name, old_json)) = fw.serialized_active_tool() {
            fw.persistence
                .saved_tool_states
                .insert(old_name.to_string(), old_json.to_string());
        }
    }
    oxidizemath::scientific_metadata::citation_registry::CitationRegistry::register(
        new_tool.name().to_string(),
        new_tool.theory().theory_citation(),
    );
    if let Some(mut old_tool) = fw.active_tool.take() {
        old_tool.set_suspended(true);
    }
    new_tool.set_suspended(fw.session.suspended);
    fw.challenge.active_challenge = None;
    fw.challenge.challenge_was_passed = false;
    fw.session.selected_tool_index = Some(idx);
    fw.active_tool = Some(new_tool);
    fw.persistence.preset_dialog.toast_error = None;
    crate::framework::plot_persistence::reset_active_tool_manual_bounds(fw);
    sync_active_baseline(fw);
    Ok(())
}
