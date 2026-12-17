//! URL parameter hydration for inverse challenges, AST challenges, stories, and presets.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::super::{ChallengeHudMode, CompiledGoalPredicate, InteractiveTool, SimulationFramework};
use crate::framework::InteractiveToolExt;
use eframe::egui;

/// Atomically validates and hydrates `ShareUrlParams` (supporting inverse challenges, AST challenges, stories, and presets).
pub(in crate::framework) fn import_url_share_params(
    fw: &mut SimulationFramework,
    params: &crate::url_state::ShareUrlParams,
    ctx: Option<&egui::Context>,
) -> Result<(), crate::GuiError> {
    import_url_share_params_with_bounds(fw, params, ctx, false)
}

/// Atomically validates and hydrates `#ws=...` workspace `ShareUrlParams` (allowing up to 32,768 bytes per pane).
pub(in crate::framework) fn import_workspace_url_share_params(
    fw: &mut SimulationFramework,
    params: &crate::url_state::ShareUrlParams,
    ctx: Option<&egui::Context>,
) -> Result<(), crate::GuiError> {
    import_url_share_params_with_bounds(fw, params, ctx, true)
}

pub(in crate::framework) fn import_url_share_params_with_bounds(
    fw: &mut SimulationFramework,
    params: &crate::url_state::ShareUrlParams,
    ctx: Option<&egui::Context>,
    allow_workspace_bounds: bool,
) -> Result<(), crate::GuiError> {
    if let Some(ref challenge_id) = params.challenge {
        if crate::starter_gallery::find_challenge_metadata(challenge_id).is_some() {
            return import_url_inverse_challenge(
                fw,
                params.tool.as_deref(),
                challenge_id,
                params.state_json.as_deref(),
                ctx,
                allow_workspace_bounds,
            );
        }
        return hydrate_url_goal_challenge(fw, challenge_id, params, ctx, allow_workspace_bounds);
    }
    if let Some(ref preset_id) = params.preset {
        return hydrate_url_preset_or_story(fw, preset_id, params, ctx, allow_workspace_bounds);
    }
    (crate::framework::url_share::import_url_preset_with_bounds(
        fw,
        params.tool.as_deref(),
        params.state_json.as_deref(),
        allow_workspace_bounds,
    ))
    .map_err(crate::GuiError::from)
}

pub(in crate::framework) fn verify_requested_url_tool(
    fw: &SimulationFramework,
    requested_tool: Option<&str>,
    expected_tool_id: &str,
) -> Result<usize, crate::GuiError> {
    let target_idx =
        crate::framework::url_share::resolve_url_tool_index(fw, Some(expected_tool_id))?;
    if let Some(req) = requested_tool {
        let req_idx = crate::framework::url_share::resolve_url_tool_index(fw, Some(req))?;
        if req_idx != target_idx {
            return Err(crate::GuiError::from(format!(
                "Shared URL tool '{req}' does not match target tool '{expected_tool_id}'"
            )));
        }
    }
    Ok(target_idx)
}

pub(in crate::framework) fn validate_candidate_tool_preset(
    fw: &SimulationFramework,
    target_idx: usize,
    base_preset_json: &str,
    override_state_json: Option<&str>,
    allow_workspace_bounds: bool,
) -> Result<Box<dyn InteractiveTool>, crate::GuiError> {
    let meta = fw.available_tools[target_idx];
    let mut candidate = (meta.build)();
    validate_json_with_bounds(base_preset_json, allow_workspace_bounds)?;
    candidate.import_preset_json(base_preset_json)?;
    if let Some(extra_json) = override_state_json {
        validate_json_with_bounds(extra_json, allow_workspace_bounds)?;
        candidate.import_preset_json(extra_json)?;
    }
    if !candidate.has_finite_parameters() {
        return Err(crate::GuiError::from(format!(
            "Shared URL parameters for '{}' are non-finite or unstable",
            candidate.name()
        )));
    }
    Ok(candidate)
}

pub(in crate::framework) fn import_url_inverse_challenge(
    fw: &mut SimulationFramework,
    tool_id: Option<&str>,
    challenge_id: &str,
    preset_json: Option<&str>,
    ctx: Option<&egui::Context>,
    allow_workspace_bounds: bool,
) -> Result<(), crate::GuiError> {
    let Some(ch_meta) = crate::starter_gallery::find_challenge_metadata(challenge_id) else {
        return Err(crate::GuiError::from(format!(
            "Unknown challenge '{challenge_id}' in shared URL"
        )));
    };
    if !crate::starter_gallery::challenge_matches_domain(ch_meta, &fw.domain) {
        return Err(crate::GuiError::from(format!(
            "Challenge '{}' belongs to domain '{}', not '{}'",
            ch_meta.id, ch_meta.domain, fw.domain
        )));
    }
    let target_idx = crate::framework::challenge::resolve_challenge_tool_index(fw, ch_meta)?;
    if let Some(explicit_tool) = tool_id {
        let requested_idx =
            crate::framework::url_share::resolve_url_tool_index(fw, Some(explicit_tool))?;
        if requested_idx != target_idx {
            return Err(crate::GuiError::from(format!(
                "Challenge '{}' belongs to tool '{}', not '{explicit_tool}'",
                ch_meta.id, ch_meta.tool_name
            )));
        }
    }
    let clamped_config_json = match preset_json {
        Some(json_str) => extract_and_clamp_challenge_json(
            json_str,
            fw.available_tools[target_idx],
            ch_meta,
            allow_workspace_bounds,
        )?,
        None => ch_meta.clamp_state_json(&ch_meta.generate_baseline_state())?,
    };
    crate::framework::challenge::commit_challenge_instance(
        fw,
        target_idx,
        ch_meta,
        &clamped_config_json,
    )?;
    fw.show_starter_gallery = false;
    crate::framework::challenge::dispatch_challenge_announcement(
        ctx,
        &format!("Hydrated challenge from URL: {}", ch_meta.title),
    );
    Ok(())
}

pub(in crate::framework) fn hydrate_url_goal_challenge(
    fw: &mut SimulationFramework,
    challenge_id: &str,
    params: &crate::url_state::ShareUrlParams,
    ctx: Option<&egui::Context>,
    allow_workspace_bounds: bool,
) -> Result<(), crate::GuiError> {
    let challenge =
        crate::starter_gallery::find_goal_challenge_by_id(challenge_id, Some(fw.domain.as_str()))
            .ok_or_else(|| {
            format!(
                "Unknown challenge '{challenge_id}' for domain '{}'",
                fw.domain
            )
        })?;
    let target_idx = verify_requested_url_tool(fw, params.tool.as_deref(), challenge.tool_name)?;
    let base_json = (challenge.initial_preset_generator)();
    let mut base_candidate =
        validate_candidate_tool_preset(fw, target_idx, base_json, None, allow_workspace_bounds)?;
    base_candidate.sync_callouts(challenge.callouts);
    let initial_state = base_candidate.export_url_state();
    let candidate = validate_candidate_tool_preset(
        fw,
        target_idx,
        base_json,
        params.state_json.as_deref(),
        allow_workspace_bounds,
    )?;
    let compiled = CompiledGoalPredicate::compile(challenge.predicate_expr);
    crate::framework::url_share::commit_validated_url_candidate(fw, target_idx, candidate);
    if let Some(tool) = &mut fw.active_tool {
        tool.sync_callouts(challenge.callouts);
    }
    fw.challenge
        .challenge_hud
        .sandbox
        .set_formula(challenge.predicate_expr);
    fw.challenge.challenge_hud.mode = ChallengeHudMode::Challenge {
        challenge,
        compiled: compiled.map_err(String::from),
        initial_state,
        currently_satisfied: false,
        solved: false,
        show_hint: false,
    };
    crate::framework::state_guard::rollback::sync_active_baseline(fw);
    let _ = crate::framework::story_hud::evaluate_challenge_predicates(fw, ctx);
    Ok(())
}

pub(in crate::framework) fn hydrate_url_preset_or_story(
    fw: &mut SimulationFramework,
    preset_id: &str,
    params: &crate::url_state::ShareUrlParams,
    ctx: Option<&egui::Context>,
    allow_workspace_bounds: bool,
) -> Result<(), crate::GuiError> {
    if let Some(story) =
        crate::starter_gallery::find_story_by_id(preset_id, Some(fw.domain.as_str()))
    {
        return hydrate_url_story(fw, story, params, ctx, allow_workspace_bounds);
    }
    hydrate_url_static_preset(fw, preset_id, params, allow_workspace_bounds)
}

pub(in crate::framework) fn hydrate_url_story(
    fw: &mut SimulationFramework,
    story: &'static crate::starter_gallery::PresetStoryMetadata,
    params: &crate::url_state::ShareUrlParams,
    ctx: Option<&egui::Context>,
    allow_workspace_bounds: bool,
) -> Result<(), crate::GuiError> {
    let step_idx = params.step.unwrap_or(0);
    let step = story.steps.get(step_idx).ok_or_else(|| {
        format!(
            "Story '{}' step index {step_idx} is out of bounds (max {})",
            story.id,
            story.steps.len().saturating_sub(1)
        )
    })?;
    let target_idx = verify_requested_url_tool(fw, params.tool.as_deref(), story.tool_name)?;
    let step_json = (step.preset_generator)();
    let mut step_candidate =
        validate_candidate_tool_preset(fw, target_idx, step_json, None, allow_workspace_bounds)?;
    step_candidate.sync_callouts(step.callouts);
    let step_state = step_candidate.export_url_state();
    let candidate = validate_candidate_tool_preset(
        fw,
        target_idx,
        step_json,
        params.state_json.as_deref(),
        allow_workspace_bounds,
    )?;
    crate::framework::url_share::commit_validated_url_candidate(fw, target_idx, candidate);
    if let Some(tool) = &mut fw.active_tool {
        tool.sync_callouts(step.callouts);
    }
    fw.challenge.challenge_hud.mode = ChallengeHudMode::Story {
        story,
        step_index: step_idx,
        step_state,
    };
    crate::framework::state_guard::rollback::sync_active_baseline(fw);
    if let Some(egui_ctx) = ctx {
        crate::framework::story_hud::flush_hud_announcements(fw, egui_ctx);
    }
    Ok(())
}

pub(in crate::framework) fn hydrate_url_static_preset(
    fw: &mut SimulationFramework,
    preset_id: &str,
    params: &crate::url_state::ShareUrlParams,
    allow_workspace_bounds: bool,
) -> Result<(), crate::GuiError> {
    let starter =
        crate::starter_gallery::find_starter_preset_by_id(preset_id, Some(fw.domain.as_str()))
            .ok_or_else(|| {
                format!(
                    "Unknown preset or story '{preset_id}' for domain '{}'",
                    fw.domain
                )
            })?;
    if params.step.is_some_and(|s| s > 0) {
        return Err(crate::GuiError::from(format!(
            "Static starter preset '{}' does not support multi-step index",
            starter.id
        )));
    }
    let expected_tool = starter
        .tool_name
        .ok_or_else(|| format!("Starter preset '{}' has no target tool", starter.id))?;
    let target_idx = verify_requested_url_tool(fw, params.tool.as_deref(), expected_tool)?;
    let candidate = validate_candidate_tool_preset(
        fw,
        target_idx,
        starter.generate_preset(),
        params.state_json.as_deref(),
        allow_workspace_bounds,
    )?;
    crate::framework::url_share::commit_validated_url_candidate(fw, target_idx, candidate);
    crate::framework::story_hud::clear_challenge_hud(fw);
    crate::framework::state_guard::rollback::sync_active_baseline(fw);
    Ok(())
}

fn validate_json_with_bounds(
    json_str: &str,
    allow_workspace_bounds: bool,
) -> Result<(), crate::GuiError> {
    if allow_workspace_bounds {
        crate::url_state::validate_workspace_url_preset_json(json_str)
    } else {
        crate::url_state::validate_url_preset_json(json_str)
    }
}

fn extract_and_clamp_challenge_json(
    json_str: &str,
    tool_meta: &super::super::ToolMetadata,
    ch_meta: &crate::starter_gallery::ChallengeMetadata,
    allow_workspace_bounds: bool,
) -> Result<String, crate::GuiError> {
    validate_json_with_bounds(json_str, allow_workspace_bounds)?;
    let probe = (tool_meta.build)();
    let bounds = probe.state_bounds();
    let parsed: serde_json::Value =
        serde_json::from_str(plot_workbench::export::strip_utf8_bom(json_str))
            .map_err(|e| format!("Invalid URL challenge JSON: {e}"))?;
    let raw_inner = if parsed.get("metadata").is_some() || parsed.get("config").is_some() {
        let raw_cfg: Box<serde_json::value::RawValue> =
            crate::presets::deserialize_preset_envelope_bounded(
                json_str,
                probe.domain(),
                probe.name(),
                bounds,
            )?;
        raw_cfg.get().to_string()
    } else {
        json_str.to_string()
    };
    let clamped = ch_meta.clamp_state_json(&raw_inner)?;
    validate_json_with_bounds(&clamped, allow_workspace_bounds)?;
    Ok(clamped)
}
