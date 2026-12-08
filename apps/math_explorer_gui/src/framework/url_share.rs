//! URL fragment state export, share-link encoding, and atomic candidate-instance import
//! for [`super::SimulationFramework`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{ActionBarExportStatus, ExportStatusSeverity, SimulationFramework};
use eframe::egui;
use std::hash::{Hash, Hasher};

pub(in crate::framework) fn poll_action_bar_clipboard_status(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
) {
    let status_id = egui::Id::new((
        "framework_action_bar_clipboard_status",
        fw.session.instance_id,
    ));
    if let Some(async_status) = ctx.data_mut(|d| d.remove_temp::<ActionBarExportStatus>(status_id))
    {
        let sev = if async_status.is_error {
            ExportStatusSeverity::Error
        } else {
            ExportStatusSeverity::Success
        };
        fw.set_export_status(sev, async_status.message);
    }
}

pub(in crate::framework) fn copy_active_share_link(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
) {
    match encode_single_pane_share_url(fw) {
        Ok(url) => {
            let status_id = egui::Id::new((
                "framework_action_bar_clipboard_status",
                fw.session.instance_id,
            ));
            let ctx_cb = ctx.clone();
            crate::url_state::copy_share_url_to_clipboard(ctx, url, move |res| {
                let status = match res {
                    Ok(()) => ActionBarExportStatus {
                        message: "Copied shareable simulation link to clipboard!".to_string(),
                        is_error: false,
                        expires_at_time: None,
                    },
                    Err(err) => ActionBarExportStatus {
                        message: err,
                        is_error: true,
                        expires_at_time: None,
                    },
                };
                ctx_cb.data_mut(|d| d.insert_temp(status_id, status));
            });
        }
        Err(err) => fw.persistence.preset_dialog.record_import_error(err),
    }
}

/// Returns the canonical `ToolMetadata::id` of the currently selected tool, if any.
#[must_use]
pub(in crate::framework) fn active_tool_id(fw: &SimulationFramework) -> Option<&'static str> {
    fw.session
        .selected_tool_index
        .and_then(|idx| fw.available_tools.get(idx).map(|meta| meta.id))
}

pub(in crate::framework) fn cached_untracked_url_digest(
    fw: &SimulationFramework,
    tool: &dyn super::InteractiveTool,
) -> u64 {
    let current_rev = fw.session.rev_cache.untracked_tool_revision;
    let name = tool.name();
    if let Some(cached) = fw.session.rev_cache.untracked_url_digest.get() {
        if cached.tool_name == name && cached.checked_untracked_rev == current_rev {
            return cached.url_digest;
        }
    }
    let digest = compute_untracked_tool_url_digest(tool);
    fw.session
        .rev_cache
        .untracked_url_digest
        .set(Some(super::UntrackedUrlDigestCache {
            tool_name: name,
            checked_untracked_rev: current_rev,
            url_digest: digest,
        }));
    digest
}

/// Computes a parameter-only revision token for live URL fragment synchronization.
#[must_use]
pub(in crate::framework) fn url_state_revision(fw: &SimulationFramework) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    fw.session.selected_tool_index.hash(&mut hasher);
    fw.challenge
        .active_challenge
        .map(|m| m.id)
        .hash(&mut hasher);
    crate::framework::story_hud::hash_hud_for_url(fw, &mut hasher);
    if let Some(tool) = &fw.active_tool {
        tool.name().hash(&mut hasher);
        let tool_rev = tool.url_state_revision();
        if tool_rev > 0 {
            1_u8.hash(&mut hasher);
            tool_rev.hash(&mut hasher);
        } else {
            0_u8.hash(&mut hasher);
            cached_untracked_url_digest(fw, tool.as_ref()).hash(&mut hasher);
        }
    }
    hasher.finish().max(1)
}

/// Exports the active tool's parameters as a compact, deterministic [`crate::presets::PresetWrapper`] JSON string (`<= 4 KiB`).
pub(in crate::framework) fn export_url_preset_json(
    fw: &SimulationFramework,
) -> Result<Option<String>, String> {
    export_url_preset_json_with_bounds(fw, false)
}

/// Exports the active tool's parameters for `#ws=...` workspace URL sharing (`<= 32 KiB`, with `.mws` guidance on overflow).
pub(in crate::framework) fn export_workspace_url_preset_json(
    fw: &SimulationFramework,
) -> Result<Option<String>, String> {
    export_url_preset_json_with_bounds(fw, true)
}

pub(in crate::framework) fn export_url_preset_json_with_bounds(
    fw: &SimulationFramework,
    allow_workspace_bounds: bool,
) -> Result<Option<String>, String> {
    let Some(tool) = &fw.active_tool else {
        return Ok(None);
    };
    let Some(state_str) = tool.export_url_state() else {
        return Ok(None);
    };
    let cleaned = egui_plot::export::strip_utf8_bom(&state_str).trim();
    let cap = if allow_workspace_bounds {
        crate::url_state::MAX_DECODED_WORKSPACE_URL_BYTES
    } else {
        crate::url_state::MAX_DECODED_URL_STATE_BYTES
    };
    if cleaned.len() > cap {
        let mws_hint = if allow_workspace_bounds {
            "; export a .mws workspace session via File -> Save Workspace Session As... instead"
        } else {
            ""
        };
        return Err(format!(
            "URL state for '{}' ({} bytes) exceeds maximum allowed limit ({cap} bytes){mws_hint}",
            tool.name(),
            cleaned.len()
        ));
    }
    let raw_config: &serde_json::value::RawValue = serde_json::from_str(cleaned)
        .map_err(|e| format!("Failed to serialize state for '{}': {e}", tool.name()))?;
    let envelope_json =
        crate::presets::serialize_compact_preset_envelope(tool.name(), tool.domain(), raw_config)?;
    if allow_workspace_bounds {
        crate::url_state::validate_workspace_url_preset_json(&envelope_json).map_err(|e| {
            format!("{e}; export a .mws workspace session via File -> Save Workspace Session As... instead")
        })?;
    } else {
        crate::url_state::validate_url_preset_json(&envelope_json)?;
    }
    Ok(Some(envelope_json))
}

/// Exports structured [`crate::url_state::ShareUrlParams`] for `tab_slug` (`<= 4 KiB` state cap).
#[cfg(test)]
pub(in crate::framework) fn export_share_url_params(
    fw: &SimulationFramework,
    tab_slug: &str,
) -> Result<crate::url_state::ShareUrlParams, String> {
    export_share_url_params_with_bounds(fw, tab_slug, false)
}

/// Exports structured [`crate::url_state::ShareUrlParams`] for `#ws=...` workspace URL sharing (`<= 32 KiB` state cap).
pub(in crate::framework) fn export_workspace_share_url_params(
    fw: &SimulationFramework,
    tab_slug: &str,
) -> Result<crate::url_state::ShareUrlParams, String> {
    export_share_url_params_with_bounds(fw, tab_slug, true)
}

pub(in crate::framework) fn export_share_url_params_with_bounds(
    fw: &SimulationFramework,
    tab_slug: &str,
    allow_workspace_bounds: bool,
) -> Result<crate::url_state::ShareUrlParams, String> {
    let tool = active_tool_id(fw).map(str::to_string);
    if let Some(inv_meta) = fw.challenge.active_challenge {
        return Ok(crate::url_state::ShareUrlParams {
            tab: tab_slug.to_string(),
            tool,
            state_json: export_url_preset_json_with_bounds(fw, allow_workspace_bounds)?,
            preset: None,
            challenge: Some(inv_meta.id.to_string()),
            step: None,
            pipeline: None,
        });
    }
    let current_tool_state = fw.active_tool.as_ref().and_then(|t| t.export_url_state());
    let (preset, challenge, step, state_json) = match &fw.challenge.challenge_hud.mode {
        super::ChallengeHudMode::Story {
            story,
            step_index,
            step_state,
        } => {
            let extra = if current_tool_state == *step_state {
                None
            } else {
                export_url_preset_json_with_bounds(fw, allow_workspace_bounds)?
            };
            (
                Some(story.id.to_string()),
                None,
                (*step_index > 0).then_some(*step_index),
                extra,
            )
        }
        super::ChallengeHudMode::Challenge {
            challenge,
            initial_state,
            ..
        } => {
            let extra = if current_tool_state == *initial_state {
                None
            } else {
                export_url_preset_json_with_bounds(fw, allow_workspace_bounds)?
            };
            (None, Some(challenge.id.to_string()), None, extra)
        }
        super::ChallengeHudMode::Inactive => (
            None,
            None,
            None,
            export_url_preset_json_with_bounds(fw, allow_workspace_bounds)?,
        ),
    };
    Ok(crate::url_state::ShareUrlParams {
        tab: tab_slug.to_string(),
        tool,
        state_json,
        preset,
        challenge,
        step,
        pipeline: None,
    })
}

/// Encodes a `#tab=...` fragment for `tab_slug`, supporting active inverse challenges, guided stories, and AST challenges.
#[cfg(test)]
pub(in crate::framework) fn encode_share_fragment_for_tab(
    fw: &SimulationFramework,
    tab_slug: &str,
) -> Result<String, String> {
    let params = export_share_url_params(fw, tab_slug)?;
    crate::url_state::encode_share_fragment_with_hud(
        &params.tab,
        params.tool.as_deref(),
        params.preset.as_deref(),
        params.challenge.as_deref(),
        params.step,
        params.state_json.as_deref(),
    )
}

/// Encodes a full shareable web URL (`https://...#tab=...&tool=...&state=...`) for the active tool.
#[cfg(test)]
pub(in crate::framework) fn encode_share_url(fw: &SimulationFramework) -> Result<String, String> {
    let tab_slug = if fw.domain == "biology" {
        "morphogenesis"
    } else {
        fw.domain.as_str()
    };
    let fragment = encode_share_fragment_for_tab(fw, tab_slug)?;
    Ok(crate::url_state::build_share_url_from_fragment(&fragment))
}

/// Encodes a single-pane share URL for this pane's action-bar button (`#tab=...` up to 4 KiB,
/// falling back to a single-pane `#ws=...` envelope up to 32 KiB).
pub(in crate::framework) fn encode_single_pane_share_url(
    fw: &SimulationFramework,
) -> Result<String, String> {
    let tab_slug = if fw.domain == "biology" {
        "morphogenesis"
    } else {
        fw.domain.as_str()
    };
    let params = export_workspace_share_url_params(fw, tab_slug)?;
    let fragment = crate::url_state::encode_single_pane_smart_fragment_from_params(&params)?;
    Ok(crate::url_state::build_share_url_from_fragment(&fragment))
}

pub(in crate::framework) fn resolve_url_tool_index(
    fw: &SimulationFramework,
    tool_id: Option<&str>,
) -> Result<usize, String> {
    match tool_id {
        Some(requested) => fw
            .available_tools
            .iter()
            .position(|meta| {
                meta.id.eq_ignore_ascii_case(requested)
                    || meta.display_name.eq_ignore_ascii_case(requested)
                    || crate::url_state::matches_tab_slug(requested, meta.id, meta.display_name)
                    || tool_matches_legacy_alias(&fw.domain, meta, requested)
            })
            .ok_or_else(|| {
                format!(
                    "Tool '{requested}' is not available in domain '{}'",
                    fw.domain
                )
            }),
        None => fw
            .session
            .selected_tool_index
            .or_else(|| (!fw.available_tools.is_empty()).then_some(0))
            .ok_or_else(|| format!("No simulation tools registered for '{}'", fw.domain)),
    }
}

/// Validates and atomically applies a shared URL tool identifier and `PresetWrapper` JSON payload.
pub(in crate::framework) fn import_url_preset_json(
    fw: &mut SimulationFramework,
    tool_id: Option<&str>,
    preset_json: Option<&str>,
) -> Result<(), String> {
    import_url_preset_with_bounds(fw, tool_id, preset_json, false)
}

/// Validates and atomically applies a `#ws=...` workspace pane tool and preset JSON (up to 32 KiB).
pub(in crate::framework) fn import_workspace_url_preset_json(
    fw: &mut SimulationFramework,
    tool_id: Option<&str>,
    preset_json: Option<&str>,
) -> Result<(), String> {
    import_url_preset_with_bounds(fw, tool_id, preset_json, true)
}

pub(in crate::framework) fn import_url_preset_with_bounds(
    fw: &mut SimulationFramework,
    tool_id: Option<&str>,
    preset_json: Option<&str>,
    allow_workspace_bounds: bool,
) -> Result<(), String> {
    let target_idx = resolve_url_tool_index(fw, tool_id)?;
    let meta = fw.available_tools[target_idx];
    let mut candidate = (meta.build)();
    if let Some(json_str) = preset_json {
        if allow_workspace_bounds {
            crate::url_state::validate_workspace_url_preset_json(json_str)?;
        } else {
            crate::url_state::validate_url_preset_json(json_str)?;
        }
        candidate.import_preset_json(json_str)?;
        if !candidate.has_finite_parameters() {
            return Err(format!(
                "Shared URL parameters for '{}' are non-finite or unstable",
                candidate.name()
            ));
        }
    }
    commit_validated_url_candidate(fw, target_idx, candidate);
    crate::framework::story_hud::clear_challenge_hud(fw);
    crate::framework::state_guard::rollback::sync_active_baseline(fw);
    Ok(())
}

pub(in crate::framework) fn commit_validated_url_candidate(
    fw: &mut SimulationFramework,
    target_idx: usize,
    mut candidate: Box<dyn super::InteractiveTool>,
) {
    if fw.session.selected_tool_index != Some(target_idx) {
        if let Some((old_name, old_json)) = fw.serialized_active_tool() {
            fw.persistence
                .saved_tool_states
                .insert(old_name.to_string(), old_json.to_string());
        }
    }
    if let Some(mut old_tool) = fw.active_tool.take() {
        old_tool.set_suspended(true);
    }
    scientific_metadata::citation_registry::CitationRegistry::register(
        candidate.name().to_string(),
        candidate.theory().theory_citation(),
    );
    candidate.set_suspended(fw.session.suspended);
    fw.challenge.active_challenge = None;
    fw.challenge.challenge_was_passed = false;
    fw.session.selected_tool_index = Some(target_idx);
    fw.active_tool = Some(candidate);
    crate::framework::plot_persistence::promote_legacy_plot_keys_for_active_tool(fw);
    fw.is_diverged = false;
    fw.recovery.diagnostic_report = None;
    fw.show_starter_gallery = false;
    fw.persistence.preset_dialog.toast_error = None;
    crate::framework::plot_persistence::reset_active_tool_manual_bounds(fw);
}

fn compute_untracked_tool_url_digest(tool: &dyn super::InteractiveTool) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    match tool.export_url_state() {
        Some(state_str) => {
            let cleaned = egui_plot::export::strip_utf8_bom(&state_str).trim();
            if cleaned.len() <= crate::url_state::MAX_DECODED_WORKSPACE_URL_BYTES {
                1_u8.hash(&mut hasher);
                cleaned.hash(&mut hasher);
            } else {
                2_u8.hash(&mut hasher);
            }
        }
        None => {
            0_u8.hash(&mut hasher);
        }
    }
    hasher.finish()
}

fn legacy_aliases_for_tool(domain: &str, tool_id: &str) -> &'static [&'static str] {
    match (domain, tool_id) {
        ("paradox_lab", "ParrondoJumpRatchetTool") => &[
            "ParrondoParadoxTool",
            "Parrondo's Paradox",
            "parrondo_s_paradox",
            "parrondo-s-paradox",
            "parrondos_paradox",
        ],
        ("financial_math", "ParrondoParadoxTool") => &[
            "Parrondo's Paradox",
            "parrondo_s_paradox",
            "parrondo-s-paradox",
            "parrondos_paradox",
        ],
        _ => &[],
    }
}

pub(super) fn tool_matches_legacy_alias(
    domain: &str,
    meta: &super::ToolMetadata,
    requested: &str,
) -> bool {
    let trimmed = requested.trim();
    legacy_aliases_for_tool(domain, meta.id)
        .iter()
        .any(|alias| alias.eq_ignore_ascii_case(trimmed))
}

pub(super) fn tool_matches_domain_query(
    domain: &str,
    meta: &super::ToolMetadata,
    query: &str,
    include_tags: bool,
) -> bool {
    meta.id.eq_ignore_ascii_case(query)
        || meta.display_name.eq_ignore_ascii_case(query)
        || tool_matches_legacy_alias(domain, meta, query)
        || (include_tags && meta.tags.iter().any(|tag| tag.eq_ignore_ascii_case(query)))
}

pub(super) fn lookup_saved_tool_state<'a>(
    saved: &'a std::collections::HashMap<String, String>,
    domain: &str,
    meta: &super::ToolMetadata,
    runtime_name: &str,
) -> Option<&'a String> {
    saved
        .get(runtime_name)
        .or_else(|| saved.get(meta.id))
        .or_else(|| {
            legacy_aliases_for_tool(domain, meta.id)
                .iter()
                .find_map(|alias| saved.get(*alias))
        })
}

#[path = "url_share/hydrate.rs"]
pub(super) mod hydrate;
