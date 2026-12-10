//! Serializable snapshots and bounded restore helpers for [`SimulationFramework`] challenges,
//! Guided Story / AST Challenge HUD, AST sandbox, and 2D parameter atlas host state.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::atlas_host::ToolAtlasState;
use super::state_bounds::{ToolStateBounds, MAX_SESSION_TOOL_ENTRIES};
use super::story_hud::{AstSandboxState, ChallengeHudMode, CompiledGoalPredicate};
use super::SimulationFramework;
use crate::framework::InteractiveToolExt;
use crate::starter_gallery::{
    challenge_matches_domain, domain_matches_gallery, find_challenge_metadata,
    find_goal_challenge_by_id, find_story_by_id,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const MAX_SANDBOX_FORMULA_BYTES: usize = 1024;
const MAX_ID_BYTES: usize = 256;

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SerializedAstSandbox {
    #[serde(default)]
    pub is_open: bool,
    #[serde(default)]
    pub formula: String,
}

impl SerializedAstSandbox {
    fn is_default(&self) -> bool {
        !self.is_open && self.formula.is_empty()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum SerializedChallengeHudMode {
    #[default]
    Inactive,
    Story {
        story_id: String,
        #[serde(default)]
        step_index: usize,
    },
    Challenge {
        challenge_id: String,
        #[serde(default)]
        solved: bool,
        #[serde(default)]
        show_hint: bool,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SerializedChallengeHud {
    #[serde(default)]
    pub mode: SerializedChallengeHudMode,
    #[serde(default)]
    pub sandbox: SerializedAstSandbox,
}

impl SerializedChallengeHud {
    fn is_default(&self) -> bool {
        matches!(self.mode, SerializedChallengeHudMode::Inactive) && self.sandbox.is_default()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SerializedToolAtlasState {
    #[serde(default, skip_serializing_if = "is_false")]
    pub visible: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub selected_pair_idx: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SerializedAtlasHost {
    #[serde(default, skip_serializing_if = "is_false")]
    pub visible: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub selected_pair_idx: usize,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_tool: BTreeMap<String, SerializedToolAtlasState>,
}

impl SerializedAtlasHost {
    fn is_default(&self) -> bool {
        !self.visible && self.selected_pair_idx == 0 && self.per_tool.is_empty()
    }
}

pub(super) struct FrameworkExtrasCapture {
    pub active_challenge: Option<&'static str>,
    pub challenge_was_passed: bool,
    pub challenge_hud: Option<SerializedChallengeHud>,
    pub atlas_host: Option<SerializedAtlasHost>,
}

pub(super) fn capture_framework_extras(fw: &SimulationFramework) -> FrameworkExtrasCapture {
    let hud_mode = match &fw.challenge.challenge_hud.mode {
        ChallengeHudMode::Inactive => SerializedChallengeHudMode::Inactive,
        ChallengeHudMode::Story {
            story, step_index, ..
        } => SerializedChallengeHudMode::Story {
            story_id: story.id.to_string(),
            step_index: *step_index,
        },
        ChallengeHudMode::Challenge {
            challenge,
            solved,
            show_hint,
            ..
        } => SerializedChallengeHudMode::Challenge {
            challenge_id: challenge.id.to_string(),
            solved: *solved,
            show_hint: *show_hint,
        },
    };
    let hud = SerializedChallengeHud {
        mode: hud_mode,
        sandbox: SerializedAstSandbox {
            is_open: fw.challenge.challenge_hud.sandbox.is_open,
            formula: fw.challenge.challenge_hud.sandbox.formula.clone(),
        },
    };
    let per_tool = fw
        .session
        .atlas_host
        .snapshot_per_tool()
        .into_iter()
        .map(|(k, v)| {
            (
                k,
                SerializedToolAtlasState {
                    visible: v.visible,
                    selected_pair_idx: v.selected_pair_idx,
                },
            )
        })
        .collect();
    let atlas = SerializedAtlasHost {
        visible: fw.session.atlas_host.is_visible(),
        selected_pair_idx: fw.session.atlas_host.selected_pair_index(),
        per_tool,
    };
    FrameworkExtrasCapture {
        active_challenge: fw.challenge.active_challenge.map(|m| m.id),
        challenge_was_passed: fw.challenge.challenge_was_passed,
        challenge_hud: (!hud.is_default()).then_some(hud),
        atlas_host: (!atlas.is_default()).then_some(atlas),
    }
}

pub(super) fn restore_framework_extras(
    fw: &mut SimulationFramework,
    active_challenge: Option<&str>,
    challenge_was_passed: bool,
    challenge_hud: Option<SerializedChallengeHud>,
    atlas_host: Option<SerializedAtlasHost>,
) {
    restore_inverse_challenge(fw, active_challenge, challenge_was_passed);
    restore_challenge_hud(fw, challenge_hud.unwrap_or_default());
    restore_atlas_host(fw, atlas_host.unwrap_or_default());
}

fn restore_inverse_challenge(
    fw: &mut SimulationFramework,
    active_challenge: Option<&str>,
    challenge_was_passed: bool,
) {
    let Some(id) = active_challenge.filter(|s| !s.is_empty() && s.len() <= MAX_ID_BYTES) else {
        fw.challenge.active_challenge = None;
        fw.challenge.challenge_was_passed = false;
        if let Some(tool) = &mut fw.active_tool {
            if tool.active_challenge_id().is_some() {
                let _ = tool.apply_challenge(None);
            }
        }
        return;
    };
    let Some(meta) = find_challenge_metadata(id) else {
        fw.challenge.active_challenge = None;
        fw.challenge.challenge_was_passed = false;
        return;
    };
    if !challenge_matches_domain(meta, &fw.domain) {
        fw.challenge.active_challenge = None;
        fw.challenge.challenge_was_passed = false;
        return;
    }
    if let Some(tool) = &mut fw.active_tool {
        let clamped = tool
            .save_state()
            .filter(|raw| ToolStateBounds::SESSION.validate_json(raw).is_ok())
            .and_then(|raw| meta.clamp_state_json(&raw).ok());
        if let Some(clamped_json) = clamped {
            let _ = tool.try_load_state(&clamped_json);
        }
        if tool.apply_challenge(Some(meta.id)).is_ok() {
            fw.challenge.active_challenge = Some(meta);
            fw.challenge.challenge_was_passed =
                challenge_was_passed || tool.evaluate_challenge().is_some_and(|eval| eval.passed);
        }
    }
}

fn restore_challenge_hud_mode(
    domain: &str,
    mode: SerializedChallengeHudMode,
    url_state: Option<String>,
) -> ChallengeHudMode {
    match mode {
        SerializedChallengeHudMode::Inactive => ChallengeHudMode::Inactive,
        SerializedChallengeHudMode::Story {
            story_id,
            step_index,
        } if story_id.len() <= MAX_ID_BYTES => find_story_by_id(&story_id, Some(domain))
            .or_else(|| find_story_by_id(&story_id, None))
            .filter(|s| domain_matches_gallery(s.domain, domain))
            .map_or(ChallengeHudMode::Inactive, |story| {
                ChallengeHudMode::Story {
                    story,
                    step_index: step_index.min(story.steps.len().saturating_sub(1)),
                    step_state: url_state,
                }
            }),
        SerializedChallengeHudMode::Challenge {
            challenge_id,
            solved,
            show_hint,
        } if challenge_id.len() <= MAX_ID_BYTES => {
            find_goal_challenge_by_id(&challenge_id, Some(domain))
                .or_else(|| find_goal_challenge_by_id(&challenge_id, None))
                .filter(|g| domain_matches_gallery(g.domain, domain))
                .map_or(ChallengeHudMode::Inactive, |goal| {
                    let compiled = CompiledGoalPredicate::compile(goal.predicate_expr);
                    ChallengeHudMode::Challenge {
                        challenge: goal,
                        compiled: compiled.map_err(String::from),
                        initial_state: url_state,
                        currently_satisfied: solved,
                        solved,
                        show_hint,
                    }
                })
        }
        _ => ChallengeHudMode::Inactive,
    }
}

fn restore_challenge_hud(fw: &mut SimulationFramework, hud: SerializedChallengeHud) {
    if hud.is_default() {
        super::story_hud::clear_challenge_hud(fw);
        fw.challenge.challenge_hud.sandbox = AstSandboxState::default();
        return;
    }
    let url_state = fw.active_tool.as_ref().and_then(|t| t.export_url_state());
    fw.challenge.challenge_hud.mode = restore_challenge_hud_mode(&fw.domain, hud.mode, url_state);

    if hud.sandbox.formula.is_empty() {
        fw.challenge.challenge_hud.sandbox = AstSandboxState::default();
    } else if hud.sandbox.formula.len() <= MAX_SANDBOX_FORMULA_BYTES {
        fw.challenge
            .challenge_hud
            .sandbox
            .set_formula(&hud.sandbox.formula);
    }
    fw.challenge.challenge_hud.sandbox.is_open = hud.sandbox.is_open;
    super::story_hud::resync_active_hud_callouts(fw);
    let _ = super::story_hud::evaluate_challenge_predicates(fw, None);
}

fn restore_atlas_host(fw: &mut SimulationFramework, atlas: SerializedAtlasHost) {
    let per_tool: BTreeMap<String, ToolAtlasState> = atlas
        .per_tool
        .into_iter()
        .take(MAX_SESSION_TOOL_ENTRIES)
        .filter(|(k, v)| {
            !k.is_empty() && k.len() <= MAX_ID_BYTES && (v.visible || v.selected_pair_idx > 0)
        })
        .map(|(k, v)| {
            (
                k,
                ToolAtlasState {
                    visible: v.visible,
                    selected_pair_idx: v.selected_pair_idx,
                },
            )
        })
        .collect();
    let active_state = fw
        .active_tool
        .as_deref()
        .and_then(|t| per_tool.get(t.name()).copied())
        .unwrap_or(ToolAtlasState {
            visible: atlas.visible,
            selected_pair_idx: atlas.selected_pair_idx,
        });
    fw.session.atlas_host.restore_per_tool_states(per_tool);
    fw.session.atlas_host.set_visible(active_state.visible);
    if let Some(tool) = fw.active_tool.as_deref() {
        if active_state.visible
            || active_state.selected_pair_idx > 0
            || fw.session.atlas_host.controller().is_some()
        {
            if let Some(ctrl) = fw.session.atlas_host.ensure_controller_for(tool) {
                ctrl.select_axis_pair_index(active_state.selected_pair_idx);
            }
        }
    }
}
