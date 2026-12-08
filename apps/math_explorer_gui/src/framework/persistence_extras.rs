//! Serializable snapshots and bounded restore helpers for [`SimulationFramework`] challenges,
//! Guided Story / AST Challenge HUD, AST sandbox, and 2D parameter atlas host state.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::story_hud::{ChallengeHudMode, CompiledGoalPredicate};
use super::SimulationFramework;
use crate::starter_gallery::{
    challenge_matches_domain, domain_matches_gallery, find_challenge_metadata,
    find_goal_challenge_by_id, find_story_by_id,
};
use serde::{Deserialize, Serialize};

const MAX_SANDBOX_FORMULA_BYTES: usize = 1024;
const MAX_ID_BYTES: usize = 256;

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

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SerializedAtlasHost {
    #[serde(default)]
    pub visible: bool,
    #[serde(default)]
    pub selected_pair_idx: usize,
}

impl SerializedAtlasHost {
    fn is_default(&self) -> bool {
        !self.visible && self.selected_pair_idx == 0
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
    let atlas = SerializedAtlasHost {
        visible: fw.session.atlas_host.is_visible(),
        selected_pair_idx: fw
            .session
            .atlas_host
            .controller()
            .map_or(0, |c| c.selected_pair_index()),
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
    if let Some(hud) = challenge_hud {
        restore_challenge_hud(fw, hud);
    }
    if let Some(atlas) = atlas_host {
        restore_atlas_host(fw, atlas);
    }
}

fn restore_inverse_challenge(
    fw: &mut SimulationFramework,
    active_challenge: Option<&str>,
    challenge_was_passed: bool,
) {
    let Some(id) = active_challenge.filter(|s| !s.is_empty() && s.len() <= MAX_ID_BYTES) else {
        fw.challenge.active_challenge = None;
        fw.challenge.challenge_was_passed = false;
        return;
    };
    let Some(meta) = find_challenge_metadata(id) else {
        return;
    };
    if !challenge_matches_domain(meta, &fw.domain) {
        return;
    }
    if let Some(tool) = &mut fw.active_tool {
        if tool.apply_challenge(Some(meta.id)).is_ok() {
            fw.challenge.active_challenge = Some(meta);
            fw.challenge.challenge_was_passed =
                challenge_was_passed || tool.evaluate_challenge().is_some_and(|eval| eval.passed);
        }
    }
}

fn restore_challenge_hud(fw: &mut SimulationFramework, hud: SerializedChallengeHud) {
    let url_state = fw.active_tool.as_ref().and_then(|t| t.export_url_state());
    match hud.mode {
        SerializedChallengeHudMode::Inactive => {
            fw.challenge.challenge_hud.mode = ChallengeHudMode::Inactive;
        }
        SerializedChallengeHudMode::Story {
            story_id,
            step_index,
        } if story_id.len() <= MAX_ID_BYTES => {
            if let Some(story) = find_story_by_id(&story_id, Some(&fw.domain))
                .or_else(|| find_story_by_id(&story_id, None))
                .filter(|s| domain_matches_gallery(s.domain, &fw.domain))
            {
                let clamped = step_index.min(story.steps.len().saturating_sub(1));
                fw.challenge.challenge_hud.mode = ChallengeHudMode::Story {
                    story,
                    step_index: clamped,
                    step_state: url_state,
                };
            }
        }
        SerializedChallengeHudMode::Challenge {
            challenge_id,
            solved,
            show_hint,
        } if challenge_id.len() <= MAX_ID_BYTES => {
            if let Some(goal) = find_goal_challenge_by_id(&challenge_id, Some(&fw.domain))
                .or_else(|| find_goal_challenge_by_id(&challenge_id, None))
                .filter(|g| domain_matches_gallery(g.domain, &fw.domain))
            {
                let compiled = CompiledGoalPredicate::compile(goal.predicate_expr);
                fw.challenge.challenge_hud.mode = ChallengeHudMode::Challenge {
                    challenge: goal,
                    compiled,
                    initial_state: url_state,
                    currently_satisfied: solved,
                    solved,
                    show_hint,
                };
            }
        }
        _ => {}
    }

    if hud.sandbox.formula.len() <= MAX_SANDBOX_FORMULA_BYTES && !hud.sandbox.formula.is_empty() {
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
    fw.session.atlas_host.set_visible(atlas.visible);
    if atlas.visible || atlas.selected_pair_idx > 0 {
        if let Some(tool) = fw.active_tool.as_deref() {
            if let Some(ctrl) = fw.session.atlas_host.ensure_controller_for(tool) {
                ctrl.select_axis_pair_index(atlas.selected_pair_idx);
            }
        }
    }
}
