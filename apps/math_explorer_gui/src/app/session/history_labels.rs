//! Contextual `Undo` / `Redo` button labels and restored-mode status summaries derived from
//! adjacent [`AppState`] snapshots.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::app::AppState;
use serde::Deserialize;

#[derive(Default, Deserialize)]
struct HudSummary {
    #[serde(default)]
    mode: HudModeSummary,
    #[serde(default)]
    sandbox: SandboxSummary,
}

#[derive(Default, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum HudModeSummary {
    #[default]
    Inactive,
    Story {
        #[serde(default)]
        story_id: String,
        #[serde(default)]
        step_index: usize,
    },
    Challenge {
        #[serde(default)]
        challenge_id: String,
    },
}

#[derive(Default, Deserialize)]
struct SandboxSummary {
    #[serde(default)]
    is_open: bool,
    #[serde(default)]
    formula: String,
}

#[derive(Default, Deserialize)]
struct AtlasSummary {
    #[serde(default)]
    visible: bool,
    #[serde(default)]
    selected_pair_idx: usize,
}

#[derive(Default, Deserialize)]
struct FrameworkSummary {
    #[serde(default)]
    selected_tool_name: Option<String>,
    #[serde(default)]
    active_challenge: Option<String>,
    #[serde(default)]
    challenge_hud: Option<HudSummary>,
    #[serde(default)]
    atlas_host: Option<AtlasSummary>,
}

fn active_framework_summary(state: &AppState) -> Option<FrameworkSummary> {
    let tab_name = state.selected_tab_name.as_deref()?;
    let raw = state.tab_states.get(tab_name)?;
    let cleaned = plot_workbench::export::strip_utf8_bom(raw.as_ref());
    serde_json::from_str::<FrameworkSummary>(cleaned).ok()
}

fn describe_hud_diff(cur: &FrameworkSummary, tgt: &FrameworkSummary) -> Option<&'static str> {
    if cur.active_challenge != tgt.active_challenge {
        return Some(match (&cur.active_challenge, &tgt.active_challenge) {
            (None, Some(_)) => "Exit Challenge",
            (Some(_), None) => "Challenge",
            _ => "Challenge",
        });
    }
    let cur_hud = cur.challenge_hud.as_ref();
    let tgt_hud = tgt.challenge_hud.as_ref();
    let cur_mode = cur_hud.map(|h| &h.mode);
    let tgt_mode = tgt_hud.map(|h| &h.mode);
    match (cur_mode, tgt_mode) {
        (
            Some(HudModeSummary::Story {
                story_id: a,
                step_index: sa,
            }),
            Some(HudModeSummary::Story {
                story_id: b,
                step_index: sb,
            }),
        ) if a != b || sa != sb => return Some("Story Step"),
        (Some(HudModeSummary::Story { .. }), None | Some(HudModeSummary::Inactive)) => {
            return Some("Story");
        }
        (None | Some(HudModeSummary::Inactive), Some(HudModeSummary::Story { .. })) => {
            return Some("Exit Story");
        }
        (
            Some(HudModeSummary::Challenge { challenge_id: a }),
            Some(HudModeSummary::Challenge { challenge_id: b }),
        ) if a != b => return Some("Challenge"),
        (Some(HudModeSummary::Challenge { .. }), None | Some(HudModeSummary::Inactive)) => {
            return Some("Challenge");
        }
        (None | Some(HudModeSummary::Inactive), Some(HudModeSummary::Challenge { .. })) => {
            return Some("Exit Challenge");
        }
        _ => {}
    }
    let cur_sb = cur_hud.map(|h| (&h.sandbox.is_open, h.sandbox.formula.as_str()));
    let tgt_sb = tgt_hud.map(|h| (&h.sandbox.is_open, h.sandbox.formula.as_str()));
    if cur_sb != tgt_sb {
        return Some("AST Sandbox");
    }
    None
}

fn describe_atlas_diff(cur: &FrameworkSummary, tgt: &FrameworkSummary) -> Option<&'static str> {
    let cur_vis = cur.atlas_host.as_ref().is_some_and(|a| a.visible);
    let tgt_vis = tgt.atlas_host.as_ref().is_some_and(|a| a.visible);
    let cur_pair = cur.atlas_host.as_ref().map_or(0, |a| a.selected_pair_idx);
    let tgt_pair = tgt.atlas_host.as_ref().map_or(0, |a| a.selected_pair_idx);
    if cur_vis != tgt_vis {
        Some("2D Atlas")
    } else if cur_pair != tgt_pair {
        Some("Atlas Axes")
    } else {
        None
    }
}

/// Returns a concise contextual label describing the history step from `current` toward `target`.
#[must_use]
pub(crate) fn describe_history_transition(current: &AppState, target: &AppState) -> String {
    if current.selected_tab != target.selected_tab
        || current.selected_tab_name != target.selected_tab_name
    {
        return "Module Switch".to_string();
    }
    if current.viewport_layout != target.viewport_layout
        || current.split_layout_mode != target.split_layout_mode
    {
        return "Layout".to_string();
    }
    if let (Some(cur_fw), Some(tgt_fw)) = (
        active_framework_summary(current),
        active_framework_summary(target),
    ) {
        if let Some(label) = describe_hud_diff(&cur_fw, &tgt_fw) {
            return label.to_string();
        }
        if let Some(label) = describe_atlas_diff(&cur_fw, &tgt_fw) {
            return label.to_string();
        }
        if cur_fw.selected_tool_name != tgt_fw.selected_tool_name {
            return "Tool Switch".to_string();
        }
    }
    "Parameters".to_string()
}

/// Returns a concise restored-mode summary chip string (e.g. `"Restored: Challenge + 2D Atlas"`)
/// for the active modes present in `restored`.
#[must_use]
pub(crate) fn describe_restored_modes(restored: &AppState) -> Option<String> {
    let fw = active_framework_summary(restored)?;
    let mut parts: Vec<&'static str> = Vec::new();
    let has_inverse = fw.active_challenge.is_some();
    let has_goal = fw
        .challenge_hud
        .as_ref()
        .is_some_and(|h| matches!(h.mode, HudModeSummary::Challenge { .. }));
    let has_story = fw
        .challenge_hud
        .as_ref()
        .is_some_and(|h| matches!(h.mode, HudModeSummary::Story { .. }));
    let has_sandbox = fw.challenge_hud.as_ref().is_some_and(|h| h.sandbox.is_open);
    let has_atlas = fw.atlas_host.as_ref().is_some_and(|a| a.visible);

    if has_inverse || has_goal {
        parts.push("Challenge");
    } else if has_story {
        parts.push("Story");
    }
    if has_sandbox {
        parts.push("AST Sandbox");
    }
    if has_atlas {
        parts.push("2D Atlas");
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("Restored: {}", parts.join(" + ")))
    }
}
