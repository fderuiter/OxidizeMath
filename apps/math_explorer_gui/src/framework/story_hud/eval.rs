#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{evaluate_challenge_predicates, ChallengeHudMode};
use crate::framework::SimulationFramework;
use eframe::egui;

pub(in crate::framework) fn eval_sandbox_with_observables(
    fw: &mut SimulationFramework,
    observables: &[(&'static str, f64)],
    ctx: Option<&egui::Context>,
) {
    let eval_res = match &fw.challenge.challenge_hud.sandbox.compiled {
        Ok(pred) => {
            pred.eval_observables(observables, &mut fw.challenge.challenge_hud.vars_scratch)
        }
        Err(err) => Err(err.clone()),
    };
    let now_true = matches!(eval_res, Ok(true));
    if now_true && !fw.challenge.challenge_hud.sandbox.announced_satisfied {
        if let Some(egui_ctx) = ctx {
            let msg = format!(
                "Sandbox AST goal satisfied: {}",
                fw.challenge.challenge_hud.sandbox.formula
            );
            crate::accessibility::announce_live_status(egui_ctx, msg);
            fw.challenge.challenge_hud.sandbox.announced_satisfied = true;
        }
    } else if !now_true {
        fw.challenge.challenge_hud.sandbox.announced_satisfied = false;
    }
    fw.challenge.challenge_hud.sandbox.last_eval = eval_res;
}

/// Dispatches polite ARIA live announcements for newly entered story steps or solved AST challenges.
pub(in crate::framework) fn flush_hud_announcements(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
) {
    if let ChallengeHudMode::Story {
        story, step_index, ..
    } = fw.challenge.challenge_hud.mode
    {
        if fw.challenge.challenge_hud.last_announced_story != Some((story.id, step_index)) {
            if let Some(step) = story.steps.get(step_index) {
                let msg = format!(
                    "Guided story {}, step {} of {}: {}. {}",
                    story.title,
                    step_index + 1,
                    story.steps.len(),
                    step.title,
                    step.narrative
                );
                crate::accessibility::announce_live_status(ctx, msg);
                fw.challenge.challenge_hud.last_announced_story = Some((story.id, step_index));
            }
        }
    }
    let _ = evaluate_challenge_predicates(fw, Some(ctx));
}
