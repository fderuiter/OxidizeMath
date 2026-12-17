//! Top-banner UI rendering for guided stories, playable AST challenges, and custom AST sandbox.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::ChallengeHudMode;
use crate::accessibility::AccessibleHoverText;
use crate::framework::InteractiveToolExt;
use crate::framework::{scoped_panel_id, SimulationFramework};
use crate::starter_gallery::{GoalChallengeMetadata, PresetStoryMetadata};
use eframe::egui;

enum HudBannerAction {
    None,
    StepStory(usize),
    ToggleHint,
    ResetChallenge,
    ToggleSandbox,
    CloseHud,
}

pub(in crate::framework) fn render_challenge_hud_panel(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    id_source: &str,
) {
    if matches!(fw.challenge.challenge_hud.mode, ChallengeHudMode::Inactive)
        && !fw.challenge.challenge_hud.sandbox.is_open
    {
        return;
    }
    crate::framework::story_hud::flush_hud_announcements(fw, ctx);
    let observables = fw
        .active_tool
        .as_ref()
        .map(|t| t.observables())
        .unwrap_or_default();
    let panel_id = scoped_panel_id(ui, format!("{id_source}_challenge_hud_banner"));
    let mut action = HudBannerAction::None;
    egui::TopBottomPanel::top(panel_id).show_inside(ui, |ui| {
        action = match &fw.challenge.challenge_hud.mode {
            ChallengeHudMode::Story {
                story, step_index, ..
            } => draw_story_banner(ui, story, *step_index, &observables),
            ChallengeHudMode::Challenge {
                challenge,
                solved,
                currently_satisfied,
                show_hint,
                ..
            } => draw_challenge_banner(
                ui,
                challenge,
                (
                    *solved,
                    *currently_satisfied,
                    *show_hint,
                    fw.recovery.is_diverged,
                ),
                &observables,
            ),
            ChallengeHudMode::Inactive => HudBannerAction::None,
        };
        if fw.challenge.challenge_hud.sandbox.is_open {
            ui.separator();
            draw_sandbox_row(fw, ui, &observables);
        }
    });
    apply_hud_banner_action(fw, ctx, action);
}

pub(in crate::framework) fn draw_sandbox_row(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    observables: &[(&'static str, f64)],
) {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    let mut edited = false;
    ui.horizontal_wrapped(|ui| {
        ui.strong("🧪 AST Sandbox:");
        edited = ui
            .add(
                egui::TextEdit::singleline(&mut fw.challenge.challenge_hud.sandbox.formula)
                    .hint_text("e.g. expected_growth_rate < 0 && stake_multiplier > 2")
                    .desired_width(280.0),
            )
            .changed();
        match &fw.challenge.challenge_hud.sandbox.last_eval {
            Ok(true) => ui.colored_label(palette.success, "✅ Predicate TRUE"),
            Ok(false) => ui.colored_label(ui.visuals().weak_text_color(), "⏳ Predicate FALSE"),
            Err(err) => ui.colored_label(palette.error, format!("⚠️ {err}")),
        };
    });
    if edited {
        let next = fw.challenge.challenge_hud.sandbox.formula.clone();
        fw.challenge.challenge_hud.sandbox.set_formula(&next);
        fw.bump_framework_revision();
        crate::framework::story_hud::eval_sandbox_with_observables(
            fw,
            observables,
            Some(&ui.ctx().clone()),
        );
    }
}

fn apply_hud_banner_action(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
    action: HudBannerAction,
) {
    match action {
        HudBannerAction::None => {}
        HudBannerAction::StepStory(idx) => {
            let _ = crate::framework::story_hud::step_story(fw, idx);
            crate::framework::story_hud::flush_hud_announcements(fw, ctx);
            ctx.request_repaint();
        }
        HudBannerAction::ToggleHint => {
            if let ChallengeHudMode::Challenge {
                ref mut show_hint, ..
            } = fw.challenge.challenge_hud.mode
            {
                *show_hint = !*show_hint;
                fw.bump_framework_revision();
            }
        }
        HudBannerAction::ResetChallenge => {
            let _ = crate::framework::story_hud::reset_active_challenge(fw);
            ctx.request_repaint();
        }
        HudBannerAction::ToggleSandbox => {
            fw.challenge.challenge_hud.sandbox.is_open =
                !fw.challenge.challenge_hud.sandbox.is_open;
            fw.bump_framework_revision();
        }
        HudBannerAction::CloseHud => {
            crate::framework::story_hud::clear_challenge_hud(fw);
            ctx.request_repaint();
        }
    }
}

fn draw_story_banner(
    ui: &mut egui::Ui,
    story: &'static PresetStoryMetadata,
    step_index: usize,
    observables: &[(&'static str, f64)],
) -> HudBannerAction {
    let mut action = HudBannerAction::None;
    let total = story.steps.len();
    let Some(step) = story.steps.get(step_index) else {
        return action;
    };
    ui.horizontal_wrapped(|ui| {
        let heading_job = plot_workbench::parse_prose_with_inline_math(
            &format!(
                "{} {} — Step {}/{total}: {}",
                story.icon,
                story.title,
                step_index + 1,
                step.title
            ),
            egui::TextStyle::Body,
            ui,
            ui.visuals().strong_text_color(),
        );
        ui.label(heading_job);
        if ui
            .add_enabled(step_index > 0, egui::Button::new("◀ Prev"))
            .accessible_hover_text("Previous story step")
            .clicked()
        {
            action = HudBannerAction::StepStory(step_index.saturating_sub(1));
        }
        if ui
            .add_enabled(step_index + 1 < total, egui::Button::new("Next ▶"))
            .accessible_hover_text("Next story step")
            .clicked()
        {
            action = HudBannerAction::StepStory(step_index + 1);
        }
        if ui
            .button("🧪 Sandbox")
            .accessible_hover_text("Toggle custom AST sandbox")
            .clicked()
        {
            action = HudBannerAction::ToggleSandbox;
        }
        if ui
            .button("✖ Exit Story")
            .accessible_hover_text("Close story banner")
            .clicked()
        {
            action = HudBannerAction::CloseHud;
        }
    });
    let narrative_job = plot_workbench::parse_prose_with_inline_math(
        step.narrative,
        egui::TextStyle::Body,
        ui,
        ui.visuals().text_color(),
    );
    ui.add(egui::Label::new(narrative_job).wrap());
    draw_observable_strip(ui, observables, step.focus_observables);
    action
}

fn draw_challenge_banner(
    ui: &mut egui::Ui,
    challenge: &'static GoalChallengeMetadata,
    flags: (bool, bool, bool, bool),
    observables: &[(&'static str, f64)],
) -> HudBannerAction {
    let (solved, currently_satisfied, show_hint, is_diverged) = flags;
    let mut action = HudBannerAction::None;
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    ui.horizontal_wrapped(|ui| {
        let title_job = plot_workbench::parse_prose_with_inline_math(
            &format!("{} Challenge: {}", challenge.icon, challenge.title),
            egui::TextStyle::Body,
            ui,
            ui.visuals().strong_text_color(),
        );
        ui.label(title_job);
        let (color, badge) = if is_diverged {
            (palette.warning, "⏸ Paused (solver diverged)")
        } else if solved && currently_satisfied {
            (palette.success, "✅ Solved!")
        } else if solved {
            (palette.success, "✅ Solved (goal explored)")
        } else {
            (palette.accent, "🎯 In Progress")
        };
        ui.colored_label(color, badge);
        if ui.button("💡 Hint").clicked() {
            action = HudBannerAction::ToggleHint;
        }
        if ui.button("↻ Reset Challenge").clicked() {
            action = HudBannerAction::ResetChallenge;
        }
        if ui.button("🧪 Sandbox").clicked() {
            action = HudBannerAction::ToggleSandbox;
        }
        if ui.button("✖ Exit Challenge").clicked() {
            action = HudBannerAction::CloseHud;
        }
    });
    let summary_job = plot_workbench::parse_prose_with_inline_math(
        challenge.goal_summary,
        egui::TextStyle::Body,
        ui,
        ui.visuals().text_color(),
    );
    ui.add(egui::Label::new(summary_job).wrap());
    ui.small(format!("Target AST: {}", challenge.predicate_expr));
    if show_hint {
        let hint_job = plot_workbench::parse_prose_with_inline_math(
            &format!("Hint: {}", challenge.hint),
            egui::TextStyle::Body,
            ui,
            palette.accent,
        );
        ui.add(egui::Label::new(hint_job).wrap());
    }
    draw_observable_strip(ui, observables, challenge.focus_observables);
    action
}

fn draw_observable_strip(
    ui: &mut egui::Ui,
    observables: &[(&'static str, f64)],
    focus: &[&'static str],
) {
    let mut chips: Vec<(&'static str, f64)> = focus
        .iter()
        .filter_map(|&wanted| observables.iter().copied().find(|(k, _)| *k == wanted))
        .collect();
    if chips.is_empty() {
        chips.extend(observables.iter().copied().take(4));
    }
    if chips.is_empty() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.small("Live Observables:");
        for (name, val) in chips {
            let text = if val.abs() >= 100.0 || val == 0.0 {
                format!("{name} = {val:.2}")
            } else {
                format!("{name} = {val:.4}")
            };
            ui.code(text);
        }
    });
}

/// Dispatches polite ARIA live announcements for newly entered story steps or solved AST challenges.
pub(in crate::framework) fn flush_hud_announcements(
    fw: &mut super::SimulationFramework,
    ctx: &eframe::egui::Context,
) {
    let hud = &mut fw.challenge.challenge_hud;
    if let super::ChallengeHudMode::Story {
        story, step_index, ..
    } = hud.mode
    {
        let key = Some((story.id, step_index));
        if let Some(step) = (hud.last_announced_story != key)
            .then(|| story.steps.get(step_index))
            .flatten()
        {
            let msg = plot_workbench::format_math_for_speech(&format!(
                "Guided story {}, step {} of {}: {}. {}",
                story.title,
                step_index + 1,
                story.steps.len(),
                step.title,
                step.narrative
            ));
            crate::accessibility::announce_live_status(ctx, msg);
            hud.last_announced_story = key;
        }
    }
    let _ = super::evaluate_challenge_predicates(fw, Some(ctx));
}
