#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{AccessibleHoverText, InputMode, SimulationFramework};
use crate::app::session::shortcuts::{
    is_workspace_history_active, read_workspace_history_bridge, request_workspace_redo,
    request_workspace_undo,
};
use crate::framework::InteractiveToolExt;
use eframe::egui;
use std::hash::{Hash, Hasher};

fn sync_history_button_min_size(ctx: &egui::Context) -> egui::Vec2 {
    let (saw_touch, saw_mouse_move) = ctx.input(|i| {
        let touch = i.any_touches()
            || i.multi_touch().is_some()
            || i.events
                .iter()
                .any(|e| matches!(e, egui::Event::Touch { .. }));
        (touch, !touch && i.pointer.is_moving())
    });
    if saw_touch {
        ctx.data_mut(|d| {
            d.insert_temp(egui::Id::unique("INPUT_MODE"), InputMode::Touch);
            d.insert_temp(egui::Id::unique("INPUT_MODE_TOUCH"), true);
        });
    } else if saw_mouse_move {
        ctx.data_mut(|d| {
            d.insert_temp(egui::Id::unique("INPUT_MODE"), InputMode::Mouse);
            d.insert_temp(egui::Id::unique("INPUT_MODE_TOUCH"), false);
        });
    }
    let touch_mode = ctx.data(|d| {
        d.get_temp::<InputMode>(egui::Id::unique("INPUT_MODE")) == Some(InputMode::Touch)
            || d.get_temp::<bool>(egui::Id::unique("INPUT_MODE_TOUCH"))
                .unwrap_or(false)
    });
    if touch_mode {
        egui::vec2(44.0, 44.0)
    } else {
        egui::vec2(24.0, 24.0)
    }
}

/// Renders accessible workspace `Undo` and `Redo` toolbar buttons synchronized with
/// [`crate::app::session::shortcuts::WorkspaceHistoryBridge`].
pub fn render_workspace_history_buttons(ui: &mut egui::Ui) {
    let ctx = ui.ctx();
    let min_size = sync_history_button_min_size(ctx);
    let active = is_workspace_history_active(ctx);
    let bridge = read_workspace_history_bridge(ctx);

    let undo_text = match (active && bridge.can_undo, bridge.undo_label.as_deref()) {
        (true, Some(label)) if !label.is_empty() => format!("↩ Undo: {label}"),
        _ => "↩ Undo".to_string(),
    };
    let undo_btn = egui::Button::new(undo_text).min_size(min_size);
    if ui
        .add_enabled(active && bridge.can_undo, undo_btn)
        .accessible_hover_text("Undo the last workspace change (Ctrl+Z / Cmd+Z)")
        .clicked()
    {
        request_workspace_undo(ui.ctx());
    }

    let redo_text = match (active && bridge.can_redo, bridge.redo_label.as_deref()) {
        (true, Some(label)) if !label.is_empty() => format!("↪ Redo: {label}"),
        _ => "↪ Redo".to_string(),
    };
    let redo_btn = egui::Button::new(redo_text).min_size(min_size);
    if ui
        .add_enabled(active && bridge.can_redo, redo_btn)
        .accessible_hover_text("Redo the last undone workspace change (Ctrl+Y / Cmd+Shift+Z)")
        .clicked()
    {
        request_workspace_redo(ui.ctx());
    }

    if active {
        if let Some(status) = bridge.restored_status.as_deref() {
            render_restored_status_chip(ui, status);
        }
    }
}

fn render_restored_status_chip(ui: &mut egui::Ui, status: &str) {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    egui::Frame::NONE
        .fill(palette.success.gamma_multiply(0.14))
        .stroke(egui::Stroke::new(
            1.0_f32,
            palette.success.gamma_multiply(0.45),
        ))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (rect, _) = ui.allocate_exact_size(egui::vec2(6.0, 6.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(rect.center(), 3.0, palette.success);
                ui.label(egui::RichText::new(status).small().color(palette.success));
            });
        });
}

pub(in crate::framework) fn render_starter_gallery_toggle(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
) {
    if ui
        .button("🎨 Starter Gallery")
        .accessible_hover_text("Toggle starter template gallery overlay")
        .clicked()
    {
        fw.show_starter_gallery = !fw.show_starter_gallery;
        ctx.data_mut(|d| {
            d.insert_temp(
                egui::Id::unique("SHOW_STARTER_GALLERY"),
                fw.show_starter_gallery,
            );
        });
    }
}

pub(in crate::framework) fn render_theory_portal_toggle(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
) {
    let btn = ui
        .button("📖 Theory")
        .accessible_hover_text("Toggle Theory Context Portal");
    super::overlay_sync::record_default_theory_portal_toggle(ctx, btn.id);
    if btn.clicked() {
        fw.show_theory_portal = !fw.show_theory_portal;
        super::overlay_sync::record_theory_portal_toggle(ctx, btn.id, fw.show_theory_portal);
    }
}

/// Computes a deterministic O(1) revision token for this framework's persisted state.
pub(in crate::framework) fn state_revision(fw: &SimulationFramework) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hash_history_fields(fw, &mut hasher);
    fw.show_theory_portal.hash(&mut hasher);
    fw.show_starter_gallery.hash(&mut hasher);
    hasher.finish().max(1)
}

/// Computes a deterministic O(1) revision token excluding transient overlay chrome.
pub(in crate::framework) fn history_revision(fw: &SimulationFramework) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hash_history_fields(fw, &mut hasher);
    hasher.finish().max(1)
}

pub(in crate::framework) fn hash_history_fields(
    fw: &SimulationFramework,
    hasher: &mut impl Hasher,
) {
    fw.url_sync.rev_cache.framework_revision.hash(hasher);
    fw.session.selected_tool_index.hash(hasher);
    fw.persistence.saved_tool_states.len().hash(hasher);
    crate::framework::plot_persistence::hash_saved_plot_states(fw, hasher);
    fw.challenge.active_challenge.map(|m| m.id).hash(hasher);
    fw.challenge.challenge_was_passed.hash(hasher);
    match &fw.challenge.challenge_hud.mode {
        super::story_hud::ChallengeHudMode::Inactive => 0_u8.hash(hasher),
        super::story_hud::ChallengeHudMode::Story {
            story, step_index, ..
        } => {
            (1_u8, story.id, step_index).hash(hasher);
        }
        super::story_hud::ChallengeHudMode::Challenge {
            challenge,
            solved,
            show_hint,
            ..
        } => {
            (2_u8, challenge.id, solved, show_hint).hash(hasher);
        }
    }
    fw.challenge.challenge_hud.sandbox.is_open.hash(hasher);
    fw.challenge.challenge_hud.sandbox.formula.hash(hasher);
    fw.session.atlas_host.hash_state(hasher);
    if let Some(tool) = &fw.active_tool {
        tool.name().hash(hasher);
        let tool_rev = tool.state_revision();
        if tool_rev > 0 {
            1_u8.hash(hasher);
            tool_rev.hash(hasher);
        } else {
            0_u8.hash(hasher);
            fw.url_sync.rev_cache.untracked_tool_revision.hash(hasher);
        }
    }
}

/// Restores live `show_theory_portal` and `show_starter_gallery` flags without disturbing tool state.
pub(in crate::framework) fn restore_overlay_chrome(
    fw: &mut SimulationFramework,
    portal: bool,
    gallery: bool,
) {
    fw.show_theory_portal = portal;
    fw.show_starter_gallery = gallery;
    fw.url_sync.sync_state.theory_portal = Some(portal);
    fw.url_sync.sync_state.starter_gallery = Some(gallery);
}
