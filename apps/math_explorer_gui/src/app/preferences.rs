#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub use gui_framework::app::preferences::*;

use eframe::egui;

impl super::MathExplorerApp {
    /// Updates the character-key shortcut preference, publishes it to `ctx`, and announces the change.
    pub fn set_character_shortcuts_enabled(&mut self, ctx: &egui::Context, enabled: bool) {
        if self.character_shortcuts_enabled != enabled {
            self.character_shortcuts_enabled = enabled;
            publish_input_and_motion_preferences(
                ctx,
                self.character_shortcuts_enabled,
                self.motion_preference,
            );
            let msg = if enabled {
                "Character shortcuts enabled"
            } else {
                "Character shortcuts disabled"
            };
            crate::accessibility::announce_live_status(ctx, msg);
        }
    }

    /// Updates the motion preference, publishes effective reduced motion to `ctx`, and announces the change.
    pub fn set_motion_preference(&mut self, ctx: &egui::Context, preference: MotionPreference) {
        if self.motion_preference != preference {
            self.motion_preference = preference;
            publish_input_and_motion_preferences(
                ctx,
                self.character_shortcuts_enabled,
                self.motion_preference,
            );
            crate::accessibility::announce_live_status(
                ctx,
                format!("Motion preference set to {}", preference.name()),
            );
        }
    }
}

/// Renders the Character Shortcuts toggle and 3-way Motion segmented selector in the help modal header.
pub(super) fn render_help_preferences_bar(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    character_shortcuts_enabled: &mut bool,
    motion_preference: &mut MotionPreference,
) {
    let mut next_shortcuts = *character_shortcuts_enabled;
    let mut next_motion = *motion_preference;
    ui.group(|ui| {
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut next_shortcuts,
                "Character Shortcuts (?, ., ,, [, Space)",
            );
            ui.add_space(8.0);
            ui.label("Motion:");
            for pref in MotionPreference::ALL {
                if ui
                    .selectable_label(next_motion == pref, pref.name())
                    .clicked()
                {
                    next_motion = pref;
                }
            }
        });
    });
    if next_shortcuts != *character_shortcuts_enabled {
        *character_shortcuts_enabled = next_shortcuts;
        publish_input_and_motion_preferences(ctx, next_shortcuts, *motion_preference);
        let msg = if next_shortcuts {
            "Character shortcuts enabled"
        } else {
            "Character shortcuts disabled"
        };
        crate::accessibility::announce_live_status(ctx, msg);
    }
    if next_motion != *motion_preference {
        *motion_preference = next_motion;
        publish_input_and_motion_preferences(ctx, *character_shortcuts_enabled, next_motion);
        crate::accessibility::announce_live_status(
            ctx,
            format!("Motion preference set to {}", next_motion.name()),
        );
    }
}
