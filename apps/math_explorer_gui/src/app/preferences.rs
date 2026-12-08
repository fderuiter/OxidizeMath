#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use eframe::egui;

const CHARACTER_SHORTCUTS_ENABLED_KEY: &str = "OXIDIZE_CHARACTER_SHORTCUTS_ENABLED";
const REDUCED_MOTION_ACTIVE_KEY: &str = "OXIDIZE_REDUCED_MOTION_ACTIVE";

/// User preference controlling automatic simulation playback and continuous UI animations.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MotionPreference {
    /// Follow the operating system or browser `prefers-reduced-motion` setting.
    #[default]
    System,
    /// Start continuous visualizations paused and halt automatic slider sweeps.
    Reduced,
    /// Allow full simulation autoplay and animated slider sweeps.
    Full,
}

impl MotionPreference {
    /// All selectable motion preference modes in display order.
    pub const ALL: [Self; 3] = [Self::System, Self::Reduced, Self::Full];

    /// Returns the human-readable display label for this motion preference.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::System => "System",
            Self::Reduced => "Reduced",
            Self::Full => "Full",
        }
    }

    /// Resolves whether reduced motion is effectively active given the OS/browser query.
    #[inline]
    #[must_use]
    pub const fn is_reduced(self, system_prefers_reduced_motion: bool) -> bool {
        match self {
            Self::System => system_prefers_reduced_motion,
            Self::Reduced => true,
            Self::Full => false,
        }
    }
}

/// Publishes effective character-shortcut and reduced-motion flags into `egui::Context` for this frame.
pub fn publish_input_and_motion_preferences(
    ctx: &egui::Context,
    character_shortcuts_enabled: bool,
    motion_preference: MotionPreference,
) {
    let reduced_motion = motion_preference.is_reduced(super::theme::query_prefers_reduced_motion());
    ctx.data_mut(|d| {
        d.insert_temp(
            egui::Id::new(CHARACTER_SHORTCUTS_ENABLED_KEY),
            character_shortcuts_enabled,
        );
        d.insert_temp(egui::Id::new(REDUCED_MOTION_ACTIVE_KEY), reduced_motion);
    });
}

/// Returns whether unfocused single-character keyboard shortcuts are currently enabled.
#[must_use]
pub fn are_character_shortcuts_enabled(ctx: &egui::Context) -> bool {
    ctx.data(|d| {
        d.get_temp::<bool>(egui::Id::new(CHARACTER_SHORTCUTS_ENABLED_KEY))
            .unwrap_or(true)
    })
}

/// Returns whether reduced motion is effectively active for the current frame.
#[must_use]
pub fn is_reduced_motion_active(ctx: &egui::Context) -> bool {
    ctx.data(|d| {
        d.get_temp::<bool>(egui::Id::new(REDUCED_MOTION_ACTIVE_KEY))
            .unwrap_or(false)
    })
}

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
