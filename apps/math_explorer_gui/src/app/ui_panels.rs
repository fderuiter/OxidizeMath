#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
#[cfg(any(not(target_os = "macos"), test))]
#[path = "ui_viewport_menus.rs"]
mod viewport_menus;

#[cfg(any(not(target_os = "macos"), test))]
use crate::app::ThemeMode;
use crate::app::{MathExplorerApp, MotionPreference};
use eframe::egui;
use federated_registry::{Severity, TelemetryEvent};

/// Renders the Issues & Diagnostics bottom panel in the UI.
#[allow(clippy::too_many_lines)]
pub fn render_issues_panel(
    ctx: &egui::Context,
    diagnostic_events: &mut Vec<TelemetryEvent>,
    show_errors: &mut bool,
    show_warnings: &mut bool,
    show_info: &mut bool,
    show_panel: &mut bool,
) {
    let panel_resp = egui::TopBottomPanel::bottom("issues_panel")
        .resizable(true)
        .min_height(100.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Issues & Diagnostics");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Hide").clicked() {
                        *show_panel = false;
                    }
                    if ui.button("Clear").clicked() {
                        diagnostic_events.clear();
                    }
                    ui.checkbox(show_errors, "Errors/Fatal");
                    ui.checkbox(show_warnings, "Warnings");
                    ui.checkbox(show_info, "Info");
                });
            });
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| {
                if diagnostic_events.is_empty() {
                    ui.label(egui::RichText::new("No issues or diagnostics logged.").italics());
                    return;
                }

                let palette = super::SemanticPalette::from_visuals(ui.visuals());
                let mut visible_count = 0;
                for event in &*diagnostic_events {
                    let show = match event.severity {
                        Severity::Info => *show_info,
                        Severity::Warning => *show_warnings,
                        Severity::Error | Severity::Fatal => *show_errors,
                    };
                    if !show {
                        continue;
                    }
                    visible_count += 1;

                    let color = match event.severity {
                        Severity::Info => palette.info,
                        Severity::Warning => palette.warning,
                        Severity::Error => palette.error,
                        Severity::Fatal => palette.fatal,
                    };

                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "[{} - {}]",
                                    event.source, event.severity
                                ))
                                .color(color)
                                .strong(),
                            );
                            if let Some(thread) = &event.thread_name {
                                ui.label(
                                    egui::RichText::new(format!("(Thread: {})", thread)).italics(),
                                );
                            }
                            ui.label(&event.message);
                        });
                        if !event.metadata.is_empty() {
                            ui.horizontal_wrapped(|ui| {
                                for (k, v) in &event.metadata {
                                    ui.label(
                                        egui::RichText::new(format!("{}: {}", k, v))
                                            .monospace()
                                            .size(10.0),
                                    );
                                }
                            });
                        }
                    });
                }

                if visible_count == 0 {
                    ui.label(
                        egui::RichText::new("No events match the current filter settings.")
                            .italics(),
                    );
                }
            });
        });
    crate::accessibility::labeled_controls::register_panel_resize_splitter(
        ctx,
        egui::Id::new("issues_panel"),
        "Issues & Diagnostics panel resize handle",
        egui::accesskit::Orientation::Horizontal,
        panel_resp.response.rect.height(),
        100.0,
        ctx.content_rect().height().max(100.0),
    );
}

fn group_commands_by_context(
    commands: Vec<egui_plot::commands::CommandMetadata>,
) -> Vec<(String, Vec<egui_plot::commands::CommandMetadata>)> {
    let mut groups: Vec<(String, Vec<egui_plot::commands::CommandMetadata>)> = Vec::new();
    for cmd in commands {
        if let Some((_, list)) = groups
            .iter_mut()
            .find(|(ctx_name, _)| *ctx_name == cmd.context)
        {
            list.push(cmd);
        } else {
            groups.push((cmd.context.clone(), vec![cmd]));
        }
    }
    groups
}

fn render_command_entry(ui: &mut egui::Ui, cmd: &egui_plot::commands::CommandMetadata) {
    ui.group(|ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(&cmd.name).strong());
            ui.label(egui::RichText::new(cmd.trigger.display_label()).code());
            if cmd.desktop_only {
                ui.label(egui::RichText::new("Desktop Only").italics().small());
            }
        });
        if !cmd.description.is_empty() {
            ui.label(&cmd.description);
        }
    });
}

/// Renders the global keyboard shortcuts modal window bound to `MathExplorerApp` preferences.
pub fn render_help_window_for_app(app: &mut MathExplorerApp, ctx: &egui::Context) {
    render_help_window_with_preferences(
        ctx,
        &mut app.chrome.show_help_menu,
        &mut app.character_shortcuts_enabled,
        &mut app.motion_preference,
    );
}

/// Renders the global keyboard shortcuts modal window with editable shortcut and motion preferences.
pub fn render_help_window_with_preferences(
    ctx: &egui::Context,
    show_help_menu: &mut bool,
    character_shortcuts_enabled: &mut bool,
    motion_preference: &mut MotionPreference,
) {
    crate::ModalLifecycle::new(egui::Id::new("keyboard_shortcuts_modal"))
        .accessible_name("Keyboard Shortcuts")
        .default_width(500.0)
        .max_width(540.0)
        .max_height(580.0)
        .show(ctx, show_help_menu, |ui, frame_ctx| {
            ui.horizontal(|ui| {
                ui.heading("Keyboard Shortcuts");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Close").clicked() {
                        frame_ctx.close();
                    }
                });
            });
            ui.separator();
            super::preferences::render_help_preferences_bar(
                ui,
                ctx,
                character_shortcuts_enabled,
                motion_preference,
            );
            ui.separator();

            let registry_data = ctx.data(|d| {
                d.get_temp::<egui_plot::commands::CommandRegistryData>(egui::Id::new(
                    "CMD_REGISTRY",
                ))
                .unwrap_or_default()
            });

            if registry_data.commands.is_empty() {
                ui.label("No shortcuts available for the current context.");
                return;
            }

            for (context_name, cmds) in group_commands_by_context(registry_data.commands) {
                ui.label(egui::RichText::new(&context_name).heading().strong());
                for cmd in &cmds {
                    render_command_entry(ui, cmd);
                }
                ui.add_space(6.0);
            }
        });
}

/// Renders the global keyboard shortcuts modal window.
#[cfg(test)]
pub fn render_help_window(ctx: &egui::Context, show_help_menu: &mut bool) {
    let mut character_shortcuts_enabled = super::theme::are_character_shortcuts_enabled(ctx);
    let mut motion_preference = if super::theme::is_reduced_motion_active(ctx) {
        MotionPreference::Reduced
    } else {
        MotionPreference::System
    };
    render_help_window_with_preferences(
        ctx,
        show_help_menu,
        &mut character_shortcuts_enabled,
        &mut motion_preference,
    );
}

/// Renders the top menu bar in the UI.
#[cfg(any(not(target_os = "macos"), test))]
pub fn render_main_menu(app: &mut MathExplorerApp, ctx: &egui::Context, ui: &mut egui::Ui) {
    let modifiers = if cfg!(target_os = "macos") {
        egui::Modifiers::MAC_CMD
    } else {
        egui::Modifiers::CTRL
    };

    let quit_allowed = !app.has_active_modal_or_popup(ctx);
    let quit_triggered = super::global_shortcuts::register_and_check_shortcut_if_allowed(
        ctx,
        super::global_shortcuts::DesktopShortcutSpec {
            name: "Quit",
            description: "Quit the application",
            trigger: egui_plot::commands::CommandTrigger::Shortcut(modifiers, egui::Key::Q),
            context_name: "Global",
        },
        Some(ui),
        quit_allowed,
    );

    if quit_triggered {
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    egui::MenuBar::new().ui(ui, |ui| {
        let (cmd_str, shift_cmd_str) = if cfg!(target_os = "macos") {
            ("Cmd+", "Cmd+Shift+")
        } else {
            ("Ctrl+", "Ctrl+Shift+")
        };
        render_file_menu(app, ctx, ui, cmd_str, shift_cmd_str);
        render_edit_menu(app, ui, cmd_str, shift_cmd_str);
        render_view_menu(app, ctx, ui);
        render_appearance_and_help_menus(app, ctx, ui);
    });

    app.session_manager.render_toast(ui);
}

#[cfg(any(not(target_os = "macos"), test))]
fn render_file_menu(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    cmd_str: &str,
    shift_cmd_str: &str,
) {
    ui.menu_button("File", |ui| {
        if ui
            .add(
                egui::Button::new("Open Workspace Session...")
                    .shortcut_text(format!("{}O", cmd_str)),
            )
            .clicked()
        {
            app.session_manager.trigger_open();
            ui.close();
        }
        if ui
            .add(egui::Button::new("Save Workspace Session").shortcut_text(format!("{}S", cmd_str)))
            .clicked()
        {
            app.clear_active_pane_caches();
            let state = app.get_app_state();
            let env_json = app.session_manager.create_envelope(state);
            app.session_manager.trigger_save(env_json);
            ui.close();
        }
        if ui
            .add(
                egui::Button::new("Save Workspace Session As...")
                    .shortcut_text(format!("{}S", shift_cmd_str)),
            )
            .clicked()
        {
            app.clear_active_pane_caches();
            let state = app.get_app_state();
            let env_json = app.session_manager.create_envelope(state);
            app.session_manager.trigger_save_as(env_json);
            ui.close();
        }
        ui.separator();
        super::share_link::render_file_share_menu_item(app, ctx, ui);
        ui.separator();
        if ui
            .add(egui::Button::new("Quit").shortcut_text(format!("{}Q", cmd_str)))
            .clicked()
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    });
}

#[cfg(any(not(target_os = "macos"), test))]
fn render_edit_menu(
    app: &mut MathExplorerApp,
    ui: &mut egui::Ui,
    cmd_str: &str,
    shift_cmd_str: &str,
) {
    ui.menu_button("Edit", |ui| {
        let undo_btn = egui::Button::new("Undo").shortcut_text(format!("{}Z", cmd_str));
        if ui.add_enabled(app.can_undo(), undo_btn).clicked() {
            app.undo();
            ui.close();
        }

        let redo_shortcut = if cfg!(target_os = "macos") {
            format!("{}Z", shift_cmd_str)
        } else {
            format!("{}Y", cmd_str)
        };
        let redo_btn = egui::Button::new("Redo").shortcut_text(redo_shortcut);
        if ui.add_enabled(app.can_redo(), redo_btn).clicked() {
            app.redo();
            ui.close();
        }
    });
}

#[cfg(any(not(target_os = "macos"), test))]
fn render_view_menu(app: &mut MathExplorerApp, ctx: &egui::Context, ui: &mut egui::Ui) {
    ui.menu_button("View", |ui| {
        let cmd_shortcut = if cfg!(target_os = "macos") {
            "Cmd+K"
        } else {
            "Ctrl+K"
        };
        if ui
            .add(egui::Button::new("🔍 Command Palette...").shortcut_text(cmd_shortcut))
            .clicked()
        {
            app.chrome.command_palette.toggle();
            let status_msg = if app.chrome.command_palette.is_open {
                "Command palette opened"
            } else {
                "Command palette closed"
            };
            crate::accessibility::announce_live_status(ctx, status_msg);
            ui.close();
        }
        let gallery_shortcut = if cfg!(target_os = "macos") {
            "Cmd+Shift+G"
        } else {
            "Ctrl+Shift+G"
        };
        if ui
            .add(egui::Button::new("🎨 Starter Gallery...").shortcut_text(gallery_shortcut))
            .clicked()
        {
            app.open_starter_gallery(ctx);
            ui.close();
        }
        ui.separator();
        viewport_menus::render_viewport_layout_submenu(app, ctx, ui);
        viewport_menus::render_focus_pane_submenu(app, ctx, ui);
        if app.viewport_layout != crate::app::ViewportLayout::Single {
            viewport_menus::render_pane_assignments_submenu(app, ctx, ui);
        }
        ui.separator();
        ui.menu_button("Primary Module", |ui| {
            let selected = app.selected_tab;
            if let Some(tab_idx) =
                crate::app::domain_bar::render_domain_module_submenus(ui, &app.tabs, selected)
            {
                crate::app::domain_bar::select_primary_tab(app, ctx, tab_idx);
                ui.close();
            }
        });
        ui.separator();
        if ui
            .checkbox(
                &mut app.diagnostics.show_diagnostics_panel,
                "Issues & Diagnostics Panel",
            )
            .clicked()
        {
            ui.close();
        }
    });
}

#[cfg(any(not(target_os = "macos"), test))]
fn render_appearance_and_help_menus(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
) {
    ui.menu_button("Appearance", |ui| {
        for mode in [
            ThemeMode::Dark,
            ThemeMode::Light,
            ThemeMode::HighContrast,
            ThemeMode::HighContrastLight,
        ] {
            if ui.radio_value(&mut app.theme, mode, mode.name()).clicked() {
                app.theme.apply_to_context(ctx);
                ui.close();
            }
        }
        ui.separator();
        let mut speech_enabled = crate::audio::is_browser_speech_enabled();
        if ui.checkbox(&mut speech_enabled, "Browser Speech").changed() {
            crate::audio::set_browser_speech_enabled(ctx, speech_enabled);
            ui.close();
        }
        ui.separator();
        let mut shortcuts_enabled = app.character_shortcuts_enabled;
        if ui
            .checkbox(&mut shortcuts_enabled, "Character Shortcuts")
            .changed()
        {
            app.set_character_shortcuts_enabled(ctx, shortcuts_enabled);
            ui.close();
        }
        ui.menu_button("Motion", |ui| {
            for pref in MotionPreference::ALL {
                let mut current = app.motion_preference;
                if ui.radio_value(&mut current, pref, pref.name()).clicked() {
                    app.set_motion_preference(ctx, pref);
                    ui.close();
                }
            }
        });
    });

    crate::accessibility::popover::render_menu_bar_accessibility_button(
        ui,
        &mut app.chrome.show_accessibility_popover,
        ctx,
    );

    ui.menu_button("Help", |ui| {
        if ui
            .checkbox(&mut app.chrome.show_help_menu, "Keyboard Shortcuts")
            .clicked()
        {
            ui.close();
        }
    });
}
