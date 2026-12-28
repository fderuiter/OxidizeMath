#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{ui_panels, viewport, MathExplorerApp, ViewportLayout};
use eframe::egui;
use egui_plot::commands::{CommandRegistryData, CommandTrigger};
use federated_registry::Severity;

pub(crate) fn is_context_modal_or_popup_open(ctx: &egui::Context) -> bool {
    egui::Popup::is_any_open(ctx) || plot_workbench::active_top_modal_layer(ctx).is_some()
}

pub(crate) struct DesktopShortcutSpec<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub trigger: CommandTrigger,
    pub context_name: &'a str,
}

pub(crate) fn register_and_check_shortcut_if_allowed(
    ctx: &egui::Context,
    spec: DesktopShortcutSpec<'_>,
    ui: Option<&egui::Ui>,
    allowed: bool,
) -> bool {
    if !allowed {
        CommandRegistryData::register(
            ctx,
            spec.name,
            spec.description,
            spec.trigger,
            true,
            spec.context_name,
        );
        return false;
    }
    CommandRegistryData::register_and_check(
        ctx,
        spec.name,
        spec.description,
        spec.trigger,
        true,
        spec.context_name,
        ui,
        None,
    )
}

fn cmd_modifiers() -> egui::Modifiers {
    if cfg!(target_os = "macos") {
        egui::Modifiers::MAC_CMD
    } else {
        egui::Modifiers::CTRL
    }
}

/// Returns `true` when any foreground modal dialog or popup menu currently holds focus.
pub(crate) fn has_active_modal_or_popup(app: &MathExplorerApp, ctx: &egui::Context) -> bool {
    is_context_modal_or_popup_open(ctx)
        || app.chrome.command_palette.is_open
        || app.chrome.show_help_menu
        || app.show_starter_gallery
}

fn can_trigger_command_palette_shortcut(app: &MathExplorerApp, ctx: &egui::Context) -> bool {
    if egui::Popup::is_any_open(ctx) || app.chrome.show_help_menu {
        return false;
    }
    let palette_layer = egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::unique("command_palette_modal"),
    );
    let gallery_layer = egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::unique("global_workspace_starter_gallery_overlay"),
    );
    match plot_workbench::active_top_modal_layer(ctx) {
        None => true,
        Some(layer) => {
            (app.chrome.command_palette.is_open && layer == palette_layer)
                || (app.show_starter_gallery && layer == gallery_layer)
        }
    }
}

fn can_trigger_starter_gallery_shortcut(app: &MathExplorerApp, ctx: &egui::Context) -> bool {
    if egui::Popup::is_any_open(ctx)
        || app.chrome.command_palette.is_open
        || app.chrome.show_help_menu
    {
        return false;
    }
    let gallery_layer = egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::unique("global_workspace_starter_gallery_overlay"),
    );
    match plot_workbench::active_top_modal_layer(ctx) {
        None => true,
        Some(layer) => app.show_starter_gallery && layer == gallery_layer,
    }
}

fn can_trigger_help_shortcut(app: &MathExplorerApp, ctx: &egui::Context) -> bool {
    if egui::Popup::is_any_open(ctx)
        || app.chrome.command_palette.is_open
        || app.show_starter_gallery
    {
        return false;
    }
    let help_layer = egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::unique("keyboard_shortcuts_modal"),
    );
    match plot_workbench::active_top_modal_layer(ctx) {
        None => true,
        Some(layer) => app.chrome.show_help_menu && layer == help_layer,
    }
}

pub(super) fn register_and_handle_global_shortcuts(app: &mut MathExplorerApp, ctx: &egui::Context) {
    viewport::focus::register_and_handle_pane_focus_shortcuts(app, ctx);
    let modifiers = cmd_modifiers();

    let palette_allowed = can_trigger_command_palette_shortcut(app, ctx);
    if register_and_check_shortcut_if_allowed(
        ctx,
        DesktopShortcutSpec {
            name: "Command Palette",
            description:
                "Open unified command palette for actions, tabs, tools, and starter presets",
            trigger: CommandTrigger::Shortcut(modifiers, egui::Key::K),
            context_name: "Global",
        },
        None,
        palette_allowed,
    ) {
        if !app.chrome.command_palette.is_open {
            app.show_starter_gallery = false;
        }
        app.chrome.command_palette.toggle();
        let msg = if app.chrome.command_palette.is_open {
            "Command palette opened"
        } else {
            "Command palette closed"
        };
        crate::accessibility::announce_live_status(ctx, msg);
    }

    register_and_handle_starter_gallery_shortcut(app, ctx, modifiers);
    register_and_handle_help_and_diagnostics_shortcuts(app, ctx, modifiers);
    app.poll_share_shortcut_and_clipboard(ctx);
    super::pane_clone::poll_duplicate_pane_shortcut(app, ctx);
}

fn register_and_handle_starter_gallery_shortcut(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    modifiers: egui::Modifiers,
) {
    let gallery_allowed = can_trigger_starter_gallery_shortcut(app, ctx);
    if register_and_check_shortcut_if_allowed(
        ctx,
        DesktopShortcutSpec {
            name: "Open Starter Gallery",
            description: "Browse and filter pre-configured starter templates across all domains",
            trigger: CommandTrigger::Shortcut(modifiers | egui::Modifiers::SHIFT, egui::Key::G),
            context_name: "Global",
        },
        None,
        gallery_allowed,
    ) {
        if app.show_starter_gallery {
            app.show_starter_gallery = false;
            crate::accessibility::announce_live_status(ctx, "Starter template gallery closed");
        } else {
            app.open_starter_gallery(ctx);
        }
    }
}

fn register_and_handle_help_and_diagnostics_shortcuts(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    modifiers: egui::Modifiers,
) {
    let help_allowed = can_trigger_help_shortcut(app, ctx);
    let slash_triggered = register_and_check_shortcut_if_allowed(
        ctx,
        DesktopShortcutSpec {
            name: "Keyboard Shortcuts",
            description: "Toggle keyboard shortcuts modal",
            trigger: CommandTrigger::Shortcut(modifiers, egui::Key::Slash),
            context_name: "Global",
        },
        None,
        help_allowed,
    );
    let question_triggered = if app.character_shortcuts_enabled {
        CommandRegistryData::register(
            ctx,
            "Keyboard Shortcuts",
            "Toggle keyboard shortcuts modal",
            CommandTrigger::Key(egui::Key::Questionmark),
            true,
            "Global",
        );
        help_allowed
            && !ctx.egui_wants_keyboard_input()
            && ctx.input_mut(|i| {
                i.consume_key(egui::Modifiers::NONE, egui::Key::Questionmark)
                    || i.consume_key(egui::Modifiers::SHIFT, egui::Key::Questionmark)
            })
    } else {
        false
    };
    if slash_triggered || question_triggered {
        app.chrome.show_help_menu = !app.chrome.show_help_menu;
        let msg = if app.chrome.show_help_menu {
            "Keyboard shortcuts opened"
        } else {
            "Keyboard shortcuts closed"
        };
        crate::accessibility::announce_live_status(ctx, msg);
    }

    let no_modal_or_popup = !has_active_modal_or_popup(app, ctx);
    if register_and_check_shortcut_if_allowed(
        ctx,
        DesktopShortcutSpec {
            name: "Toggle Issues & Diagnostics",
            description: "Toggle visibility of the Issues & Diagnostics panel",
            trigger: CommandTrigger::Shortcut(modifiers | egui::Modifiers::SHIFT, egui::Key::D),
            context_name: "Global",
        },
        None,
        no_modal_or_popup,
    ) {
        app.diagnostics.show_diagnostics_panel = !app.diagnostics.show_diagnostics_panel;
        let msg = if app.diagnostics.show_diagnostics_panel {
            "Issues & Diagnostics panel opened"
        } else {
            "Issues & Diagnostics panel closed"
        };
        crate::accessibility::announce_live_status(ctx, msg);
    }
}

pub(super) fn poll_and_render_diagnostics(app: &mut MathExplorerApp, root_ui: &mut egui::Ui) {
    let new_events = crate::telemetry::poll_app_telemetry();
    let mut has_error_or_fatal = false;
    for event in &new_events {
        if matches!(event.severity, Severity::Error | Severity::Fatal) {
            has_error_or_fatal = true;
            crate::accessibility::announce_status_with_priority(
                &format!("{}: {}", event.severity, event.message),
                "assertive",
            );
        }
    }
    if has_error_or_fatal {
        app.diagnostics.show_diagnostics_panel = true;
    }
    app.diagnostics.diagnostic_events.extend(new_events);

    if app.diagnostics.show_diagnostics_panel {
        ui_panels::render_issues_panel(
            root_ui,
            &mut app.diagnostics.diagnostic_events,
            &mut app.diagnostics.show_errors,
            &mut app.diagnostics.show_warnings,
            &mut app.diagnostics.show_info,
            &mut app.diagnostics.show_diagnostics_panel,
        );
    }
}

pub(super) fn resolve_active_viewport_layout(app: &mut MathExplorerApp) -> ViewportLayout {
    if app.viewport_layout != ViewportLayout::Single {
        app.sync_layout();
        app.viewport_layout
    } else if app.layout.split_layout_mode != super::SplitLayoutMode::Single {
        let layout = match app.layout.split_layout_mode {
            super::SplitLayoutMode::Horizontal => ViewportLayout::SplitHorizontal,
            super::SplitLayoutMode::Vertical => ViewportLayout::SplitVertical,
            super::SplitLayoutMode::Single => ViewportLayout::Single,
        };
        app.viewport_layout = layout;
        if !app.layout.pane_tabs.is_empty() {
            app.layout.pane_tabs[0] = app.selected_tab;
        }
        if app.layout.pane_tabs.len() > 1 {
            app.layout.pane_tabs[1] = app.layout.secondary_tab;
        }
        app.sync_viewport_visibility();
        layout
    } else {
        ViewportLayout::Single
    }
}
