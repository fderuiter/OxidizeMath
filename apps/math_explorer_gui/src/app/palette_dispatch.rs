#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Unified command palette action execution and global starter gallery routing for [`MathExplorerApp`].

use super::{MathExplorerApp, ThemeMode, ViewportLayout};
use crate::command_palette::{PaletteAction, PaletteSelection};
use crate::framework::ExportFormat;
use crate::starter_gallery::{GallerySelection, StarterCard};
use eframe::egui;

pub(super) fn open_starter_gallery(app: &mut MathExplorerApp, ctx: &egui::Context) {
    app.chrome.command_palette.close();
    close_pane_starter_galleries(app, ctx);
    app.show_starter_gallery = true;
    crate::accessibility::announce_live_status(ctx, "Starter template gallery opened");
    ctx.request_repaint();
}

fn close_pane_starter_galleries(app: &mut MathExplorerApp, ctx: &egui::Context) {
    let mut closed_ids = Vec::new();
    for tab in &mut app.tabs {
        let slug = tab.url_slug().to_string();
        if let Some(fw) = tab.framework_mut() {
            if fw.show_starter_gallery {
                fw.show_starter_gallery = false;
                closed_ids.push(format!("{slug}_starter_gallery_overlay"));
                for p in 0..4 {
                    closed_ids.push(format!("pane_{p}_{slug}_starter_gallery_overlay"));
                }
            }
        }
    }
    for pane_idx in 1..4 {
        if let Some(slot) = app.layout.pane_slots.slot_mut(pane_idx) {
            if let Some((_, ref mut tab)) = slot.active {
                let slug = tab.url_slug().to_string();
                if let Some(fw) = tab.framework_mut() {
                    if fw.show_starter_gallery {
                        fw.show_starter_gallery = false;
                        closed_ids.push(format!("pane_{pane_idx}_{slug}_starter_gallery_overlay"));
                    }
                }
            }
        }
    }
    for id in closed_ids {
        let mut open = false;
        crate::ModalLifecycle::new(egui::Id::unique(id)).show(ctx, &mut open, |_, _| {});
    }
}

/// Renders the global workspace `StarterGallery` modal when opened via `View` or `CommandPalette`.
pub(super) fn render_global_starter_gallery(app: &mut MathExplorerApp, ctx: &egui::Context) {
    if !app.show_starter_gallery {
        let modal_id = egui::Id::unique("global_workspace_starter_gallery_overlay");
        let mut closed = false;
        crate::ModalLifecycle::new(modal_id).show(ctx, &mut closed, |_, _| {});
        crate::starter_gallery::filter_ui::clear_gallery_filter_state(ctx, modal_id);
        return;
    }
    let cards = crate::starter_gallery::get_all_starter_cards();
    let challenges = crate::starter_gallery::get_all_challenge_cards();
    let selected = crate::starter_gallery::show_starter_gallery_with_challenges(
        ctx,
        "global_workspace",
        &cards,
        &challenges,
        &mut app.show_starter_gallery,
    );
    if let Some(selection) = selected {
        app.show_starter_gallery = false;
        let pane = app.active_focused_pane();
        launch_gallery_selection_in_pane(app, ctx, pane, selection);
    }
}

/// Routes a root-hoisted per-pane `StarterGallery` selection, switching tabs if a cross-domain card or challenge was chosen.
pub(crate) fn apply_deferred_starter_gallery_selection(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    pane_idx: usize,
    id_source: &str,
    is_open: bool,
    selected: Option<GallerySelection>,
) {
    let Some(selection) = selected else {
        if let Some(tab) = app.pane_tab_mut(pane_idx) {
            tab.apply_starter_gallery_selection(ctx, id_source, is_open, None);
        }
        return;
    };
    if let Some(tab) = app.pane_tab_mut(pane_idx) {
        tab.apply_starter_gallery_selection(ctx, id_source, false, None);
    }
    launch_gallery_selection_in_pane(app, ctx, pane_idx, selection);
}

fn launch_gallery_selection_in_pane(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    pane_idx: usize,
    selection: GallerySelection,
) {
    match selection {
        GallerySelection::Starter(card) => {
            launch_starter_card_in_pane(app, ctx, pane_idx, card);
        }
        GallerySelection::Story(story) => {
            launch_domain_gallery_selection_in_pane(
                app,
                ctx,
                pane_idx,
                story.domain,
                GallerySelection::Story(story),
            );
        }
        GallerySelection::Challenge(ch) => {
            let domain = ch.domain;
            launch_domain_gallery_selection_in_pane(
                app,
                ctx,
                pane_idx,
                domain,
                GallerySelection::Challenge(ch),
            );
        }
        GallerySelection::GoalChallenge(goal) => {
            launch_domain_gallery_selection_in_pane(
                app,
                ctx,
                pane_idx,
                goal.domain,
                GallerySelection::GoalChallenge(goal),
            );
        }
    }
}

fn launch_domain_gallery_selection_in_pane(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    pane_idx: usize,
    domain: &str,
    selection: GallerySelection,
) {
    if app.tabs.is_empty() {
        return;
    }
    let target_tab = crate::command_palette::resolve_domain_tab_index(&app.tabs, domain);
    let cur_tab = if pane_idx == 0 {
        app.active_primary_tab_index()
    } else {
        app.layout.pane_tabs.get(pane_idx).copied().unwrap_or(0)
    };
    if cur_tab != target_tab {
        app.select_pane_tab(ctx, pane_idx, target_tab);
        app.prune_incompatible_pipeline_links();
    }
    if let Some(tab) = app.pane_tab_mut(pane_idx) {
        let slug = tab.url_slug();
        tab.apply_starter_gallery_selection(ctx, slug, false, Some(selection));
    }
    app.clear_active_pane_caches();
    request_pane_focus_handoff(app, ctx, pane_idx);
}

fn request_pane_focus_handoff(app: &mut MathExplorerApp, ctx: &egui::Context, target_pane: usize) {
    app.focus_pane(target_pane);
    ctx.data_mut(|d| {
        d.insert_temp(
            egui::Id::unique(super::viewport::focus::PENDING_PANE_FOCUS_KEY),
            target_pane,
        );
        d.insert_temp(
            egui::Id::unique(super::viewport::focus::ACTIVE_FOCUSED_PANE_KEY),
            target_pane,
        );
    });
    ctx.request_repaint();
}

pub(super) fn launch_starter_card_in_pane(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    pane_idx: usize,
    card: StarterCard,
) {
    if app.tabs.is_empty() {
        return;
    }
    let target_tab = crate::command_palette::resolve_domain_tab_index(&app.tabs, card.domain);
    let cur_tab = if pane_idx == 0 {
        app.active_primary_tab_index()
    } else {
        app.layout.pane_tabs.get(pane_idx).copied().unwrap_or(0)
    };
    if cur_tab != target_tab {
        app.select_pane_tab(ctx, pane_idx, target_tab);
        app.prune_incompatible_pipeline_links();
    }
    let card_title = card.title;
    let mut tab_label = "Simulation";
    if let Some(tab) = app.pane_tab_mut(pane_idx) {
        tab_label = tab.name();
        let slug = tab.url_slug();
        tab.apply_starter_gallery_outcome(ctx, slug, false, Some(card));
    }
    app.clear_active_pane_caches();
    let msg = format!("Launched starter preset {card_title} in {tab_label}");
    crate::accessibility::announce_live_status(ctx, msg);
    request_pane_focus_handoff(app, ctx, pane_idx);
}

/// Renders the global `CommandPalette` and executes any returned selection on `focused_pane`.
pub(super) fn apply_command_palette_selection(app: &mut MathExplorerApp, ctx: &egui::Context) {
    if let Some(selection) = app.chrome.command_palette.show(ctx, &app.tabs) {
        execute_palette_selection(app, ctx, selection);
    }
}

pub(super) fn execute_palette_selection(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    selection: PaletteSelection,
) {
    if let Some(action) = selection.action {
        execute_palette_action(app, ctx, action);
        return;
    }
    if let Some(preset) = selection.preset {
        let card = StarterCard {
            id: preset.id,
            title: preset.title,
            description: preset.description,
            category: preset.category,
            icon: preset.icon,
            domain: preset.domain,
            tool_name: preset.tool_name,
            preset_json: Some(preset.generate_preset()),
        };
        let pane = app.active_focused_pane();
        launch_starter_card_in_pane(app, ctx, pane, card);
        return;
    }
    if selection.tab_index >= app.tabs.len() {
        return;
    }
    app.select_tab(ctx, selection.tab_index);
    if let Some(tool_name) = &selection.tool_name {
        if let Some(tab) = app.focused_pane_tab_mut() {
            tab.select_tool_by_name(tool_name);
            let label = inventory::iter::<crate::framework::ToolMetadata>
                .into_iter()
                .find(|m| {
                    m.id.eq_ignore_ascii_case(tool_name)
                        || m.display_name.eq_ignore_ascii_case(tool_name)
                })
                .map_or(tool_name.as_str(), |m| m.display_name);
            let msg = format!("Switched to tool {} in tab {}", label, tab.name());
            crate::accessibility::announce_live_status(ctx, msg);
        }
    }
    app.clear_active_pane_caches();
    let target_pane = app.active_focused_pane();
    request_pane_focus_handoff(app, ctx, target_pane);
}

fn execute_palette_action(app: &mut MathExplorerApp, ctx: &egui::Context, action: PaletteAction) {
    if try_execute_workspace_action(app, ctx, &action)
        || try_execute_layout_action(app, ctx, &action)
        || try_execute_framework_action(app, ctx, &action)
    {
        ctx.request_repaint();
        return;
    }
    execute_dispatched_widget_action(ctx, action);
}

fn try_execute_workspace_action(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    action: &PaletteAction,
) -> bool {
    use PaletteAction as A;
    match action {
        A::OpenWorkspaceSession => app.session_manager.trigger_open(),
        A::SaveWorkspaceSession => {
            app.clear_active_pane_caches();
            let env = app.session_manager.create_envelope(app.get_app_state());
            app.session_manager.trigger_save(env);
        }
        A::SaveWorkspaceSessionAs => {
            app.clear_active_pane_caches();
            let env = app.session_manager.create_envelope(app.get_app_state());
            app.session_manager.trigger_save_as(env);
        }
        A::CopyShareLink => app.copy_current_share_link(ctx),
        A::Undo => app.undo(),
        A::Redo => app.redo(),
        A::Quit => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
        A::OpenStarterGallery => open_starter_gallery(app, ctx),
        A::ToggleTheoryPortal => {
            if let Some(fw) = app.focused_pane_tab_mut().and_then(|t| t.framework_mut()) {
                fw.toggle_theory_portal_with_ctx(ctx);
            }
        }
        A::ToggleDiagnosticsPanel => {
            app.diagnostics.show_diagnostics_panel = !app.diagnostics.show_diagnostics_panel
        }
        A::ToggleKeyboardShortcuts => app.chrome.show_help_menu = !app.chrome.show_help_menu,
        A::SetThemeDark => apply_palette_theme(app, ctx, ThemeMode::Dark),
        A::SetThemeLight => apply_palette_theme(app, ctx, ThemeMode::Light),
        A::SetThemeHighContrast => apply_palette_theme(app, ctx, ThemeMode::HighContrast),
        A::SetThemeHighContrastLight => apply_palette_theme(app, ctx, ThemeMode::HighContrastLight),
        _ => return false,
    }
    true
}

fn apply_palette_theme(app: &mut MathExplorerApp, ctx: &egui::Context, mode: ThemeMode) {
    app.theme = mode;
    app.theme.apply_to_context(ctx);
    crate::accessibility::announce_live_status(ctx, format!("Switched theme to {}", mode.name()));
}

fn try_execute_layout_action(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    action: &PaletteAction,
) -> bool {
    use PaletteAction as A;
    match action {
        A::SetLayoutSingle => app.set_layout(ViewportLayout::Single),
        A::SetLayoutSplitHorizontal => app.set_layout(ViewportLayout::SplitHorizontal),
        A::SetLayoutSplitVertical => app.set_layout(ViewportLayout::SplitVertical),
        A::SetLayoutQuadGrid => app.set_layout(ViewportLayout::QuadGrid),
        A::DuplicateFocusedPane => {
            let _ = app.duplicate_focused_pane(Some(ctx));
        }
        A::SwapPanes => app.swap_panes(),
        A::RotatePanesClockwise => app.rotate_panes_clockwise(),
        A::RotatePanesCounterClockwise => app.rotate_panes_counter_clockwise(),
        A::FocusNextPane => super::viewport::focus::cycle_focused_pane(app, ctx, false),
        A::FocusPreviousPane => super::viewport::focus::cycle_focused_pane(app, ctx, true),
        A::FocusPane(idx) => super::viewport::focus::focus_pane_interactive(app, ctx, *idx),
        A::ToggleLinkPlotAxes => {
            app.set_link_plot_axes(Some(ctx), !app.layout.compare_sync.link_axes);
        }
        A::ToggleLinkPlotCursors => {
            app.set_link_plot_cursors(Some(ctx), !app.layout.compare_sync.link_cursors);
        }
        A::ToggleSyncPlayback => {
            app.set_sync_playback(Some(ctx), !app.layout.compare_sync.sync_playback);
        }
        _ => return false,
    }
    true
}

fn try_execute_framework_action(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    action: &PaletteAction,
) -> bool {
    use PaletteAction as A;
    let is_fw_action = matches!(
        action,
        A::ExportCsv
            | A::CopyCsvClipboard
            | A::ExportJson
            | A::OpenExportImageModal
            | A::ExportWebGl2Shader
            | A::CopyWebGl2Shader
            | A::ExportShadertoyShader
            | A::CopyShadertoyShader
            | A::ImportPresetJson
            | A::ExportPresetJson
            | A::ResetParameters
    );
    if !is_fw_action {
        return false;
    }
    if let Some(fw) = app.focused_pane_tab_mut().and_then(|t| t.framework_mut()) {
        match action {
            A::ExportCsv => fw.queue_export(ExportFormat::Csv),
            A::CopyCsvClipboard => fw.queue_clipboard_export(),
            A::ExportJson => fw.queue_export(ExportFormat::Json),
            A::OpenExportImageModal => fw.trigger_palette_figure_export(),
            A::ExportWebGl2Shader => fw.queue_export(ExportFormat::GlslWebGl2),
            A::CopyWebGl2Shader => fw.queue_shader_clipboard_export(ExportFormat::GlslWebGl2),
            A::ExportShadertoyShader => fw.queue_export(ExportFormat::GlslShadertoy),
            A::CopyShadertoyShader => {
                fw.queue_shader_clipboard_export(ExportFormat::GlslShadertoy);
            }
            A::ImportPresetJson => fw.preset_dialog_mut().trigger_import(),
            A::ExportPresetJson => fw.trigger_palette_preset_export(),
            A::ResetParameters => {
                fw.reset_parameters();
                crate::accessibility::announce_live_status(
                    ctx,
                    "Parameters reset to baseline defaults",
                );
            }
            _ => {}
        }
    }
    app.clear_active_pane_caches();
    true
}

fn execute_dispatched_widget_action(ctx: &egui::Context, action: PaletteAction) {
    use egui_plot::commands::CommandRegistryData;
    use plot_workbench::{dispatch_plot_ui_action, DispatchedPlotUiAction, FitType};
    use PaletteAction as A;
    if let Some((context, name)) = dispatched_command_pair(&action) {
        CommandRegistryData::dispatch(ctx, name, context);
        return;
    }
    match action {
        A::DispatchedCommand { name, context } => {
            CommandRegistryData::dispatch(ctx, name, context);
        }
        A::PlotFitLinear
        | A::PlotFitQuadratic
        | A::PlotFitCubic
        | A::PlotFitExponential
        | A::PlotFitPowerLaw
        | A::PlotFitLogarithmic
        | A::PlotFitLogistic
        | A::PlotFitSinusoidal => {
            let fit = match action {
                A::PlotFitLinear => FitType::Linear,
                A::PlotFitQuadratic => FitType::Quadratic,
                A::PlotFitCubic => FitType::Cubic,
                A::PlotFitExponential => FitType::Exponential,
                A::PlotFitPowerLaw => FitType::PowerLaw,
                A::PlotFitLogarithmic => FitType::Logarithmic,
                A::PlotFitLogistic => FitType::Logistic,
                _ => FitType::Sinusoidal,
            };
            dispatch_plot_ui_action(ctx, DispatchedPlotUiAction::SetFit(Some(fit)));
        }
        A::PlotClearFit
        | A::PlotToggleFitResiduals
        | A::PlotToggleDataTable
        | A::PlotOpenSettings => {
            let ui_action = match action {
                A::PlotClearFit => DispatchedPlotUiAction::SetFit(None),
                A::PlotToggleFitResiduals => DispatchedPlotUiAction::ToggleFitResiduals,
                A::PlotToggleDataTable => DispatchedPlotUiAction::ToggleDataTable,
                _ => DispatchedPlotUiAction::OpenPlotSettings,
            };
            dispatch_plot_ui_action(ctx, ui_action);
        }
        _ => {}
    }
}

fn dispatched_command_pair(action: &PaletteAction) -> Option<(&'static str, &'static str)> {
    use PaletteAction as A;
    Some(match action {
        A::PlayPauseSimulation => ("Simulation Playback", "Play / Pause"),
        A::StepSimulationForward => ("Simulation Playback", "Step Forward"),
        A::StepSimulationBack => ("Simulation Playback", "Step Back"),
        A::JumpPreviousKeyframe => ("Simulation Playback", "Previous Keyframe"),
        A::ResetSimulationPlayback => ("Simulation Playback", "Reset Simulation"),
        A::CameraResetView => ("Camera 3D", "Reset View"),
        A::CameraToggleProjection => ("Camera 3D", "Toggle Projection"),
        A::CameraZoomIn => ("Camera 3D", "Zoom In"),
        A::CameraZoomOut => ("Camera 3D", "Zoom Out"),
        A::CameraPitchUp => ("Camera 3D", "Pitch Up"),
        A::CameraPitchDown => ("Camera 3D", "Pitch Down"),
        A::CameraYawLeft => ("Camera 3D", "Yaw Left"),
        A::CameraYawRight => ("Camera 3D", "Yaw Right"),
        A::CameraPanUp => ("Camera 3D", "Pan Up"),
        A::CameraPanDown => ("Camera 3D", "Pan Down"),
        A::CameraPanLeft => ("Camera 3D", "Pan Left"),
        A::CameraPanRight => ("Camera 3D", "Pan Right"),
        A::PlotZoomIn => ("Plot Viewport", "Zoom In"),
        A::PlotZoomOut => ("Plot Viewport", "Zoom Out"),
        A::PlotResetBounds => ("Plot Viewport", "Reset Bounds"),
        A::PlotPanLeft => ("Plot Viewport", "Pan Left"),
        A::PlotPanRight => ("Plot Viewport", "Pan Right"),
        A::PlotPanUp => ("Plot Viewport", "Pan Up"),
        A::PlotPanDown => ("Plot Viewport", "Pan Down"),
        A::PlotNextDataset => ("Plot Accessibility", "Next Dataset"),
        A::PlotPreviousDataset => ("Plot Accessibility", "Previous Dataset"),
        A::PlotNextPoint => ("Plot Accessibility", "Next Point"),
        A::PlotPreviousPoint => ("Plot Accessibility", "Previous Point"),
        A::PlotNextCriticalPoint => ("Plot Accessibility", "Next Critical Point"),
        A::PlotPreviousCriticalPoint => ("Plot Accessibility", "Previous Critical Point"),
        A::PlotIsolateSeries => ("Plot Legend", "Isolate Plot"),
        _ => return None,
    })
}
