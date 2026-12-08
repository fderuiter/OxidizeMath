#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
pub(super) use super::code_export_modal::{export_action_button, wrapped_colored_label};
use super::*;
use eframe::egui;

/// Pane toolbar width threshold below which `Export` and `Presets` collapse into overflow menus.
pub const EXPORT_BAR_OVERFLOW_BREAKPOINT: f32 = 960.0;

pub(in crate::framework) fn show_export_action_bar(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    id_source: &str,
) {
    if fw.active_tool.is_none() {
        return;
    }

    let ctx = ui.ctx().clone();
    crate::framework::plot_persistence::poll_preset_import_and_sync(fw, &ctx);

    let bar_id = scoped_panel_id(ui, format!("{id_source}_export_bar"));
    egui::TopBottomPanel::top(bar_id)
        .min_height(32.0)
        .show_inside(ui, |ui| {
            render_export_bar_row(fw, ui, &ctx);
        });
}

pub(in crate::framework) fn render_export_bar_row(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
) {
    let bar_width = ui.available_width();
    let compact = bar_width < EXPORT_BAR_OVERFLOW_BREAKPOINT;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
        super::history_ui::render_workspace_history_buttons(ui);
        if !compact {
            ui.separator();
        }
        let file_slug = if compact {
            render_compact_export_menu(fw, ui)
        } else {
            render_dataset_and_figure_buttons(fw, ui)
        };
        render_action_bar_export_status(fw, ctx, ui);
        if !compact {
            ui.separator();
        }
        crate::framework::history_ui::render_starter_gallery_toggle(fw, ctx, ui);
        crate::framework::atlas_host::render_atlas_bar_toggle(fw, ui);
        crate::framework::history_ui::render_theory_portal_toggle(fw, ctx, ui);
        if compact {
            crate::framework::export_preset_ui::render_compact_preset_controls(
                fw,
                ui,
                &file_slug,
                bar_width >= 420.0,
            );
        } else {
            crate::framework::export_preset_ui::render_preset_action_bar_controls(
                fw, ui, &file_slug,
            );
        }
    });
}

pub(in crate::framework) fn active_tool_slug_and_caps(
    fw: &SimulationFramework,
) -> (String, ExportCapabilities) {
    let (tool_name, caps) = if let Some(tool) = &fw.active_tool {
        (tool.name(), tool.export_capabilities())
    } else {
        ("simulation", ExportCapabilities::none())
    };
    (tool_name.to_lowercase().replace(' ', "_"), caps)
}

/// Renders dataset, figure, audio, code, 3D mesh, fragment shader, and [`ExportFormat::WgslCompute`] actions.
pub(in crate::framework) fn render_export_action_items(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    caps: ExportCapabilities,
    close_on_click: bool,
) {
    let ds_tip = |tip| {
        if caps.dataset {
            tip
        } else {
            caps.dataset_disabled_reason
        }
    };
    if export_action_button(
        ui,
        caps.dataset,
        "Export CSV",
        ds_tip("Export dataset points to CSV file"),
        close_on_click,
    ) {
        fw.queue_export(ExportFormat::Csv);
    }
    if export_action_button(
        ui,
        caps.dataset,
        "Copy CSV",
        ds_tip("Copy dataset points as CSV to clipboard"),
        close_on_click,
    ) {
        fw.queue_clipboard_export();
    }
    if export_action_button(
        ui,
        caps.dataset,
        "Export JSON",
        ds_tip("Export dataset points to JSON file"),
        close_on_click,
    ) {
        fw.queue_export(ExportFormat::Json);
    }
    let fig_tip = if caps.figure {
        "Configure and render high-resolution PNG figure"
    } else {
        caps.figure_disabled_reason
    };
    if export_action_button(ui, caps.figure, "Export PNG Image", fig_tip, close_on_click) {
        crate::framework::export_modal_host::open_export_modal_for_active_tool(fw);
    }
    crate::framework::export_audio::render_audio_export_items(fw, ui, caps, close_on_click);
    let code_tip = if caps.code {
        "Preview, copy, and download calibrated LaTeX, Rust (.rs), and Python (.py) model code"
    } else {
        caps.code_disabled_reason
    };
    if export_action_button(ui, caps.code, "Code & LaTeX", code_tip, close_on_click) {
        crate::framework::code_export_modal::open_code_export_modal(fw);
    }
    crate::framework::export_3d::render_3d_export_action_items(fw, ui, caps, close_on_click);
    crate::framework::export_shader::render_shader_export_items(fw, ui, caps, close_on_click);
}

pub(in crate::framework) fn render_compact_export_menu(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
) -> String {
    let (file_slug, caps) = active_tool_slug_and_caps(fw);
    let resp = ui.menu_button("📊 Export ▾", |menu_ui| {
        render_export_action_items(fw, menu_ui, caps, true);
    });
    resp.response
        .accessible_hover_text("Open dataset and figure export menu");
    file_slug
}

pub(in crate::framework) fn render_dataset_and_figure_buttons(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
) -> String {
    ui.label(egui::RichText::new("📊 Export:").strong());
    let (file_slug, caps) = active_tool_slug_and_caps(fw);
    render_export_action_items(fw, ui, caps, false);
    file_slug
}

pub(in crate::framework) fn render_action_bar_gif_progress(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
) -> bool {
    let Some((completed, total)) = crate::framework::export_gif_job::active_gif_progress(fw) else {
        return false;
    };
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    wrapped_colored_label(
        ui,
        palette.success,
        format!("⏳ Encoding GIF frame {completed}/{total}..."),
    );
    if ui
        .add(egui::Button::new("⏹ Cancel GIF").min_size(egui::vec2(24.0, 24.0)))
        .accessible_hover_text("Cancel active GIF animation export")
        .clicked()
    {
        crate::framework::export_gif_job::cancel_active_gif_export(fw, true);
        ui.ctx().request_repaint();
    }
    true
}

pub(in crate::framework) fn render_action_bar_export_status(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
) {
    crate::framework::url_share::poll_action_bar_clipboard_status(fw, ctx);
    if render_action_bar_gif_progress(fw, ui) {
        return;
    }

    let now = ctx.input(|i| i.time);
    let mut clear_status = false;
    let mut dismissed_by_user = false;

    if let Some(ref mut status) = fw.export_queue.status {
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        if !status.is_error {
            let exp = *status.expires_at_time.get_or_insert(now + 3.0);
            if now > 0.0 && now >= exp {
                clear_status = true;
            } else {
                let remaining = (exp - now).max(0.05);
                ctx.request_repaint_after(std::time::Duration::from_secs_f64(remaining));
                if !fw.show_export_modal && !fw.export.show_code_export_modal {
                    wrapped_colored_label(ui, palette.success, format!("✓ {}", status.message));
                    if ui
                        .add(egui::Button::new("✖").min_size(egui::vec2(24.0, 24.0)))
                        .accessible_hover_text("Dismiss notification")
                        .clicked()
                    {
                        clear_status = true;
                        dismissed_by_user = true;
                    }
                }
            }
        } else if !fw.show_export_modal && !fw.export.show_code_export_modal {
            let err_color = if fw.export_status_severity == ExportStatusSeverity::Warning {
                palette.warning
            } else {
                palette.error
            };
            wrapped_colored_label(ui, err_color, format!("⚠️ {}", status.message));
            if ui
                .add(egui::Button::new("✖").min_size(egui::vec2(24.0, 24.0)))
                .accessible_hover_text("Dismiss warning")
                .clicked()
            {
                clear_status = true;
                dismissed_by_user = true;
            }
        }
    }

    if clear_status {
        fw.export_queue.status = None;
        if dismissed_by_user {
            fw.export_status_message = None;
        }
    }
}
