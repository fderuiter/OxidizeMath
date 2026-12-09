//! Preset JSON, share-link, and parameter-reset action bar controls extracted from [`super::export_ui`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::InteractiveToolExt;
use eframe::egui;

use super::export_ui::{export_action_button, wrapped_colored_label};
use super::{AccessibleHoverText, SimulationFramework};

pub(in crate::framework) fn export_active_preset_json(
    fw: &mut SimulationFramework,
    file_slug: &str,
) {
    if let Some(tool) = &fw.active_tool {
        fw.persistence
            .preset_dialog
            .export_preset_result(tool.export_preset_json(), file_slug);
    }
}

pub(in crate::framework) fn render_reset_parameters_button(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    close_on_click: bool,
) {
    let resp = ui
        .button("↻ Reset Parameters")
        .accessible_hover_text("Restore default baseline parameters");
    if resp.clicked() {
        crate::framework::state_guard::rollback::reset_parameters(fw);
        crate::accessibility::announce_live_status(
            ui.ctx(),
            "Parameters reset to baseline defaults",
        );
        crate::accessibility::mark_tooltip_announced(ui.ctx(), resp.id);
        ui.ctx().request_repaint();
        if close_on_click {
            ui.close();
        }
    }
}

pub(in crate::framework) fn render_preset_toasts(fw: &mut SimulationFramework, ui: &mut egui::Ui) {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    if let Some(ref msg) = fw.persistence.preset_dialog.toast_info {
        ui.separator();
        wrapped_colored_label(ui, palette.success, format!("ℹ️ {msg}"));
        if ui
            .add(egui::Button::new("✖").min_size(egui::vec2(24.0, 24.0)))
            .accessible_hover_text("Dismiss notification")
            .clicked()
        {
            fw.persistence.preset_dialog.toast_info = None;
        }
    }
    if let Some(ref err) = fw.persistence.preset_dialog.toast_error {
        ui.separator();
        wrapped_colored_label(ui, palette.error, format!("⚠️ {err}"));
        if ui
            .add(egui::Button::new("✖").min_size(egui::vec2(24.0, 24.0)))
            .accessible_hover_text("Dismiss warning")
            .clicked()
        {
            fw.persistence.preset_dialog.toast_error = None;
        }
    }
}

pub(in crate::framework) fn render_preset_json_buttons(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    file_slug: &str,
    close_on_click: bool,
) {
    if export_action_button(
        ui,
        true,
        "Import Preset JSON",
        "Import parameter preset from a JSON file",
        close_on_click,
    ) {
        fw.persistence.preset_dialog.trigger_import();
    }
    if export_action_button(
        ui,
        true,
        "Export Preset JSON",
        "Export current parameter preset to a JSON file",
        close_on_click,
    ) {
        export_active_preset_json(fw, file_slug);
    }
    if export_action_button(
        ui,
        true,
        "🔗 Copy Share Link",
        "Copy a shareable simulation link to the clipboard",
        close_on_click,
    ) {
        let ctx = ui.ctx().clone();
        crate::framework::url_share::copy_active_share_link(fw, &ctx);
    }
}

pub(in crate::framework) fn render_compact_preset_controls(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    file_slug: &str,
    inline_reset: bool,
) {
    let resp = ui.menu_button("⚙ Presets ▾", |menu_ui| {
        render_preset_json_buttons(fw, menu_ui, file_slug, true);
        if !inline_reset {
            menu_ui.separator();
            render_reset_parameters_button(fw, menu_ui, true);
        }
    });
    resp.response
        .accessible_hover_text("Open parameter presets menu");
    if inline_reset {
        render_reset_parameters_button(fw, ui, false);
    }
    render_preset_toasts(fw, ui);
}

pub(in crate::framework) fn render_preset_action_bar_controls(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    file_slug: &str,
) {
    ui.separator();
    ui.label(egui::RichText::new("⚙ Presets:").strong());
    render_preset_json_buttons(fw, ui, file_slug, false);
    render_reset_parameters_button(fw, ui, false);
    render_preset_toasts(fw, ui);
}
