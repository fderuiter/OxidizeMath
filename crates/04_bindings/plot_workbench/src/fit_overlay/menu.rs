//! `Fit Curve` menu rendering for docked plot toolbars and context menus.

use egui::{RichText, Ui};

use crate::{
    a11y::{self, AccessibleTooltipExt as _},
    fit::FitType,
    runtime_cache::CachedItemSeries,
    state::AccessState,
};

use super::{FitOverlayStatus, display_dataset_name, has_custom_fit_callback};

/// Renders the shared `Fit Curve` menu items for both the docked header and context menu.
pub(crate) fn render_fit_curve_menu(
    ui: &mut Ui,
    base_datasets: &[CachedItemSeries],
    access_state: &mut AccessState,
    in_context_menu: bool,
    fit_status: &FitOverlayStatus,
) {
    let valid: Vec<(usize, &str, usize)> = base_datasets
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.points.len() >= 2)
        .map(|(i, entry)| (i, entry.name.as_str(), entry.points.len()))
        .collect();
    if valid.is_empty() {
        let reason = "Requires a dataset with at least 2 points for curve fitting";
        for preset in FitType::MENU_PRESETS {
            let lbl = preset.label();
            let _ = a11y::focusable_action_button(ui, false, egui::Button::new(lbl), Some(lbl))
                .accessible_tooltip(reason);
        }
        return;
    }
    if let Some(&(first_idx, _, _)) = valid.first()
        && !valid
            .iter()
            .any(|&(idx, _, _)| idx == access_state.fit_dataset_idx)
    {
        access_state.fit_dataset_idx = first_idx;
    }
    render_dataset_selector(ui, &valid, access_state);
    ui.label(RichText::new("Fit Model:").small().weak());
    for preset in FitType::MENU_PRESETS {
        let selected = access_state.fit_model == Some(preset);
        if ui.selectable_label(selected, preset.label()).clicked() {
            access_state.fit_model = Some(preset);
            access_state.show_fit_overlay = true;
            ui.close();
        }
    }
    render_custom_fit_controls(ui, access_state);
    ui.separator();
    ui.checkbox(&mut access_state.show_fit_residuals, "Show Residuals");
    let log_supported = access_state
        .fit_model
        .is_none_or(FitType::supports_log_mode);
    ui.add_enabled_ui(log_supported, |ui| {
        ui.checkbox(&mut access_state.fit_log_mode, "Log Mode (Transformed)")
            .accessible_tooltip(
                "Fit Exponential or Power Law via linearized logarithmic least squares",
            );
    });
    if in_context_menu && access_state.fit_model.is_some() {
        render_context_fit_actions(ui, access_state, fit_status);
    }
}

fn render_context_fit_actions(
    ui: &mut Ui,
    access_state: &mut AccessState,
    fit_status: &FitOverlayStatus,
) {
    ui.separator();
    if fit_status.can_toggle_visibility() {
        let toggle_text = if access_state.show_fit_overlay {
            "Hide Fit"
        } else {
            "Show Fit"
        };
        if ui.button(toggle_text).clicked() {
            access_state.show_fit_overlay = !access_state.show_fit_overlay;
            ui.close();
        }
    }
    if ui.button("Clear Fit").clicked() {
        access_state.fit_model = None;
        access_state.custom_fit_error = None;
        access_state.last_fit_error_announced = None;
        ui.close();
    }
}

fn render_custom_fit_controls(ui: &mut Ui, access_state: &mut AccessState) {
    if !has_custom_fit_callback(ui.ctx()) {
        return;
    }
    let selected = access_state.fit_model == Some(FitType::Custom);
    if ui
        .selectable_label(selected, FitType::Custom.label())
        .clicked()
    {
        access_state.fit_model = Some(FitType::Custom);
        access_state.show_fit_overlay = true;
    }
    if access_state.fit_model == Some(FitType::Custom) {
        ui.add_space(4.0);
        let _ = crate::a11y::labeled_text_edit(
            ui,
            RichText::new("Formula y = f(x) (up to 6 params):").small(),
            egui::TextEdit::singleline(&mut access_state.custom_fit_formula)
                .desired_width(210.0)
                .font(egui::TextStyle::Monospace),
        );
        let _ = crate::a11y::labeled_text_edit(
            ui,
            RichText::new("Initial Seeds (optional CSV):").small(),
            egui::TextEdit::singleline(&mut access_state.custom_fit_seeds_text)
                .hint_text("e.g. 1.0, 0.5, 0.0")
                .desired_width(210.0),
        );
        if let Some(ref err) = access_state.custom_fit_error {
            ui.colored_label(ui.visuals().error_fg_color, err);
        }
    }
}

fn render_dataset_selector(
    ui: &mut Ui,
    valid: &[(usize, &str, usize)],
    access_state: &mut AccessState,
) {
    if valid.len() <= 1 {
        return;
    }
    ui.label(RichText::new("Select Dataset:").small().weak());
    for &(idx, name, len) in valid {
        let label = display_dataset_name(name, idx);
        if ui
            .selectable_label(
                access_state.fit_dataset_idx == idx,
                format!("{label} ({len} pts)"),
            )
            .clicked()
        {
            access_state.fit_dataset_idx = idx;
        }
    }
    ui.separator();
}
