//! Curve-fit copy/save action buttons for [`crate::fit_export`].

use egui::{Button, Ui};

#[cfg(not(test))]
use crate::export::save_file_dialog;
use crate::{
    a11y::{AccessibleTooltipExt as _, focusable_action_button},
    fit::FitResult,
};

use super::dataset_slug;

fn render_fit_copy_buttons(
    ui: &mut Ui,
    fit_res: &FitResult,
    enabled: bool,
    toast: &mut Option<(String, bool)>,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if focusable_action_button(
            ui,
            enabled,
            Button::new("📋 .tex").small(),
            Some("Copy Fit LaTeX"),
        )
        .accessible_tooltip("Copy fitted LaTeX equation to clipboard")
        .clicked()
        {
            handle_fit_copy(ui, fit_res.to_latex(), "LaTeX fit equation", toast);
        }
        if focusable_action_button(
            ui,
            enabled,
            Button::new("📋 .rs").small(),
            Some("Copy Fit Rust"),
        )
        .accessible_tooltip("Copy standalone Rust fit evaluator to clipboard")
        .clicked()
        {
            handle_fit_copy(ui, fit_res.to_rust_fn(), "Rust fit evaluator", toast);
        }
        if focusable_action_button(
            ui,
            enabled,
            Button::new("📋 .py").small(),
            Some("Copy Fit Python"),
        )
        .accessible_tooltip("Copy Python numpy fit evaluator to clipboard")
        .clicked()
        {
            handle_fit_copy(ui, fit_res.to_python_fn(), "Python fit evaluator", toast);
        }
    });
}

fn render_fit_save_buttons(
    ui: &mut Ui,
    fit_res: &FitResult,
    slug: &str,
    enabled: bool,
    toast: &mut Option<(String, bool)>,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if focusable_action_button(
            ui,
            enabled,
            Button::new("💾 .tex").small(),
            Some("Save Fit .tex"),
        )
        .accessible_tooltip("Save fitted LaTeX equation as .tex file")
        .clicked()
        {
            handle_fit_save(
                ui,
                fit_res.to_latex(),
                &format!("{slug}_fit.tex"),
                "LaTeX Equation",
                "tex",
                toast,
            );
        }
        if focusable_action_button(
            ui,
            enabled,
            Button::new("💾 .rs").small(),
            Some("Save Fit .rs"),
        )
        .accessible_tooltip("Save standalone Rust fit evaluator as .rs file")
        .clicked()
        {
            handle_fit_save(
                ui,
                fit_res.to_rust_fn(),
                &format!("{slug}_fit.rs"),
                "Rust Source",
                "rs",
                toast,
            );
        }
        if focusable_action_button(
            ui,
            enabled,
            Button::new("💾 .py").small(),
            Some("Save Fit .py"),
        )
        .accessible_tooltip("Save Python numpy fit evaluator as .py file")
        .clicked()
        {
            handle_fit_save(
                ui,
                fit_res.to_python_fn(),
                &format!("{slug}_fit.py"),
                "Python Script",
                "py",
                toast,
            );
        }
    });
}

pub(crate) fn render_fit_overlay_actions(
    ui: &mut Ui,
    fit_res: &FitResult,
    toast: &mut Option<(String, bool)>,
) {
    let enabled = fit_res.has_finite_coefficients();
    let slug = dataset_slug(&fit_res.dataset_name);
    render_fit_copy_buttons(ui, fit_res, enabled, toast);
    render_fit_save_buttons(ui, fit_res, &slug, enabled, toast);
}

fn handle_fit_copy(
    ui: &Ui,
    payload: Result<String, String>,
    label: &str,
    toast: &mut Option<(String, bool)>,
) {
    match payload {
        Ok(text) => {
            ui.ctx().copy_text(text.clone());
            #[cfg(not(test))]
            let _ = crate::export::copy_text_to_clipboard(&text);
            let msg = format!("Copied {label} to clipboard.");
            *toast = Some((msg.clone(), false));
            crate::emit_plot_live_message(ui.ctx(), msg, false);
        }
        Err(err) => {
            *toast = Some((err.clone(), true));
            crate::emit_plot_live_message(ui.ctx(), err, true);
        }
    }
}

fn handle_fit_save(
    ui: &Ui,
    payload: Result<String, String>,
    filename: &str,
    filter_name: &str,
    ext: &str,
    toast: &mut Option<(String, bool)>,
) {
    match payload {
        Ok(text) => {
            #[cfg(not(test))]
            save_file_dialog(filename, text.as_bytes(), filter_name, &[ext]);
            #[cfg(test)]
            let _ = (filename, text, filter_name, ext);
            let msg = format!("Saved {filename}.");
            crate::emit_plot_live_message(ui.ctx(), msg.clone(), false);
            *toast = Some((msg, false));
        }
        Err(err) => {
            crate::emit_plot_live_message(ui.ctx(), err.clone(), true);
            *toast = Some((err, true));
        }
    }
}
