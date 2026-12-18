//! Overlay copy and file-save buttons for [`crate::fit::FitResult`] badges.

use egui::{Button, Ui};

use crate::a11y::{AccessibleTooltipExt as _, focusable_action_button};
#[cfg(not(test))]
use crate::export::save_file_dialog;
use crate::fit::FitResult;

fn dataset_slug(name: &str) -> String {
    let slug: String = name
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let trimmed = slug.trim_matches('_');
    if trimmed.is_empty() {
        "regression".to_string()
    } else {
        trimmed.to_string()
    }
}

pub(crate) fn render_fit_overlay_actions(
    ui: &mut Ui,
    fit_res: &FitResult,
    toast: &mut Option<(String, bool)>,
) {
    let enabled = fit_res.has_finite_coefficients();
    let slug = dataset_slug(&fit_res.dataset_name);
    render_copy_row(ui, enabled, fit_res, toast);
    render_save_row(ui, enabled, &slug, fit_res, toast);
}

fn render_copy_row(
    ui: &mut Ui,
    enabled: bool,
    fit_res: &FitResult,
    toast: &mut Option<(String, bool)>,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if focusable_action_button(
            ui,
            enabled,
            Button::new("📋 .tex").min_size(egui::vec2(24.0, 24.0)),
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
            Button::new("📋 .rs").min_size(egui::vec2(24.0, 24.0)),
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
            Button::new("📋 .py").min_size(egui::vec2(24.0, 24.0)),
            Some("Copy Fit Python"),
        )
        .accessible_tooltip("Copy Python numpy fit evaluator to clipboard")
        .clicked()
        {
            handle_fit_copy(ui, fit_res.to_python_fn(), "Python fit evaluator", toast);
        }
    });
}

fn render_save_row(
    ui: &mut Ui,
    enabled: bool,
    slug: &str,
    fit_res: &FitResult,
    toast: &mut Option<(String, bool)>,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if focusable_action_button(
            ui,
            enabled,
            Button::new("💾 .tex").min_size(egui::vec2(24.0, 24.0)),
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
            Button::new("💾 .rs").min_size(egui::vec2(24.0, 24.0)),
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
            Button::new("💾 .py").min_size(egui::vec2(24.0, 24.0)),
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

fn handle_fit_copy(
    ui: &Ui,
    payload: Result<String, crate::PlotWorkbenchError>,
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
            crate::a11y::emit_plot_live_message(ui.ctx(), msg, false);
        }
        Err(err) => {
            let msg = err.to_string();
            *toast = Some((msg.clone(), true));
            crate::a11y::emit_plot_live_message(ui.ctx(), msg, true);
        }
    }
}

fn handle_fit_save(
    ui: &Ui,
    payload: Result<String, crate::PlotWorkbenchError>,
    filename: &str,
    filter_name: &str,
    ext: &str,
    toast: &mut Option<(String, bool)>,
) {
    match payload {
        Ok(text) => {
            #[cfg(test)]
            let _ = (&text, filter_name, ext);
            #[cfg(not(test))]
            save_file_dialog(filename, text.as_bytes(), filter_name, &[ext]);
            let msg = format!("Saved {filename}.");
            *toast = Some((msg.clone(), false));
            crate::a11y::emit_plot_live_message(ui.ctx(), msg, false);
        }
        Err(err) => {
            let msg = err.to_string();
            *toast = Some((msg.clone(), true));
            crate::a11y::emit_plot_live_message(ui.ctx(), msg, true);
        }
    }
}
