//! Re-exports canonical WCAG 2.2 AA theme types from [`math_explorer_gui_framework`].

pub use math_explorer_gui_framework::app::theme::*;

use eframe::egui;

pub(super) fn init_startup_theme(
    app: &mut super::MathExplorerApp,
    cc: &eframe::CreationContext<'_>,
) -> bool {
    let detected = read_preserved_dom_theme().unwrap_or_else(|| detect_startup_theme(cc));
    app.theme = detected;
    let mut restored_from_storage = false;
    if let Some(storage) = cc.storage {
        if let Some(state_str) = storage.get_string(eframe::APP_KEY) {
            let explicit_theme = extract_explicit_theme_from_json(&state_str);
            restored_from_storage = app.try_load_state_from_json(&state_str);
            if explicit_theme.is_none() {
                app.theme = detected;
            }
        }
    }
    app.theme.apply_to_context(&cc.egui_ctx);
    sync_document_theme(app.theme);
    app.chrome.last_synced_theme = Some(app.theme);
    restored_from_storage
}

pub(crate) fn sync_theme_with_storage(
    app: &mut super::MathExplorerApp,
    ctx: &egui::Context,
    storage: Option<&mut (dyn eframe::Storage + '_)>,
) {
    let target_visuals = app.theme.visuals();
    let target_egui_theme = app.theme.egui_theme();
    if ctx.theme() != target_egui_theme || ctx.style().visuals != target_visuals {
        app.theme.apply_to_context(ctx);
    }
    if app.chrome.last_synced_theme != Some(app.theme) {
        sync_document_theme(app.theme);
        app.chrome.last_synced_theme = Some(app.theme);
        if let Some(storage) = storage {
            use eframe::App as _;
            app.save(storage);
            storage.flush();
        }
        ctx.request_repaint();
    }
}

/// Per-frame theme synchronization hook invoked by `<MathExplorerApp as eframe::App>::update`.
pub(super) fn sync_frame_theme(
    app: &mut super::MathExplorerApp,
    ctx: &egui::Context,
    frame: &mut eframe::Frame,
) {
    sync_theme_with_storage(app, ctx, frame.storage_mut());
}

#[cfg(test)]
#[path = "theme_palette_tests.rs"]
mod palette_tests;

#[cfg(test)]
#[path = "theme_tests.rs"]
mod tests;
