#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub use gui_framework::app::theme::*;

use eframe::egui;

/// Host no-op stub for [`sync_document_theme`] outside `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn sync_document_theme(theme: ThemeMode) {
    let _ = resolve_document_theme_metadata(theme, false, false);
}

/// Extracts an explicit [`ThemeMode`] from valid raw `AppState` or versioned `WorkspaceEnvelope` JSON.
pub(crate) fn extract_explicit_theme_from_json(json_str: &str) -> Option<ThemeMode> {
    let cleaned = plot_workbench::export::strip_utf8_bom(json_str);
    let val: serde_json::Value = serde_json::from_str(cleaned).ok()?;
    let theme_str = if val.get("schema_version").is_some() {
        val.get("app_state")?.get("theme")?.as_str()?
    } else {
        val.get("theme")?.as_str()?
    };
    let explicit = ThemeMode::from_token(theme_str)?;
    super::WorkspaceSessionManager::default()
        .parse_envelope(cleaned)
        .ok()
        .map(|_| explicit)
}

#[cfg(target_arch = "wasm32")]
fn read_preserved_dom_theme() -> Option<ThemeMode> {
    let root = web_sys::window()?.document()?.document_element()?;
    let raw = root
        .get_attribute("data-preserved-theme")
        .or_else(|| root.get_attribute("data-theme"))?;
    ThemeMode::from_token(&raw)
}

#[cfg(not(target_arch = "wasm32"))]
const fn read_preserved_dom_theme() -> Option<ThemeMode> {
    None
}

/// Initializes startup theme from browser/OS detection, restores `eframe::APP_KEY`, and syncs DOM.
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
    app.chrome.last_synced_prefs = Some((app.character_shortcuts_enabled, app.motion_preference));
    publish_input_and_motion_preferences(
        &cc.egui_ctx,
        app.character_shortcuts_enabled,
        app.motion_preference,
    );
    restored_from_storage
}

/// Synchronizes `egui` visuals, DOM theme metadata, and immediate `eframe::Storage` persistence.
pub(crate) fn sync_theme_with_storage(
    app: &mut super::MathExplorerApp,
    ctx: &egui::Context,
    storage: Option<&mut (dyn eframe::Storage + '_)>,
) {
    publish_input_and_motion_preferences(
        ctx,
        app.character_shortcuts_enabled,
        app.motion_preference,
    );
    let target_visuals = app.theme.visuals();
    let target_egui_theme = app.theme.egui_theme();
    if ctx.theme() != target_egui_theme || ctx.global_style().visuals != target_visuals {
        app.theme.apply_to_context(ctx);
    }
    let current_prefs = (app.character_shortcuts_enabled, app.motion_preference);
    let theme_changed = app.chrome.last_synced_theme != Some(app.theme);
    let prefs_changed = app.chrome.last_synced_prefs != Some(current_prefs);
    if theme_changed || prefs_changed {
        if theme_changed {
            sync_document_theme(app.theme);
            app.chrome.last_synced_theme = Some(app.theme);
        }
        app.chrome.last_synced_prefs = Some(current_prefs);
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

#[cfg(all(test, target_arch = "wasm32"))]
#[path = "theme_wasm_tests.rs"]
mod wasm_tests;
