//! Application-level URL fragment hydration, 300 ms debounced `replaceState` sync,
//! and `File` menu clipboard share-link controls for [`MathExplorerApp`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::MathExplorerApp;
use crate::url_state::{
    parse_workspace_or_share_location, read_browser_location_parts,
    read_self_synced_history_metadata, SelfSyncHistoryMetadata, UrlStateSignature,
    URL_SYNC_DEBOUNCE_MS,
};
use eframe::egui;
use federated_registry::Severity;
use std::time::Duration;

const APP_SHARE_CLIPBOARD_ID: &str = "app_share_clipboard_status";

impl MathExplorerApp {
    /// Captures the O(1) shareable URL signature for the active single-pane or multi-pane workspace.
    #[must_use]
    pub fn current_url_signature(&self) -> UrlStateSignature {
        super::workspace_url::capture_workspace_url_signature(self)
    }

    /// Encodes the active workspace (`#tab=...` for <= 4 KiB single panes, `&pipe=...` for compact
    /// linked pipelines, or `#ws=...` for multi-pane / larger states up to 32 KiB).
    pub fn encode_current_share_fragment(&self) -> Result<String, String> {
        super::workspace_url::encode_workspace_or_single_fragment(self)
    }

    /// Encodes a full shareable web URL (`https://...#tab=...` or `https://...#ws=...`) for the workspace.
    pub fn encode_current_share_url(&self) -> Result<String, String> {
        let fragment = self.encode_current_share_fragment()?;
        Ok(crate::url_state::build_share_url_from_fragment(&fragment))
    }

    /// Copies a shareable web URL for the active workspace to the clipboard.
    pub fn copy_current_share_link(&mut self, ctx: &egui::Context) {
        match self.encode_current_share_url() {
            Ok(url) => {
                let status_id = egui::Id::new(APP_SHARE_CLIPBOARD_ID);
                let ctx_cb = ctx.clone();
                crate::url_state::copy_share_url_to_clipboard(ctx, url, move |res| {
                    let entry = match res {
                        Ok(()) => (false, String::new()),
                        Err(err) => (true, err),
                    };
                    ctx_cb.data_mut(|d| d.insert_temp(status_id, entry));
                });
                self.poll_share_clipboard_status(ctx);
            }
            Err(err) => {
                let msg = format!("Failed to copy share link: {err}");
                self.session_manager.set_toast(msg.clone(), true);
                crate::accessibility::announce_live_assertive_status(ctx, &msg);
            }
        }
    }

    pub(super) fn poll_share_clipboard_status(&mut self, ctx: &egui::Context) {
        let status_id = egui::Id::new(APP_SHARE_CLIPBOARD_ID);
        let Some((is_err, err)) = ctx.data_mut(|d| d.remove_temp::<(bool, String)>(status_id))
        else {
            return;
        };
        if is_err {
            let msg = format!("Failed to copy share link: {err}");
            self.session_manager.set_toast(msg.clone(), true);
            crate::accessibility::announce_live_assertive_status(ctx, &msg);
        } else {
            let msg = "Copied shareable simulation link to clipboard";
            self.session_manager.set_toast(msg, false);
            crate::accessibility::announce_live_status(ctx, msg);
        }
    }

    /// Hydrates from `window.location.hash` / `window.location.search` on startup:
    /// - Keeps the `WorkspaceEnvelope` + undo stack restored from `localStorage` when `History.state`
    ///   proves the current URL was self-synced by this tab (across reloads and WebGL recovery).
    /// - Pushes the restored workspace onto `undo_stack` before applying an external share URL.
    pub(crate) fn hydrate_from_browser_url(
        &mut self,
        ctx: &egui::Context,
        restored_from_storage: bool,
    ) -> bool {
        if let Some((hash, search)) = read_browser_location_parts() {
            return self.hydrate_startup_location_strings(
                &hash,
                &search,
                Some(ctx),
                restored_from_storage,
            );
        }
        false
    }

    fn should_prefer_storage_over_self_synced_url(&self, meta: &SelfSyncHistoryMetadata) -> bool {
        let (storage_rev, storage_ts_ms) = self.session_manager.storage_freshness();
        if let (Some(url_rev), Some(s_rev)) = (meta.revision, storage_rev) {
            if url_rev > s_rev {
                return false;
            }
        }
        if let (Some(url_ts), Some(s_ts)) = (meta.synced_at_ms, storage_ts_ms) {
            if url_ts > s_ts {
                return false;
            }
        }
        if meta.revision.is_some()
            && storage_rev.is_none()
            && meta.synced_at_ms.is_some()
            && storage_ts_ms.is_none()
        {
            return false;
        }
        true
    }

    pub(crate) fn hydrate_startup_location_strings(
        &mut self,
        hash: &str,
        search: &str,
        ctx: Option<&egui::Context>,
        restored_from_storage: bool,
    ) -> bool {
        if restored_from_storage {
            if let Some(meta) = read_self_synced_history_metadata(hash, search) {
                if self.should_prefer_storage_over_self_synced_url(&meta) {
                    self.chrome
                        .url_sync
                        .mark_synced(self.current_url_signature(), Some(hash.to_string()));
                    return true;
                }
            }
        }
        let prev_state = restored_from_storage.then(|| self.get_app_state());
        let parsed = match parse_workspace_or_share_location(hash, search) {
            Ok(Some(p)) => p,
            Ok(None) => return false,
            Err(err) => {
                self.record_invalid_share_url(String::from(err), ctx);
                return false;
            }
        };
        super::workspace_url::hydrate_parsed_location(self, parsed, ctx, prev_state)
            .unwrap_or(false)
    }

    /// Parses and applies `hash` (with `search` query-parameter fallback) to the workspace,
    /// returning `Ok(true)` if a shared simulation/workspace link was hydrated, `Ok(false)` if no
    /// share parameters were present, or `Err(reason)` after safely recording warnings on invalid input.
    #[cfg(test)]
    pub fn apply_share_location_strings(
        &mut self,
        hash: &str,
        search: &str,
        ctx: Option<&egui::Context>,
    ) -> Result<bool, String> {
        let parsed = match parse_workspace_or_share_location(hash, search) {
            Ok(Some(params)) => params,
            Ok(None) => return Ok(false),
            Err(err) => {
                let err_msg = err.to_string();
                self.record_invalid_share_url(err_msg.clone(), ctx);
                return Err(err_msg);
            }
        };
        super::workspace_url::hydrate_parsed_location(self, parsed, ctx, None)
    }

    pub(super) fn record_invalid_share_url(&mut self, err: String, ctx: Option<&egui::Context>) {
        self.chrome
            .url_sync
            .suppress_initial_overwrite(self.current_url_signature());
        let warning = format!("Invalid shared simulation link ignored: {err}");
        self.session_manager.set_toast(warning.clone(), true);
        crate::telemetry::emit_telemetry(
            "UrlState",
            Severity::Warning,
            warning.clone(),
            std::collections::HashMap::new(),
        );
        if let Some(egui_ctx) = ctx {
            crate::accessibility::announce_live_assertive_status(egui_ctx, &warning);
        }
        crate::accessibility::announce_status_with_priority(&warning, "assertive");
    }

    /// Drains queued `hashchange`/`popstate` navigations, registers `Ctrl+Shift+L` / `Cmd+Shift+L`
    /// in `CMD_REGISTRY`, and drains clipboard callbacks prior to rendering menus and viewports.
    pub(crate) fn poll_share_shortcut_and_clipboard(&mut self, ctx: &egui::Context) {
        super::workspace_url::drain_browser_url_navigations(self, ctx);
        self.poll_share_clipboard_status(ctx);

        let modifiers = if cfg!(target_os = "macos") {
            egui::Modifiers::MAC_CMD | egui::Modifiers::SHIFT
        } else {
            egui::Modifiers::CTRL | egui::Modifiers::SHIFT
        };
        let allowed = !self.has_active_modal_or_popup(ctx);
        let shortcut_triggered = super::global_shortcuts::register_and_check_shortcut_if_allowed(
            ctx,
            super::global_shortcuts::DesktopShortcutSpec {
                name: "Copy Share Link",
                description: "Copy a shareable simulation URL for the active workspace",
                trigger: egui_plot::commands::CommandTrigger::Shortcut(modifiers, egui::Key::L),
                context_name: "Global",
            },
            None,
            allowed,
        );
        if shortcut_triggered {
            self.copy_current_share_link(ctx);
        }
    }

    /// Polls end-of-frame clipboard status and 300 ms debounced `History::replaceState` sync.
    pub(crate) fn tick_url_sync(&mut self, ctx: &egui::Context) {
        self.poll_share_clipboard_status(ctx);

        let pointer_or_sweep_active = ctx.input(|i| i.pointer.any_down())
            || self.layout.is_dragging_divider
            || self.layout.dragging_quad_axes != (false, false)
            || crate::reflective_ui::slider::has_active_sweeps(ctx);
        let now = crate::web_io::PlatformInstant::now();
        self.poll_url_sync_at(ctx, pointer_or_sweep_active, now);
    }

    /// Advances the debounced URL synchronization state machine at `now`.
    pub fn poll_url_sync_at(
        &mut self,
        ctx: &egui::Context,
        pointer_down: bool,
        now: crate::web_io::PlatformInstant,
    ) {
        let mut sync = std::mem::take(&mut self.chrome.url_sync);
        let sig = self.current_url_signature();
        let remaining = sync.poll_with_now(
            sig,
            pointer_down,
            now,
            Duration::from_millis(URL_SYNC_DEBOUNCE_MS),
            || self.encode_current_share_fragment(),
        );
        self.chrome.url_sync = sync;
        if let Some(wait) = remaining {
            ctx.request_repaint_after(wait.max(Duration::from_millis(16)));
        }
    }

    /// Opens the global starter gallery modal and announces the action.
    pub fn open_starter_gallery(&mut self, ctx: &egui::Context) {
        super::palette_dispatch::open_starter_gallery(self, ctx);
    }

    /// Launches a starter gallery card inside `pane_idx`.
    pub fn launch_starter_card_in_pane(
        &mut self,
        ctx: &egui::Context,
        pane_idx: usize,
        card: crate::starter_gallery::StarterCard,
    ) {
        super::palette_dispatch::launch_starter_card_in_pane(self, ctx, pane_idx, card);
    }

    /// Executes a command palette selection against the active workspace.
    pub fn execute_palette_selection(
        &mut self,
        ctx: &egui::Context,
        selection: crate::command_palette::PaletteSelection,
    ) {
        super::palette_dispatch::execute_palette_selection(self, ctx, selection);
    }

    pub(crate) fn apply_deferred_starter_gallery_selection(
        &mut self,
        ctx: &egui::Context,
        pane_idx: usize,
        id_source: &str,
        is_open: bool,
        selected: Option<crate::starter_gallery::GallerySelection>,
    ) {
        super::palette_dispatch::apply_deferred_starter_gallery_selection(
            self, ctx, pane_idx, id_source, is_open, selected,
        );
    }

    /// Returns `true` if there is at least one undoable state in the workspace history stack.
    pub fn can_undo(&self) -> bool {
        self.session_manager.can_undo()
    }

    /// Returns `true` if there is at least one redoable state in the workspace history stack.
    pub fn can_redo(&self) -> bool {
        self.session_manager.can_redo()
    }

    /// Updates the character-key shortcut preference, publishes it to `ctx`, and announces the change.
    pub fn set_character_shortcuts_enabled(&mut self, ctx: &egui::Context, enabled: bool) {
        super::preferences::set_character_shortcuts_enabled(self, ctx, enabled);
    }

    /// Updates the motion preference, publishes effective reduced motion to `ctx`, and announces the change.
    pub fn set_motion_preference(
        &mut self,
        ctx: &egui::Context,
        preference: super::MotionPreference,
    ) {
        super::preferences::set_motion_preference(self, ctx, preference);
    }

    pub(crate) fn has_active_modal_or_popup(&self, ctx: &egui::Context) -> bool {
        super::global_shortcuts::has_active_modal_or_popup(self, ctx)
    }

    pub(crate) fn sync_workspace_history_bridge(&self, ctx: &egui::Context) {
        super::session::shortcuts::sync_workspace_history_bridge(self, ctx);
    }

    pub(crate) fn try_load_state_from_json(&mut self, json_str: &str) -> bool {
        super::session::persistence::try_load_state_from_json(self, json_str)
    }

    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn capture_recovery_snapshot_with_ctx(
        &mut self,
        ctx: Option<&egui::Context>,
    ) -> super::session::recovery::WorkspaceRecoverySnapshot {
        super::session::recovery::capture_recovery_snapshot_with_ctx(self, ctx)
    }

    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn restore_recovery_snapshot(
        &mut self,
        snapshot: &super::session::recovery::WorkspaceRecoverySnapshot,
        ctx: &egui::Context,
    ) {
        super::session::recovery::restore_recovery_snapshot(self, snapshot, ctx);
    }

    #[cfg(test)]
    pub(crate) fn apply_external_browser_navigation(
        &mut self,
        hash: &str,
        search: &str,
        ctx: &egui::Context,
    ) {
        super::workspace_url::apply_external_browser_navigation(self, hash, search, ctx);
    }
}

#[cfg(test)]
impl MathExplorerApp {
    pub(crate) fn capture_recovery_snapshot(
        &mut self,
    ) -> super::session::recovery::WorkspaceRecoverySnapshot {
        super::session::recovery::capture_recovery_snapshot(self)
    }

    pub(super) fn resolve_active_viewport_layout(&mut self) -> super::ViewportLayout {
        super::global_shortcuts::resolve_active_viewport_layout(self)
    }

    #[cfg(all(
        feature = "ai",
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn reset_tabs_for_test(&mut self, dirty_indices: &[usize]) {
        super::workspace_url::reset_tabs_for_test(self, dirty_indices);
    }

    #[cfg(all(feature = "pure_math", feature = "ai", feature = "epidemiology"))]
    pub(crate) fn command_palette_mut(&mut self) -> &mut crate::command_palette::CommandPalette {
        &mut self.chrome.command_palette
    }

    #[cfg(all(feature = "pure_math", feature = "ai", feature = "epidemiology"))]
    pub(crate) fn set_show_help_menu(&mut self, open: bool) {
        self.chrome.show_help_menu = open;
    }

    #[cfg(all(feature = "pure_math", feature = "ai", feature = "epidemiology"))]
    pub(crate) fn show_diagnostics_panel(&self) -> bool {
        self.diagnostics.show_diagnostics_panel
    }

    #[cfg(all(
        feature = "actuarial",
        feature = "ai",
        feature = "analytics",
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "cs",
        feature = "economics",
        feature = "engineering",
        feature = "epidemiology",
        feature = "finance",
        feature = "medicine",
        feature = "or",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn pane_tabs(&self) -> &[usize] {
        &self.layout.pane_tabs
    }

    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn quad_split_ratios(&self) -> (f32, f32) {
        self.layout.quad_split_ratios
    }

    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn set_quad_split_ratios(&mut self, ratios: (f32, f32)) {
        self.layout.quad_split_ratios = ratios;
    }

    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn compare_sync(&self) -> super::ComparisonSyncConfig {
        self.layout.compare_sync
    }

    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn set_compare_sync(&mut self, cfg: super::ComparisonSyncConfig) {
        self.layout.compare_sync = cfg;
    }

    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn pipeline_dag(&self) -> &super::bus::PanePipelineDag {
        &self.buses.pipeline_dag
    }

    pub(crate) fn url_sync_last_fragment_for_test(&self) -> Option<&str> {
        self.chrome.url_sync.last_synced_fragment()
    }
}

/// Renders the `🔗 Copy Share Link` entry inside the non-macOS `File` menu.
#[cfg(any(not(target_os = "macos"), test))]
pub(super) fn render_file_share_menu_item(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
) {
    let shortcut = if cfg!(target_os = "macos") {
        "Cmd+Shift+L"
    } else {
        "Ctrl+Shift+L"
    };
    if ui
        .add(egui::Button::new("🔗 Copy Share Link").shortcut_text(shortcut))
        .clicked()
    {
        app.copy_current_share_link(ctx);
        ui.close();
    }
}

#[cfg(test)]
mod freshness_tests {
    use crate::app::MathExplorerApp;
    use crate::url_state::{with_mock_self_synced_metadata, SelfSyncHistoryMetadata};

    #[test]
    fn test_newer_url_revision_or_timestamp_overrides_stale_storage() {
        let mut app = MathExplorerApp::default();
        app.session_manager.last_loaded_storage_revision = Some(4);
        app.session_manager.last_loaded_storage_timestamp_ms = Some(2_000);

        let newer_rev = SelfSyncHistoryMetadata {
            revision: Some(5),
            synced_at_ms: Some(1_000),
        };
        assert!(!app.should_prefer_storage_over_self_synced_url(&newer_rev));

        app.session_manager.last_loaded_storage_revision = None;
        app.session_manager.last_loaded_storage_timestamp_ms = Some(4_000);
        let newer_ts = SelfSyncHistoryMetadata {
            revision: None,
            synced_at_ms: Some(5_000),
        };
        assert!(!app.should_prefer_storage_over_self_synced_url(&newer_ts));

        app.session_manager.last_loaded_storage_revision = Some(5);
        app.session_manager.last_loaded_storage_timestamp_ms = Some(5_000);
        let same_or_newer_storage = SelfSyncHistoryMetadata {
            revision: Some(5),
            synced_at_ms: Some(5_000),
        };
        assert!(app.should_prefer_storage_over_self_synced_url(&same_or_newer_storage));
    }

    #[test]
    fn test_hydrate_startup_location_loads_newer_tab_url_over_older_storage() {
        let mut app = MathExplorerApp::default();
        app.session_manager.last_loaded_storage_revision = Some(2);
        app.session_manager.last_loaded_storage_timestamp_ms = Some(1_000);
        let initial_tab = app.selected_tab;
        let target_tab = app
            .tabs
            .iter()
            .position(|t| t.url_slug() != app.tabs[initial_tab].url_slug())
            .expect("at least two tabs");
        let target_slug = app.tabs[target_tab].url_slug().to_string();
        let frag = format!("#tab={target_slug}");

        with_mock_self_synced_metadata(&frag, Some(4), Some(2_000), || {
            app.hydrate_startup_location_strings(&frag, "", None, true);
        });
        assert_eq!(app.selected_tab, target_tab);
    }
}
