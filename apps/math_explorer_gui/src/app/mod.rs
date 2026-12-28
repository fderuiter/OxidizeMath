#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
pub mod bus;
/// `domain_bar` (a module).
pub mod domain_bar;
mod domain_bar_overflow;
pub(crate) mod global_shortcuts;
#[cfg(target_os = "macos")]
mod macos_menu;
#[cfg(all(test, not(target_os = "macos")))]
#[path = "macos_menu/edit.rs"]
pub(crate) mod macos_menu_edit;
#[cfg(target_os = "macos")]
mod macos_menu_view;
pub use gui_framework::app::palette;
mod palette_dispatch;
mod pane_clone;
mod pane_ops;
mod pane_slots;
/// `preferences` (a module).
pub mod preferences;
pub(crate) mod session;
mod share_link;
pub mod shared_json;
mod state;
pub(crate) mod state_history;
/// `theme` (a module).
pub mod theme;
pub(crate) mod ui_panels;
pub(crate) mod viewport;
mod visibility;
#[cfg(target_arch = "wasm32")]
mod wasm_fonts;
mod workspace_url;
mod workspace_url_pipeline;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_accessibility_prefs;
#[cfg(test)]
mod tests_adaptive_chrome;
#[cfg(test)]
mod tests_cold_start_and_palette;
#[cfg(test)]
mod tests_command_palette;
#[cfg(all(
    test,
    feature = "biology",
    feature = "applied",
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
mod tests_data_bus_coupling;
#[cfg(test)]
mod tests_dataflow_bus;
#[cfg(all(
    test,
    feature = "pure_math",
    feature = "epidemiology",
    feature = "biology",
    feature = "physics"
))]
mod tests_dataflow_pipelines;
#[cfg(test)]
mod tests_diagnostics;
#[cfg(test)]
mod tests_domain_bar;
#[cfg(test)]
mod tests_focus_routing;
#[cfg(test)]
mod tests_history_toolbar;
#[cfg(test)]
mod tests_multi_pane;
#[cfg(test)]
mod tests_multi_pane_a11y;
#[cfg(test)]
mod tests_multi_pane_plot_live;
#[cfg(test)]
mod tests_pane_clone_sync;
#[cfg(test)]
mod tests_pane_isolation;
#[cfg(test)]
mod tests_pointer_targets;
#[cfg(test)]
mod tests_secondary_menus;
#[cfg(test)]
mod tests_session_lifecycle;
#[cfg(test)]
mod tests_shortcuts;
#[cfg(test)]
mod tests_sim_bus;
#[cfg(test)]
mod tests_split_view;
#[cfg(all(
    test,
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
mod tests_tab_cache_perf;
#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests;
#[cfg(all(
    test,
    target_arch = "wasm32",
    feature = "biology",
    feature = "applied",
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
mod wasm_tests_data_bus;

#[allow(unused_imports)]
pub use bus::{
    render_topology_source_bar, DataflowStreamKind, EpidemicTraceSignal, FrameBusContext,
    GraphCsrView, PanePipelineDag, ScalarField2DPayload, SharedGraphSnapshot, SharedNode,
    SharedPointCloud3D, TopologySource, WorkspaceBus, WorkspaceDataBusSnapshot,
    MAX_NEURAL_SHARED_NODES, MAX_SHARED_GRAPH_EDGES, MAX_SHARED_GRAPH_NODES,
};
#[allow(unused_imports)]
pub use domain_bar::AcademicDomain;
#[allow(unused_imports)]
pub use session::{SessionLifecycleState, WorkspaceEnvelope, WorkspaceSessionManager};
pub use shared_json::SharedTabJson;
pub use state::{AppState, MotionPreference, SplitLayoutMode};
#[allow(unused_imports)]
pub use theme::{
    contrast_ratio, contrasting_text_color, focus_outline_color, paint_focus_outline,
    relative_luminance, SemanticPalette, ThemeMode,
};
pub use viewport::compare_sync::ComparisonSyncConfig;
pub use viewport::ViewportLayout;

use crate::command_palette::CommandPalette;
use crate::tabs::ExplorerTab;
use eframe::egui;
use federated_registry::TelemetryEvent;
#[cfg(test)]
use federated_registry::{global_registry, Severity};

pub(in crate::app) struct AppDiagnosticsState {
    pub(in crate::app) diagnostic_events: Vec<TelemetryEvent>,
    pub(in crate::app) show_diagnostics_panel: bool,
    pub(in crate::app) show_info: bool,
    pub(in crate::app) show_warnings: bool,
    pub(in crate::app) show_errors: bool,
}

pub(in crate::app) struct AppChromeState {
    pub(in crate::app) show_help_menu: bool,
    pub(in crate::app) show_accessibility_popover: bool,
    pub(in crate::app) last_synced_theme: Option<ThemeMode>,
    pub(in crate::app) last_synced_prefs: Option<(bool, MotionPreference)>,
    pub(in crate::app) command_palette: CommandPalette,
    pub(in crate::app) url_sync: crate::url_state::UrlSyncController,
}

pub(in crate::app) struct AppLayoutState {
    pub(in crate::app) split_layout_mode: SplitLayoutMode,
    pub(in crate::app) secondary_tab: usize,
    pub(in crate::app) pane_tabs: Vec<usize>,
    pub(in crate::app) pane_slots: pane_slots::SecondaryPaneSlots,
    pub(in crate::app) is_dragging_divider: bool,
    pub(in crate::app) quad_split_ratios: (f32, f32),
    pub(in crate::app) dragging_quad_axes: (bool, bool),
    pub(in crate::app) compare_sync: ComparisonSyncConfig,
}

pub(in crate::app) struct AppBusHub {
    pub(in crate::app) workspace_bus: WorkspaceBus,
    pub(in crate::app) pipeline_dag: PanePipelineDag,
}

/// `MathExplorerApp` (a struct).
pub struct MathExplorerApp {
    pub(super) tabs: Vec<Box<dyn ExplorerTab>>,
    /// `selected_tab` (a struct field).
    pub selected_tab: usize,
    /// `split_ratio` (a struct field).
    pub split_ratio: f32,
    /// `show_starter_gallery` (a struct field).
    pub show_starter_gallery: bool,
    /// `theme` (a struct field).
    pub theme: ThemeMode,
    /// `character_shortcuts_enabled` (a struct field).
    pub character_shortcuts_enabled: bool,
    /// `motion_preference` (a struct field).
    pub motion_preference: MotionPreference,
    /// `session_manager` (a struct field).
    pub session_manager: WorkspaceSessionManager,
    /// `viewport_layout` (a struct field).
    pub viewport_layout: ViewportLayout,
    /// `focused_pane` (a struct field).
    pub focused_pane: usize,
    diagnostics: AppDiagnosticsState,
    chrome: AppChromeState,
    layout: AppLayoutState,
    buses: AppBusHub,
    tab_state_cache: state::TabStateCache,
    last_frame_had_input: bool,
    first_frame_notified: bool,
    pending_focus_prune: bool,
}

impl Default for MathExplorerApp {
    #[allow(clippy::vec_init_then_push)]
    fn default() -> Self {
        let tabs: Vec<Box<dyn ExplorerTab>> = crate::tabs::instantiate_tabs();

        let mut app = Self {
            tabs,
            selected_tab: 0,
            split_ratio: 0.5,
            show_starter_gallery: false,
            theme: ThemeMode::Dark,
            character_shortcuts_enabled: true,
            motion_preference: MotionPreference::System,
            session_manager: WorkspaceSessionManager::new(),
            viewport_layout: ViewportLayout::Single,
            focused_pane: 0,
            diagnostics: AppDiagnosticsState {
                diagnostic_events: Vec::new(),
                show_diagnostics_panel: false,
                show_info: true,
                show_warnings: true,
                show_errors: true,
            },
            chrome: AppChromeState {
                show_help_menu: false,
                show_accessibility_popover: false,
                last_synced_theme: Some(ThemeMode::Dark),
                last_synced_prefs: Some((true, MotionPreference::System)),
                command_palette: CommandPalette::default(),
                url_sync: crate::url_state::UrlSyncController::default(),
            },
            layout: AppLayoutState {
                split_layout_mode: SplitLayoutMode::Single,
                secondary_tab: 1,
                pane_tabs: vec![0, 1, 2, 3],
                pane_slots: pane_slots::SecondaryPaneSlots::default(),
                is_dragging_divider: false,
                quad_split_ratios: (0.5, 0.5),
                dragging_quad_axes: (false, false),
                compare_sync: ComparisonSyncConfig::default(),
            },
            buses: AppBusHub {
                workspace_bus: WorkspaceBus::new(),
                pipeline_dag: PanePipelineDag::default(),
            },
            tab_state_cache: state::TabStateCache::default(),
            last_frame_had_input: false,
            first_frame_notified: false,
            pending_focus_prune: false,
        };
        app.sync_viewport_visibility();
        app
    }
}

/// Fixed ID scope of the menu bar, domain bar, and viewport panels.
pub(crate) const APP_CHROME_SCOPE: &str = "app_chrome";

impl MathExplorerApp {
    /// `new` (an associated function).
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        plot_workbench::install_plot_chrome_hooks();
        #[cfg(target_arch = "wasm32")]
        wasm_fonts::install_compact_fonts(&cc.egui_ctx);
        let mut app = Self::default();
        let restored = theme::init_startup_theme(&mut app, cc);
        crate::url_state::install_browser_history_listeners(&cc.egui_ctx);
        let safe_mode = crate::is_safe_mode_quarantine_active();
        let hydrated = if safe_mode {
            false
        } else {
            app.hydrate_from_browser_url(&cc.egui_ctx, restored)
        };
        if !restored && !hydrated && !safe_mode && crate::starter_gallery::has_any_starter_presets()
        {
            app.show_starter_gallery = true;
        }

        #[cfg(target_os = "macos")]
        macos_menu::setup_macos_menu(&app);

        app
    }

    /// Extracts current application state into an `AppState` struct.
    pub fn get_app_state(&self) -> AppState {
        AppState::extract(self)
    }

    /// Restores application state from an `AppState` struct.
    pub fn apply_app_state(&mut self, app_state: AppState) {
        app_state.apply(self);
        for pane_idx in 1..self.viewport_layout.pane_count() {
            let _ = self.pane_tab_mut(pane_idx);
        }
        self.sync_viewport_visibility();
    }

    /// Serializes the entire application state (selected tab, panel toggles, individual tab states) to JSON.
    #[cfg(test)]
    pub fn save_state_to_json(&self) -> String {
        if self.session_manager.lifecycle_state == SessionLifecycleState::DragEditing {
            self.clear_active_pane_caches();
        }
        serde_json::to_string(&self.get_app_state()).unwrap_or_default()
    }

    /// Deserializes and restores the application state from JSON.
    #[cfg(test)]
    pub fn load_state_from_json(&mut self, json_str: &str) {
        let _ = self.try_load_state_from_json(json_str);
    }

    /// Selects an active tab by index, synchronizing primary pane and emitting accessibility announcements.
    pub fn select_tab(&mut self, ctx: &egui::Context, tab_idx: usize) {
        domain_bar::select_tab(self, ctx, tab_idx);
    }

    /// Assigns a simulation module to a specific viewport pane, synchronizing state and announcing the change.
    pub fn select_pane_tab(&mut self, ctx: &egui::Context, pane_idx: usize, tab_idx: usize) {
        domain_bar::select_pane_tab(self, ctx, pane_idx, tab_idx);
    }

    /// Restores the previous application state from the workspace undo history stack.
    pub fn undo(&mut self) {
        let mut sm = std::mem::take(&mut self.session_manager);
        sm.execute_undo(self);
        self.session_manager = sm;
    }

    /// Re-applies an undone application state from the workspace redo history stack.
    pub fn redo(&mut self) {
        let mut sm = std::mem::take(&mut self.session_manager);
        sm.execute_redo(self);
        self.session_manager = sm;
    }
    #[cfg(test)]
    pub(crate) fn show_help_menu(&self) -> bool {
        self.chrome.show_help_menu
    }

    fn begin_update_frame(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        crate::reflective_ui::slider::reset_frame_sweep_flags(ctx);
        ctx.data_mut(|d| {
            d.insert_temp(
                egui::Id::unique("CMD_REGISTRY"),
                egui_plot::commands::CommandRegistryData::default(),
            );
        });

        theme::sync_frame_theme(self, ctx, frame);
        crate::accessibility::ensure_plot_live_bridge(ctx);
        crate::framework::ensure_custom_fit_bridge(ctx);
        crate::accessibility::sync_context_live_messages(ctx, true);
        crate::audio::sync_browser_speech_option(ctx);
        if ctx.input(|i| {
            i.events
                .iter()
                .any(|e| matches!(e, egui::Event::WindowFocused(false)))
        }) {
            crate::audio::notify_window_blurred();
        }

        self.flush_stale_pane_focus(ctx);
        let mut session_mgr = std::mem::take(&mut self.session_manager);
        session_mgr.register_and_check_shortcuts(ctx, self);
        session_mgr.poll(self, ctx);
        self.session_manager = session_mgr;
        theme::sync_frame_theme(self, ctx, frame);
    }

    fn render_top_chrome_and_viewports(
        &mut self,
        root_ui: &mut egui::Ui,
        frame: &mut eframe::Frame,
    ) {
        #[cfg(target_os = "macos")]
        {
            macos_menu::sync_macos_edit_menu(self);
            macos_menu::handle_macos_menu_events(self, &root_ui.ctx().clone());
            if self.session_manager.toast().is_some() {
                egui::Panel::top("toast_panel").show(root_ui, |ui| {
                    self.session_manager.render_toast(ui);
                });
            }
        }

        // Root panels share one auto-ID counter, so a fixed scope keeps widget IDs (and with them
        // keyboard focus) stable when the diagnostics panel or toast appears above this chrome.
        let chrome = egui::UiBuilder::new().scope_id(egui::Id::unique(APP_CHROME_SCOPE));
        root_ui.scope_builder(chrome, |ui| self.render_chrome_and_viewports(ui, frame));
    }

    fn render_chrome_and_viewports(&mut self, root_ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = &root_ui.ctx().clone();
        #[cfg(not(target_os = "macos"))]
        egui::Panel::top("main_menu").show(root_ui, |ui| {
            ui_panels::render_main_menu(self, ctx, ui);
        });

        egui::Panel::top("domain_switcher_bar")
            .exact_size(34.0)
            .show(root_ui, |ui| {
                domain_bar::render_domain_switcher_bar(self, ctx, ui);
            });

        let active_layout = global_shortcuts::resolve_active_viewport_layout(self);
        self.prune_inactive_pane_slots(active_layout.pane_count());
        domain_bar::poll_cross_tab_tool_handoffs(self, ctx);
        self.sync_viewport_visibility();
        self.sync_workspace_history_bridge(ctx);
        bus::project_frame_bus_context(self, ctx);

        if active_layout != ViewportLayout::Single {
            viewport::render_multi_pane_manager(self, root_ui, frame);
            self.prune_incompatible_pipeline_links();
        } else {
            viewport::render_single_pane_viewport(self, root_ui, frame);
        }
        bus::commit_frame_bus_context(self, ctx);
        session::shortcuts::drain_workspace_history_bridge(self, ctx);
    }
}

impl eframe::App for MathExplorerApp {
    fn ui(&mut self, root_ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = &root_ui.ctx().clone();
        // The app registers its own Ctrl+Q/Cmd+Q command, which stays blocked while a modal is open.
        ctx.options_mut(|o| o.quit_shortcuts.clear());
        self.begin_update_frame(ctx, frame);
        global_shortcuts::register_and_handle_global_shortcuts(self, ctx);
        global_shortcuts::poll_and_render_diagnostics(self, root_ui);
        self.render_top_chrome_and_viewports(root_ui, frame);

        ui_panels::render_help_window_for_app(self, ctx);
        palette_dispatch::render_global_starter_gallery(self, ctx);
        palette_dispatch::apply_command_palette_selection(self, ctx);
        let pop = &mut self.chrome.show_accessibility_popover;
        crate::accessibility::popover::render_accessibility_popover(ctx, pop);
        self.sync_viewport_visibility();
        crate::accessibility::sync_context_live_messages(ctx, false);
        crate::accessibility::emit_live_region_accesskit_nodes(ctx);

        self.last_frame_had_input =
            state::has_frame_input(ctx) || crate::reflective_ui::slider::has_sweep_mutation(ctx);
        let mut session_manager = std::mem::take(&mut self.session_manager);
        session_manager.track_frame_changes(ctx, self);
        self.session_manager = session_manager;
        #[cfg(target_os = "macos")]
        macos_menu::sync_macos_edit_menu(self);
        crate::framework::record_focused_widget_type_from_output(ctx);
        theme::sync_frame_theme(self, ctx, frame);
        self.tick_url_sync(ctx);
        if !self.first_frame_notified {
            self.first_frame_notified = true;
            crate::notify_first_interactive_frame_rendered();
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        session::persistence::save_envelope_to_storage(self, storage);
    }
    fn auto_save_interval(&self) -> std::time::Duration {
        std::time::Duration::from_secs(5)
    }
    #[cfg(target_arch = "wasm32")]
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}
