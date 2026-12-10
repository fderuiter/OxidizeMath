#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub use super::preferences::MotionPreference;
use super::theme::ThemeMode;
use super::viewport::compare_sync::ComparisonSyncConfig;
use super::viewport::ViewportLayout;
use super::SharedTabJson;
use crate::tabs::ExplorerTab;
use eframe::egui;
use std::cell::RefCell;
use std::collections::HashMap;

/// Layout mode for the main simulation viewport container.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplitLayoutMode {
    /// Single viewport rendering one active module.
    #[default]
    Single,
    /// Dual viewport split horizontally (left and right panes).
    Horizontal,
    /// Dual viewport split vertically (top and bottom panes).
    Vertical,
}

impl SplitLayoutMode {
    /// Returns the human-readable display label for the layout mode.
    #[cfg(test)]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Single => "Single View",
            Self::Horizontal => "Horizontal Split",
            Self::Vertical => "Vertical Split",
        }
    }
}

fn default_character_shortcuts_enabled() -> bool {
    true
}

fn default_secondary_tab() -> usize {
    1
}

fn default_split_ratio() -> f32 {
    0.5
}

fn default_quad_split_ratios() -> (f32, f32) {
    (0.5, 0.5)
}

pub(super) fn has_frame_input(ctx: &egui::Context) -> bool {
    ctx.input(|i| {
        i.pointer.any_down()
            || i.pointer.any_pressed()
            || i.pointer.any_released()
            || i.any_touches()
            || i.raw_scroll_delta != egui::Vec2::ZERO
            || i.smooth_scroll_delta != egui::Vec2::ZERO
            || (i.zoom_delta() - 1.0).abs() > f32::EPSILON
            || i.events.iter().any(|e| {
                !matches!(
                    e,
                    egui::Event::PointerMoved(_)
                        | egui::Event::PointerGone
                        | egui::Event::WindowFocused(_)
                )
            })
    })
}

/// Interior-mutable per-tab JSON cache avoiding redundant `ExplorerTab::save_state` calls.
#[derive(Default)]
pub(super) struct TabStateCache {
    entries: RefCell<HashMap<&'static str, (u64, Option<SharedTabJson>)>>,
}

impl TabStateCache {
    pub(super) fn clear(&self) {
        self.entries.borrow_mut().clear();
    }

    pub(super) fn invalidate_tab(&self, name: &str) {
        self.entries.borrow_mut().remove(name);
    }

    pub(super) fn extract_tab_json(
        &self,
        tab: &dyn ExplorerTab,
        is_active_pane: bool,
        had_input: bool,
    ) -> Option<SharedTabJson> {
        let rev = tab.state_revision();
        let name = tab.name();
        {
            let guard = self.entries.borrow();
            if let Some((cached_rev, cached_json)) = guard.get(name) {
                let can_reuse = if !is_active_pane || rev > 0 {
                    *cached_rev == rev
                } else {
                    !had_input
                };
                if can_reuse {
                    return cached_json.clone();
                }
            }
        }
        let fresh = tab.save_state().map(SharedTabJson::from);
        self.entries.borrow_mut().insert(name, (rev, fresh.clone()));
        fresh
    }
}

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
/// `AppState` (a struct).
pub struct AppState {
    /// `selected_tab` (a struct field).
    pub selected_tab: usize,
    /// `selected_tab_name` (a struct field).
    pub selected_tab_name: Option<String>,
    /// `show_info` (a struct field).
    pub show_info: bool,
    /// `show_warnings` (a struct field).
    pub show_warnings: bool,
    /// `show_errors` (a struct field).
    pub show_errors: bool,
    #[serde(default)]
    /// `show_diagnostics_panel` (a struct field).
    pub show_diagnostics_panel: bool,
    #[serde(default)]
    /// `theme` (a struct field).
    pub theme: ThemeMode,
    #[serde(default = "default_character_shortcuts_enabled")]
    /// `character_shortcuts_enabled` (a struct field).
    pub character_shortcuts_enabled: bool,
    #[serde(default)]
    /// `motion_preference` (a struct field).
    pub motion_preference: MotionPreference,
    /// `tab_states` (a struct field).
    pub tab_states: HashMap<String, SharedTabJson>,
    #[serde(default)]
    /// `split_layout_mode` (a struct field).
    pub split_layout_mode: SplitLayoutMode,
    #[serde(default = "default_secondary_tab")]
    /// `secondary_tab` (a struct field).
    pub secondary_tab: usize,
    #[serde(default)]
    /// `secondary_tab_name` (a struct field).
    pub secondary_tab_name: Option<String>,
    #[serde(default = "default_split_ratio")]
    /// `split_ratio` (a struct field).
    pub split_ratio: f32,
    /// Horizontal and vertical split ratios `(x, y)` for `ViewportLayout::QuadGrid`.
    #[serde(default = "default_quad_split_ratios")]
    pub quad_split_ratios: (f32, f32),
    #[serde(default)]
    /// `viewport_layout` (a struct field).
    pub viewport_layout: ViewportLayout,
    #[serde(default)]
    /// `pane_tabs` (a struct field).
    pub pane_tabs: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    /// `pane_tab_names` (a struct field).
    pub pane_tab_names: Vec<String>,
    #[serde(default)]
    /// `focused_pane` (a struct field).
    pub focused_pane: usize,
    #[serde(default)]
    /// `pane_tab_states` (a struct field).
    pub pane_tab_states: Vec<HashMap<String, SharedTabJson>>,
    #[serde(default)]
    /// `compare_sync` (a struct field).
    pub compare_sync: ComparisonSyncConfig,
    #[serde(
        default,
        skip_serializing_if = "super::bus::WorkspaceDataBusSnapshot::is_empty"
    )]
    /// `data_bus` (a struct field).
    pub data_bus: super::bus::WorkspaceDataBusSnapshot,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    /// `pipeline_links` (a struct field).
    pub pipeline_links: Vec<super::bus::PaneLink>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            selected_tab: 0,
            selected_tab_name: None,
            show_info: true,
            show_warnings: true,
            show_errors: true,
            show_diagnostics_panel: false,
            theme: ThemeMode::Dark,
            character_shortcuts_enabled: true,
            motion_preference: MotionPreference::System,
            tab_states: HashMap::new(),
            split_layout_mode: SplitLayoutMode::Single,
            secondary_tab: 1,
            secondary_tab_name: None,
            split_ratio: 0.5,
            quad_split_ratios: (0.5, 0.5),
            viewport_layout: ViewportLayout::Single,
            pane_tabs: vec![0, 1, 2, 3],
            pane_tab_names: Vec::new(),
            focused_pane: 0,
            pane_tab_states: Vec::new(),
            compare_sync: ComparisonSyncConfig::default(),
            data_bus: super::bus::WorkspaceDataBusSnapshot::default(),
            pipeline_links: Vec::new(),
        }
    }
}

impl AppState {
    fn collect_primary_tab_states(app: &super::MathExplorerApp) -> HashMap<String, SharedTabJson> {
        let active_primary = app.active_primary_tab_index();
        let mut tab_states = HashMap::with_capacity(app.tabs.len());
        for (idx, tab) in app.tabs.iter().enumerate() {
            let is_active = idx == active_primary;
            if let Some(tab_str) = app.tab_state_cache.extract_tab_json(
                tab.as_ref(),
                is_active,
                app.last_frame_had_input,
            ) {
                tab_states.insert(tab.name().to_string(), tab_str);
            }
        }
        tab_states
    }

    /// Extracts the serialized state snapshot from a live `MathExplorerApp` instance,
    /// reusing cached JSON for tabs outside active panes and clean visible tabs.
    pub fn extract(app: &super::MathExplorerApp) -> Self {
        let tab_states = Self::collect_primary_tab_states(app);
        let selected_tab_name = app.tabs.get(app.selected_tab).map(|t| t.name().to_string());
        let secondary_tab_name = app
            .tabs
            .get(app.layout.secondary_tab)
            .map(|t| t.name().to_string());
        let mut pane_tabs = app.layout.pane_tabs.clone();
        if !pane_tabs.is_empty() {
            pane_tabs[0] = app.selected_tab;
        }
        if pane_tabs.len() > 1 && app.viewport_layout != ViewportLayout::QuadGrid {
            pane_tabs[1] = app.layout.secondary_tab;
        }
        let pane_tab_names = pane_tabs
            .iter()
            .map(|&i| {
                app.tabs
                    .get(i)
                    .map(|t| t.name().to_string())
                    .unwrap_or_default()
            })
            .collect();
        let (split_layout_mode, viewport_layout) = Self::resolve_extract_layouts(app);
        Self {
            selected_tab: app.selected_tab,
            selected_tab_name,
            show_info: app.diagnostics.show_info,
            show_warnings: app.diagnostics.show_warnings,
            show_errors: app.diagnostics.show_errors,
            show_diagnostics_panel: app.diagnostics.show_diagnostics_panel,
            theme: app.theme,
            character_shortcuts_enabled: app.character_shortcuts_enabled,
            motion_preference: app.motion_preference,
            tab_states,
            split_layout_mode,
            secondary_tab: app.layout.secondary_tab,
            secondary_tab_name,
            split_ratio: app.split_ratio.clamp(0.20, 0.80),
            quad_split_ratios: (
                app.layout.quad_split_ratios.0.clamp(0.20, 0.80),
                app.layout.quad_split_ratios.1.clamp(0.20, 0.80),
            ),
            viewport_layout,
            pane_tabs,
            pane_tab_names,
            focused_pane: app.active_focused_pane(),
            pane_tab_states: app.extract_pane_tab_states(),
            compare_sync: app.layout.compare_sync,
            data_bus: app.buses.workspace_bus.snapshot_data_bus(),
            pipeline_links: if viewport_layout == ViewportLayout::Single {
                Vec::new()
            } else {
                app.buses.pipeline_dag.links().to_vec()
            },
        }
    }

    fn resolve_extract_layouts(app: &super::MathExplorerApp) -> (SplitLayoutMode, ViewportLayout) {
        let split_layout_mode = if app.viewport_layout != ViewportLayout::Single {
            match app.viewport_layout {
                ViewportLayout::Single | ViewportLayout::QuadGrid => SplitLayoutMode::Single,
                ViewportLayout::SplitHorizontal => SplitLayoutMode::Horizontal,
                ViewportLayout::SplitVertical => SplitLayoutMode::Vertical,
            }
        } else {
            app.layout.split_layout_mode
        };
        let viewport_layout = if app.viewport_layout != ViewportLayout::Single {
            app.viewport_layout
        } else {
            match split_layout_mode {
                SplitLayoutMode::Horizontal => ViewportLayout::SplitHorizontal,
                SplitLayoutMode::Vertical => ViewportLayout::SplitVertical,
                SplitLayoutMode::Single => ViewportLayout::Single,
            }
        };
        (split_layout_mode, viewport_layout)
    }

    /// Restores serialized state into the provided `MathExplorerApp` instance.
    pub fn apply(self, app: &mut super::MathExplorerApp) {
        app.diagnostics.show_info = self.show_info;
        app.diagnostics.show_warnings = self.show_warnings;
        app.diagnostics.show_errors = self.show_errors;
        app.diagnostics.show_diagnostics_panel = self.show_diagnostics_panel;
        app.theme = self.theme;
        app.character_shortcuts_enabled = self.character_shortcuts_enabled;
        app.motion_preference = self.motion_preference;
        app.layout.split_layout_mode = self.split_layout_mode;
        app.split_ratio = self.split_ratio.clamp(0.20, 0.80);
        app.layout.quad_split_ratios = (
            self.quad_split_ratios.0.clamp(0.20, 0.80),
            self.quad_split_ratios.1.clamp(0.20, 0.80),
        );
        app.viewport_layout = self.viewport_layout;
        app.layout.compare_sync = self.compare_sync;
        app.buses
            .workspace_bus
            .restore_data_bus(self.data_bus.clone());

        if app.viewport_layout == ViewportLayout::Single
            && app.layout.split_layout_mode != SplitLayoutMode::Single
        {
            app.viewport_layout = match app.layout.split_layout_mode {
                SplitLayoutMode::Horizontal => ViewportLayout::SplitHorizontal,
                SplitLayoutMode::Vertical => ViewportLayout::SplitVertical,
                SplitLayoutMode::Single => ViewportLayout::Single,
            };
        } else {
            app.sync_layout();
        }

        Self::apply_pane_indices_and_focus(&self, app);
        let active_primary = app.active_primary_tab_index();
        for (idx, tab) in app.tabs.iter_mut().enumerate() {
            tab.set_suspended(idx != active_primary);
            if let Some(tab_str) = self.tab_states.get(tab.name()) {
                tab.load_state(tab_str);
            }
        }
        app.tab_state_cache.clear();
        app.restore_pane_tab_states(self.pane_tab_states, &self.tab_states);
        let active_panes = app.viewport_layout.pane_count();
        if active_panes <= 1
            || self.pipeline_links.is_empty()
            || app
                .buses
                .pipeline_dag
                .restore_links(&self.pipeline_links, active_panes)
                .is_err()
        {
            app.buses.pipeline_dag.clear();
        }
        app.prune_incompatible_pipeline_links();
        app.sync_viewport_visibility();
    }

    fn resolve_saved_pane_tab(
        &self,
        pane_idx: usize,
        fallback_idx: usize,
        app: &super::MathExplorerApp,
    ) -> usize {
        let find_tab = |name: &str| app.tabs.iter().position(|t| t.name() == name);
        if let Some(idx) = self
            .pane_tab_names
            .get(pane_idx)
            .filter(|n| !n.is_empty())
            .and_then(|n| find_tab(n))
        {
            return idx;
        }
        if pane_idx == 0 {
            if let Some(idx) = self.selected_tab_name.as_deref().and_then(find_tab) {
                return idx;
            }
            if self.tab_states.len() == 1 {
                if let Some(idx) = self.tab_states.keys().next().and_then(|n| find_tab(n)) {
                    return idx;
                }
            }
        } else if pane_idx == 1 && app.viewport_layout != ViewportLayout::QuadGrid {
            if let Some(idx) = self.secondary_tab_name.as_deref().and_then(find_tab) {
                return idx;
            }
        }
        if pane_idx >= 1 {
            if let Some(idx) = self
                .pane_tab_states
                .get(pane_idx)
                .filter(|m| m.len() == 1)
                .and_then(|m| m.keys().next())
                .and_then(|n| find_tab(n))
            {
                return idx;
            }
            if pane_idx == 1 {
                if let Some(idx) = self.secondary_tab_name.as_deref().and_then(find_tab) {
                    return idx;
                }
            }
        }
        if fallback_idx < app.tabs.len() {
            fallback_idx
        } else {
            0
        }
    }

    fn apply_pane_indices_and_focus(&self, app: &mut super::MathExplorerApp) {
        app.selected_tab = self.resolve_saved_pane_tab(0, self.selected_tab, app);
        app.layout.secondary_tab = self.resolve_saved_pane_tab(1, self.secondary_tab, app);

        let raw_panes = if self.pane_tabs.is_empty() {
            vec![app.selected_tab, app.layout.secondary_tab, 2, 3]
        } else {
            self.pane_tabs.clone()
        };
        app.layout.pane_tabs = raw_panes
            .into_iter()
            .enumerate()
            .map(|(i, raw)| self.resolve_saved_pane_tab(i, raw, app))
            .collect();
        while app.layout.pane_tabs.len() < 4 {
            let next_idx = app
                .layout
                .pane_tabs
                .len()
                .min(app.tabs.len().saturating_sub(1));
            app.layout.pane_tabs.push(next_idx);
        }
        if app.viewport_layout == ViewportLayout::Single {
            app.layout.pane_tabs[0] = app.selected_tab;
            app.focused_pane = 0;
        } else {
            if let Some(&first) = app.layout.pane_tabs.first() {
                app.selected_tab = first;
            }
            if let Some(&second) = app.layout.pane_tabs.get(1) {
                app.layout.secondary_tab = second;
            }
            let max_pane = app.viewport_layout.pane_count().saturating_sub(1);
            app.focused_pane = self.focused_pane.min(max_pane);
        }
    }
}
