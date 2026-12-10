//! Framework-hosted progressive 2D parameter-space atlas overlay for [`InteractiveTool`]s.
//!
//! Any [`InteractiveTool`] that overrides `ToolAtlasProvider::atlas_axis_pairs` and
//! `ToolAtlasProvider::build_atlas_cartographer` automatically receives a toolbar toggle and a
//! progressive, non-blocking 2D regime explorer inside [`SimulationFramework`] without needing
//! bespoke UI wiring or extra fields in `#[serde(deny_unknown_fields)]` state structs.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use super::{scoped_panel_id, AccessibleHoverText, InteractiveTool, SimulationFramework};
use crate::async_sim::atlas::ParameterAtlasController;
use crate::framework::InteractiveToolExt;
use eframe::egui;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

/// Compact per-tool persisted state for the framework-hosted 2D parameter atlas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolAtlasState {
    /// Whether the 2D parameter atlas panel is visible for this tool.
    pub visible: bool,
    /// Selected `(x, y)` axis-pair index in `tool.atlas_axis_pairs()`.
    pub selected_pair_idx: usize,
}

impl ToolAtlasState {
    /// Returns `true` when this tool's atlas is hidden with default axis pair `0`.
    #[must_use]
    pub const fn is_default(self) -> bool {
        !self.visible && self.selected_pair_idx == 0
    }
}

/// Lazy framework-owned controller state for the active tool's 2D parameter atlas.
#[derive(Default)]
pub struct FrameworkAtlasHost {
    owner_tool_name: Option<&'static str>,
    visible: bool,
    suspended: bool,
    controller: Option<ParameterAtlasController>,
    saved_states: BTreeMap<String, ToolAtlasState>,
}

impl FrameworkAtlasHost {
    fn sync_owner_to_saved(&mut self) {
        let Some(name) = self.owner_tool_name else {
            return;
        };
        let state = ToolAtlasState {
            visible: self.visible,
            selected_pair_idx: self
                .controller
                .as_ref()
                .map_or(0, |c| c.selected_pair_index()),
        };
        if state.is_default() {
            self.saved_states.remove(name);
        } else {
            self.saved_states.insert(name.to_string(), state);
        }
    }

    /// Saves the outgoing tool's atlas state and resets the hosted controller when switching tools.
    pub fn reset_for_tool_switch(&mut self) {
        self.sync_owner_to_saved();
        if let Some(mut ctrl) = self.controller.take() {
            ctrl.set_suspended(true);
        }
        self.owner_tool_name = None;
        self.visible = false;
    }

    /// Activates per-tool atlas visibility and axis-pair selection for `tool` without leaking
    /// visibility from any previously active tool.
    pub fn activate_for_tool(&mut self, tool: &dyn InteractiveTool) {
        if tool.atlas_axis_pairs().is_empty() {
            self.owner_tool_name = None;
            self.visible = false;
            return;
        }
        self.owner_tool_name = Some(tool.name());
        let saved = self
            .saved_states
            .get(tool.name())
            .copied()
            .unwrap_or_default();
        self.visible = saved.visible;
        if saved.visible || saved.selected_pair_idx > 0 {
            if let Some(ctrl) = self.ensure_controller_for(tool) {
                ctrl.select_axis_pair_index(saved.selected_pair_idx);
            }
        }
    }

    /// Suspends or resumes any hosted 2D parameter atlas worker when framework visibility changes.
    pub fn set_suspended(&mut self, suspended: bool) {
        self.suspended = suspended;
        if let Some(ctrl) = &mut self.controller {
            ctrl.set_suspended(suspended);
        }
    }

    /// Returns whether the framework-hosted 2D parameter atlas panel is currently open.
    #[must_use]
    pub fn is_visible(&self) -> bool {
        self.visible
    }

    /// Sets visibility of the framework-hosted 2D parameter atlas panel.
    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
        if let Some(ctrl) = &mut self.controller {
            ctrl.set_visible(visible);
        }
        self.sync_owner_to_saved();
    }

    /// Returns the active tool's selected axis-pair index (`0` when uninitialized).
    #[must_use]
    pub fn selected_pair_index(&self) -> usize {
        self.controller
            .as_ref()
            .map_or(0, |c| c.selected_pair_index())
    }

    /// Returns a reference to the underlying [`ParameterAtlasController`], if initialized.
    #[must_use]
    pub fn controller(&self) -> Option<&ParameterAtlasController> {
        self.controller.as_ref()
    }

    /// Captures all non-default per-tool atlas states including the currently active tool.
    #[must_use]
    pub fn snapshot_per_tool(&self) -> BTreeMap<String, ToolAtlasState> {
        let mut map = self.saved_states.clone();
        if let Some(name) = self.owner_tool_name {
            let state = ToolAtlasState {
                visible: self.visible,
                selected_pair_idx: self.selected_pair_index(),
            };
            if state.is_default() {
                map.remove(name);
            } else {
                map.insert(name.to_string(), state);
            }
        }
        map
    }

    /// Replaces the saved per-tool atlas states map and resets active visibility when empty.
    pub fn restore_per_tool_states(&mut self, states: BTreeMap<String, ToolAtlasState>) {
        self.saved_states = states;
    }

    /// Hashes active and per-tool atlas state into `hasher` for O(1) history revision tracking.
    pub fn hash_state(&self, hasher: &mut impl Hasher) {
        self.visible.hash(hasher);
        self.selected_pair_index().hash(hasher);
        self.saved_states.len().hash(hasher);
        for (name, st) in &self.saved_states {
            name.hash(hasher);
            st.visible.hash(hasher);
            st.selected_pair_idx.hash(hasher);
        }
    }

    /// Returns a mutable reference to the underlying [`ParameterAtlasController`], initializing it
    /// for `tool` when `tool.atlas_axis_pairs()` is non-empty.
    pub fn ensure_controller_for(
        &mut self,
        tool: &dyn InteractiveTool,
    ) -> Option<&mut ParameterAtlasController> {
        let pairs = tool.atlas_axis_pairs();
        if pairs.is_empty() {
            return None;
        }
        let name = tool.name();
        if self.owner_tool_name != Some(name) || self.controller.is_none() {
            if let Some(mut old) = self.controller.take() {
                old.set_suspended(true);
            }
            let mut ctrl = ParameterAtlasController::new(pairs.to_vec());
            ctrl.set_visible(self.visible);
            ctrl.set_suspended(self.suspended);
            self.owner_tool_name = Some(name);
            self.controller = Some(ctrl);
        } else if let Some(ctrl) = &mut self.controller {
            ctrl.replace_axis_pair_options(pairs.to_vec());
            ctrl.set_visible(self.visible);
            ctrl.set_suspended(self.suspended);
        }
        self.controller.as_mut()
    }
}

/// Returns whether the active tool exposes a framework-hosted 2D parameter atlas.
#[must_use]
pub(in crate::framework) fn active_tool_supports_atlas(fw: &SimulationFramework) -> bool {
    fw.active_tool
        .as_ref()
        .is_some_and(|t| !t.atlas_axis_pairs().is_empty())
}

/// Opens or closes the framework-hosted 2D parameter atlas for the active tool.
pub(in crate::framework) fn set_parameter_atlas_visible(
    fw: &mut SimulationFramework,
    visible: bool,
) {
    fw.session.atlas_host.set_visible(visible);
    if let Some(tool) = fw.active_tool.as_deref() {
        let _ = fw.session.atlas_host.ensure_controller_for(tool);
    }
}

pub(in crate::framework) fn render_atlas_bar_toggle(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
) {
    let Some(tool) = fw.active_tool.as_deref() else {
        return;
    };
    if tool.atlas_axis_pairs().is_empty() {
        return;
    }
    let is_open = fw.session.atlas_host.is_visible();
    let label = if is_open {
        "🗺 Hide 2D Atlas"
    } else {
        "🗺 2D Atlas"
    };
    let btn = ui.selectable_label(is_open, label).accessible_hover_text(
        "Toggle progressive 2D parameter-space regime explorer and click-to-teleport map",
    );
    if btn.clicked() {
        let next = !is_open;
        fw.session.atlas_host.set_visible(next);
        let _ = fw.session.atlas_host.ensure_controller_for(tool);
        fw.bump_framework_revision();
    }
}

pub(in crate::framework) fn show_framework_atlas_panel(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    id_source: &str,
) {
    if !active_tool_supports_atlas(fw) || !fw.session.atlas_host.is_visible() {
        return;
    }
    let panel_id = scoped_panel_id(ui, format!("{id_source}_parameter_atlas"));
    let mut changed = false;
    crate::framework::PaneBottomPanel::bottom(panel_id)
        .resizable(true)
        .default_height(285.0)
        .min_height(190.0)
        .max_height(430.0)
        .splitter_label("Parameter atlas panel resize handle")
        .show_inside(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt(("framework_atlas_scroll", id_source, fw.session.instance_id))
                .show(ui, |ui| {
                    changed = render_framework_atlas_contents(fw, ui, id_source);
                });
        });
    if changed {
        fw.bump_framework_revision();
    }
}

pub(in crate::framework) fn render_framework_atlas_contents(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    id_source: &str,
) -> bool {
    let Some(tool) = fw.active_tool.as_deref_mut() else {
        return false;
    };
    let Some(ctrl) = fw.session.atlas_host.ensure_controller_for(tool) else {
        return false;
    };
    let prev_pair = ctrl.selected_pair_index();
    let axis_keys = ctrl.axis_keys();
    let (ax, ay) = tool.active_atlas_coords(axis_keys);
    let sig = tool.atlas_context_signature(axis_keys);
    let salt = format!("fw_atlas_{id_source}_{}", fw.session.instance_id);
    let ev = ctrl.show_panel(ui, &salt, ax, ay, sig, |keys| {
        tool.build_atlas_cartographer(keys)
            .expect("tool with non-empty atlas_axis_pairs must build a cartographer")
    });
    let pair_changed = ctrl.selected_pair_index() != prev_pair;
    let closed = !ctrl.is_visible();
    if closed {
        fw.session.atlas_host.set_visible(false);
    } else if pair_changed {
        fw.session.atlas_host.sync_owner_to_saved();
    }
    if let Some(teleport) = ev {
        tool.apply_atlas_teleport(teleport);
        ui.ctx().request_repaint();
        return true;
    }
    pair_changed || closed
}
