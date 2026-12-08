//! Pure `egui::Context` workspace undo/redo history bridge for framework widgets.

use eframe::egui;

const WORKSPACE_HISTORY_BRIDGE_ID: &str = "WORKSPACE_HISTORY_BRIDGE";

/// Pending workspace undo/redo action queued by a widget for the host application.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingHistoryAction {
    /// Undo the latest workspace session state.
    Undo,
    /// Redo the previously undone workspace session state.
    Redo,
}

/// Snapshot of workspace undo/redo availability stored in `egui::Context` temp data.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkspaceHistoryBridge {
    /// Whether the host application has installed a workspace history manager.
    pub active: bool,
    /// Whether an undo step is currently available.
    pub can_undo: bool,
    /// Whether a redo step is currently available.
    pub can_redo: bool,
    /// Optional pending action queued by UI controls.
    pub pending: Option<PendingHistoryAction>,
}

/// Reads the current [`WorkspaceHistoryBridge`] from `egui::Context`.
pub fn read_workspace_history_bridge(ctx: &egui::Context) -> WorkspaceHistoryBridge {
    ctx.data(|d| {
        d.get_temp::<WorkspaceHistoryBridge>(egui::Id::new(WORKSPACE_HISTORY_BRIDGE_ID))
            .unwrap_or_default()
    })
}

/// Writes the current [`WorkspaceHistoryBridge`] into `egui::Context`.
pub fn write_workspace_history_bridge(ctx: &egui::Context, bridge: WorkspaceHistoryBridge) {
    ctx.data_mut(|d| {
        d.insert_temp(egui::Id::new(WORKSPACE_HISTORY_BRIDGE_ID), bridge);
    });
}

/// Returns `true` when the host application has an active workspace history bridge.
pub fn is_workspace_history_active(ctx: &egui::Context) -> bool {
    read_workspace_history_bridge(ctx).active
}

/// Requests a workspace undo action on the next host frame.
pub fn request_workspace_undo(ctx: &egui::Context) {
    ctx.data_mut(|d| {
        let id = egui::Id::new(WORKSPACE_HISTORY_BRIDGE_ID);
        let mut bridge = d.get_temp::<WorkspaceHistoryBridge>(id).unwrap_or_default();
        bridge.pending = Some(PendingHistoryAction::Undo);
        d.insert_temp(id, bridge);
    });
}

/// Requests a workspace redo action on the next host frame.
pub fn request_workspace_redo(ctx: &egui::Context) {
    ctx.data_mut(|d| {
        let id = egui::Id::new(WORKSPACE_HISTORY_BRIDGE_ID);
        let mut bridge = d.get_temp::<WorkspaceHistoryBridge>(id).unwrap_or_default();
        bridge.pending = Some(PendingHistoryAction::Redo);
        d.insert_temp(id, bridge);
    });
}

/// Drains any pending workspace history action from `egui::Context`.
pub fn take_pending_workspace_history_action(ctx: &egui::Context) -> Option<PendingHistoryAction> {
    ctx.data_mut(|d| {
        let id = egui::Id::new(WORKSPACE_HISTORY_BRIDGE_ID);
        let mut bridge = d.get_temp::<WorkspaceHistoryBridge>(id).unwrap_or_default();
        let action = bridge.pending.take();
        d.insert_temp(id, bridge);
        action
    })
}
