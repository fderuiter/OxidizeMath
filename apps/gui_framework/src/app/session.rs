#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub mod shortcuts {
    use eframe::egui;

    pub const WORKSPACE_HISTORY_BRIDGE_ID: &str = "WORKSPACE_HISTORY_BRIDGE";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PendingHistoryAction {
        Undo,
        Redo,
    }

    #[derive(Clone, Debug, Default)]
    pub struct WorkspaceHistoryBridge {
        pub active: bool,
        pub can_undo: bool,
        pub can_redo: bool,
        pub undo_label: Option<String>,
        pub redo_label: Option<String>,
        pub restored_status: Option<String>,
        pub pending: Option<PendingHistoryAction>,
    }

    pub fn read_workspace_history_bridge(ctx: &egui::Context) -> WorkspaceHistoryBridge {
        ctx.data(|d| {
            d.get_temp::<WorkspaceHistoryBridge>(egui::Id::unique(WORKSPACE_HISTORY_BRIDGE_ID))
                .unwrap_or_default()
        })
    }

    pub fn is_workspace_history_active(ctx: &egui::Context) -> bool {
        read_workspace_history_bridge(ctx).active
    }

    pub fn request_workspace_undo(ctx: &egui::Context) {
        ctx.data_mut(|d| {
            let id = egui::Id::unique(WORKSPACE_HISTORY_BRIDGE_ID);
            let mut bridge = d.get_temp::<WorkspaceHistoryBridge>(id).unwrap_or_default();
            bridge.pending = Some(PendingHistoryAction::Undo);
            d.insert_temp(id, bridge);
        });
    }

    pub fn request_workspace_redo(ctx: &egui::Context) {
        ctx.data_mut(|d| {
            let id = egui::Id::unique(WORKSPACE_HISTORY_BRIDGE_ID);
            let mut bridge = d.get_temp::<WorkspaceHistoryBridge>(id).unwrap_or_default();
            bridge.pending = Some(PendingHistoryAction::Redo);
            d.insert_temp(id, bridge);
        });
    }
}
