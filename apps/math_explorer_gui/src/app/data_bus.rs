#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub use gui_framework::app::data_bus::*;

use eframe::egui;

pub(crate) fn sync_app_bus_before_viewport(app: &super::MathExplorerApp, ctx: &egui::Context) {
    app.buses.data_bus.install_in_context(ctx);
}

pub(crate) fn commit_app_bus_after_viewport(
    app: &mut super::MathExplorerApp,
    ctx: &egui::Context,
) {
    if let Some(updated) = WorkspaceDataBus::read_from_context(ctx) {
        app.buses.data_bus = updated;
    }
}
