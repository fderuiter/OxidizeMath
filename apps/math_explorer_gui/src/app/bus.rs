//! Thin shell bridge forwarding `MathExplorerApp` frame bus projections to `gui_framework::app::bus`.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use eframe::egui;
pub use gui_framework::app::bus::*;

/// Projects a single [`FrameBusContext`] onto `egui::Context` once before viewport rendering.
pub(crate) fn project_frame_bus_context(app: &crate::app::MathExplorerApp, ctx: &egui::Context) {
    gui_framework::app::bus::project_frame_bus_context_parts(
        &app.buses.workspace_bus,
        &app.buses.pipeline_dag,
        app.layout.compare_sync.link_topology,
        app.viewport_layout.pane_count(),
        ctx,
    );
}

/// Commits per-frame bus publication effects once after viewport rendering.
pub(crate) fn commit_frame_bus_context(app: &crate::app::MathExplorerApp, ctx: &egui::Context) {
    gui_framework::app::bus::commit_frame_bus_context_parts(&app.buses.workspace_bus, ctx);
}

/// Updates the `link_topology` flag on the currently projected [`FrameBusContext`], if present.
pub(crate) fn sync_link_topology_flag(
    app: &crate::app::MathExplorerApp,
    ctx: &egui::Context,
    enabled: bool,
) {
    gui_framework::app::bus::sync_link_topology_flag_parts(&app.buses.workspace_bus, ctx, enabled);
}
