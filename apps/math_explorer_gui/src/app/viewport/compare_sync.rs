#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::app::MathExplorerApp;
use eframe::egui;

pub use math_explorer_gui_framework::app::viewport::compare_sync::{
    claim_pending_sync_key, clear_single_pane_sync_context, emit_playback_broadcast,
    poll_playback_broadcast, ComparisonSyncConfig, PendingSyncKey, PlaybackBroadcastEvent,
    PlaybackSyncFrameState, SyncTransportCaps,
};

/// Publishes multi-pane plot and playback comparison sync state into `egui::Context` for the frame.
pub(crate) fn publish_multi_pane_sync_context(app: &MathExplorerApp, ctx: &egui::Context) {
    math_explorer_gui_framework::app::viewport::compare_sync::publish_multi_pane_sync_context(
        app.layout.compare_sync,
        &app.buses.sim_bus,
        ctx,
    );
}

/// Renders comparison sync checkboxes (`Link Plot Axes`, `Link Plot Cursors`, `Sync Playback`).
pub(crate) fn render_comparison_sync_checkboxes(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
) {
    let mut link_axes = app.layout.compare_sync.link_axes;
    if ui.checkbox(&mut link_axes, "Link Plot Axes").changed() {
        app.set_link_plot_axes(Some(ctx), link_axes);
    }
    let mut link_cursors = app.layout.compare_sync.link_cursors;
    if ui
        .checkbox(&mut link_cursors, "Link Plot Cursors")
        .changed()
    {
        app.set_link_plot_cursors(Some(ctx), link_cursors);
    }
    let mut sync_playback = app.layout.compare_sync.sync_playback;
    if ui.checkbox(&mut sync_playback, "Sync Playback").changed() {
        app.set_sync_playback(Some(ctx), sync_playback);
    }
    let mut link_topology = app.layout.compare_sync.link_topology;
    if ui.checkbox(&mut link_topology, "Link Topology").changed() {
        app.set_link_topology(Some(ctx), link_topology);
    }
}

impl MathExplorerApp {
    /// Updates `Link Plot Axes` and emits a polite ARIA live announcement when `ctx` is provided.
    pub fn set_link_plot_axes(&mut self, ctx: Option<&egui::Context>, enabled: bool) {
        if self.layout.compare_sync.link_axes == enabled {
            return;
        }
        self.layout.compare_sync.link_axes = enabled;
        if let Some(c) = ctx {
            let msg = if enabled {
                "Plot axis linking enabled across comparison panes"
            } else {
                "Plot axis linking disabled"
            };
            crate::accessibility::announce_live_status(c, msg);
            c.request_repaint();
        }
    }

    /// Updates `Link Plot Cursors` and emits a polite ARIA live announcement when `ctx` is provided.
    pub fn set_link_plot_cursors(&mut self, ctx: Option<&egui::Context>, enabled: bool) {
        if self.layout.compare_sync.link_cursors == enabled {
            return;
        }
        self.layout.compare_sync.link_cursors = enabled;
        if let Some(c) = ctx {
            let msg = if enabled {
                "Plot cursor linking enabled across comparison panes"
            } else {
                "Plot cursor linking disabled"
            };
            crate::accessibility::announce_live_status(c, msg);
            c.request_repaint();
        }
    }

    /// Updates `Sync Playback` and emits a polite ARIA live announcement when `ctx` is provided.
    pub fn set_sync_playback(&mut self, ctx: Option<&egui::Context>, enabled: bool) {
        if self.layout.compare_sync.sync_playback == enabled {
            return;
        }
        self.layout.compare_sync.sync_playback = enabled;
        if let Some(c) = ctx {
            let msg = if enabled {
                "Synchronized simulation playback enabled across panes"
            } else {
                "Synchronized simulation playback disabled"
            };
            crate::accessibility::announce_live_status(c, msg);
            c.request_repaint();
        }
    }

    /// Updates `Link Topology` and emits a polite ARIA live announcement when `ctx` is provided.
    pub fn set_link_topology(&mut self, ctx: Option<&egui::Context>, enabled: bool) {
        if self.layout.compare_sync.link_topology == enabled {
            return;
        }
        self.layout.compare_sync.link_topology = enabled;
        if let Some(c) = ctx {
            self.buses.sim_bus.install_in_context(c, enabled);
            let msg = if enabled {
                "Shared topology linking enabled across comparison panes"
            } else {
                "Shared topology linking disabled"
            };
            crate::accessibility::announce_live_status(c, msg);
            c.request_repaint();
        }
    }
}

#[cfg(test)]
#[path = "compare_sync_tests.rs"]
mod compare_sync_tests;
