#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub use gui_framework::app::viewport::compare_sync::*;
use crate::app::MathExplorerApp;
use eframe::egui;

/// Publishes multi-pane plot and playback comparison sync state into `egui::Context` for the frame.
pub(crate) fn publish_multi_pane_sync_context(app: &MathExplorerApp, ctx: &egui::Context) {
    let cfg = app.layout.compare_sync;
    app.buses.sim_bus.install_in_context(ctx, cfg.link_topology);
    egui_plot::set_ambient_plot_link_config(
        ctx,
        egui_plot::AmbientPlotLinkConfig {
            link_axes: cfg.link_axes,
            link_cursors: cfg.link_cursors,
        },
    );
    let pending_key = cfg
        .sync_playback
        .then(|| detect_workspace_sync_key(ctx))
        .flatten();
    ctx.data_mut(|d| {
        let state: &mut PlaybackSyncFrameState =
            d.get_temp_mut_or_default(egui::Id::new(SYNC_PLAYBACK_STATE_KEY));
        state.frame_seq = state.frame_seq.wrapping_add(1);
        state.enabled = cfg.sync_playback;
        state.pending_key = pending_key;
        if !cfg.sync_playback {
            state.active_broadcast = None;
        } else if let Some(ref bcast) = state.active_broadcast {
            if state.frame_seq.saturating_sub(bcast.emitted_frame) > 1 {
                state.active_broadcast = None;
            }
        }
    });
}

/// Clears multi-pane comparison sync flags on `egui::Context` when rendering single-pane mode.
pub(super) fn clear_single_pane_sync_context(ctx: &egui::Context) {
    egui_plot::set_ambient_plot_link_config(ctx, egui_plot::AmbientPlotLinkConfig::default());
    ctx.data_mut(|d| {
        let state: &mut PlaybackSyncFrameState =
            d.get_temp_mut_or_default(egui::Id::new(SYNC_PLAYBACK_STATE_KEY));
        state.frame_seq = state.frame_seq.wrapping_add(1);
        state.enabled = false;
        state.pending_key = None;
        state.active_broadcast = None;
    });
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
