//! Accessible UI controls, topology source bars, and WCAG 2.2 AA banners for [`super::WorkspaceBus`] consumers.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::payloads::TopologySource;
use super::staging::WorkspaceBus;
use crate::accessibility::{announce_live_status, mark_tooltip_announced, AccessibleHoverText};
use crate::app::{contrasting_text_color, SemanticPalette};
use eframe::egui;

const PANE_SYNC_META_ID: &str = "oxidize_workspace_pane_sync_meta";

/// Per-pane header sync state `[pane_idx -> (assigned_tab_idx, follow_enabled)]` and pending clicks.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PaneGraphSyncMeta {
    pub active_status: [Option<(usize, bool)>; 4],
    pub pending_toggle: [Option<bool>; 4],
}

pub(crate) fn read_pane_sync_meta(ctx: &egui::Context) -> PaneGraphSyncMeta {
    ctx.data(|d| {
        d.get_temp::<PaneGraphSyncMeta>(egui::Id::new(PANE_SYNC_META_ID))
            .unwrap_or_default()
    })
}

pub(crate) fn write_pane_sync_meta(ctx: &egui::Context, meta: PaneGraphSyncMeta) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::new(PANE_SYNC_META_ID), meta));
}

#[allow(dead_code)]
fn current_pane_and_tab(ctx: &egui::Context) -> (usize, usize) {
    let pane = ctx
        .data(|d| {
            d.get_temp::<usize>(egui::Id::new(
                crate::app::viewport::focus::CURRENT_RENDERING_PANE_KEY,
            ))
        })
        .unwrap_or(0)
        .min(3);
    let tab = ctx
        .data(|d| d.get_temp::<usize>(egui::Id::new(("pane_assigned_tab_idx", pane))))
        .unwrap_or(0);
    (pane, tab)
}

/// Synchronizes a consumer tool's `follow_workspace_graph` flag with any pane-header toggle click
/// and records active pane capability so `pane_chrome` can surface a header toggle button.
#[allow(dead_code)]
pub fn sync_consumer_follow_flag(ctx: &egui::Context, follow: &mut bool, tool_label: &str) -> bool {
    let (pane, tab_idx) = current_pane_and_tab(ctx);
    let mut meta = read_pane_sync_meta(ctx);
    let mut changed = false;
    if let Some(override_val) = meta.pending_toggle[pane].take() {
        if *follow != override_val {
            *follow = override_val;
            changed = true;
            announce_sync_toggle(ctx, tool_label, *follow);
        }
    }
    meta.active_status[pane] = Some((tab_idx, *follow));
    write_pane_sync_meta(ctx, meta);
    changed
}

/// Emits a polite live-region screen-reader announcement when workspace graph sync toggles.
#[allow(dead_code)]
pub fn announce_sync_toggle(ctx: &egui::Context, tool_label: &str, enabled: bool) {
    let msg = if enabled {
        format!("{tool_label}: Follow Workspace Graph enabled")
    } else {
        format!("{tool_label}: Follow Workspace Graph paused; retaining local graph snapshot")
    };
    announce_live_status(ctx, &msg);
}

/// Renders the accessible `Follow Workspace Graph` sidebar toggle and revision status badge.
///
/// Returns `true` if the user toggled the checkbox during this frame.
#[allow(dead_code)]
pub fn render_follow_workspace_toggle(
    ui: &mut egui::Ui,
    follow: &mut bool,
    tool_label: &str,
    applied_revision: Option<u64>,
) -> bool {
    let header_changed = sync_consumer_follow_flag(ui.ctx(), follow, tool_label);
    let mut clicked = false;
    let palette = SemanticPalette::from_visuals(ui.visuals());

    ui.horizontal_wrapped(|ui| {
        let resp = ui
            .checkbox(follow, "Follow Workspace Graph")
            .accessible_hover_text(
                "Subscribe to live signed-graph edits from Graph Editor across panes, or uncheck to isolate this pane.",
            );
        if resp.changed() {
            clicked = true;
            mark_tooltip_announced(ui.ctx(), resp.id);
            let (pane, tab_idx) = current_pane_and_tab(ui.ctx());
            let mut meta = read_pane_sync_meta(ui.ctx());
            meta.active_status[pane] = Some((tab_idx, *follow));
            write_pane_sync_meta(ui.ctx(), meta);
            announce_sync_toggle(ui.ctx(), tool_label, *follow);
        }

        let (badge_text, color) = match (*follow, applied_revision) {
            (true, Some(rev)) if rev > 0 => (format!("Live rev #{rev}"), palette.success),
            (true, _) => ("Awaiting graph".to_string(), palette.muted_text),
            (false, _) => ("Isolated".to_string(), palette.warning),
        };
        ui.label(egui::RichText::new(badge_text).small().strong().color(color));
    });

    header_changed || clicked
}

/// Renders a polite WCAG 2.2 AA node-budget warning banner when a shared graph exceeds `budget`.
#[allow(dead_code)]
pub fn render_node_budget_banner(
    ui: &mut egui::Ui,
    source_nodes: Option<usize>,
    budget: usize,
    unit_label: &str,
) {
    let Some(total) = source_nodes.filter(|&n| n > budget) else {
        return;
    };
    let palette = SemanticPalette::from_visuals(ui.visuals());
    let bg = ui.visuals().faint_bg_color;
    let fg = contrasting_text_color(bg);
    let msg = format!(
        "Polite limit: clamped shared graph from {total} nodes to {budget} {unit_label} for real-time stability."
    );

    let announce_key = egui::Id::new(("node_budget_announced", unit_label));
    let prev = ui.ctx().data(|d| d.get_temp::<usize>(announce_key));
    if prev != Some(total) {
        ui.ctx().data_mut(|d| d.insert_temp(announce_key, total));
        announce_live_status(ui.ctx(), &msg);
    }

    egui::Frame::group(ui.style())
        .fill(bg)
        .stroke(egui::Stroke::new(1.5_f32, palette.warning))
        .inner_margin(egui::Margin::same(6))
        .show(ui, |banner_ui| {
            let resp = banner_ui.label(egui::RichText::new(&msg).small().color(fg));
            banner_ui.ctx().accesskit_node_builder(resp.id, |b| {
                b.set_role(egui::accesskit::Role::Status);
                b.set_live(egui::accesskit::Live::Polite);
            });
        });
}

/// Renders a compact `Follow Workspace Graph` button in `pane_chrome` headers when the pane's
/// active tool participates in workspace graph coupling.
pub(crate) fn render_pane_header_graph_sync(
    header_ui: &mut egui::Ui,
    ctx: &egui::Context,
    pane_idx: usize,
    assigned_tab_idx: usize,
    header_width: f32,
) {
    if pane_idx >= 4 || header_width < 220.0 {
        return;
    }
    let mut meta = read_pane_sync_meta(ctx);
    let Some((recorded_tab, is_following)) = meta.active_status[pane_idx] else {
        return;
    };
    if recorded_tab != assigned_tab_idx {
        return;
    }

    header_ui.separator();
    let label = if header_width >= 360.0 {
        if is_following {
            "🔗 Follow Graph: On"
        } else {
            "⏸ Follow Graph: Off"
        }
    } else if is_following {
        "🔗 Sync"
    } else {
        "⏸ Isolated"
    };
    let resp = header_ui
        .selectable_label(is_following, label)
        .accessible_hover_text("Toggle Follow Workspace Graph for this pane");
    if resp.clicked() {
        mark_tooltip_announced(ctx, resp.id);
        let next = !is_following;
        meta.pending_toggle[pane_idx] = Some(next);
        meta.active_status[pane_idx] = Some((assigned_tab_idx, next));
        write_pane_sync_meta(ctx, meta);
    }
}

/// Renders an accessible `Topology Source` selector with WCAG 2.2 AA status and clamping badges.
#[allow(dead_code)]
pub fn render_topology_source_bar(
    ui: &mut egui::Ui,
    id_salt: &'static str,
    source: &mut TopologySource,
    synced_rev: Option<u64>,
    clamp_badge: Option<&str>,
) -> bool {
    let ctx = ui.ctx().clone();
    let palette = SemanticPalette::from_visuals(ui.visuals());
    let linked = WorkspaceBus::is_link_topology_enabled(&ctx);
    let mut changed = false;

    ui.horizontal_wrapped(|ui| {
        let prev = *source;
        let combo = egui::ComboBox::from_id_salt((id_salt, "topology_source_combo"))
            .selected_text(source.label());
        let _ = crate::accessibility::labeled_controls::labeled_combo_box(
            ui,
            "Topology Source:",
            combo,
            |ui| {
                ui.selectable_value(source, TopologySource::SharedBus, "Shared Bus");
                ui.selectable_value(source, TopologySource::LocalPreset, "Local Preset");
            },
        );
        if *source != prev {
            changed = true;
            let msg = match *source {
                TopologySource::SharedBus => "Topology source set to Shared Bus",
                TopologySource::LocalPreset => {
                    "Topology source set to Local Preset (opted out of shared bus)"
                }
            };
            announce_live_status(&ctx, msg);
        }

        let (badge_bg, badge_txt) = match (*source, linked, synced_rev) {
            (TopologySource::LocalPreset, _, _) => {
                (palette.surface_fill, "Local Preset".to_string())
            }
            (TopologySource::SharedBus, true, Some(rev)) => {
                (palette.info, format!("Bus rev #{rev}"))
            }
            (TopologySource::SharedBus, true, None) => {
                (palette.surface_fill, "Awaiting Graph Editor".to_string())
            }
            (TopologySource::SharedBus, false, _) => {
                (palette.surface_fill, "Link Topology Off".to_string())
            }
        };
        paint_accessible_pill(ui, badge_bg, &badge_txt, false);
        if let Some(clamp_msg) = clamp_badge {
            paint_accessible_pill(ui, palette.warning, clamp_msg, true);
        }
    });

    changed
}

#[allow(dead_code)]
fn paint_accessible_pill(ui: &mut egui::Ui, bg: egui::Color32, text: &str, strong: bool) {
    let fg = contrasting_text_color(bg);
    egui::Frame::NONE
        .fill(bg)
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            let mut rt = egui::RichText::new(text).color(fg).small();
            if strong {
                rt = rt.strong();
            }
            ui.label(rt);
        });
}
