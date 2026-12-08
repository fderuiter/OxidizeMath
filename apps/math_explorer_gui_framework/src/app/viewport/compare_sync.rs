#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::PlaybackAction;
use eframe::egui;
use serde::{Deserialize, Serialize};

const SYNC_PLAYBACK_STATE_KEY: &str = "COMPARE_SYNC_PLAYBACK_STATE";

/// Persistent multi-pane comparison synchronization toggles stored in `AppState`.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ComparisonSyncConfig {
    /// Synchronizes X and Y coordinate bounds (including union auto-bounds) across matching 2D plots.
    #[serde(default)]
    pub link_axes: bool,
    /// Synchronizes hover crosshair cursors across matching 2D plots.
    #[serde(default)]
    pub link_cursors: bool,
    /// Broadcasts `Play`, `Pause`, `Step`, `StepBack`, `ScrubTo`, and `Reset` across all active `PlaybackTransport` panes.
    #[serde(default)]
    pub sync_playback: bool,
    /// Streams immutable CSR graph topologies from `GraphEditorTool` to linked sibling panes.
    #[serde(default)]
    pub link_topology: bool,
}

/// Per-frame playback synchronization state stored in `egui::Context` temporary data.
#[derive(Clone, Debug, Default)]
pub struct PlaybackSyncFrameState {
    /// Whether synchronized playback across panes is enabled.
    pub enabled: bool,
    /// Monotonic frame sequence number.
    pub frame_seq: u64,
    /// Pending workspace-level sync shortcut captured for this frame.
    pub pending_key: Option<PendingSyncKey>,
    /// Active playback broadcast event, if any.
    pub active_broadcast: Option<PlaybackBroadcastEvent>,
}

/// Workspace-level synchronized playback shortcut key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingSyncKey {
    /// Toggle play/pause (`Space`).
    TogglePlayPause,
    /// Step forward one frame (`.`).
    StepForward,
    /// Step backward one frame (`,`).
    StepBack,
    /// Jump to previous keyframe (`[`).
    PreviousKeyframe,
}

/// Capabilities of an active [`crate::framework::PlaybackTransport`] when claiming workspace sync shortcuts.
#[derive(Clone, Copy, Debug)]
pub struct SyncTransportCaps {
    /// Whether the transport supports play/pause toggling.
    pub can_toggle: bool,
    /// Whether the transport is currently playing.
    pub is_playing: bool,
    /// Whether the transport supports stepping forward.
    pub can_step: bool,
    /// Whether the transport supports stepping backward.
    pub can_step_back: bool,
    /// Previous keyframe step index, if available.
    pub prev_keyframe_step: Option<usize>,
}

/// Synchronized playback broadcast payload delivered across panes.
#[derive(Clone, Debug)]
pub struct PlaybackBroadcastEvent {
    /// Playback action being broadcast.
    pub action: PlaybackAction,
    /// Frame sequence number when the broadcast was emitted.
    pub emitted_frame: u64,
    /// Whether a live accessibility announcement has been emitted for this broadcast.
    pub announced: bool,
    /// Shortcut key consumed when triggering this broadcast, if any.
    pub consumed_key: Option<egui::Key>,
    /// Transport IDs that have already received this broadcast.
    pub delivered_ids: Vec<egui::Id>,
}

fn detect_workspace_sync_key(ctx: &egui::Context) -> Option<PendingSyncKey> {
    let shell_or_modal = crate::framework::is_text_edit_focused(ctx)
        || egui::Popup::is_any_open(ctx)
        || egui_plot::active_top_modal_layer(ctx).is_some()
        || ctx.data(|d| {
            d.get_temp::<bool>(egui::Id::new(super::focus::SHELL_MODAL_OR_SASH_FOCUSED_KEY))
                .unwrap_or(false)
        });
    if shell_or_modal {
        return None;
    }
    let activation_allowed = !crate::framework::is_button_activation_focused(ctx);
    ctx.input(|i| {
        if !i.modifiers.is_none() {
            return None;
        }
        if activation_allowed && i.key_pressed(egui::Key::Space) {
            Some(PendingSyncKey::TogglePlayPause)
        } else if i.key_pressed(egui::Key::Period) {
            Some(PendingSyncKey::StepForward)
        } else if i.key_pressed(egui::Key::Comma) {
            Some(PendingSyncKey::StepBack)
        } else if activation_allowed && i.key_pressed(egui::Key::OpenBracket) {
            Some(PendingSyncKey::PreviousKeyframe)
        } else {
            None
        }
    })
}

/// Publishes multi-pane plot and playback comparison sync state into `egui::Context` for the frame.
pub fn publish_multi_pane_sync_context(
    cfg: ComparisonSyncConfig,
    sim_bus: &crate::app::SharedSimulationBus,
    ctx: &egui::Context,
) {
    sim_bus.install_in_context(ctx, cfg.link_topology);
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
pub fn clear_single_pane_sync_context(ctx: &egui::Context) {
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

/// Consumes a pre-detected workspace sync shortcut (`Space`, `.`, `,`, or `[`) for the first eligible transport.
pub fn claim_pending_sync_key(
    ctx: &egui::Context,
    caps: SyncTransportCaps,
) -> Option<(PlaybackAction, egui::Key)> {
    let (key, action) = ctx.data_mut(|d| {
        let state: &mut PlaybackSyncFrameState =
            d.get_temp_mut_or_default(egui::Id::new(SYNC_PLAYBACK_STATE_KEY));
        if !state.enabled {
            return None;
        }
        match state.pending_key {
            Some(PendingSyncKey::TogglePlayPause) if caps.can_toggle => {
                state.pending_key = None;
                Some((
                    egui::Key::Space,
                    if caps.is_playing {
                        PlaybackAction::Pause
                    } else {
                        PlaybackAction::Play
                    },
                ))
            }
            Some(PendingSyncKey::StepForward) if caps.can_step => {
                state.pending_key = None;
                Some((egui::Key::Period, PlaybackAction::Step))
            }
            Some(PendingSyncKey::StepBack) if caps.can_step_back => {
                state.pending_key = None;
                Some((egui::Key::Comma, PlaybackAction::StepBack))
            }
            Some(PendingSyncKey::PreviousKeyframe) if caps.can_step_back => {
                let target = caps.prev_keyframe_step?;
                state.pending_key = None;
                Some((egui::Key::OpenBracket, PlaybackAction::ScrubTo(target)))
            }
            _ => None,
        }
    })?;
    ctx.input_mut(|i| {
        let _ = i.consume_key(egui::Modifiers::NONE, key);
    });
    Some((action, key))
}

/// Emits a new synchronized playback broadcast from `origin_id` and returns whether this caller should announce.
pub fn emit_playback_broadcast(
    ctx: &egui::Context,
    origin_id: egui::Id,
    action: PlaybackAction,
    consumed_key: Option<egui::Key>,
) -> bool {
    ctx.data_mut(|d| {
        let state: &mut PlaybackSyncFrameState =
            d.get_temp_mut_or_default(egui::Id::new(SYNC_PLAYBACK_STATE_KEY));
        if !state.enabled {
            return true;
        }
        state.pending_key = None;
        state.active_broadcast = Some(PlaybackBroadcastEvent {
            action,
            emitted_frame: state.frame_seq,
            announced: true,
            consumed_key,
            delivered_ids: vec![origin_id],
        });
        true
    })
}

/// Polls whether an active synchronized playback broadcast applies to `transport_id`.
/// Returns `(action, should_announce)` when delivered.
pub fn poll_playback_broadcast(
    ctx: &egui::Context,
    transport_id: egui::Id,
) -> Option<(PlaybackAction, bool)> {
    let (action, should_announce, maybe_key) = ctx.data_mut(|d| {
        let state: &mut PlaybackSyncFrameState =
            d.get_temp_mut_or_default(egui::Id::new(SYNC_PLAYBACK_STATE_KEY));
        if !state.enabled {
            return None;
        }
        let seq = state.frame_seq;
        let bcast = state.active_broadcast.as_mut()?;
        if seq.saturating_sub(bcast.emitted_frame) > 1
            || bcast.delivered_ids.contains(&transport_id)
        {
            return None;
        }
        bcast.delivered_ids.push(transport_id);
        let should_announce = !bcast.announced;
        bcast.announced = true;
        Some((bcast.action, should_announce, bcast.consumed_key))
    })?;
    if let Some(key) = maybe_key {
        ctx.input_mut(|i| {
            let _ = i.consume_key(egui::Modifiers::NONE, key);
        });
    }
    Some((action, should_announce))
}
