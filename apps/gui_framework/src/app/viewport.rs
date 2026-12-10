#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use eframe::egui;
use serde::{Deserialize, Serialize};

/// Temp context key storing the `egui::Rect` of the currently rendering viewport pane.
pub const CURRENT_PANE_RECT_KEY: &str = "CURRENT_PANE_RECT";

/// Supported viewport layout presets.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewportLayout {
    /// Single viewport showing one active tab.
    #[default]
    Single,
    /// Side-by-side view with left and right panes.
    SplitHorizontal,
    /// Stacked view with top and bottom panes.
    SplitVertical,
    /// Four-quadrant grid view (2x2).
    QuadGrid,
}

impl ViewportLayout {
    /// Returns the user-facing preset name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Single => "Single",
            Self::SplitHorizontal => "Split Horizontal",
            Self::SplitVertical => "Split Vertical",
            Self::QuadGrid => "2x2 Quad Grid",
        }
    }

    /// Returns the number of active panes for this layout preset.
    pub fn pane_count(&self) -> usize {
        match self {
            Self::Single => 1,
            Self::SplitHorizontal | Self::SplitVertical => 2,
            Self::QuadGrid => 4,
        }
    }

    /// Returns descriptive labels for each pane in this layout.
    pub fn pane_labels(&self) -> &'static [&'static str] {
        match self {
            Self::Single => &["Main Viewport"],
            Self::SplitHorizontal => &["Left Pane", "Right Pane"],
            Self::SplitVertical => &["Top Pane", "Bottom Pane"],
            Self::QuadGrid => &[
                "Top-Left Pane",
                "Top-Right Pane",
                "Bottom-Left Pane",
                "Bottom-Right Pane",
            ],
        }
    }

    /// Returns descriptive pane label prefixes with trailing colons for zero-allocation menu buttons.
    #[cfg(any(not(target_os = "macos"), test))]
    pub fn pane_label_prefixes(&self) -> &'static [&'static str] {
        match self {
            Self::Single => &["Main Viewport:"],
            Self::SplitHorizontal => &["Left Pane:", "Right Pane:"],
            Self::SplitVertical => &["Top Pane:", "Bottom Pane:"],
            Self::QuadGrid => &[
                "Top-Left Pane:",
                "Top-Right Pane:",
                "Bottom-Left Pane:",
                "Bottom-Right Pane:",
            ],
        }
    }
}



pub mod focus {
    pub const CURRENT_RENDERING_PANE_KEY: &str = "CURRENT_RENDERING_PANE";
    pub const SHELL_MODAL_OR_SASH_FOCUSED_KEY: &str = "SHELL_MODAL_OR_SASH_FOCUSED";

}

pub mod sash {
    use eframe::egui;
    pub fn split_sash_id() -> egui::Id {
    egui::Id::new("viewport_split_sash")
}
    pub fn quad_vertical_sash_id() -> egui::Id {
    egui::Id::new("viewport_quad_vertical_sash")
}
    pub fn quad_horizontal_sash_id() -> egui::Id {
    egui::Id::new("viewport_quad_horizontal_sash")
}

    pub fn is_any_sash_id(id: egui::Id) -> bool {
        id == split_sash_id() || id == quad_vertical_sash_id() || id == quad_horizontal_sash_id()
    }

}

pub mod compare_sync {
    
    pub use crate::framework::PlaybackAction;
    use eframe::egui;
    use serde::{Deserialize, Serialize};
    
    pub const SYNC_PLAYBACK_STATE_KEY: &str = "COMPARE_SYNC_PLAYBACK_STATE";
    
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
    
    #[derive(Clone, Debug, Default)]
    pub struct PlaybackSyncFrameState {
        pub enabled: bool,
        pub frame_seq: u64,
        pub pending_key: Option<PendingSyncKey>,
        pub active_broadcast: Option<PlaybackBroadcastEvent>,
    }
    
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PendingSyncKey {
        TogglePlayPause,
        StepForward,
        StepBack,
        PreviousKeyframe,
    }
    
    /// Capabilities of an active [`crate::framework::PlaybackTransport`] when claiming workspace sync shortcuts.
    #[derive(Clone, Copy, Debug)]
    pub struct SyncTransportCaps {
        pub can_toggle: bool,
        pub is_playing: bool,
        pub can_step: bool,
        pub can_step_back: bool,
        pub prev_keyframe_step: Option<usize>,
    }
    
    #[derive(Clone, Debug)]
    pub struct PlaybackBroadcastEvent {
        pub action: PlaybackAction,
        pub emitted_frame: u64,
        pub announced: bool,
        pub consumed_key: Option<egui::Key>,
        pub delivered_ids: Vec<egui::Id>,
    }
    
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_workspace_sync_key(ctx: &egui::Context) -> bool {
        detect_workspace_sync_key(ctx).is_some()
    }
    
    pub fn detect_workspace_sync_key(ctx: &egui::Context) -> Option<PendingSyncKey> {
        if !crate::app::theme::are_character_shortcuts_enabled(ctx) {
            return None;
        }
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
}

pub use compare_sync::ComparisonSyncConfig;
