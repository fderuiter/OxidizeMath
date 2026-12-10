//! Scoped audio state synchronization, default-muted controls, and divergence silence guards
//! for [`crate::framework::SimulationFramework`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::playback::{scoped_audio_bridge_id, ScopedAudioUiBridge};
use super::{InteractiveTool, SimulationFramework};
use crate::audio::{AcousticSettings, SonificationFrame};
use crate::framework::InteractiveToolExt;
use eframe::egui;

pub(super) fn sample_tool_sonification_frames<T: InteractiveTool + ?Sized>(
    tool: &mut T,
    num_frames: usize,
) -> Vec<SonificationFrame> {
    let count = num_frames.max(1);
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        tool.step_simulation();
        if let Some(frame) = tool.sonification_frame() {
            frames.push(frame.sanitize());
        }
    }
    frames
}

/// Returns `true` if live sonification audio is muted (`true` by default on boot and load).
#[must_use]
pub(in crate::framework) const fn is_audio_muted(fw: &SimulationFramework) -> bool {
    fw.session.audio_controller.is_muted()
}

/// Explicitly unmutes audio via user gesture and announces the state change via ARIA.
pub(in crate::framework) fn unmute_audio_with_gesture(fw: &mut SimulationFramework) {
    let tool_name = fw.active_tool.as_ref().map_or("simulation", |t| t.name());
    fw.session
        .audio_controller
        .unmute_from_user_gesture(tool_name);
}

/// Mutes audio via user gesture and ramps output gain to zero within `20 ms`.
pub(in crate::framework) fn mute_audio(fw: &mut SimulationFramework) {
    let tool_name = fw.active_tool.as_ref().map_or("simulation", |t| t.name());
    fw.session.audio_controller.mute_by_user(tool_name);
}

/// Updates persisted non-mute acoustic settings on both the active tool and audio controller.
pub(in crate::framework) fn set_acoustic_settings(
    fw: &mut SimulationFramework,
    settings: AcousticSettings,
) {
    let clean = settings.sanitized();
    if let Some(ref mut tool) = fw.active_tool {
        tool.set_acoustic_settings(clean);
    }
    fw.session.audio_controller.set_settings(clean);
    crate::audio::set_user_master_volume(clean.gain);
    fw.bump_framework_revision();
}

pub(in crate::framework) fn begin_frame_audio_bridge(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
) {
    if fw.recovery.is_diverged {
        let tool_name = fw.active_tool.as_ref().map_or("simulation", |t| t.name());
        fw.session
            .audio_controller
            .auto_mute_on_divergence(tool_name);
    }
    let settings = fw
        .active_tool
        .as_ref()
        .map_or_else(AcousticSettings::default, |t| t.acoustic_settings());
    fw.session.audio_controller.set_settings(settings);
    let bridge = ScopedAudioUiBridge {
        muted: fw.session.audio_controller.is_muted(),
        toggled_mute: false,
        pause_triggered: false,
        settings_changed: false,
        settings,
    };
    ctx.data_mut(|d| {
        d.insert_temp(scoped_audio_bridge_id(), bridge);
    });
}

pub(in crate::framework) fn finish_frame_audio_bridge(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
) {
    let bridge_opt =
        ctx.data_mut(|d| d.remove_temp::<ScopedAudioUiBridge>(scoped_audio_bridge_id()));
    let tool_name = fw.active_tool.as_ref().map_or("simulation", |t| t.name());

    if let Some(bridge) = bridge_opt {
        if bridge.settings_changed {
            if let Some(ref mut tool) = fw.active_tool {
                tool.set_acoustic_settings(bridge.settings);
            }
            fw.session.audio_controller.set_settings(bridge.settings);
            fw.bump_framework_revision();
        }
        if bridge.toggled_mute {
            if bridge.muted {
                fw.session.audio_controller.mute_by_user(tool_name);
            } else {
                fw.session
                    .audio_controller
                    .unmute_from_user_gesture(tool_name);
            }
        }
        if bridge.pause_triggered {
            fw.session.audio_controller.silence_on_pause();
        }
    }

    let tool_diverged = fw
        .active_tool
        .as_ref()
        .is_some_and(|t| !t.has_finite_parameters() || t.runtime_divergence_status().is_some());
    if fw.recovery.is_diverged || tool_diverged {
        fw.session
            .audio_controller
            .auto_mute_on_divergence(tool_name);
        return;
    }

    let next_frame = fw.active_tool.as_ref().and_then(|t| t.sonification_frame());
    if let Some(ref tool) = fw.active_tool {
        fw.session
            .audio_controller
            .set_settings(tool.acoustic_settings());
    }
    fw.session.audio_controller.update_frame(next_frame);
}
