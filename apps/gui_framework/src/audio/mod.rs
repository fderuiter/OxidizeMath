//! Dual-backend Web Audio sonification coordinator, `.wav` export ring buffer, and fault hooks.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
pub mod backend;
pub mod controller;
pub mod fourier;
pub mod frame;
pub mod limiter;
pub mod mappings;
pub mod settings;
pub mod synth;
pub mod ui;
pub mod wav;
#[cfg(target_arch = "wasm32")]
pub mod web_audio;

use std::cell::RefCell;
#[cfg(not(all(test, not(target_arch = "wasm32"))))]
use std::sync::mpsc::channel;

pub use backend::{MuteReason, SonificationBackend};
pub use controller::{silence_all_audio_on_webgl_loss, AudioEngineController, AutoSilenceReason};
pub use frame::{MeterReading, SonificationFrame, VoiceSpec, WaveformPreset};
pub use limiter::{
    equal_power_pan_gains, soft_clip_sample, soft_clip_stereo, GainRampEnvelope,
    MAX_SILENCE_RAMP_MS, SILENCE_RAMP_DURATION_SECS,
};
pub use settings::{AcousticSettings, DEFAULT_AUDIO_GAIN, DEFAULT_PITCH_SCALE};
pub use synth::OfflinePcmSynthesizer;
pub use ui::render_sonification_panel;
pub use wav::{
    synthesize_wav_16bit, write_wav_header, DEFAULT_WAV_DURATION_SECS, DEFAULT_WAV_FRAME_COUNT,
    DEFAULT_WAV_SAMPLE_RATE, WAV_HEADER_BYTES,
};

use crate::accessibility::announce_status;
#[cfg(not(all(test, not(target_arch = "wasm32"))))]
use crate::web_io::{spawn_save_binary_file_dialog, SaveAsDialogConfig};

const HISTORY_CAPACITY: usize = 180;
const EXPORT_SAMPLES_PER_FRAME: usize = 735; // 44_100 Hz / 60 fps = 735 samples per frame (~3s clip)

/// Immutable snapshot of controller state consumed by `audio::ui`.
#[derive(Clone, Copy, Debug)]
pub struct AudioUiState {
    /// Whether audio output is currently muted.
    pub muted: bool,
    /// User master volume in `[0.0, 1.0]`.
    pub master_volume: f32,
    /// Optional user-selected Fourier waveform override.
    pub waveform_override: Option<WaveformPreset>,
    /// Current peak `dBFS` and dominant `Hz` meter reading.
    pub meter: MeterReading,
}

struct AudioController {
    #[cfg(target_arch = "wasm32")]
    backend: web_audio::WebAudioNodeBackend,
    #[cfg(not(target_arch = "wasm32"))]
    backend: OfflinePcmSynthesizer,
    active_tool_id: Option<&'static str>,
    waveform_override: Option<WaveformPreset>,
    browser_speech_enabled: bool,
    #[cfg(test)]
    speech_cancel_count: usize,
    history: [SonificationFrame; HISTORY_CAPACITY],
    history_head: usize,
    history_len: usize,
    latest_frame: SonificationFrame,
    #[cfg(all(any(test, feature = "test-support"), feature = "physics"))]
    last_exported_wav: Option<(String, Vec<u8>)>,
}

impl AudioController {
    fn new() -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            backend: web_audio::WebAudioNodeBackend::new(),
            #[cfg(not(target_arch = "wasm32"))]
            backend: OfflinePcmSynthesizer::new(wav::WAV_EXPORT_SAMPLE_RATE, 1024),
            active_tool_id: None,
            waveform_override: None,
            browser_speech_enabled: false,
            #[cfg(test)]
            speech_cancel_count: 0,
            history: [SonificationFrame::silent(); HISTORY_CAPACITY],
            history_head: 0,
            history_len: 0,
            latest_frame: SonificationFrame::silent(),
            #[cfg(all(any(test, feature = "test-support"), feature = "physics"))]
            last_exported_wav: None,
        }
    }

    fn record_frame(&mut self, frame: SonificationFrame) {
        self.latest_frame = frame;
        if frame.is_audible() {
            self.history[self.history_head] = frame;
            self.history_head = (self.history_head + 1) % HISTORY_CAPACITY;
            self.history_len = (self.history_len + 1).min(HISTORY_CAPACITY);
        }
    }

    fn export_frames_snapshot(&self) -> Vec<SonificationFrame> {
        if self.history_len == 0 {
            return vec![self.latest_frame; 120];
        }
        let mut ordered = Vec::with_capacity(self.history_len);
        let start = if self.history_len < HISTORY_CAPACITY {
            0
        } else {
            self.history_head
        };
        for idx in 0..self.history_len {
            ordered.push(self.history[(start + idx) % HISTORY_CAPACITY]);
        }
        ordered
    }

    fn suspend_with_reason(&mut self, reason: MuteReason, always_announce: bool) {
        let was_active = !self.backend.is_muted();
        self.backend.mute_and_suspend(reason);
        crate::accessibility::speech::on_audio_muted();
        if was_active || always_announce {
            announce_status(reason.aria_announcement());
        }
    }
}

thread_local! {
    static AUDIO_CONTROLLER: RefCell<AudioController> = RefCell::new(AudioController::new());
}

#[cfg(any(test, feature = "test-support"))]
/// Resets the global audio controller state for deterministic unit tests.
pub fn reset_audio_controller_for_test() {
    controller::reset_force_mute_epoch_for_test();
    AUDIO_CONTROLLER.with(|cell| {
        *cell.borrow_mut() = AudioController::new();
    });
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn set_controller_muted_from_gesture(muted: bool) {
    AUDIO_CONTROLLER.with(|cell| {
        let _ = cell.borrow_mut().backend.set_muted_from_user_gesture(muted);
    });
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn suspend_controller_backend(reason: MuteReason) {
    AUDIO_CONTROLLER.with(|cell| {
        cell.borrow_mut().backend.mute_and_suspend(reason);
    });
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn apply_controller_frame(frame: SonificationFrame) {
    AUDIO_CONTROLLER.with(|cell| {
        let mut ctrl = cell.borrow_mut();
        ctrl.record_frame(frame);
        ctrl.backend.apply_frame(&frame);
    });
}

/// Routes a simulation tool's latest [`SonificationFrame`] to the active backend.
pub fn submit_tool_frame(tool_id: &'static str, mut frame: SonificationFrame, is_paused: bool) {
    AUDIO_CONTROLLER.with(|cell| {
        let mut ctrl = cell.borrow_mut();
        if ctrl.active_tool_id != Some(tool_id) {
            if ctrl.active_tool_id.is_some() && !ctrl.backend.is_muted() {
                ctrl.backend.apply_frame(&SonificationFrame::silent());
            }
            ctrl.active_tool_id = Some(tool_id);
            ctrl.history_head = 0;
            ctrl.history_len = 0;
        }
        if let Some(preset) = ctrl.waveform_override {
            frame.waveform = preset;
            frame.custom_harmonics = None;
        }
        ctrl.record_frame(frame);
        if is_paused {
            ctrl.backend.apply_frame(&SonificationFrame::silent());
        } else {
            ctrl.backend.apply_frame(&frame);
        }
    });
}

/// Unlocks or mutes audio strictly inside an explicit user button click or keyboard gesture.
pub fn toggle_mute_from_user_gesture() {
    let target_muted = AUDIO_CONTROLLER.with(|cell| !cell.borrow().backend.is_muted());
    set_muted_from_user_gesture_target(target_muted);
}

pub(crate) fn set_muted_from_user_gesture_target(target_muted: bool) {
    let mut should_cancel_speech = false;
    AUDIO_CONTROLLER.with(|cell| {
        let mut ctrl = cell.borrow_mut();
        match ctrl.backend.set_muted_from_user_gesture(target_muted) {
            Ok(()) => {
                if target_muted {
                    crate::accessibility::speech::on_audio_muted();
                    ctrl.browser_speech_enabled = false;
                    should_cancel_speech = true;
                    announce_status(MuteReason::UserMuted.aria_announcement());
                } else {
                    let frame = ctrl.latest_frame;
                    ctrl.backend.apply_frame(&frame);
                    announce_status("Sonification enabled; Web Audio active.");
                }
            }
            Err(err) => {
                announce_status(&format!("Unable to start Web Audio: {err}"));
            }
        }
    });
    if should_cancel_speech {
        cancel_browser_speech();
    }
}

/// Returns whether opt-in browser `speechSynthesis` narration is currently enabled.
#[must_use]
pub fn is_browser_speech_enabled() -> bool {
    AUDIO_CONTROLLER.with(|cell| cell.borrow().browser_speech_enabled)
}

/// Immediately cancels any active browser `speechSynthesis` utterance.
pub fn cancel_browser_speech() {
    #[cfg(target_arch = "wasm32")]
    if let Some(window) = web_sys::window() {
        if let Ok(synth) = window.speech_synthesis() {
            synth.cancel();
        }
    }
    #[cfg(test)]
    AUDIO_CONTROLLER.with(|cell| {
        cell.borrow_mut().speech_cancel_count += 1;
    });
}

/// Toggles opt-in browser `speechSynthesis` narration and synchronizes `egui::Options::screen_reader`.
pub fn set_browser_speech_enabled(ctx: &eframe::egui::Context, enabled: bool) {
    AUDIO_CONTROLLER.with(|cell| {
        cell.borrow_mut().browser_speech_enabled = enabled;
    });
    ctx.options_mut(|o| o.screen_reader = enabled);
    if !enabled {
        cancel_browser_speech();
        announce_status("Browser speech disabled.");
    } else {
        announce_status("Browser speech enabled.");
    }
}

/// Synchronizes `egui::Options::screen_reader` with the opt-in browser speech state.
pub fn sync_browser_speech_option(ctx: &eframe::egui::Context) {
    let enabled = is_browser_speech_enabled();
    if ctx.options(|o| o.screen_reader) != enabled {
        ctx.options_mut(|o| o.screen_reader = enabled);
    }
}

#[cfg(test)]
pub(crate) fn speech_cancel_count() -> usize {
    AUDIO_CONTROLLER.with(|cell| cell.borrow().speech_cancel_count)
}

#[cfg(test)]
pub(crate) fn reset_browser_speech_for_test() {
    AUDIO_CONTROLLER.with(|cell| {
        let mut ctrl = cell.borrow_mut();
        ctrl.browser_speech_enabled = false;
        ctrl.speech_cancel_count = 0;
    });
}

/// Updates user master gain (`0.0..=1.0`).
pub fn set_user_master_volume(volume: f32) {
    AUDIO_CONTROLLER.with(|cell| {
        cell.borrow_mut().backend.set_master_volume(volume);
    });
}

/// Sets or clears the user Fourier `PeriodicWave` timbre override.
pub fn set_waveform_override(preset: Option<WaveformPreset>) {
    AUDIO_CONTROLLER.with(|cell| {
        let mut ctrl = cell.borrow_mut();
        ctrl.waveform_override = preset;
        let mut frame = ctrl.latest_frame;
        if let Some(p) = preset {
            frame.waveform = p;
            frame.custom_harmonics = None;
        }
        ctrl.backend.apply_frame(&frame);
    });
}

/// Reads the current UI state for rendering controls and the visual `dBFS` / `Hz` meter.
#[must_use]
pub fn snapshot_ui_state() -> AudioUiState {
    AUDIO_CONTROLLER.with(|cell| {
        let ctrl = cell.borrow();
        AudioUiState {
            muted: ctrl.backend.is_muted(),
            master_volume: ctrl.backend.master_volume(),
            waveform_override: ctrl.waveform_override,
            meter: ctrl.backend.meter_reading(),
        }
    })
}

/// Synthesizes recent frames via `OfflinePcmSynthesizer` and triggers a `.wav` download/save.
pub fn export_current_tool_wav(tool_id: &'static str) {
    let (frames, master_vol) = AUDIO_CONTROLLER.with(|cell| {
        let ctrl = cell.borrow();
        (ctrl.export_frames_snapshot(), ctrl.backend.master_volume())
    });
    let wav_bytes = wav::synthesize_frames_to_wav(
        &frames,
        wav::WAV_EXPORT_SAMPLE_RATE,
        EXPORT_SAMPLES_PER_FRAME,
        master_vol,
    );
    let filename = format!("{tool_id}_sonification.wav");
    #[cfg(all(any(test, feature = "test-support"), feature = "physics"))]
    AUDIO_CONTROLLER.with(|cell| {
        cell.borrow_mut().last_exported_wav = Some((filename.clone(), wav_bytes.clone()));
    });
    #[cfg(all(test, not(feature = "physics"), not(target_arch = "wasm32")))]
    let _ = &wav_bytes;
    #[cfg(not(all(test, not(target_arch = "wasm32"))))]
    {
        let config = SaveAsDialogConfig {
            filter_name: "WAV Audio (*.wav)",
            extensions: &["wav"],
            fallback_filename: "sonification.wav",
            write_error_prefix: "Failed to write WAV audio",
        };
        let (tx, _rx) = channel();
        spawn_save_binary_file_dialog(tx, config, &filename, wav_bytes);
    }
    announce_status(&format!("Exported {filename} stereo PCM audio."));
}

/// Takes and returns the most recently exported WAV filename and bytes (for tests).
#[cfg(all(any(test, feature = "test-support"), feature = "physics"))]
pub fn take_last_exported_wav() -> Option<(String, Vec<u8>)> {
    AUDIO_CONTROLLER.with(|cell| cell.borrow_mut().last_exported_wav.take())
}

/// Suspends audio within `<= 30 ms` and announces politely when `PlaybackAction::Pause` fires.
pub fn notify_playback_paused() {
    cancel_browser_speech();
    AUDIO_CONTROLLER.with(|cell| {
        cell.borrow_mut()
            .suspend_with_reason(MuteReason::Paused, false);
    });
}

/// Suspends audio within `<= 30 ms` when a simulation resets.
pub fn notify_playback_reset() {
    AUDIO_CONTROLLER.with(|cell| {
        cell.borrow_mut()
            .suspend_with_reason(MuteReason::Reset, false);
    });
}

/// Suspends audio within `<= 30 ms` on numerical solver divergence, announcing politely only when audio was active.
pub fn notify_solver_diverged() {
    AUDIO_CONTROLLER.with(|cell| {
        cell.borrow_mut()
            .suspend_with_reason(MuteReason::SolverDiverged, false);
    });
}

/// Suspends audio within `<= 30 ms`, bumps the WebGL mute epoch, and announces politely on `webglcontextlost`.
pub fn on_webgl_context_lost() {
    controller::bump_force_mute_epoch();
    AUDIO_CONTROLLER.with(|cell| {
        let mut ctrl = cell.borrow_mut();
        ctrl.browser_speech_enabled = false;
        ctrl.suspend_with_reason(MuteReason::WebGlContextLost, true);
    });
    cancel_browser_speech();
}

/// Suspends audio within `<= 30 ms` when the browser tab or window loses focus.
pub fn notify_window_blurred() {
    cancel_browser_speech();
    AUDIO_CONTROLLER.with(|cell| {
        cell.borrow_mut()
            .suspend_with_reason(MuteReason::WindowBlurred, false);
    });
}

/// Silences previous audio if the user switches away from the currently sonified tool.
pub fn notify_tool_switched(new_tool_id: &'static str) {
    AUDIO_CONTROLLER.with(|cell| {
        let mut ctrl = cell.borrow_mut();
        if let Some(prev) = ctrl.active_tool_id {
            if prev != new_tool_id {
                ctrl.active_tool_id = Some(new_tool_id);
                ctrl.suspend_with_reason(MuteReason::ToolSwitched, false);
            }
        }
    });
}

#[cfg(test)]
mod medical_tests;
#[cfg(test)]
mod number_theory_tests;
#[cfg(test)]
mod rl_tests;
#[cfg(test)]
mod spin_resonance_tests;
#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "pure_math"))]
mod acoustics_tests;
#[cfg(all(test, feature = "pure_math"))]
mod chladni_tests;

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn wasm_sonification_frame_silent_has_zero_voices() {
        let frame = SonificationFrame::silent();
        assert_eq!(frame.active_voices, 0);
    }
}
