//! Opt-in, gain-linked speech synthesis controller with live-alert ducking.
//!
//! Cold-boot sessions start strictly silent (`voice_readout_enabled = false`) per ADR 0040.
//! Opt-in state is deliberately excluded from [`crate::audio::AcousticSettings`] so presets
//! and share URLs never trigger unsolicited `speechSynthesis` utterances.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use std::cell::RefCell;

/// Minimum supported speech playback rate multiplier.
pub const MIN_SPEECH_RATE: f32 = 0.5;

/// Maximum supported speech playback rate multiplier.
pub const MAX_SPEECH_RATE: f32 = 2.0;

/// Duration (seconds) that widget speech yields after a live status/alert announcement.
pub const LIVE_ALERT_DUCK_SECONDS: f64 = 1.5;

/// Runtime configuration and ducking state for opt-in voice readout.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechController {
    /// Whether opt-in spoken widget readout is enabled (always `false` on cold boot).
    pub voice_readout_enabled: bool,
    /// Relative speech volume scalar (`0.0..=1.0`), multiplied by master audio gain.
    pub speech_volume: f32,
    /// Speech rate multiplier (`0.5..=2.0`).
    pub speech_rate: f32,
    /// Whether live status/alert announcements pause concurrent widget speech.
    pub duck_during_live_alerts: bool,
    /// Monotonic timestamp until which widget speech is ducked for a live alert.
    ducked_until_sec: f64,
    /// Count of speech utterances dispatched (used for deterministic verification).
    utterance_count: usize,
    /// Count of speech cancellations triggered by mute or live-alert ducking.
    cancel_count: usize,
    /// Most recent spoken widget text, if any.
    last_spoken_text: Option<String>,
    /// Most recent effective volume applied to an utterance.
    last_effective_volume: f32,
}

impl Default for SpeechController {
    fn default() -> Self {
        Self {
            voice_readout_enabled: false,
            speech_volume: 1.0,
            speech_rate: 1.0,
            duck_during_live_alerts: true,
            ducked_until_sec: 0.0,
            utterance_count: 0,
            cancel_count: 0,
            last_spoken_text: None,
            last_effective_volume: 0.0,
        }
    }
}

impl SpeechController {
    /// Computes effective utterance volume scaled by master audio gain (`0.0` when muted/off).
    #[must_use]
    pub fn effective_volume(&self, master_gain: f32, audio_muted: bool) -> f32 {
        if !self.voice_readout_enabled || audio_muted {
            return 0.0;
        }
        let gain = if master_gain.is_finite() {
            master_gain.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let vol = if self.speech_volume.is_finite() {
            self.speech_volume.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (vol * gain).clamp(0.0, 1.0)
    }

    /// Returns sanitized speech rate clamped to `[MIN_SPEECH_RATE, MAX_SPEECH_RATE]`.
    #[must_use]
    pub fn clamped_rate(&self) -> f32 {
        if self.speech_rate.is_finite() {
            self.speech_rate.clamp(MIN_SPEECH_RATE, MAX_SPEECH_RATE)
        } else {
            1.0
        }
    }

    /// Returns `true` when widget speech is currently ducked by a live announcement.
    #[must_use]
    pub fn is_ducked(&self, now_sec: f64) -> bool {
        self.duck_during_live_alerts && now_sec < self.ducked_until_sec
    }

    /// Pauses/cancels concurrent widget speech when a polite or assertive live alert fires.
    pub fn on_live_announcement(&mut self, _is_assertive: bool, now_sec: f64) -> bool {
        if !self.duck_during_live_alerts {
            return false;
        }
        self.ducked_until_sec = now_sec + LIVE_ALERT_DUCK_SECONDS;
        if self.voice_readout_enabled {
            self.cancel_count += 1;
            cancel_browser_speech();
            return true;
        }
        false
    }

    /// Immediately cancels active speech synthesis when `Mute Audio` is engaged.
    pub fn on_audio_muted(&mut self) {
        self.cancel_count += 1;
        cancel_browser_speech();
    }

    /// Attempts to speak widget text; returns `true` only if an utterance was dispatched.
    pub fn speak_widget(
        &mut self,
        text: &str,
        master_gain: f32,
        audio_muted: bool,
        now_sec: f64,
    ) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() || self.is_ducked(now_sec) {
            return false;
        }
        let volume = self.effective_volume(master_gain, audio_muted);
        if volume <= 0.0 {
            return false;
        }
        let rate = self.clamped_rate();
        self.utterance_count += 1;
        self.last_spoken_text = Some(trimmed.to_owned());
        self.last_effective_volume = volume;
        dispatch_browser_speech(trimmed, volume, rate);
        true
    }

    /// Number of utterances dispatched in this session.
    #[must_use]
    pub fn utterance_count(&self) -> usize {
        self.utterance_count
    }

    /// Number of speech cancellations triggered by mute or live-alert ducking.
    #[must_use]
    pub fn cancel_count(&self) -> usize {
        self.cancel_count
    }

    /// Most recent spoken text, if any.
    #[must_use]
    pub fn last_spoken_text(&self) -> Option<&str> {
        self.last_spoken_text.as_deref()
    }

    /// Most recent effective utterance volume.
    #[must_use]
    pub fn last_effective_volume(&self) -> f32 {
        self.last_effective_volume
    }
}

thread_local! {
    static SPEECH_CONTROLLER: RefCell<SpeechController> = RefCell::new(SpeechController::default());
}

/// Inspects the thread-local [`SpeechController`] state.
pub fn with_speech_controller<R>(f: impl FnOnce(&SpeechController) -> R) -> R {
    SPEECH_CONTROLLER.with(|cell| f(&cell.borrow()))
}

/// Mutates the thread-local [`SpeechController`] state.
pub fn with_speech_controller_mut<R>(f: impl FnOnce(&mut SpeechController) -> R) -> R {
    SPEECH_CONTROLLER.with(|cell| f(&mut cell.borrow_mut()))
}

/// Notifies the speech controller that a polite or assertive live announcement was dispatched.
pub fn notify_live_announcement(is_assertive: bool) {
    let now = monotonic_now_sec();
    SPEECH_CONTROLLER.with(|cell| {
        cell.borrow_mut().on_live_announcement(is_assertive, now);
    });
}

/// Cancels any active speech synthesis utterance when master audio is muted.
pub fn on_audio_muted() {
    SPEECH_CONTROLLER.with(|cell| {
        cell.borrow_mut().on_audio_muted();
    });
}

/// Speaks a focused widget description using current master audio gain and mute state.
pub fn speak_focused_widget(text: &str) -> bool {
    let audio_state = crate::audio::snapshot_ui_state();
    let now = monotonic_now_sec();
    SPEECH_CONTROLLER.with(|cell| {
        cell.borrow_mut()
            .speak_widget(text, audio_state.master_volume, audio_state.muted, now)
    })
}

/// Resets the thread-local speech controller to silent cold-boot defaults (tests only).
#[cfg(test)]
pub(crate) fn reset_speech_controller_for_test() {
    SPEECH_CONTROLLER.with(|cell| {
        *cell.borrow_mut() = SpeechController::default();
    });
}

fn monotonic_now_sec() -> f64 {
    use std::sync::OnceLock;
    static START: OnceLock<crate::web_io::PlatformInstant> = OnceLock::new();
    START
        .get_or_init(crate::web_io::PlatformInstant::now)
        .elapsed()
        .as_secs_f64()
}

#[cfg(target_arch = "wasm32")]
fn cancel_browser_speech() {
    if let Some(synth) = web_sys::window().and_then(|w| w.speech_synthesis().ok()) {
        synth.cancel();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn cancel_browser_speech() {}

#[cfg(target_arch = "wasm32")]
fn dispatch_browser_speech(text: &str, volume: f32, rate: f32) {
    let Some(synth) = web_sys::window().and_then(|w| w.speech_synthesis().ok()) else {
        return;
    };
    let Ok(utterance) = web_sys::SpeechSynthesisUtterance::new_with_text(text) else {
        return;
    };
    utterance.set_volume(volume);
    utterance.set_rate(rate);
    synth.cancel();
    synth.speak(&utterance);
}

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_browser_speech(_text: &str, _volume: f32, _rate: f32) {}
