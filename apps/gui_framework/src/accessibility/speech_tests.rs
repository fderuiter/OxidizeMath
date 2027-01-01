#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::speech::{
    self, notify_live_announcement, on_audio_muted, reset_speech_controller_for_test,
    speak_focused_widget, SpeechController, LIVE_ALERT_DUCK_SECONDS,
};
use crate::audio::settings::AcousticSettings;

#[test]
fn test_speech_controller_silent_cold_boot_gain_scaling_ducking_and_mute() {
    reset_speech_controller_for_test();

    // Cold boot must be muted and emit zero utterances.
    let mut ctrl = SpeechController::default();
    assert!(!ctrl.voice_readout_enabled);
    assert!(!ctrl.speak_widget("Run Simulation", 1.0, false, 1.0));
    assert_eq!(ctrl.utterance_count(), 0);
    assert!(!speak_focused_widget("Run Simulation"));

    // AcousticSettings must NOT carry opt-in voice readout flags.
    let gain_settings = AcousticSettings {
        gain: 0.5,
        ..AcousticSettings::default()
    };
    let serialized = serde_json::to_string(&gain_settings).expect("serialize AcousticSettings");
    assert!(
        !serialized.contains("voice_readout"),
        "Opt-in voice readout flag must not be stored in AcousticSettings"
    );

    // Opt-in voice readout scales volume with master gain.
    ctrl.voice_readout_enabled = true;
    ctrl.speech_volume = 0.8;
    ctrl.speech_rate = 1.1;
    ctrl.duck_during_live_alerts = true;

    assert!(ctrl.speak_widget("Damping Ratio, 0.25", gain_settings.gain, false, 1.0));
    assert_eq!(ctrl.utterance_count(), 1);
    assert!((ctrl.last_effective_volume() - 0.4).abs() < 1e-4);
    assert_eq!(ctrl.last_spoken_text(), Some("Damping Ratio, 0.25"));

    // Live alert ducks concurrent widget speech for LIVE_ALERT_DUCK_SECONDS.
    assert!(ctrl.on_live_announcement(true, 2.0));
    assert!(ctrl.is_ducked(2.5));
    assert!(!ctrl.speak_widget("Suppressed during alert", 0.5, false, 2.5));
    assert!(!ctrl.is_ducked(2.0 + LIVE_ALERT_DUCK_SECONDS + 0.1));

    // Mute Audio silences speech immediately and increments cancel_count.
    ctrl.on_audio_muted();
    assert!(!ctrl.speak_widget("Ignored while muted", 0.5, true, 10.0));
    assert_eq!(ctrl.effective_volume(0.5, true), 0.0);

    // Thread-local hooks also respect ducking and mute without panicking.
    speech::with_speech_controller_mut(|c| c.voice_readout_enabled = true);
    notify_live_announcement(true);
    on_audio_muted();
    assert!(speech::with_speech_controller(|c| c.cancel_count() >= 2));

    reset_speech_controller_for_test();
}
