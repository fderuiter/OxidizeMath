use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::AudioContextState;

use super::{create_periodic_wave, WebAudioNodeBackend};
use crate::audio::backend::{MuteReason, SonificationBackend};
use crate::audio::fourier::compute_preset_harmonics;
use crate::audio::frame::{SonificationFrame, VoiceSpec, WaveformPreset, LIMITER_CEILING_DBFS};

#[wasm_bindgen_test]
fn wasm_web_audio_backend_starts_muted_without_creating_audio_context() {
    let backend = WebAudioNodeBackend::new();
    assert!(backend.is_muted());
    assert!(!backend.has_audio_context());
    assert_eq!(backend.context_state(), None);
    assert_eq!(backend.last_mute_reason(), MuteReason::InitialDefault);
    assert_eq!(backend.meter_reading().peak_dbfs, -60.0);
}

#[wasm_bindgen_test]
fn wasm_web_audio_backend_unlocks_applies_fourier_waves_and_suspends_on_faults() {
    let mut backend = WebAudioNodeBackend::new();
    backend
        .set_muted_from_user_gesture(false)
        .expect("explicit user gesture unlock should build Web Audio node graph");
    assert!(!backend.is_muted());
    assert!(backend.has_audio_context());
    assert_eq!(backend.analyser_bin_count(), Some(128));

    let mut frame = SonificationFrame::silent();
    frame.waveform = WaveformPreset::FourierWarm;
    frame.active_voices = 1;
    frame.master_gain = 0.7;
    frame.voices[0] = VoiceSpec {
        freq_hz: 440.0,
        gain: 0.8,
        pan: 0.0,
        fm_mod_hz: 5.0,
        fm_index: 0.3,
        filter_cutoff_hz: 4_000.0,
        transient_impulse: 0.1,
    };
    backend.apply_frame(&frame);
    let meter = backend.meter_reading();
    assert!(meter.peak_dbfs <= LIMITER_CEILING_DBFS);
    assert!(meter.dominant_hz >= 20.0 && meter.dominant_hz <= 8000.0);

    let mut chord = SonificationFrame::silent();
    chord.waveform = WaveformPreset::JustHarmonic;
    chord.active_voices = 3;
    chord.master_gain = 0.7;
    for (idx, freq) in [220.0_f32, 330.0, 440.0].into_iter().enumerate() {
        chord.voices[idx] = VoiceSpec {
            freq_hz: freq,
            gain: 0.5,
            pan: 0.0,
            fm_mod_hz: 0.0,
            fm_index: 0.0,
            filter_cutoff_hz: 5_000.0,
            transient_impulse: 0.0,
        };
    }
    backend.apply_frame(&chord);
    assert_eq!(backend.meter_reading().active_voices, 3);

    backend.mute_and_suspend(MuteReason::WebGlContextLost);
    assert!(backend.is_muted());
    assert_eq!(backend.last_mute_reason(), MuteReason::WebGlContextLost);
    assert_eq!(backend.meter_reading().peak_dbfs, -60.0);
    let state = backend.context_state();
    assert!(
        matches!(
            state,
            Some(AudioContextState::Suspended | AudioContextState::Running)
        ),
        "unexpected AudioContextState after suspend: {state:?}"
    );
}

#[wasm_bindgen_test]
fn wasm_periodic_wave_builds_from_fourier_coefficients() {
    let ctx = web_sys::AudioContext::new().expect("AudioContext should instantiate in test");
    let weights = compute_preset_harmonics(WaveformPreset::FourierWarm);
    let wave = create_periodic_wave(&ctx, &weights);
    assert!(wave.is_ok());
    let _ = ctx.close();
}
