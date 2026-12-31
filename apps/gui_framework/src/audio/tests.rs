#![cfg_attr(any(), verified(opt_out = "tests"))]

use oxidizemath::verified_engine::engine::VerifiedEngine;

use super::backend::{MuteReason, SonificationBackend};
use super::controller::{
    silence_all_audio_on_webgl_loss, AudioEngineController, AutoSilenceReason,
};
use super::frame::{
    HarmonicWeights, SonificationFrame, VoiceSpec, WaveformPreset, FLOOR_DBFS,
    LIMITER_CEILING_DBFS, LIMITER_CEILING_LINEAR, MAX_FREQ_HZ, MIN_FREQ_HZ,
};
use super::limiter::{soft_clip_sample, GainRampEnvelope};
use super::settings::AcousticSettings;
use super::synth::OfflinePcmSynthesizer;
use super::ui::{format_meter_readout, meter_fill_fraction, render_sonification_panel};
use super::wav::{
    encode_wav_stereo_pcm16, synthesize_frames_to_wav, synthesize_wav_16bit,
    DEFAULT_WAV_SAMPLE_RATE, WAV_HEADER_BYTES,
};
use crate::test_isolation::{compute_mono_fft_magnitudes, peak_magnitude_around};

fn sample_test_frame(freq_hz: f32, pan: f32, waveform: WaveformPreset) -> SonificationFrame {
    let mut frame = SonificationFrame::silent();
    frame.waveform = waveform;
    frame.active_voices = 2;
    frame.master_gain = 0.75;
    frame.voices[0] = VoiceSpec {
        freq_hz,
        gain: 0.8,
        pan,
        fm_mod_hz: 6.0,
        fm_index: 0.4,
        filter_cutoff_hz: 4_000.0,
        transient_impulse: 0.1,
    };
    frame.voices[1] = VoiceSpec {
        freq_hz: freq_hz * 1.5,
        gain: 0.4,
        pan: -pan,
        fm_mod_hz: 0.0,
        fm_index: 0.0,
        filter_cutoff_hz: 5_000.0,
        transient_impulse: 0.0,
    };
    frame
}

#[test]
fn test_sonification_frame_sanitize_pitch_scale_and_settings_validation() {
    let mut dirty = SonificationFrame::silent();
    dirty.active_voices = 99;
    dirty.master_gain = 5.0;
    dirty.noise_gain = f32::NAN;
    dirty.noise_cutoff_hz = 2.0;
    dirty.custom_harmonics = Some(HarmonicWeights {
        cos_a: [f32::NAN, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        sin_b: [0.0, 4.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0],
    });
    dirty.voices[0] = VoiceSpec {
        freq_hz: 99_999.0,
        gain: 3.0,
        pan: -9.0,
        fm_mod_hz: -10.0,
        fm_index: 50.0,
        filter_cutoff_hz: 5.0,
        transient_impulse: 3.0,
    };
    let clean = dirty.sanitize();
    assert_eq!(clean.active_voices, 8);
    assert_eq!(clean.master_gain, 1.0);
    assert_eq!(clean.noise_gain, 0.0);
    assert_eq!(clean.noise_cutoff_hz, MIN_FREQ_HZ);
    assert_eq!(clean.voices[0].freq_hz, MAX_FREQ_HZ);
    assert_eq!(clean.voices[0].gain, 1.0);
    assert_eq!(clean.voices[0].pan, -1.0);
    assert_eq!(clean.voices[0].fm_mod_hz, 0.0);
    assert_eq!(clean.voices[0].fm_index, 8.0);
    assert_eq!(clean.voices[0].filter_cutoff_hz, MIN_FREQ_HZ);
    assert_eq!(clean.voices[0].transient_impulse, 1.0);

    let transposed =
        sample_test_frame(330.0, 0.0, WaveformPreset::FourierWarm).with_pitch_scale(1.5);
    assert!(transposed.is_audible());
    assert!((AcousticSettings {
        gain: 0.7,
        pitch_scale: 1.5
    })
    .validate()
    .is_ok());
    assert!((AcousticSettings {
        gain: 1.5,
        pitch_scale: 1.0
    })
    .validate()
    .is_err());
}

#[test]
fn test_soft_clip_tanh_limiter_and_20ms_silence_ramp() {
    assert_eq!(soft_clip_sample(f32::NAN), 0.0);
    assert_eq!(soft_clip_sample(f32::INFINITY), 0.0);
    assert!(soft_clip_sample(10.0) <= 1.0);
    assert!(soft_clip_sample(-10.0) >= -1.0);
    assert!((soft_clip_sample(0.5) - 0.5_f32.tanh()).abs() < 1e-6);

    let mut env = GainRampEnvelope::new_muted();
    assert_eq!(env.advance(), 0.0);
    env.ramp_to(0.8);
    assert!((env.sample_after_elapsed(std::time::Duration::from_millis(20)) - 0.8).abs() < 1e-5);

    #[cfg(not(target_arch = "wasm32"))]
    std::thread::sleep(std::time::Duration::from_millis(18));
    let _ = env.advance();
    env.ramp_to_zero();
    assert_eq!(
        env.sample_after_elapsed(std::time::Duration::from_millis(20)),
        0.0,
        "GainRampEnvelope must reach exact 0.0 within 20 ms"
    );
}

#[test]
fn test_zero_alloc_1000_steps_frame_synthesis() {
    let mut synth = OfflinePcmSynthesizer::new(44_100, 64);
    let _ = synth.set_muted_from_user_gesture(false);

    let (max_sample, _metrics) = VerifiedEngine::run_verified(|| {
        let mut peak = 0.0_f32;
        for step in 0..1_000usize {
            let phase = (step as f32) * 0.05;
            let freq = 220.0 + 180.0 * (phase.sin() * 0.5 + 0.5);
            let pan = phase.cos().clamp(-0.9, 0.9);
            let preset = if step.is_multiple_of(2) {
                WaveformPreset::FourierWarm
            } else {
                WaveformPreset::JustHarmonic
            };
            let frame = sample_test_frame(freq, pan, preset);
            synth.apply_frame(&frame);
            for &s in synth.render_frames(32) {
                peak = peak.max(s.abs());
            }
        }
        peak
    });
    assert!(max_sample > 0.01);
    assert!(max_sample <= LIMITER_CEILING_LINEAR + 1e-6);
    assert!(synth.meter_reading().peak_dbfs <= LIMITER_CEILING_DBFS);
}

#[test]
fn test_rustfft_fundamental_overtones_and_limiter_ceiling() {
    let sr = 16_384_u32;
    let fft_len = 4_096_usize;
    let mut synth = OfflinePcmSynthesizer::new(sr, fft_len + 1024);
    let _ = synth.set_muted_from_user_gesture(false);
    synth.set_master_volume(1.0);

    let mut frame = SonificationFrame::silent();
    frame.waveform = WaveformPreset::JustHarmonic;
    frame.active_voices = 8;
    frame.master_gain = 1.0;
    frame.voices.fill(VoiceSpec {
        freq_hz: 440.0,
        gain: 1.0,
        pan: 0.0,
        fm_mod_hz: 0.0,
        fm_index: 0.0,
        filter_cutoff_hz: 6000.0,
        transient_impulse: 0.0,
    });
    synth.apply_frame(&frame);
    let _ = synth.render_frames(1024);
    let rendered = synth.render_frames(fft_len);
    for &sample in rendered {
        assert!(sample.abs() <= LIMITER_CEILING_LINEAR + 1e-6);
    }

    let mags = compute_mono_fft_magnitudes(rendered, fft_len);
    let f1 = peak_magnitude_around(&mags, sr, fft_len, 440.0);
    let f2 = peak_magnitude_around(&mags, sr, fft_len, 880.0);
    let off = peak_magnitude_around(&mags, sr, fft_len, 610.0);
    assert!(f1 > 80.0, "expected strong 440 Hz fundamental, got {f1}");
    assert!(
        f2 > 15.0,
        "expected Fourier 2nd harmonic at 880 Hz, got {f2}"
    );
    assert!(f1 > off * 10.0);
}

#[test]
fn test_mute_within_30ms_wav_encoding_and_accessible_ui_themes() {
    let mut synth = OfflinePcmSynthesizer::new(44_100, 2048);
    let _ = synth.set_muted_from_user_gesture(false);
    let frame = sample_test_frame(330.0, -0.25, WaveformPreset::FourierWarm);
    synth.apply_frame(&frame);
    let _ = synth.render_frames(1024);

    synth.mute_and_suspend(MuteReason::WebGlContextLost);
    let tail = synth.render_frames(1350);
    let after_30ms_peak = tail[2640..]
        .iter()
        .copied()
        .fold(0.0_f32, |a, b| a.max(b.abs()));
    assert!(
        after_30ms_peak < 0.005,
        "output must decay to silence within 30 ms, got {after_30ms_peak}"
    );
    assert_eq!(synth.meter_reading().peak_dbfs, FLOOR_DBFS);

    let wav = synthesize_frames_to_wav(&[frame], 44_100, 256, 0.8);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    assert_eq!(&wav[36..40], b"data");
    assert_eq!(encode_wav_stereo_pcm16(44_100, &[0.25, -0.25]).len(), 48);

    let wav_16 = synthesize_wav_16bit(
        &[frame; 16],
        AcousticSettings::default(),
        DEFAULT_WAV_SAMPLE_RATE,
        0.25,
        42,
    );
    assert!(wav_16.len() > WAV_HEADER_BYTES);

    assert_eq!(meter_fill_fraction(FLOOR_DBFS, false), 0.0);
    assert!(format_meter_readout(&synth.meter_reading(), true).contains("MUTED"));

    let ctx = eframe::egui::Context::default();
    for mode in [
        crate::app::theme::ThemeMode::Dark,
        crate::app::theme::ThemeMode::Light,
        crate::app::theme::ThemeMode::HighContrast,
    ] {
        mode.apply_to_context(&ctx);
        let _ = crate::headless::run(&ctx, eframe::egui::RawInput::default(), |ctx| {
            ctx.root_ui(|root_ui| {
                eframe::egui::CentralPanel::default().show(root_ui, |ui| {
                    render_sonification_panel(ui, "test_tool", &frame, false);
                })
            });
        });
    }

    crate::accessibility::clear_test_announcements();
    super::toggle_mute_from_user_gesture();
    super::on_webgl_context_lost();
    let msgs = crate::accessibility::all_announcements();
    assert!(msgs
        .iter()
        .any(|(text, prio)| prio == "polite" && text.contains("suspended cleanly")));
}

#[test]
fn test_controller_default_muted_divergence_and_webgl_loss_guards() {
    crate::accessibility::clear_test_announcements();
    let mut ctrl = AudioEngineController::new();
    assert!(ctrl.is_muted());
    assert!(!ctrl.has_user_gesture());
    assert!(!ctrl.has_audio_context());

    ctrl.unmute_from_user_gesture("Test Tool");
    assert!(!ctrl.is_muted());
    assert!(ctrl.has_user_gesture());

    ctrl.auto_mute_on_divergence("Test Tool");
    assert!(ctrl.is_muted());
    assert_eq!(
        ctrl.last_silence_reason(),
        AutoSilenceReason::SolverDiverged
    );
    assert_eq!(
        ctrl.current_gain_after_elapsed(std::time::Duration::from_millis(20)),
        0.0
    );
    assert!(crate::accessibility::all_announcements()
        .iter()
        .any(|(msg, prio)| msg.contains("solver divergence") && prio == "assertive"));

    ctrl.unmute_from_user_gesture("Test Tool");
    assert!(!ctrl.is_muted());
    silence_all_audio_on_webgl_loss();
    ctrl.update_frame(Some(sample_test_frame(
        440.0,
        0.0,
        WaveformPreset::FourierWarm,
    )));
    assert!(ctrl.is_muted());
    assert_eq!(
        ctrl.last_silence_reason(),
        AutoSilenceReason::WebGlContextLost
    );
}
