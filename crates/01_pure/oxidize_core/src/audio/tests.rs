use super::*;

#[test]
fn test_wav_header_and_encode_pcm16_roundtrip() {
    let stereo = [0.5_f32, -0.5_f32, f32::NAN, 2.0_f32];
    let wav = encode_wav_stereo_pcm16(44_100, &stereo);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(wav.len(), WAV_HEADER_BYTES + 2 * 4);
}

#[test]
fn test_synthesize_wav_16bit_produces_valid_riff_buffer() {
    let mut frame = SonificationFrame::silent();
    frame.active_voices = 1;
    frame.master_gain = 0.8;
    frame.voices[0].freq_hz = 440.0;
    frame.voices[0].gain = 0.7;

    let wav = synthesize_wav_16bit(&[frame], AcousticSettings::default(), 22_050, 0.25, 42);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert!(wav.len() > WAV_HEADER_BYTES + 1000);
}

#[test]
fn test_preset_harmonic_bank_all_normalized() {
    let bank = PresetHarmonicBank::new();
    for preset in WaveformPreset::ALL {
        let h = bank.get(preset);
        let energy: f32 = h
            .cos_a
            .iter()
            .zip(h.sin_b.iter())
            .map(|(a, b)| a * a + b * b)
            .sum();
        assert!(
            (energy - 1.0).abs() < 1e-4,
            "preset {preset:?} energy={energy}"
        );
    }
}

#[test]
fn test_acoustic_settings_validation() {
    assert!(AcousticSettings::default().validate().is_ok());
    assert!(
        AcousticSettings {
            gain: 1.5,
            pitch_scale: 1.0
        }
        .validate()
        .is_err()
    );
    assert!(
        AcousticSettings {
            gain: 0.5,
            pitch_scale: 5.0
        }
        .validate()
        .is_err()
    );
}
