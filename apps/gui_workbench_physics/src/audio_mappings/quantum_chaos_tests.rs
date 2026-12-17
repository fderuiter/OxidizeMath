#![cfg_attr(any(), verified(opt_out = "tests"))]

use oxidizemath::math_scalars::Complex;

use super::{attractor_frame, bifurcation_frame, quantum_wavepacket_frame};
use crate::audio::backend::SonificationBackend;
use crate::audio::synth::OfflinePcmSynthesizer;
use crate::test_isolation::{compute_mono_fft_magnitudes, peak_magnitude_around};

fn stereo_energy(interleaved: &[f32]) -> (f32, f32) {
    let mut el = 0.0_f32;
    let mut er = 0.0_f32;
    for &[l, r] in interleaved.as_chunks::<2>().0 {
        el += l * l;
        er += r * r;
    }
    (el, er)
}

#[test]
fn test_rustfft_quantum_beats() {
    let sr = 16_384_u32;
    let fft_len = 4_096_usize;
    let mut synth = OfflinePcmSynthesizer::new(sr, fft_len + 1024);
    let _ = synth.set_muted_from_user_gesture(false);

    let mut prev_phases = [0.0_f64; 8];
    let mut modes = [Complex::new(0.0, 0.0); 8];
    modes[0] = Complex::from_polar(0.75, 0.2);
    modes[1] = Complex::from_polar(0.65, 1.4);
    let _ = quantum_wavepacket_frame(&modes, &mut prev_phases, 0.02);
    modes[0] = Complex::from_polar(0.75, 0.35);
    modes[1] = Complex::from_polar(0.65, 2.85);
    let q_frame = quantum_wavepacket_frame(&modes, &mut prev_phases, 0.02);
    assert!(q_frame.custom_harmonics.is_some());
    synth.apply_frame(&q_frame);
    let _ = synth.render_frames(1024);
    let q_mags = compute_mono_fft_magnitudes(synth.render_frames(fft_len), fft_len);
    let carrier = peak_magnitude_around(&q_mags, sr, fft_len, q_frame.voices[0].freq_hz);
    let beat_voice = peak_magnitude_around(&q_mags, sr, fft_len, q_frame.voices[4].freq_hz);
    assert!(carrier > 15.0 && beat_voice > 5.0);
}

#[test]
fn test_rustfft_period_doubling_subharmonic_and_lorenz_stereo_balance() {
    let sr = 16_384_u32;
    let fft_len = 4_096_usize;
    let mut synth = OfflinePcmSynthesizer::new(sr, fft_len + 1024);
    let _ = synth.set_muted_from_user_gesture(false);

    let p1 = bifurcation_frame(2.75);
    let p2 = bifurcation_frame(3.30);
    let chaos = bifurcation_frame(3.92);
    assert_eq!(p1.voices[1].gain, 0.0);
    assert!(
        p2.voices[1].gain > 0.15,
        "period-2 subharmonic must activate"
    );
    assert!(
        chaos.noise_gain > 0.30,
        "chaotic regime must activate filtered noise"
    );

    synth.apply_frame(&p2);
    let _ = synth.render_frames(1024);
    let mags = compute_mono_fft_magnitudes(synth.render_frames(fft_len), fft_len);
    let sub_mag = peak_magnitude_around(&mags, sr, fft_len, p2.voices[1].freq_hz);
    assert!(
        sub_mag > 10.0,
        "expected audible f0/2 subharmonic peak, got {sub_mag}"
    );

    let left_lobe = attractor_frame([-18.0, -12.0, 26.0], [10.0, 15.0, 5.0], false);
    synth.apply_frame(&left_lobe);
    let _ = synth.render_frames(1024);
    let samples_l = synth.render_frames(1024);
    let (rms_l1, rms_r1) = stereo_energy(samples_l);
    assert!(rms_l1 > rms_r1 * 2.0);

    let right_lobe = attractor_frame([18.0, 12.0, 26.0], [10.0, 15.0, 5.0], false);
    synth.apply_frame(&right_lobe);
    let _ = synth.render_frames(1024);
    let samples_r = synth.render_frames(1024);
    let (rms_l2, rms_r2) = stereo_energy(samples_r);
    assert!(rms_r2 > rms_l2 * 2.0);
}
