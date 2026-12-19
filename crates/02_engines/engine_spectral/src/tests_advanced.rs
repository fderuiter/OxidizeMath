// [cite:engine_spectral]
//! Unit and zero-heap-allocation verification tests for windows, STFT, Haar/db4 wavelets,
//! Bluestein CZT, cross-correlation, `FastFourierTransform`, and `SpectralAnalyzer2D`.

#[cfg(feature = "std")]
use crate::try_fft_1d_inplace;
use crate::{
    SpectralError, WaveletKind, WindowKind, cross_correlate_padded_len, czt_workspace_bytes,
    kaiser_weight, stft_num_frames, stft_workspace_bytes, try_apply_kaiser_window_inplace,
    try_apply_window_inplace, try_cross_correlate_real, try_czt, try_czt_zoom_band, try_dwt_1d,
    try_estimate_time_delay, try_fill_kaiser_window, try_fill_window, try_idwt_1d, try_stft,
    try_stft_power,
};
use math_memory::ByteArena;
use math_scalars::{Complex, ComplexField};

#[test]
fn windows_and_stft_locate_sinusoidal_tone_energy() {
    let mut hann = [0.0_f64; 17];
    try_fill_window(WindowKind::Hann, &mut hann).unwrap();
    assert!(hann[0].abs() < 1.0e-15);
    assert!(hann[16].abs() < 1.0e-15);
    assert!((hann[8] - 1.0).abs() < 1.0e-15);

    let mut blackman = [1.0_f64; 17];
    try_apply_window_inplace(WindowKind::Blackman, &mut blackman).unwrap();
    assert!(blackman[0].abs() < 1.0e-14);
    assert!((blackman[8] - 1.0).abs() < 1.0e-14);

    let n = 128_usize;
    let w = 32_usize;
    let hop = 16_usize;
    let signal: std::vec::Vec<f64> = (0..n)
        .map(|i| (core::f64::consts::TAU * 4.0 * (i as f64) / (w as f64)).cos())
        .collect();
    let num_frames = stft_num_frames(n, w, hop).unwrap();
    let bins = w / 2 + 1;
    let mut frames = std::vec![Complex::new(0.0, 0.0); num_frames * bins];
    let mut power = std::vec![0.0_f64; num_frames * bins];
    let mut arena = std::vec![0u8; stft_workspace_bytes::<f64>(w) + 256];
    let mut ws = ByteArena::new(&mut arena);

    try_stft(
        &signal,
        w,
        hop,
        WindowKind::HannPeriodic,
        &mut frames,
        &mut ws,
    )
    .unwrap();
    try_stft_power(
        &signal,
        w,
        hop,
        WindowKind::HannPeriodic,
        &mut power,
        &mut ws,
    )
    .unwrap();
    for m in 0..num_frames {
        let row = &power[m * bins..(m + 1) * bins];
        let peak_bin = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(peak_bin, 4);
        assert!((frames[m * bins + 4].norm_sqr() - row[4]).abs() < 1.0e-10);
    }
}

#[test]
fn haar_and_db4_wavelets_preserve_energy_and_reconstruct_to_machine_precision() {
    let mut arena = [0u8; 4096];
    let mut ws = ByteArena::new(&mut arena);
    for kind in [WaveletKind::Haar, WaveletKind::Db4] {
        for (n, levels) in [(2_usize, 1_usize), (8, 3), (24, 3), (64, 4)] {
            let orig: std::vec::Vec<f64> = (0..n)
                .map(|i| {
                    let t = i as f64;
                    0.7 * (0.31 * t).sin() - 1.2 * (0.17 * t).cos() + 0.05 * t
                })
                .collect();
            let orig_energy: f64 = orig.iter().map(|v| v * v).sum();
            let mut work = orig.clone();
            try_dwt_1d(&mut work, levels, kind, &mut ws).unwrap();
            let dwt_energy: f64 = work.iter().map(|v| v * v).sum();
            assert!(
                (orig_energy - dwt_energy).abs() < 1.0e-12,
                "Wavelet Parseval mismatch for {kind:?} n={n}"
            );
            try_idwt_1d(&mut work, levels, kind, &mut ws).unwrap();
            for i in 0..n {
                assert!(
                    (work[i] - orig[i]).abs() < 1.0e-12,
                    "Wavelet reconstruction mismatch for {kind:?} n={n} i={i}"
                );
            }
        }
    }
}

#[test]
fn bluestein_czt_matches_direct_spiral_sum_and_zooms_frequency_band() {
    let n = 19_usize;
    let m = 13_usize;
    let signal: std::vec::Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::new((0.45 * (i as f64)).cos(), -0.3 * (i as f64).sin()))
        .collect();
    let a_start = Complex::new(0.96, 0.18);
    let w_step = Complex::new(0.92, -0.35);
    let mut out = std::vec![Complex::new(0.0, 0.0); m];
    let mut arena = std::vec![0u8; czt_workspace_bytes::<f64>(n, m) + 256];
    let mut ws = ByteArena::new(&mut arena);
    try_czt(&signal, a_start, w_step, &mut out, &mut ws).unwrap();

    for (k, &got) in out.iter().enumerate() {
        let mut direct = Complex::new(0.0, 0.0);
        for (idx, &x) in signal.iter().enumerate() {
            let a_pow = a_start.powi(-(idx as i32));
            let w_pow = w_step.powi((idx * k) as i32);
            direct += x * a_pow * w_pow;
        }
        assert!(
            (got - direct).modulus() < 1.0e-9 * direct.modulus().max(1.0),
            "CZT spiral mismatch at bin {k}: got {got:?}, direct {direct:?}"
        );
    }

    // Zoom band resolution around 123.4 Hz sampled at 1000 Hz
    let fs = 1000.0_f64;
    let f_target = 123.4_f64;
    let tone: std::vec::Vec<Complex<f64>> = (0..256)
        .map(|i| {
            let phase = core::f64::consts::TAU * f_target * (i as f64) / fs;
            let (s, c) = phase.sin_cos();
            Complex::new(c, s)
        })
        .collect();
    let mut zoom = std::vec![Complex::new(0.0, 0.0); 100];
    let mut zoom_buf = std::vec![0u8; czt_workspace_bytes::<f64>(256, 100) + 256];
    let mut zoom_ws = ByteArena::new(&mut zoom_buf);
    try_czt_zoom_band(&tone, 120.0, 10.0, fs, &mut zoom, &mut zoom_ws).unwrap();
    let peak_idx = zoom
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.modulus().partial_cmp(&b.1.modulus()).unwrap())
        .unwrap()
        .0;
    let detected_hz = 120.0 + (peak_idx as f64) * (10.0 / 100.0);
    assert!((detected_hz - f_target).abs() <= 0.1001);
}

#[test]
fn cross_correlation_and_time_delay_avoid_circular_wrap_and_preserve_sign() {
    let mut s1 = [0.0_f64; 100];
    let mut s2 = [0.0_f64; 100];
    s1[10] = 1.0;
    s2[85] = 1.0; // Large +75-sample lag (> N/2 = 50) that unpadded circular xcorr wraps to -25!
    let mut arena = [0u8; 16_384];
    let mut ws = ByteArena::new(&mut arena);
    let delay = try_estimate_time_delay(&s1, &s2, 100.0, true, &mut ws).unwrap();
    assert!((delay - 0.75).abs() < 1.0e-12);

    let reverse_delay = try_estimate_time_delay(&s2, &s1, 100.0, true, &mut ws).unwrap();
    assert!((reverse_delay + 0.75).abs() < 1.0e-12);

    let padded = cross_correlate_padded_len(100).unwrap();
    let mut corr = std::vec![0.0_f64; padded];
    try_cross_correlate_real(&s1, &s2, &mut corr, &mut ws).unwrap();
    assert!((corr[75] - 1.0).abs() < 1.0e-12);
}

#[cfg(feature = "std")]
#[test]
fn bluestein_fft_executes_with_zero_dynamic_heap_allocations() {
    use verified_engine::engine::VerifiedEngine;

    let mut storage = [0u8; 4096];
    let mut data: [Complex<f64>; 17] =
        core::array::from_fn(|i| Complex::new((i as f64) * 0.25, -(i as f64) * 0.1));
    let ((), _metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = ByteArena::new(&mut storage);
        try_fft_1d_inplace(&mut data, &mut ws).unwrap();
    });
}

#[cfg(feature = "alloc")]
#[test]
fn fast_fourier_transform_and_spectral_analyzer_2d_zero_alloc_hot_loop() {
    use crate::{FastFourierTransform, SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D};
    use math_commons::math_kernel::types::flatten_2d_index;
    use math_commons::transforms::SpectralTransform;

    let mut fft = FastFourierTransform::new();
    let sig: std::vec::Vec<Complex<f64>> = (0..19)
        .map(|i| Complex::new((i as f64 * 0.4).sin(), (i as f64 * 0.2).cos()))
        .collect();
    let spec = fft.forward(&sig).unwrap();
    let recon = fft.inverse(&spec).unwrap();
    for (a, b) in sig.iter().zip(recon.iter()) {
        assert!((*a - *b).modulus() < 1.0e-12);
    }

    let n = 32_usize;
    let mut field = std::vec![0.0_f64; n * n];
    for y in 0..n {
        for x in 0..n {
            let a = (core::f64::consts::TAU * 3.0 * (x as f64) / (n as f64)).cos()
                * (core::f64::consts::TAU * 2.0 * (y as f64) / (n as f64)).cos();
            let b = 0.5
                * (core::f64::consts::TAU * 6.0 * (x as f64) / (n as f64)).cos()
                * (core::f64::consts::TAU * 5.0 * (y as f64) / (n as f64)).cos();
            field[flatten_2d_index(x, y, n)] = a + b;
        }
    }
    let mut analyzer = SpectralAnalyzer2D::new(n, n);
    let mut peaks = [SpectralPeak2D::default(); 4];
    let mut modes = [SpectralMode2D::default(); 4];
    let mut radial = [0.0_f64; 24];
    let mut counts = [0_usize; 24];

    #[cfg(feature = "std")]
    {
        use verified_engine::engine::VerifiedEngine;
        let (_found, _metrics) = VerifiedEngine::run_verified(|| {
            analyzer.compute_spectrum(&field);
            let p = analyzer.top_peaks(&mut peaks);
            let m = analyzer.extract_top_modes(&mut modes);
            analyzer.compute_radial_profile(&mut radial, &mut counts);
            (p, m)
        });
    }
    #[cfg(not(feature = "std"))]
    {
        analyzer.compute_spectrum(&field);
        let _ = analyzer.top_peaks(&mut peaks);
        let _ = analyzer.extract_top_modes(&mut modes);
        analyzer.compute_radial_profile(&mut radial, &mut counts);
    }
    assert!(peaks[0].magnitude >= peaks[1].magnitude);
    assert!(modes[0].magnitude > 0.0);
}

#[test]
fn kaiser_window_large_beta_and_zero_stable_in_f32_and_f64() {
    for idx in 0..9 {
        assert_eq!(kaiser_weight::<f64>(idx, 9, 0.0), 1.0);
        assert_eq!(kaiser_weight::<f32>(idx, 9, 0.0), 1.0);
    }
    assert_eq!(kaiser_weight::<f64>(9, 9, 0.0), 0.0);

    for beta in [14.0_f64, 15.0, 15.5, 100.0, 1000.0] {
        let mut w = [0.0_f64; 17];
        try_fill_kaiser_window(beta, &mut w).unwrap();
        assert!((w[8] - 1.0).abs() < 1.0e-12);
        for i in 0..17 {
            assert!(w[i].is_finite() && w[i] >= 0.0 && w[i] <= 1.0 + 1.0e-12);
            assert!((w[i] - w[16 - i]).abs() < 1.0e-12);
        }
    }
    for beta in [14.0_f32, 50.0, 200.0] {
        let mut w = [0.0_f32; 17];
        try_fill_kaiser_window(beta, &mut w).unwrap();
        assert!((w[8] - 1.0).abs() < 1.0e-5);
        for i in 0..17 {
            assert!(w[i].is_finite() && w[i] >= 0.0 && w[i] <= 1.0 + 1.0e-5);
            assert!((w[i] - w[16 - i]).abs() < 1.0e-5);
        }
    }
    assert!((kaiser_weight::<f64>(3, 17, -14.0) - kaiser_weight::<f64>(3, 17, 14.0)).abs() < 1e-12);
}

#[test]
fn kaiser_window_rejects_non_finite_beta_without_mutating() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(kaiser_weight::<f64>(2, 9, bad), 0.0);
        let mut sentinel = [42.0_f64; 5];
        assert_eq!(
            try_fill_kaiser_window(bad, &mut sentinel),
            Err(SpectralError::NonFiniteInput)
        );
        assert_eq!(sentinel, [42.0_f64; 5]);
        assert_eq!(
            try_apply_kaiser_window_inplace(bad, &mut sentinel),
            Err(SpectralError::NonFiniteInput)
        );
        assert_eq!(sentinel, [42.0_f64; 5]);
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(kaiser_weight::<f32>(2, 9, bad), 0.0);
        let mut sentinel = [7.0_f32; 4];
        assert_eq!(
            try_fill_kaiser_window(bad, &mut sentinel),
            Err(SpectralError::NonFiniteInput)
        );
        assert_eq!(sentinel, [7.0_f32; 4]);
    }
}

#[test]
fn time_delay_recovers_low_amplitude_negative_lag_in_f32_and_f64() {
    let mut arena = [0u8; 16_384];
    let mut ws = ByteArena::new(&mut arena);

    let mut s1 = [0.0_f64; 64];
    let mut s2 = [0.0_f64; 64];
    s1[30] = 1.0e-9;
    s2[18] = 1.0e-9; // s2 leads s1 by 12 samples -> negative lag -0.12 s at 100 Hz
    let delay_f64 = try_estimate_time_delay(&s1, &s2, 100.0, true, &mut ws).unwrap();
    assert!((delay_f64 + 0.12).abs() < 1.0e-12, "got {delay_f64}");

    let mut s1_f32 = [0.0_f32; 64];
    let mut s2_f32 = [0.0_f32; 64];
    s1_f32[25] = 1.0e-5;
    s2_f32[18] = 1.0e-5; // negative lag -7 samples -> -0.07 s at 100 Hz
    let delay_f32 = try_estimate_time_delay(&s1_f32, &s2_f32, 100.0, true, &mut ws).unwrap();
    assert!((delay_f32 + 0.07).abs() < 1.0e-6, "got {delay_f32}");

    // Symmetric tie-breaking still deterministically prefers the positive lag.
    let mut sym1 = [0.0_f64; 32];
    let mut sym2 = [0.0_f64; 32];
    sym1[16] = 1.0e-9;
    sym2[11] = 1.0e-9;
    sym2[21] = 1.0e-9;
    let sym_delay = try_estimate_time_delay(&sym1, &sym2, 100.0, false, &mut ws).unwrap();
    assert!((sym_delay - 0.05).abs() < 1.0e-12, "got {sym_delay}");
}

#[cfg(feature = "alloc")]
#[test]
fn spectral_analyzer_2d_detects_fundamental_modes_on_small_grids_zero_alloc() {
    use crate::{SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D};
    use math_commons::math_kernel::types::flatten_2d_index;

    for (n, target_kx, target_ky) in [(4_usize, 1_isize, 0_isize), (4, 0, 1), (6, 1, 1)] {
        let mut field = std::vec![0.0_f64; n * n];
        for y in 0..n {
            for x in 0..n {
                let phase = core::f64::consts::TAU
                    * ((target_kx as f64) * (x as f64) + (target_ky as f64) * (y as f64))
                    / (n as f64);
                field[flatten_2d_index(x, y, n)] = phase.cos();
            }
        }
        let mut analyzer = SpectralAnalyzer2D::new(n, n);
        analyzer.set_hann_window(false);
        let mut peaks = [SpectralPeak2D::default(); 2];
        let mut modes = [SpectralMode2D::default(); 2];
        let (_, p_count, m_count) = run_2d_verified(&mut analyzer, &field, &mut peaks, &mut modes);
        assert!(p_count >= 1, "expected peak for ({target_kx}, {target_ky})");
        assert!(m_count >= 1, "expected mode for ({target_kx}, {target_ky})");
        assert_eq!((peaks[0].kx, peaks[0].ky), (target_kx, target_ky));
        assert_eq!((modes[0].kx, modes[0].ky), (target_kx, target_ky));
    }

    // Custom DC exclusion radius filters out lower modes while retaining higher modes.
    let n = 6_usize;
    let mut field = std::vec![0.0_f64; n * n];
    for y in 0..n {
        for x in 0..n {
            field[flatten_2d_index(x, y, n)] = (core::f64::consts::TAU * (x as f64) / (n as f64))
                .cos()
                + 0.5 * (core::f64::consts::TAU * 2.0 * (x as f64) / (n as f64)).cos();
        }
    }
    let mut analyzer = SpectralAnalyzer2D::new(n, n);
    analyzer.set_hann_window(false);
    analyzer.set_dc_exclusion_radius_sq(2);
    analyzer.compute_spectrum(&field);
    assert_eq!(
        (analyzer.dominant_peak().kx, analyzer.dominant_peak().ky),
        (2, 0)
    );
}

#[cfg(feature = "alloc")]
fn run_2d_verified(
    analyzer: &mut crate::SpectralAnalyzer2D,
    field: &[f64],
    peaks: &mut [crate::SpectralPeak2D],
    modes: &mut [crate::SpectralMode2D],
) -> (crate::SpectralPeak2D, usize, usize) {
    let run = |a: &mut crate::SpectralAnalyzer2D,
               p: &mut [crate::SpectralPeak2D],
               m: &mut [crate::SpectralMode2D]| {
        a.compute_spectrum(field);
        (a.dominant_peak(), a.top_peaks(p), a.extract_top_modes(m))
    };
    #[cfg(feature = "std")]
    {
        verified_engine::engine::VerifiedEngine::run_verified(|| run(analyzer, peaks, modes)).0
    }
    #[cfg(not(feature = "std"))]
    {
        run(analyzer, peaks, modes)
    }
}

#[cfg(feature = "alloc")]
#[test]
fn spectral_analyzer_2d_retains_even_nyquist_modes_zero_alloc() {
    use crate::{SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D};
    use math_commons::math_kernel::types::flatten_2d_index;

    let mut peaks = [SpectralPeak2D::default(); 4];
    let mut modes = [SpectralMode2D::default(); 4];
    let sign = |k: usize| if k.is_multiple_of(2) { 1.0 } else { -1.0 };
    for n in [16_usize, 2_usize] {
        let nyq = -((n / 2) as isize);
        for (kind, exp) in [(0_u8, (nyq, 0)), (1, (0, nyq)), (2, (nyq, nyq))] {
            let mut field = std::vec![0.0_f64; n * n];
            for y in 0..n {
                for x in 0..n {
                    let k = if kind == 0 {
                        x
                    } else if kind == 1 {
                        y
                    } else {
                        x + y
                    };
                    field[flatten_2d_index(x, y, n)] = sign(k);
                }
            }
            let mut analyzer = SpectralAnalyzer2D::new(n, n);
            analyzer.set_hann_window(false);
            let (dom, pc, mc) = run_2d_verified(&mut analyzer, &field, &mut peaks, &mut modes);
            assert_eq!((pc, mc), (1, 1));
            assert_eq!(((dom.kx, dom.ky), (peaks[0].kx, peaks[0].ky)), (exp, exp));
            assert_eq!((modes[0].kx, modes[0].ky), exp);
            assert!((peaks[0].magnitude - 1.0).abs() < 1.0e-12);
            assert!((modes[0].magnitude - 1.0).abs() < 1.0e-12);
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn spectral_analyzer_2d_nyquist_dedup_odd_grids_and_dc_radius() {
    use crate::{SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D};
    use math_commons::math_kernel::types::flatten_2d_index;

    let mut peaks = [SpectralPeak2D::default(); 4];
    let mut modes = [SpectralMode2D::default(); 4];
    let (w, h) = (16_usize, 16_usize);
    let (mut mixed, mut sum_nyq) = (std::vec![0.0_f64; w * h], std::vec![0.0_f64; w * h]);
    for y in 0..h {
        let sy = if y.is_multiple_of(2) { 1.0 } else { -1.0 };
        for x in 0..w {
            let idx = flatten_2d_index(x, y, w);
            mixed[idx] = (core::f64::consts::TAU * 3.0 * (x as f64) / (w as f64)).cos() * sy;
            let hx = if x.is_multiple_of(2) { 1.0 } else { -1.0 };
            sum_nyq[idx] = hx + 0.5 * hx * sy;
        }
    }
    let mut analyzer = SpectralAnalyzer2D::new(w, h);
    analyzer.set_hann_window(false);
    // Conjugate pairs (3, -8) and (-3, -8) along ky = -H/2 deduplicate to (3, -8).
    let (_, pc, mc) = run_2d_verified(&mut analyzer, &mixed, &mut peaks, &mut modes);
    assert_eq!(mc, 1);
    assert!(pc >= 1 && peaks[1..pc].iter().all(|p| p.magnitude < 1.0e-12));
    assert!(peaks[..pc].iter().all(|p| (p.kx, p.ky) != (-3, -8)));
    assert_eq!((peaks[0].kx, peaks[0].ky), (3, -8));
    assert_eq!((modes[0].kx, modes[0].ky), (3, -8));
    // Custom DC exclusion radius filters (-8, 0) (r^2=64) while keeping (-8, -8) (r^2=128).
    analyzer.set_dc_exclusion_radius_sq(64);
    let (_, pc, mc) = run_2d_verified(&mut analyzer, &sum_nyq, &mut peaks, &mut modes);
    assert_eq!((pc, mc), (1, 1));
    assert_eq!((peaks[0].kx, peaks[0].ky), (-8, -8));
    assert_eq!((modes[0].kx, modes[0].ky), (-8, -8));
    // Mixed even-by-odd (8x7, 7x8) and odd-by-odd (9x9) grids guard Nyquist bins by parity.
    for (gw, gh, kx_in, ky_in, exp) in [
        (8_usize, 7_usize, 4_isize, 0_isize, (-4_isize, 0_isize)),
        (8, 7, 0, 3, (0, 3)),
        (7, 8, 0, 4, (0, -4)),
        (7, 8, 3, 0, (3, 0)),
        (9, 9, 4, 4, (4, 4)),
    ] {
        let mut f = std::vec![0.0_f64; gw * gh];
        for y in 0..gh {
            for x in 0..gw {
                let ph = core::f64::consts::TAU
                    * ((kx_in as f64) * (x as f64) / (gw as f64)
                        + (ky_in as f64) * (y as f64) / (gh as f64));
                f[flatten_2d_index(x, y, gw)] = ph.cos();
            }
        }
        let mut a = SpectralAnalyzer2D::new(gw, gh);
        a.set_hann_window(false);
        let (_, pc, mc) = run_2d_verified(&mut a, &f, &mut peaks, &mut modes);
        assert_eq!(mc, 1);
        assert!(pc >= 1 && peaks[1..pc].iter().all(|p| p.magnitude < 1.0e-12));
        assert_eq!((peaks[0].kx, peaks[0].ky), exp);
        assert_eq!((modes[0].kx, modes[0].ky), exp);
    }
}
