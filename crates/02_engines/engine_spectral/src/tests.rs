// [cite:engine_spectral]
//! Unit tests for radix-2, Bluestein arbitrary-length 1D/2D FFTs, RFFT/IRFFT, and `fftshift`/`ifftshift`.

use crate::{
    SpectralError, fft_1d_max_workspace_bytes, fft_1d_workspace_bytes, fft_2d_workspace_bytes,
    fftshift_index, ifftshift_index, irfft_2d_workspace_bytes, rfft_1d_workspace_bytes,
    rfft_2d_workspace_bytes, signed_mode_index, try_fft_1d_inplace,
    try_fft_1d_interleaved_raw_inplace, try_fft_2d_inplace, try_fft_radix2_inplace,
    try_fftshift_1d, try_fftshift_2d, try_ifft_1d_inplace, try_ifft_2d_inplace, try_ifftshift_1d,
    try_ifftshift_2d, try_irfft_1d, try_irfft_2d, try_rfft_1d, try_rfft_2d,
};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::ByteArena;
use math_scalars::{Complex, ComplexField};

fn naive_dft_1d(signal: &[Complex<f64>], inverse: bool) -> std::vec::Vec<Complex<f64>> {
    let n = signal.len();
    let sign = if inverse { 1.0 } else { -1.0 };
    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    (0..n)
        .map(|k| {
            let mut acc = Complex::new(0.0, 0.0);
            for (j, &x) in signal.iter().enumerate() {
                let angle = sign * core::f64::consts::TAU * ((k * j) as f64) / (n as f64);
                let (s, c) = angle.sin_cos();
                acc += x * Complex::new(c, s);
            }
            acc * scale
        })
        .collect()
}

#[test]
fn bluestein_and_radix2_1d_match_naive_dft_across_prime_odd_and_even_lengths() {
    let mut storage = std::vec![0u8; 65_536];
    let mut ws = ByteArena::new(&mut storage);
    for n in [1_usize, 2, 3, 5, 7, 8, 12, 17, 31, 32, 33, 64, 97] {
        assert!(fft_1d_workspace_bytes::<f64>(n) <= 65_536);
        let orig: std::vec::Vec<Complex<f64>> = (0..n)
            .map(|i| {
                let t = i as f64;
                Complex::new(
                    (0.37 * t).cos() - 0.5 * (1.1 * t).sin(),
                    0.25 * (0.73 * t).sin(),
                )
            })
            .collect();
        let expected_fwd = naive_dft_1d(&orig, false);
        let mut buf = orig.clone();
        try_fft_1d_inplace(&mut buf, &mut ws).unwrap();
        for k in 0..n {
            assert!(
                (buf[k] - expected_fwd[k]).modulus() < 1.0e-10,
                "1D forward mismatch at n={n}, k={k}: got {:?}, expected {:?}",
                buf[k],
                expected_fwd[k]
            );
        }
        try_ifft_1d_inplace(&mut buf, &mut ws).unwrap();
        for i in 0..n {
            assert!(
                (buf[i] - orig[i]).modulus() < 1.0e-11,
                "1D round-trip mismatch at n={n}, i={i}"
            );
        }
    }
}

#[test]
fn generic_f32_and_interleaved_1d_ffts_round_trip() {
    let mut storage = [0u8; 8192];
    let mut ws = ByteArena::new(&mut storage);
    let mut data_f32: [Complex<f32>; 11] =
        core::array::from_fn(|i| Complex::new((i as f32) * 0.5 - 1.0, ((i * 3) % 5) as f32 * 0.25));
    let orig_f32 = data_f32;
    try_fft_1d_inplace(&mut data_f32, &mut ws).unwrap();
    try_ifft_1d_inplace(&mut data_f32, &mut ws).unwrap();
    for i in 0..11 {
        assert!((data_f32[i] - orig_f32[i]).modulus() < 1.0e-5_f32);
    }

    let mut inter = [0.0_f64; 26]; // n = 13 prime
    for i in 0..13 {
        inter[2 * i] = (i as f64).sin();
        inter[2 * i + 1] = (i as f64).cos() * 0.3;
    }
    let orig_inter = inter;
    try_fft_1d_interleaved_raw_inplace(&mut inter, 13, false, false, &mut ws).unwrap();
    try_fft_1d_interleaved_raw_inplace(&mut inter, 13, true, true, &mut ws).unwrap();
    for i in 0..26 {
        assert!((inter[i] - orig_inter[i]).abs() < 1.0e-12);
    }
}

#[test]
fn arbitrary_2d_fft_and_parseval_hold_for_odd_prime_and_rectangular_grids() {
    let mut storage = std::vec![0u8; 65_536];
    let mut ws = ByteArena::new(&mut storage);
    for (w, h) in [(5_usize, 5_usize), (7, 11), (8, 16), (9, 6), (33, 17)] {
        assert!(fft_2d_workspace_bytes::<f64>(w, h) <= 65_536);
        let orig: std::vec::Vec<Complex<f64>> = (0..(w * h))
            .map(|idx| {
                let x = (idx % w) as f64;
                let y = (idx / w) as f64;
                Complex::new((0.4 * x + 0.7 * y).cos(), (0.3 * x - 0.5 * y).sin())
            })
            .collect();
        let energy_spatial: f64 = orig.iter().map(ComplexField::norm_sqr).sum();
        let mut grid = orig.clone();
        try_fft_2d_inplace(&mut grid, w, h, &mut ws).unwrap();
        let energy_spectral: f64 =
            grid.iter().map(ComplexField::norm_sqr).sum::<f64>() / ((w * h) as f64);
        assert!(
            (energy_spatial - energy_spectral).abs() < 1.0e-9,
            "2D Parseval mismatch on {w}x{h}"
        );
        try_ifft_2d_inplace(&mut grid, w, h, &mut ws).unwrap();
        for idx in 0..(w * h) {
            assert!((grid[idx] - orig[idx]).modulus() < 1.0e-11);
        }
    }
}

#[test]
fn packed_hermitian_1d_and_2d_rfft_irfft_round_trip() {
    let mut storage = std::vec![0u8; 65_536];
    let mut ws = ByteArena::new(&mut storage);
    for n in [1_usize, 2, 7, 16, 23, 33] {
        assert!(rfft_1d_workspace_bytes::<f64>(n) <= 65_536);
        let signal: std::vec::Vec<f64> = (0..n).map(|i| (0.61 * (i as f64)).cos() + 0.25).collect();
        let mut spec = std::vec![Complex::new(0.0, 0.0); n / 2 + 1];
        let mut recon = std::vec![0.0_f64; n];
        try_rfft_1d(&signal, &mut spec, &mut ws).unwrap();
        assert_eq!(spec[0].im, 0.0);
        if n % 2 == 0 {
            assert_eq!(spec[n / 2].im, 0.0);
        }
        try_irfft_1d(&spec, &mut recon, &mut ws).unwrap();
        for i in 0..n {
            assert!((recon[i] - signal[i]).abs() < 1.0e-11);
        }
    }

    for (w, h) in [(6_usize, 5_usize), (7, 9), (16, 12)] {
        assert!(rfft_2d_workspace_bytes::<f64>(w, h) <= 65_536);
        assert!(irfft_2d_workspace_bytes::<f64>(w, h) <= 65_536);
        let field: std::vec::Vec<f64> = (0..(w * h))
            .map(|i| ((i as f64) * 0.37).sin() - 0.4 * ((i as f64) * 0.19).cos())
            .collect();
        let mut spec = std::vec![Complex::new(0.0, 0.0); h * (w / 2 + 1)];
        let mut recon = std::vec![0.0_f64; w * h];
        try_rfft_2d(&field, &mut spec, w, h, &mut ws).unwrap();
        try_irfft_2d(&spec, &mut recon, w, h, &mut ws).unwrap();
        for idx in 0..(w * h) {
            assert!(
                (recon[idx] - field[idx]).abs() < 1.0e-11,
                "2D RFFT/IRFFT mismatch on {w}x{h} at {idx}"
            );
        }
    }
}

#[test]
fn fftshift_and_ifftshift_bijections_hold_for_even_and_odd_grids() {
    for n in [1_usize, 2, 3, 4, 5, 32, 33] {
        assert_eq!(fftshift_index(0, n), n / 2);
        assert_eq!(ifftshift_index(n / 2, n), 0);
        let raw: std::vec::Vec<usize> = (0..n).collect();
        let mut shifted = std::vec![0_usize; n];
        let mut unshifted = std::vec![0_usize; n];
        try_fftshift_1d(&raw, &mut shifted).unwrap();
        assert_eq!(shifted[n / 2], 0);
        try_ifftshift_1d(&shifted, &mut unshifted).unwrap();
        assert_eq!(unshifted, raw);
    }
    assert_eq!(signed_mode_index(0, 5), 0);
    assert_eq!(signed_mode_index(2, 5), 2);
    assert_eq!(signed_mode_index(3, 5), -2);
    assert_eq!(signed_mode_index(4, 5), -1);

    let grid: std::vec::Vec<usize> = (0..35).collect(); // 7 x 5 odd 2D grid
    let mut shifted2d = std::vec![0_usize; 35];
    let mut round2d = std::vec![0_usize; 35];
    try_fftshift_2d(&grid, &mut shifted2d, 7, 5).unwrap();
    assert_eq!(shifted2d[2 * 7 + 3], 0); // DC at (7/2=3, 5/2=2)
    try_ifftshift_2d(&shifted2d, &mut round2d, 7, 5).unwrap();
    assert_eq!(round2d, grid);
}

#[test]
fn diagnostic_and_error_preconditions_report_structured_codes() {
    struct CountVisitor(usize);
    impl DiagnosticVisitor for CountVisitor {
        fn record_str(&mut self, _k: &str, _v: &str) {
            self.0 += 1;
        }
        fn record_usize(&mut self, _k: &str, _v: usize) {
            self.0 += 1;
        }
        fn record_display(&mut self, _k: &str, _v: &dyn core::fmt::Display) {
            self.0 += 1;
        }
    }

    let mut non_pow2 = [Complex::new(1.0_f64, 0.0); 6];
    let err = try_fft_radix2_inplace(&mut non_pow2).unwrap_err();
    assert_eq!(err, SpectralError::NonPowerOfTwo { length: 6 });
    assert_eq!(err.severity(), Severity::Error);
    assert_eq!(err.code(), "SPEC-002");
    let mut visitor = CountVisitor(0);
    err.visit_fields(&mut visitor);
    assert!(visitor.0 >= 4);

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&err).unwrap();
        let decoded: SpectralError = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, err);
    }
}

#[test]
fn fft_1d_max_workspace_bytes_covers_all_lengths_up_to_max() {
    assert_eq!(fft_1d_max_workspace_bytes::<f64>(0), 0);
    assert_eq!(fft_1d_max_workspace_bytes::<f64>(1), 0);
    assert_eq!(fft_1d_max_workspace_bytes::<f64>(2), 0);
    for max_len in 3..=66 {
        let max_bytes = fft_1d_max_workspace_bytes::<f64>(max_len);
        if max_len.is_power_of_two() {
            assert_eq!(max_bytes, fft_1d_workspace_bytes::<f64>(max_len - 1));
            assert!(max_bytes > 0);
        } else {
            assert_eq!(max_bytes, fft_1d_workspace_bytes::<f64>(max_len));
        }
        for n in 0..=max_len {
            assert!(
                max_bytes >= fft_1d_workspace_bytes::<f64>(n),
                "max_bytes({max_len})={max_bytes} < exact({n})"
            );
        }
    }
}
