// [cite:engine_spectral]
//! Unit and zero-allocation tests for [`crate::CztPlanRef`], [`crate::CztPlan`], and vectorized
//! radix-2 FFT butterfly stages.

use crate::{
    CztPlanRef, SpectralError, czt_plan_storage_len, czt_plan_workspace_bytes, czt_workspace_bytes,
    try_czt, try_fft_radix2_inplace, try_fft_radix2_interleaved_inplace, try_ifft_radix2_inplace,
};
use math_memory::ByteArena;
use math_scalars::{Complex, ComplexField};

#[test]
fn czt_plan_ref_matches_try_czt_on_unit_circle_and_spiral_and_validates_errors() {
    let n = 23_usize;
    let m = 41_usize;
    let signal: std::vec::Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::new((0.31 * i as f64).cos(), -(0.47 * i as f64).sin()))
        .collect();

    for (a_start, w_step) in [
        (
            Complex::new(1.0_f64, 0.0),
            Complex::new(0.995_004_165_278_025_8, -0.099_833_416_646_828_15),
        ),
        (Complex::new(0.95_f64, 0.21), Complex::new(0.93, -0.31)),
    ] {
        let mut expected = std::vec![Complex::new(0.0, 0.0); m];
        let mut one_shot_buf = std::vec![0u8; czt_workspace_bytes::<f64>(n, m) + 128];
        let mut one_shot_ws = ByteArena::new(&mut one_shot_buf);
        try_czt(&signal, a_start, w_step, &mut expected, &mut one_shot_ws).unwrap();

        let storage_len = czt_plan_storage_len(n, m).unwrap();
        let mut storage = std::vec![0.0_f64; storage_len];
        let plan = CztPlanRef::try_new(n, m, a_start, w_step, &mut storage).unwrap();
        assert_eq!(plan.input_len(), n);
        assert_eq!(plan.output_len(), m);

        let mut plan_ws_buf = std::vec![0u8; plan.workspace_bytes() + 128];
        let mut plan_ws = ByteArena::new(&mut plan_ws_buf);
        let mut actual = std::vec![Complex::new(0.0, 0.0); m];
        plan.execute(&signal, &mut actual, &mut plan_ws).unwrap();

        for (k, (&got, &exp)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).modulus() < 1.0e-11 * exp.modulus().max(1.0),
                "CztPlanRef mismatch at bin {k}: got {got:?}, expected {exp:?}"
            );
        }
    }

    let mut small_storage = [0.0_f64; 4];
    assert!(matches!(
        CztPlanRef::try_new(
            n,
            m,
            Complex::new(1.0, 0.0),
            Complex::new(1.0, 0.0),
            &mut small_storage
        ),
        Err(SpectralError::BufferLengthMismatch { .. })
    ));
}

#[cfg(feature = "alloc")]
#[test]
fn czt_plan_heap_wrapper_executes_with_zero_dynamic_allocations() {
    use crate::CztPlan;

    let n = 64_usize;
    let m = 257_usize;
    let signal: std::vec::Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::new((0.17 * i as f64).cos(), (0.29 * i as f64).sin()))
        .collect();
    let (s0, c0) = 0.25_f64.sin_cos();
    let (sd, cd) = (-0.013_f64).sin_cos();
    let a_start = Complex::new(c0, s0);
    let w_step = Complex::new(cd, sd);

    let plan = CztPlan::try_new(n, m, a_start, w_step).unwrap();
    let mut ws_buf = std::vec![0u8; czt_plan_workspace_bytes::<f64>(n, m) + 128];
    let mut out = std::vec![Complex::new(0.0, 0.0); m];

    #[cfg(feature = "std")]
    {
        use verified_engine::engine::VerifiedEngine;
        let ((), _metrics) = VerifiedEngine::run_verified(|| {
            let mut ws = ByteArena::new(&mut ws_buf);
            plan.execute(&signal, &mut out, &mut ws).unwrap();
        });
    }
    #[cfg(not(feature = "std"))]
    {
        let mut ws = ByteArena::new(&mut ws_buf);
        plan.execute(&signal, &mut out, &mut ws).unwrap();
    }

    let mut ref_out = std::vec![Complex::new(0.0, 0.0); m];
    let mut ref_ws_buf = std::vec![0u8; czt_workspace_bytes::<f64>(n, m) + 128];
    let mut ref_ws = ByteArena::new(&mut ref_ws_buf);
    try_czt(&signal, a_start, w_step, &mut ref_out, &mut ref_ws).unwrap();
    for (&got, &exp) in out.iter().zip(ref_out.iter()) {
        assert!((got - exp).modulus() < 1.0e-11 * exp.modulus().max(1.0));
    }
}

#[test]
fn radix2_specialized_and_tiled_stages_round_trip_and_match_complex_interleaved() {
    for n in [1_usize, 2, 4, 8, 16, 64, 256, 1024] {
        let orig: std::vec::Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::new((0.23 * i as f64).cos(), (0.41 * i as f64).sin()))
            .collect();
        let mut complex_buf = orig.clone();
        let mut inter_buf = std::vec![0.0_f64; 2 * n];
        for (i, z) in orig.iter().enumerate() {
            inter_buf[2 * i] = z.re;
            inter_buf[2 * i + 1] = z.im;
        }

        try_fft_radix2_inplace(&mut complex_buf).unwrap();
        try_fft_radix2_interleaved_inplace(&mut inter_buf, n, false).unwrap();
        for i in 0..n {
            assert!((complex_buf[i].re - inter_buf[2 * i]).abs() < 1.0e-11);
            assert!((complex_buf[i].im - inter_buf[2 * i + 1]).abs() < 1.0e-11);
        }

        try_ifft_radix2_inplace(&mut complex_buf).unwrap();
        try_fft_radix2_interleaved_inplace(&mut inter_buf, n, true).unwrap();
        for i in 0..n {
            assert!((complex_buf[i] - orig[i]).modulus() < 1.0e-11);
            assert!((inter_buf[2 * i] - orig[i].re).abs() < 1.0e-11);
            assert!((inter_buf[2 * i + 1] - orig[i].im).abs() < 1.0e-11);
        }
    }
}
