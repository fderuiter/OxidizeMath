//! Integration tests verifying promoted `pure_math` facade paths (`FastFourierTransform`,
//! `SpectralAnalyzer2D`, `eigen::{is_stable, natural_frequencies}`) and zero-allocation
//! 2D wave + spectral analysis hot loops under `VerifiedEngine::run_verified`.
#![cfg(feature = "pure_math")]

use oxidizemath::num_complex::Complex;
use oxidizemath::pure_math::analysis::pde::wave_2d::{
    BoundaryMode2D, DriverConfig2D, SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D,
    Wave2DMedium, Wave2DParams, Wave2DSolver,
};
use oxidizemath::pure_math::analysis::transforms::fourier::{
    FastFourierTransform, SpectralTransform,
};
use oxidizemath::verified_engine::allocator::VerifiedAllocator;
use oxidizemath::verified_engine::engine::VerifiedEngine;
use std::f64::consts::PI;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn test_promoted_pure_math_facade_fft_and_eigen_exports() {
    let signal: Vec<Complex<f64>> = (0..19)
        .map(|k| Complex::new((2.0 * PI * 3.0 * k as f64 / 19.0).cos(), 0.0))
        .collect();
    let mut fft = FastFourierTransform::new();
    let spectrum = fft.forward(&signal).unwrap();
    let recovered = fft.inverse(&spectrum).unwrap();
    for (a, b) in signal.iter().zip(recovered.iter()) {
        assert!((a - b).norm() < 1.0e-12);
    }

    #[cfg(feature = "nalgebra")]
    {
        use oxidizemath::nalgebra::DMatrix;
        use oxidizemath::pure_math::algebra::linear_algebra::eigen::{
            is_stable, natural_frequencies,
        };

        let damped = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, -4.0, -0.5]);
        assert!(is_stable(&damped));
        let stiffness = DMatrix::from_row_slice(2, 2, &[-5.0, 1.0, 1.0, -5.0]);
        let mut freqs = natural_frequencies(&stiffness);
        freqs.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(freqs.len(), 2);
        assert!((freqs[0] - 2.0).abs() < 1.0e-10);
        assert!((freqs[1] - 6.0_f64.sqrt()).abs() < 1.0e-10);
    }
}

#[test]
fn test_100_wave_and_spectral_analyzer_2d_steps_zero_allocations() {
    let grid_n = 32_usize;
    let mut solver = Wave2DSolver::new_unit_square(grid_n);
    solver.inject_gaussian_pulse(0.35, 0.65, 0.08, 0.5);
    let params = Wave2DParams {
        medium: Wave2DMedium::BiharmonicPlate,
        boundary: BoundaryMode2D::Neumann,
        wave_speed: 0.05,
        plate_stiffness: 1.0e-4,
        damping: 0.1,
    };
    let driver = DriverConfig2D {
        enabled: true,
        line_source: false,
        x_norm: 0.25,
        y_norm: 0.35,
        frequency: 14.0,
        amplitude: 30.0,
        radius_cells: 2.0,
    };
    let mut analyzer = SpectralAnalyzer2D::new(grid_n, grid_n);
    let mut peaks = [SpectralPeak2D::default(); 4];
    let mut modes = [SpectralMode2D::default(); 4];

    let ((last_len, peak_cnt, mode_cnt), metrics) = VerifiedEngine::run_verified(|| {
        let mut n_bins = 0_usize;
        for step in 0..100 {
            solver.step_driven(&params, &driver, 2.0e-4, Some(grid_n / 2));
            if step % 25 == 24 {
                n_bins = analyzer.compute_spectrum(solver.displacement()).len();
            }
        }
        let p = analyzer.top_peaks(&mut peaks);
        let m = analyzer.extract_top_modes(&mut modes);
        (n_bins, p, m)
    });
    assert_eq!(last_len, grid_n * grid_n);
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
    assert!(peak_cnt <= peaks.len());
    assert!(mode_cnt <= modes.len());
}
