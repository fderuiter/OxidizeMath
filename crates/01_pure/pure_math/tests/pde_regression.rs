//! Regression tests for Tier 1 PDE numerical repairs (Laplace overflow & Wave2D step-ratio).

use std::f64::consts::PI;

use math_commons::math_kernel::types::flatten_2d_index;
use pure_math::pure_math::analysis::pde::laplace::RectangularLaplaceSolver;
use pure_math::pure_math::analysis::pde::wave_2d::{
    BoundaryMode2D, Wave2DMedium, Wave2DParams, Wave2DSolver,
};

#[test]
fn test_rectangular_laplace_high_harmonic_is_finite_and_bounded() {
    let mut coeffs = vec![0.0_f64; 227];
    coeffs[226] = 1.0;
    let solver = RectangularLaplaceSolver {
        width: 1.0,
        height: 1.0,
        coefficients: coeffs,
    };
    let val_zero = solver.evaluate(0.0, 0.5);
    assert!(val_zero.is_finite() && val_zero.abs() < 1e-15);

    let val_mid = solver.evaluate(0.5, 0.5);
    assert!(val_mid.is_finite() && val_mid.abs() <= 1.0);

    let val_top = solver.evaluate(0.5 / 227.0, 1.0);
    assert!(val_top.is_finite());
    assert!((val_top - 1.0).abs() < 1e-12);
}

#[test]
fn test_wave2d_variable_step_ratio_preserves_standing_mode_accuracy() {
    let nx = 33;
    let ny = 33;
    let mut solver = Wave2DSolver::new_unit_square(nx);
    let mut init = vec![0.0_f64; nx * ny];
    for j in 0..ny {
        let y = j as f64 / (ny - 1) as f64;
        for i in 0..nx {
            let x = i as f64 / (nx - 1) as f64;
            init[flatten_2d_index(i, j, nx)] = (PI * x).sin() * (PI * y).sin();
        }
    }
    solver
        .try_set_stationary_displacement(&init)
        .expect("initial field");

    let params = Wave2DParams {
        medium: Wave2DMedium::AcousticWave,
        boundary: BoundaryMode2D::Dirichlet,
        wave_speed: 1.0,
        plate_stiffness: 0.0,
        damping: 0.0,
    };

    let dts = [0.002, 0.004, 0.0015, 0.003, 0.0025, 0.001, 0.0035, 0.002];
    for &dt in &dts {
        solver.step(&params, dt);
    }

    let t = solver.time();
    let dx = solver.dx();
    let k_discrete = 2.0 * (0.5 * PI * dx).sin() / dx;
    let omega = (2.0_f64).sqrt() * k_discrete;
    let expected = (omega * t).cos();
    let center = solver.displacement()[flatten_2d_index(nx / 2, ny / 2, nx)];
    let err = (center - expected).abs();
    assert!(
        err < 1e-4,
        "Variable-dt Wave2D center error {err:.3e} exceeded tolerance (center={center}, expected={expected})"
    );
}
