use super::*;
#[cfg(feature = "alloc")]
use crate::error::Error;
#[cfg(feature = "std")]
use math_diagnostics::Diagnostic;

#[cfg(feature = "alloc")]
#[test]
fn test_solve_lu_f64_and_f32_parity_and_errors() {
    let a = [2.0_f64, 1.0, 5.0, 3.0];
    let b = [3.0_f64, 8.0];
    let mut x = [0.0_f64; 2];
    solve_lu_f64(&a, &b, &mut x, 2).expect("LU f64 solve");
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 1.0).abs() < 1e-12);

    let a32 = [2.0_f32, 1.0, 5.0, 3.0];
    let b32 = [3.0_f32, 8.0];
    let mut x32 = [0.0_f32; 2];
    solve_lu_f32(&a32, &b32, &mut x32, 2).expect("LU f32 solve");
    assert!((x32[0] - 1.0).abs() < 1e-5);
    assert!((x32[1] - 1.0).abs() < 1e-5);

    let singular = [1.0_f64, 2.0, 2.0, 4.0];
    let err = solve_lu_f64(&singular, &b, &mut x, 2).unwrap_err();
    assert!(matches!(err, Error::Linalg(LinalgError::SingularMatrix)));
    #[cfg(feature = "std")]
    assert!(!err.metadata().is_empty());

    let nan_a = [f64::NAN, 1.0, 5.0, 3.0];
    let nan_err = solve_lu_f64(&nan_a, &b, &mut x, 2).unwrap_err();
    assert!(matches!(nan_err, Error::Linalg(LinalgError::InvalidInput)));

    let dim_err = solve_lu_f64(&a, &b, &mut x, 3).unwrap_err();
    assert!(matches!(
        dim_err,
        Error::Linalg(LinalgError::DimensionMismatch)
    ));
}

#[cfg(feature = "alloc")]
#[test]
fn test_solve_cholesky_and_qr_least_squares() {
    let spd = [4.0_f64, 1.0, 1.0, 3.0];
    let b = [1.0_f64, 2.0];
    let mut x = [0.0_f64; 2];
    solve_cholesky_f64(&spd, &b, &mut x, 2).expect("Cholesky solve");
    assert!((4.0 * x[0] + x[1] - 1.0).abs() < 1e-12);
    assert!((x[0] + 3.0 * x[1] - 2.0).abs() < 1e-12);

    let indefinite = [-1.0_f64, 0.0, 0.0, 1.0];
    let err = solve_cholesky_f64(&indefinite, &b, &mut x, 2).unwrap_err();
    assert!(matches!(
        err,
        Error::Linalg(LinalgError::NotPositiveDefinite)
    ));

    let a_tall = [1.0_f64, 0.0, 1.0, 1.0, 1.0, 2.0];
    let b_tall = [1.0_f64, 3.0, 5.0];
    let rank = solve_qr_least_squares_f64(&a_tall, 3, 2, &b_tall, &mut x).expect("QR solve");
    assert_eq!(rank, 2);
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 2.0).abs() < 1e-12);
}

#[test]
fn test_no_std_fit_curve_and_fft_boundary_helpers() {
    let xs = [0.0_f64, 1.0, 2.0, 3.0];
    let ys = [1.0_f64, 3.0, 5.0, 7.0];
    let fit = fit_curve_f64(&xs, &ys, FitModel::Linear, false).expect("linear fit");
    assert!((fit.eval(2.5) - 6.0).abs() < 1e-12);
    assert!(fit_curve_f64(&xs, &ys[..3], FitModel::Linear, false).is_err());

    let mut fft_buf = [1.0_f64, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0];
    fft_1d_inplace_f64(&mut fft_buf, false).expect("forward FFT");
    fft_1d_inplace_f64(&mut fft_buf, true).expect("inverse FFT");
    assert!((fft_buf[0] - 1.0).abs() < 1e-12);
    assert!((fft_buf[6] - 4.0).abs() < 1e-12);
}

#[cfg(feature = "alloc")]
#[test]
fn test_fit_curve_ode_and_pde_boundary_helpers() {
    let a = [-1.0_f64];
    let b = [0.0_f64];
    let mut y = [1.0_f64];
    let t_end = integrate_linear_ode_rk4_f64(&a, &b, &mut y, 1, 0.0, 0.01, 100).expect("RK4");
    assert!((t_end - 1.0).abs() < 1e-12);
    assert!((y[0] - (-1.0_f64).exp()).abs() < 1e-8);
    assert!(integrate_linear_ode_rk4_f64(&a, &b, &mut y, 1, 0.0, -0.1, 10).is_err());

    let n = 32_usize;
    let dx = core::f64::consts::TAU / (n as f64);
    let mut u: alloc::vec::Vec<f64> = (0..n).map(|i| ((i as f64) * dx).sin()).collect();
    step_crank_nicolson_1d_f64(&mut u, dx, 0.1, 0.05, 1, BoundaryCondition::Periodic)
        .expect("CN 1D");
    assert!((u[8] - (-0.005_f64).exp()).abs() < 1e-3);
    assert!(
        step_crank_nicolson_1d_f64(&mut [1.0], dx, 0.1, 0.05, 1, BoundaryCondition::Periodic)
            .is_err()
    );
}
