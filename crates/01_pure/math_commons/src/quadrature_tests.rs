use super::*;

#[test]
fn clenshaw_curtis_polynomials_oscillatory_and_reversed_bounds() {
    for deg in 0..=16_i32 {
        let res = try_clenshaw_curtis(|x: f64| x.powi(deg), -1.0, 1.0, 1.0e-13).unwrap();
        let exact = if deg % 2 == 0 {
            2.0 / f64::from(deg + 1)
        } else {
            0.0
        };
        assert!(
            (res.integral - exact).abs() < 1.0e-13,
            "CC16 deg {deg}: got {}, expected {exact}",
            res.integral
        );
        if deg <= 8 {
            assert_eq!(res.subintervals, 1);
        }
    }

    let osc = try_clenshaw_curtis(
        |x: f64| (25.0 * x).cos(),
        0.0,
        core::f64::consts::PI,
        1.0e-12,
    )
    .unwrap();
    let osc_exact = (25.0 * core::f64::consts::PI).sin() / 25.0;
    assert!((osc.integral - osc_exact).abs() < 1.0e-12);

    let rev = try_clenshaw_curtis(|x: f64| x * x, 3.0, 0.0, 1.0e-12).unwrap();
    assert!((rev.integral + 9.0).abs() < 1.0e-12);

    let empty = try_clenshaw_curtis(|x: f64| x.exp(), 2.0, 2.0, 1.0e-12).unwrap();
    assert_eq!(empty.integral, 0.0);
    assert_eq!(empty.num_evaluations, 0);
}

#[test]
fn gauss_kronrod_15_high_degree_localized_peak_and_f32() {
    for deg in 0..=22_i32 {
        let res = try_gauss_kronrod_15(|x: f64| x.powi(deg), -1.0, 1.0, 1.0e-13).unwrap();
        let exact = if deg % 2 == 0 {
            2.0 / f64::from(deg + 1)
        } else {
            0.0
        };
        assert!(
            (res.integral - exact).abs() < 1.0e-13,
            "GK15 deg {deg}: got {}, expected {exact}",
            res.integral
        );
    }

    // Sharp Lorentzian peak 1 / (1 + 400 x^2) over [-1, 1] -> atan(20) / 10
    let peak = try_gauss_kronrod_15(|x: f64| 1.0 / (1.0 + 400.0 * x * x), -1.0, 1.0, 1.0e-11)
        .expect("adaptive peak convergence");
    let exact_peak = 20.0_f64.atan() / 10.0;
    assert!((peak.integral - exact_peak).abs() < 1.0e-11);

    let f32_res = try_gauss_kronrod_15(|x: f32| x.cos(), 0.0_f32, 1.0_f32, 1.0e-5_f32).unwrap();
    assert!((f32_res.integral - 1.0_f32.sin()).abs() < 1.0e-5);
}

#[test]
fn quadrature_rejects_invalid_bounds_tolerances_and_nan_integrands() {
    assert!(try_clenshaw_curtis(|x: f64| x, f64::NAN, 1.0, 1.0e-8).is_err());
    assert!(try_gauss_kronrod_15(|x: f64| x, 0.0, f64::INFINITY, 1.0e-8).is_err());
    assert!(try_clenshaw_curtis(|x: f64| x, 0.0, 1.0, -1.0e-6).is_err());
    assert!(try_gauss_kronrod_15(|x: f64| x, 0.0, 1.0, 0.0).is_err());
    assert!(try_clenshaw_curtis(|_x: f64| f64::NAN, 0.0, 1.0, 1.0e-6).is_err());
}

#[cfg(feature = "std")]
#[test]
fn zero_heap_allocations_during_adaptive_quadrature() {
    use verified_engine::engine::VerifiedEngine;

    let ((cc, gk), _metrics) = VerifiedEngine::run_verified(|| {
        let r1 = try_clenshaw_curtis(|x: f64| (-3.0 * x).exp() * (9.0 * x).sin(), 0.0, 8.0, 1e-11)
            .unwrap();
        let r2 =
            try_gauss_kronrod_15(|x: f64| 1.0 / (1.0 + 100.0 * x * x), -2.0, 2.0, 1e-11).unwrap();
        (r1.integral, r2.integral)
    });

    let exact_cc = (9.0 - (-24.0_f64).exp() * (3.0 * 72.0_f64.sin() + 9.0 * 72.0_f64.cos())) / 90.0;
    let exact_gk = 20.0_f64.atan() / 5.0;
    assert!((cc - exact_cc).abs() < 1.0e-10);
    assert!((gk - exact_gk).abs() < 1.0e-10);
}
