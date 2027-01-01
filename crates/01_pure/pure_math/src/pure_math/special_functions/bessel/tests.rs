use super::*;

#[test]
#[verified_engine::verified]
fn bessel_overflow_inputs_are_panic_free_and_signed() {
    assert_eq!(bessel_j(300.0, 0.1), 0.0);
    assert_eq!(bessel_y(300.0, 0.1), f64::NEG_INFINITY);
    assert_eq!(bessel_j(100.0, 0.01), 0.0);
    assert_eq!(bessel_y(100.0, 0.01), f64::NEG_INFINITY);
    assert_eq!(bessel_j(-300.0, 0.1), 0.0);
    assert_eq!(bessel_y(-300.0, 0.1), f64::NEG_INFINITY);
}

#[test]
#[verified_engine::verified]
fn bessel_huge_orders_return_in_bounded_time() {
    assert_eq!(bessel_j(5_000_000.0, 1.0), 0.0);
    assert_eq!(bessel_y(5_000_000.0, 1.0), f64::NEG_INFINITY);
    assert_eq!(bessel_j(5_000_000.0, 100.0), 0.0);
    assert_eq!(bessel_y(5_000_000.0, 100.0), f64::NEG_INFINITY);
    assert_eq!(bessel_j(1e20, 1.0), 0.0);
    assert_eq!(bessel_y(1e20, 1.0), f64::NEG_INFINITY);
    assert_eq!(bessel_j(-5_000_000.0, 1.0), 0.0);
    assert_eq!(bessel_y(-5_000_000.0, 1.0), f64::NEG_INFINITY);
}

#[test]
#[verified_engine::verified]
fn bessel_large_order_debye_and_airy_satisfy_wronskian() {
    // Uniform Airy transition regime (|E| ~ 10, nl > 10_000)
    let nu_airy = 1.0e10;
    let x_airy = nu_airy - 10_400.0;
    let j0 = bessel_j(nu_airy, x_airy);
    let j1 = bessel_j(nu_airy + 1.0, x_airy);
    let y0 = bessel_y(nu_airy, x_airy);
    let y1 = bessel_y(nu_airy + 1.0, x_airy);
    assert!(j0.is_finite() && j0 > 0.0 && y0.is_finite() && y0 < 0.0);
    let w_airy = j0 * y1 - j1 * y0;
    let exact_airy = -2.0 / (PI * x_airy);
    assert!((w_airy - exact_airy).abs() < 1e-10 * exact_airy.abs());

    // Debye asymptotic regime (|E| ~ 60, nl > 10_000)
    let x_debye = nu_airy - 34_341.0;
    let jd0 = bessel_j(nu_airy, x_debye);
    let jd1 = bessel_j(nu_airy + 1.0, x_debye);
    let yd0 = bessel_y(nu_airy, x_debye);
    let yd1 = bessel_y(nu_airy + 1.0, x_debye);
    assert!(jd0.is_finite() && jd0 > 0.0 && yd0.is_finite() && yd0 < 0.0);
    let w_debye = jd0 * yd1 - jd1 * yd0;
    let exact_debye = -2.0 / (PI * x_debye);
    assert!((w_debye - exact_debye).abs() < 1e-10 * exact_debye.abs());
}

#[test]
#[verified_engine::verified]
fn bessel_y_at_neumann_zero_avoids_nan() {
    let x_zero = 2.197_141_326_031_017;
    let y2 = bessel_y(2.0, x_zero);
    assert!(y2.is_finite(), "bessel_y(2.0, {x_zero}) returned {y2}");
    let y2_left = bessel_y(2.0, x_zero - 1e-12);
    let y2_right = bessel_y(2.0, x_zero + 1e-12);
    assert!((y2 - (-0.520_786_412_402)).abs() < 1e-9);
    assert!((y2 - y2_left).abs() < 1e-9);
    assert!((y2 - y2_right).abs() < 1e-9);
}

#[test]
#[verified_engine::verified]
fn spherical_bessel_j_small_x_series_and_parity() {
    let x = 5.0e-9;
    let j1 = spherical_bessel_j(1, x);
    let expected_j1 = (x / 3.0) * (1.0 - x * x / 10.0);
    assert!((j1 - expected_j1).abs() <= 1e-15 * expected_j1.abs());

    // Odd-order sign parity for negative x
    let j1_neg = spherical_bessel_j(1, -x);
    assert_eq!(j1_neg, -j1);

    // Even-order sign parity for negative x
    let j2 = spherical_bessel_j(2, x);
    let expected_j2 = (x * x / 15.0) * (1.0 - x * x / 14.0);
    assert!((j2 - expected_j2).abs() <= 1e-15 * expected_j2.abs());
    assert_eq!(spherical_bessel_j(2, -x), j2);

    // Large l underflows cleanly in bounded iterations without overflow
    assert_eq!(spherical_bessel_j(10_000, 5.0e-9), 0.0);
    assert_eq!(spherical_bessel_j(u64::MAX, 5.0e-9), 0.0);
    assert_eq!(spherical_bessel_j(0, 0.0), 1.0);
    assert_eq!(spherical_bessel_j(3, 0.0), 0.0);
}

#[test]
#[verified_engine::verified]
fn bessel_negative_non_integer_nu_avoids_zero_times_inf_nan() {
    // At half-integer negative nu, cos(|nu| * PI) == 0 so Y_{-n-1/2} = (-1)^n J_{n+1/2}
    let y_neg_half = bessel_y(-300.5, 0.1);
    assert_eq!(y_neg_half, 0.0);
    let j_neg_half = bessel_j(-100.5, 0.01);
    assert!(!j_neg_half.is_nan());
    assert!(j_neg_half.is_infinite());
}

#[cfg(not(target_arch = "wasm32"))]
mod proptest_suite {
    use super::*;
    use proptest::prelude::*;
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

    #[test]
    #[verified_engine::verified]
    fn proptest_bessel_wronskian_and_recurrence_across_all_regimes() {
        let mut runner = TestRunner::new_with_rng(
            Config::with_cases(80),
            TestRng::deterministic_rng(RngAlgorithm::ChaCha),
        );
        let strategy = (0.25f64..5.5f64, 0.2f64..80.0f64);
        let res = runner.run(&strategy, |(nu, x)| {
            let j_nu = bessel_j(nu, x);
            let j_p1 = bessel_j(nu + 1.0, x);
            let j_m1 = bessel_j(nu - 1.0, x);
            let y_nu = bessel_y(nu, x);
            let y_p1 = bessel_y(nu + 1.0, x);

            let wronskian = j_nu * y_p1 - j_p1 * y_nu;
            let expected_w = -2.0 / (PI * x);
            prop_assert!(
                (wronskian - expected_w).abs() < 1e-11 * expected_w.abs().max(1.0),
                "Wronskian mismatch at nu={nu}, x={x}: got {wronskian}, expected {expected_w}"
            );
            let rec = j_m1 + j_p1 - (2.0 * nu / x) * j_nu;
            prop_assert!(
                rec.abs() < 1e-11 * (2.0 * nu / x).max(1.0),
                "Recurrence mismatch at nu={nu}, x={x}: residual={rec}"
            );
            Ok(())
        });
        assert!(res.is_ok());
    }
}
