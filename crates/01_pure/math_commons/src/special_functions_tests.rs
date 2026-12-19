// [cite:math_commons]
//! Accuracy, tail-precision, monotonicity, and boundary tests for `special_functions`.

use crate::special_functions::{
    beta_function, digamma, erf, erfc, erfc_inv, factorial, gamma_function, ln_gamma,
    reg_incomplete_beta, reg_lower_incomplete_gamma, reg_upper_incomplete_gamma,
};
use core::f64::consts::{EULER_GAMMA, PI};
use libm::{exp, log, sqrt};

#[test]
fn test_special_functions_accuracy() {
    assert!((ln_gamma(5.0) - log(24.0)).abs() < 1e-12);
    assert!((gamma_function(0.5) - sqrt(PI)).abs() < 1e-12);
    assert!((beta_function(2.0, 3.0) - 1.0 / 12.0).abs() < 1e-12);
    assert!((factorial(6) - 720.0).abs() < 1e-9);
    assert!((digamma(1.0) + EULER_GAMMA).abs() < 1e-10);
    assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-12);
    assert!((erfc(erfc_inv(0.3)) - 0.3).abs() < 1e-12);
    assert!((reg_lower_incomplete_gamma(1.0, 1.0) - (1.0 - exp(-1.0))).abs() < 1e-12);
    assert!((reg_upper_incomplete_gamma(1.0, 1.0) - exp(-1.0)).abs() < 1e-12);
    assert!((reg_incomplete_beta(2.0, 3.0, 0.4) - 0.5248).abs() < 1e-12);
}

#[test]
fn test_reg_upper_incomplete_gamma_far_tail_precision() {
    // Exact sum: Q(10, 70) = exp(-70) * sum_{k=0}^{9} 70^k / k!
    let mut poly = 1.0;
    let mut term = 1.0;
    for k in 1..=9 {
        term *= 70.0 / (k as f64);
        poly += term;
    }
    let expected = exp(-70.0) * poly;
    let actual = reg_upper_incomplete_gamma(10.0, 70.0);
    assert!(actual > 0.0 && actual.is_finite());
    let rel_err = (actual - expected).abs() / expected;
    assert!(
        rel_err < 1e-12,
        "Q(10, 70) rel_err={rel_err}, actual={actual:e}, expected={expected:e}"
    );
}

#[test]
fn test_reg_incomplete_gamma_large_a_accuracy_and_monotonicity() {
    let a = 100_000.0;
    let p_at_a = reg_lower_incomplete_gamma(a, a);
    // Asymptotic value: 0.5 + 1 / (3 * sqrt(2 * pi * a)) ~ 0.500420522...
    let approx = 0.5 + 1.0 / (3.0 * sqrt(2.0 * PI * a));
    assert!(
        (p_at_a - approx).abs() < 1e-7,
        "P(1e5, 1e5)={p_at_a}, approx={approx}"
    );

    let xs = [
        99_000.0, 99_500.0, 99_999.0, 100_000.0, 100_000.5, 100_001.0, 100_001.5, 100_500.0,
        101_000.0,
    ];
    let mut prev_p = -1.0;
    let mut prev_q = 2.0;
    for &x in &xs {
        let p = reg_lower_incomplete_gamma(a, x);
        let q = reg_upper_incomplete_gamma(a, x);
        assert!(
            p > prev_p,
            "P not strictly increasing at x={x}: {p} <= {prev_p}"
        );
        assert!(
            q < prev_q,
            "Q not strictly decreasing at x={x}: {q} >= {prev_q}"
        );
        assert!((p + q - 1.0).abs() < 1e-14, "P+Q != 1 at x={x}");
        prev_p = p;
        prev_q = q;
    }
}

#[test]
fn test_reg_incomplete_gamma_crossover_continuity_and_boundaries() {
    // Continuity across x = a + 1.0 and a = 100.0 Temme threshold
    let p_lo = reg_lower_incomplete_gamma(25.0, 25.999_999);
    let p_hi = reg_lower_incomplete_gamma(25.0, 26.000_001);
    assert!(p_hi > p_lo && (p_hi - p_lo) < 1e-5);

    let p_below = reg_lower_incomplete_gamma(99.999_9, 100.0);
    let p_above = reg_lower_incomplete_gamma(100.000_1, 100.0);
    assert!((p_below - p_above).abs() < 1e-4);

    // Exact boundary contracts
    assert_eq!(reg_lower_incomplete_gamma(5.0, 0.0), 0.0);
    assert_eq!(reg_upper_incomplete_gamma(5.0, 0.0), 1.0);
    assert!(reg_lower_incomplete_gamma(0.0, 1.0).is_nan());
    assert!(reg_lower_incomplete_gamma(-1.0, 1.0).is_nan());
    assert!(reg_lower_incomplete_gamma(1.0, -1.0).is_nan());
    assert!(reg_lower_incomplete_gamma(f64::NAN, 1.0).is_nan());
    assert!(reg_lower_incomplete_gamma(1.0, f64::INFINITY).is_nan());
    assert!(reg_upper_incomplete_gamma(0.0, 1.0).is_nan());
    assert!(reg_upper_incomplete_gamma(1.0, -1.0).is_nan());
    assert!(reg_upper_incomplete_gamma(1.0, f64::NAN).is_nan());
}

#[test]
fn test_reg_incomplete_beta_large_params_and_boundaries() {
    let mid = reg_incomplete_beta(1e7, 1e7, 0.5);
    assert!(
        (mid - 0.5).abs() < 1e-12,
        "I_0.5(1e7, 1e7)={mid}, expected 0.5"
    );

    // Symmetry I_x(a, b) + I_{1-x}(b, a) = 1 for large asymmetric parameters
    let a = 3_500.0;
    let b = 5_500.0;
    let x = 0.39;
    let left = reg_incomplete_beta(a, b, x);
    let right = reg_incomplete_beta(b, a, 1.0 - x);
    assert!(
        (left + right - 1.0).abs() < 1e-12,
        "left={left}, right={right}"
    );

    // Continuity across a = b = 3000 threshold
    let b_below = reg_incomplete_beta(2_999.9, 2_999.9, 0.5);
    let b_above = reg_incomplete_beta(3_000.1, 3_000.1, 0.5);
    assert!((b_below - 0.5).abs() < 1e-12);
    assert!((b_above - 0.5).abs() < 1e-12);

    // Exact boundary contracts
    assert_eq!(reg_incomplete_beta(2.0, 3.0, 0.0), 0.0);
    assert_eq!(reg_incomplete_beta(2.0, 3.0, -0.5), 0.0);
    assert_eq!(reg_incomplete_beta(2.0, 3.0, 1.0), 1.0);
    assert_eq!(reg_incomplete_beta(2.0, 3.0, 1.5), 1.0);
    assert!(reg_incomplete_beta(0.0, 3.0, 0.5).is_nan());
    assert!(reg_incomplete_beta(2.0, 0.0, 0.5).is_nan());
    assert!(reg_incomplete_beta(2.0, 3.0, f64::NAN).is_nan());
    assert!(reg_incomplete_beta(f64::INFINITY, 3.0, 0.5).is_nan());
}
