//! Integration tests for test pde special funcs.
use approx::assert_abs_diff_eq;
use pure_math::pure_math::analysis::pde::{
    greens::GreenFunctionSolver1D, heat::HeatEquation1D, laplace::LaplaceEquation2D,
    wave::WaveEquation1D,
};
use pure_math::pure_math::special_functions::{bessel, gamma_beta, legendre, polynomials};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn test_wave_equation_dalembert() {
    let wave = WaveEquation1D::new(2.0); // c = 2.0

    let f = |x: f64| x * x;
    let g = |x: f64| x;

    // u(x,t) = f(x-ct) + g(x+ct)
    // At x=1, t=1: f(1-2) + g(1+2) = f(-1) + g(3) = (-1)^2 + 3 = 1 + 3 = 4
    let val = wave.dalembert_solution(f, g, 1.0, 1.0);
    assert_abs_diff_eq!(
        val,
        4.0,
        epsilon = math_commons::registry::TOLERANCE_STANDARD
    );
}

#[test]
#[verified_engine::verified]
fn test_heat_equation_separated() {
    let heat = HeatEquation1D::new(0.5); // kappa = 0.5

    // u(x,t) = (A cos(kx) + B sin(kx)) * exp(-k^2 kappa t)
    // Let A=1, B=0, k=2.
    // u(x,t) = cos(2x) * exp(-4 * 0.5 * t) = cos(2x) * exp(-2t)

    let val = heat.separated_mode(2.0, (1.0, 0.0), 0.0, 1.0);
    // x=0 => cos(0) = 1.
    // t=1 => exp(-2) = 0.135335
    assert_abs_diff_eq!(
        val,
        (-2.0f64).exp(),
        epsilon = math_commons::registry::TOLERANCE_FAST
    );
}

#[test]
#[verified_engine::verified]
fn test_laplace_equation() {
    // u(x,y) = sin(x) * sinh(y) => A=0, B=1, C=0, D=1, lambda=1
    let val = LaplaceEquation2D::separated_mode_cartesian(
        1.0,
        (0.0, 1.0),
        (0.0, 1.0),
        std::f64::consts::PI / 2.0,
        1.0,
    );
    // sin(pi/2) = 1. sinh(1) = 1.1752
    assert_abs_diff_eq!(
        val,
        1.0f64.sinh(),
        epsilon = math_commons::registry::TOLERANCE_FAST
    );
}

#[test]
#[verified_engine::verified]
fn test_greens_function_simple() {
    // Solve y'' = f(x) with y(0)=0, y(1)=0.
    // Green's function is G(x, xi) = x(xi - 1) for x < xi, xi(x - 1) for x > xi.

    let g = |x: f64, xi: f64| -> f64 {
        if x <= xi {
            x * (xi - 1.0)
        } else {
            xi * (x - 1.0)
        }
    };

    // Let f(x) = -2. Then y'' = -2 => y(x) = -x^2 + x.
    // check at x=0.5. y(0.5) = -0.25 + 0.5 = 0.25.

    let solver = GreenFunctionSolver1D::new();
    let solution = solver.solve_at(0.5, (0.0, 1.0), g, |_| -2.0);

    assert_abs_diff_eq!(solution, 0.25, epsilon = 1e-4);
}

#[test]
#[verified_engine::verified]
fn test_legendre_polynomials() {
    // P_0(x) = 1
    assert_abs_diff_eq!(legendre::legendre_p(0, 0.5), 1.0);
    // P_1(x) = x
    assert_abs_diff_eq!(legendre::legendre_p(1, 0.5), 0.5);
    // P_2(x) = 0.5(3x^2 - 1) = 0.5(3*0.25 - 1) = 0.5(-0.25) = -0.125
    assert_abs_diff_eq!(legendre::legendre_p(2, 0.5), -0.125);
}

#[test]
#[verified_engine::verified]
fn test_legendre_orthogonality() {
    // P_1 and P_2 should be orthogonal.
    let dot = legendre::check_orthogonality_legendre(1, 2);
    assert_abs_diff_eq!(dot, 0.0, epsilon = 1e-3);

    // Norm of P_1: integral P_1^2 = 2/(2*1+1) = 2/3 = 0.6666
    let norm = legendre::check_orthogonality_legendre(1, 1);
    assert_abs_diff_eq!(norm, 2.0 / 3.0, epsilon = 1e-3);
}

#[test]
#[verified_engine::verified]
fn test_hermite_polynomials() {
    // H_0 = 1
    assert_abs_diff_eq!(polynomials::hermite(0, 2.0), 1.0);
    // H_1 = 2x = 4
    assert_abs_diff_eq!(polynomials::hermite(1, 2.0), 4.0);
    // H_2 = 4x^2 - 2 = 16 - 2 = 14
    assert_abs_diff_eq!(polynomials::hermite(2, 2.0), 14.0);
}

#[test]
#[verified_engine::verified]
fn test_laguerre_polynomials() {
    // L_0 = 1
    assert_abs_diff_eq!(polynomials::laguerre(0, 2.0), 1.0);
    // L_1 = 1 - x = -1
    assert_abs_diff_eq!(polynomials::laguerre(1, 2.0), -1.0);
    // L_2 = (1/2)(x^2 - 4x + 2) = 0.5(4 - 8 + 2) = 0.5(-2) = -1
    assert_abs_diff_eq!(polynomials::laguerre(2, 2.0), -1.0);
}

#[test]
#[verified_engine::verified]
fn test_bessel_orthogonality_check() {
    // Roots of J_0: 2.4048, 5.5201 (approx)
    let alpha = 2.4048255577;
    let beta = 5.5200781103;
    let val = bessel::check_orthogonality_bessel(0.0, alpha, beta);
    // Should be close to 0
    assert!(val.abs() < 1e-3, "Bessel orthogonality failed: {}", val);
}

#[test]
#[verified_engine::verified]
fn test_bessel_y_boundary_conditions() {
    // Negative inputs x < 0 return NaN
    assert!(bessel::bessel_y(0.0, -1.0).is_nan());
    assert!(bessel::bessel_y(1.0, -0.5).is_nan());
    assert!(bessel::bessel_y(0.5, -2.0).is_nan());

    // Zero input x = 0 returns NEG_INFINITY
    assert_eq!(bessel::bessel_y(0.0, 0.0), f64::NEG_INFINITY);
    assert_eq!(bessel::bessel_y(1.0, 0.0), f64::NEG_INFINITY);
    assert_eq!(bessel::bessel_y(0.5, 0.0), f64::NEG_INFINITY);

    // NaN or infinite inputs return NaN
    assert!(bessel::bessel_y(f64::NAN, 1.0).is_nan());
    assert!(bessel::bessel_y(0.0, f64::NAN).is_nan());
    assert!(bessel::bessel_y(f64::INFINITY, 1.0).is_nan());
    assert!(bessel::bessel_y(0.0, f64::INFINITY).is_nan());
}

#[test]
#[verified_engine::verified]
fn test_bessel_y_integer_orders() {
    // Known reference values for Y_0 and Y_1
    assert_abs_diff_eq!(
        bessel::bessel_y(0.0, 1.0),
        0.08825696421567697,
        epsilon = math_commons::registry::TOLERANCE_STANDARD
    );
    assert_abs_diff_eq!(
        bessel::bessel_y(0.0, 2.0),
        0.5103756726497453,
        epsilon = math_commons::registry::TOLERANCE_STANDARD
    );
    assert_abs_diff_eq!(
        bessel::bessel_y(1.0, 1.0),
        -0.7812128213002888,
        epsilon = math_commons::registry::TOLERANCE_STANDARD
    );
    assert_abs_diff_eq!(
        bessel::bessel_y(1.0, 2.0),
        -0.10703243154093743,
        epsilon = math_commons::registry::TOLERANCE_STANDARD
    );

    // Negative integer reflection: Y_{-n}(x) = (-1)^n Y_n(x)
    assert_abs_diff_eq!(
        bessel::bessel_y(-1.0, 1.0),
        -bessel::bessel_y(1.0, 1.0),
        epsilon = math_commons::registry::TOLERANCE_STANDARD
    );
    assert_abs_diff_eq!(
        bessel::bessel_y(-2.0, 1.5),
        bessel::bessel_y(2.0, 1.5),
        epsilon = math_commons::registry::TOLERANCE_STANDARD
    );
}

#[test]
#[verified_engine::verified]
fn test_bessel_y_non_integer_orders() {
    // Analytic relation: Y_{1/2}(x) = -sqrt(2 / (pi * x)) * cos(x)
    for &x in &[0.5, 1.0, 2.0, 3.0] {
        let expected = -(2.0 / (std::f64::consts::PI * x)).sqrt() * x.cos();
        assert_abs_diff_eq!(
            bessel::bessel_y(0.5, x),
            expected,
            epsilon = math_commons::registry::TOLERANCE_STANDARD
        );
    }

    // Analytic relation: Y_{-1/2}(x) = sqrt(2 / (pi * x)) * sin(x)
    for &x in &[0.5, 1.0, 2.0, 3.0] {
        let expected = (2.0 / (std::f64::consts::PI * x)).sqrt() * x.sin();
        assert_abs_diff_eq!(
            bessel::bessel_y(-0.5, x),
            expected,
            epsilon = math_commons::registry::TOLERANCE_STANDARD
        );
    }
}

#[test]
#[verified_engine::verified]
fn test_associated_laguerre_and_spherical_harmonics() {
    for n in 0..=4 {
        assert_abs_diff_eq!(
            polynomials::associated_laguerre(n, 0.0, 1.75),
            polynomials::laguerre(n, 1.75),
            epsilon = 1e-12
        );
    }
    // L_2^(1)(x) = 0.5 * (x^2 - 6x + 6)
    let x = 2.0;
    assert_abs_diff_eq!(
        polynomials::associated_laguerre(2, 1.0, x),
        0.5 * (x * x - 6.0 * x + 6.0),
        epsilon = 1e-12
    );

    // P_2^{-1}(x) = -(1/6) P_2^1(x)
    let p_pos = legendre::legendre_p_associated(2, 1, 0.4);
    let p_neg = legendre::legendre_p_associated(2, -1, 0.4);
    assert_abs_diff_eq!(p_neg, -(1.0 / 6.0) * p_pos, epsilon = 1e-12);

    // Y_{0,0} = 1 / sqrt(4 pi)
    let y00 = legendre::real_spherical_harmonic(0, 0, 0.3, 1.1);
    assert_abs_diff_eq!(
        y00,
        (1.0 / (4.0 * std::f64::consts::PI)).sqrt(),
        epsilon = 1e-12
    );
}

#[test]
#[verified_engine::verified]
fn test_bessel_large_argument_asymptotic_accuracy() {
    assert_abs_diff_eq!(
        bessel::bessel_j(0.0, 40.0),
        0.007_366_890_584_237_29,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        bessel::bessel_j(0.0, 50.0),
        0.055_812_327_669_252_09,
        epsilon = 1e-13
    );
    assert_abs_diff_eq!(
        bessel::bessel_j(0.0, 100.0),
        0.019_985_850_304_223_33,
        epsilon = 1e-13
    );
    assert_abs_diff_eq!(
        bessel::bessel_y(0.0, 40.0),
        0.125_936_417_058_260_95,
        epsilon = 1e-13
    );
    assert_abs_diff_eq!(
        bessel::bessel_y(1.0, 50.0),
        -0.056_795_668_562_014_87,
        epsilon = 1e-13
    );
    assert_abs_diff_eq!(
        bessel::spherical_bessel_j(0, 40.0),
        40.0_f64.sin() / 40.0,
        epsilon = 1e-13
    );
}

#[test]
#[verified_engine::verified]
fn test_bessel_high_orders_negative_half_integers_and_subnormals() {
    // Downward Steed rescaling past |nu| >= 265 without overflow or panic
    assert_eq!(bessel::bessel_j(300.0, 1.0), 0.0);
    assert_eq!(bessel::bessel_j(-300.0, 1.0), 0.0);
    assert_eq!(bessel::bessel_j(-301.0, 1.0), 0.0);
    assert_eq!(bessel::bessel_j(350.0, 20.0), 0.0);

    // Upward Y_nu stops cleanly at -inf without (-inf) - (-inf) = NaN
    for &nu in &[154.0, 200.0, 264.0, 350.0] {
        assert_eq!(bessel::bessel_y(nu, 1.0), f64::NEG_INFINITY);
    }
    let y_200_15 = bessel::bessel_y(200.0, 15.0);
    assert!(y_200_15.is_finite() && y_200_15 < -1.0e190);
    assert_eq!(bessel::bessel_y(350.0, 20.0), f64::NEG_INFINITY);

    // Negative half-integer reflection avoids leaking cos((n+0.5)*pi) * Y_{n+0.5}
    assert_eq!(bessel::bessel_y(-200.5, 1.0), 0.0);
    assert_abs_diff_eq!(
        bessel::bessel_j(-1.5, 1.25),
        bessel::bessel_y(1.5, 1.25),
        epsilon = 1e-13
    );

    // Subnormal and MIN_POSITIVE tiny-x evaluations without 2.0 / x overflow
    let tiny = 1e-310_f64;
    assert_eq!(bessel::bessel_j(0.0, tiny), 1.0);
    assert!((bessel::bessel_j(1.0, tiny) - 0.5 * tiny).abs() <= 4.0 * f64::from_bits(1));
    let y0_min = bessel::bessel_y(0.0, f64::MIN_POSITIVE);
    let expected_y0 = (2.0 / std::f64::consts::PI)
        * (f64::MIN_POSITIVE.ln() - std::f64::consts::LN_2 + std::f64::consts::EULER_GAMMA);
    assert_abs_diff_eq!(y0_min, expected_y0, epsilon = 1e-11);

    // Spherical Bessel j_l(x) smooth series and odd/even parity for |x| < 1e-8 and subnormals
    assert!((bessel::spherical_bessel_j(1, 1e-10) - 1e-10 / 3.0).abs() < 1e-24);
    assert_eq!(
        bessel::spherical_bessel_j(1, -1e-10),
        -bessel::spherical_bessel_j(1, 1e-10)
    );
    assert!((bessel::spherical_bessel_j(2, -1e-9) - 1e-18 / 15.0).abs() < 1e-31);
    assert!((bessel::spherical_bessel_j(1, tiny) - tiny / 3.0).abs() <= 4.0 * f64::from_bits(1));
}

#[test]
#[verified_engine::verified]
fn test_legendre_and_spherical_harmonics_high_order_and_subnormals() {
    // High-order spherical harmonics past |m| = 89, 151, and 1000
    let y_1000 = legendre::real_spherical_harmonic(1000, 1000, 0.0, 0.0);
    assert!(y_1000.is_finite() && y_1000 > 0.0);

    // Diagonal underflow rescaling (sin_theta^1150 < 1e-320 recovered at l = 2300)
    let y_rescaled = legendre::real_spherical_harmonic(2300, -1150, 0.85, 0.35);
    assert!(y_rescaled.is_finite() && y_rescaled.abs() > 1e-3);

    // Spherical harmonic addition theorem at l = 120 (past old m = 89 flush-to-zero threshold)
    let l = 120_u64;
    let mut sum_sq = 0.0;
    for m in -(l as i64)..=(l as i64) {
        let y = legendre::real_spherical_harmonic(l, m, 0.37, 0.85);
        sum_sq += y * y;
    }
    let expected = (2 * l + 1) as f64 / (4.0 * std::f64::consts::PI);
    assert_abs_diff_eq!(sum_sq, expected, epsilon = 1e-10 * expected);

    // Negative-m and subnormal P_{155}^{-155}(0.0) without 0.0 * inf = NaN
    let p_100_neg = legendre::legendre_p_associated(100, -100, 0.0);
    assert!(p_100_neg.is_finite() && p_100_neg > 0.0);
    let p_subnormal = legendre::legendre_p_associated(155, -155, 0.0);
    assert!(p_subnormal > 0.0 && p_subnormal < f64::MIN_POSITIVE);
    assert_eq!(legendre::legendre_p_associated(200, 200, 1.0), 0.0);
    assert_eq!(legendre::legendre_p_associated(200, -200, -1.0), 0.0);
}

#[test]
#[verified_engine::verified]
fn test_gamma_beta_poles_reflection_and_hermite_stability() {
    // Non-positive integer poles return NaN
    for &pole in &[0.0, -1.0, -2.0, -10.0, -200.0] {
        assert!(gamma_beta::gamma_function(pole).is_nan());
        assert!(gamma_beta::beta_function(pole, 1.5).is_nan());
        assert!(gamma_beta::beta_function(1.5, pole).is_nan());
    }

    // Non-pole negative Euler reflection and a + b poles
    assert_abs_diff_eq!(
        gamma_beta::gamma_function(-0.5),
        -2.0 * std::f64::consts::PI.sqrt(),
        epsilon = 1e-13
    );
    let g_sub = gamma_beta::gamma_function(-175.5);
    assert!(g_sub > 0.0 && g_sub < f64::MIN_POSITIVE);
    assert_abs_diff_eq!(
        gamma_beta::beta_function(-0.5, 1.5),
        -std::f64::consts::PI,
        epsilon = 1e-13
    );
    assert_eq!(gamma_beta::beta_function(-1.5, 0.5), 0.0);
    assert_eq!(gamma_beta::beta_function(0.5, -0.5), 0.0);

    // Factorials up to n = 170 without premature statrs Lanczos overflow
    assert_eq!(gamma_beta::factorial(0), 1.0);
    assert!(gamma_beta::factorial(169).is_finite());
    assert!((gamma_beta::factorial(170) - 7.257_415_615_307_994e306).abs() < 1e294);
    assert_eq!(gamma_beta::factorial(171), f64::INFINITY);
    assert_abs_diff_eq!(
        gamma_beta::gamma_function(171.0),
        gamma_beta::factorial(170),
        epsilon = 1e295
    );

    // Hermite zero-argument closed forms and tiny-x rescaled recurrence
    assert_eq!(polynomials::hermite(271, 0.0), 0.0);
    assert_eq!(polynomials::hermite(1001, 0.0), 0.0);
    let h_268 = polynomials::hermite(268, 0.0);
    assert!(h_268.is_finite() && h_268 > 4.0e307);
    assert_eq!(polynomials::hermite(270, 0.0), f64::NEG_INFINITY);
    assert_eq!(polynomials::hermite(272, 0.0), f64::INFINITY);
    let h_tiny = polynomials::hermite(271, 1e-310);
    assert_abs_diff_eq!(h_tiny, -1_342.093_467_407_844_6, epsilon = 1e-9);

    let (acc, metrics) = VerifiedEngine::run_verified(|| {
        bessel::bessel_j(-25.5, 5.0)
            + bessel::bessel_y(0.0, 1e-310)
            + bessel::spherical_bessel_j(2, -1e-10)
            + legendre::real_spherical_harmonic(1000, 1000, 0.0, 0.1)
            + legendre::legendre_p_associated(155, -155, 0.0)
            + gamma_beta::gamma_function(-0.5)
            + gamma_beta::beta_function(-0.5, 1.5)
            + gamma_beta::factorial(170) * 1e-306
            + polynomials::hermite(271, 1e-310) * 1e-8
    });
    assert!(acc.is_finite() && metrics.function_calls >= 9);
}
