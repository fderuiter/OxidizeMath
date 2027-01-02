//! Integration tests for test pde special funcs.
use approx::assert_abs_diff_eq;
use pure_math::pure_math::analysis::pde::{
    greens::GreenFunctionSolver1D, heat::HeatEquation1D, laplace::LaplaceEquation2D,
    wave::WaveEquation1D,
};
use pure_math::pure_math::special_functions::{bessel, gamma_beta, legendre, polynomials};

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
fn test_spherical_harmonics_low_degree_and_poles() {
    let x = 0.4_f64;
    let phi = 0.7_f64;
    let s = (1.0 - x * x).sqrt();
    let pi = std::f64::consts::PI;

    assert_abs_diff_eq!(
        legendre::real_spherical_harmonic(1, 0, x, phi),
        (3.0 / (4.0 * pi)).sqrt() * x,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        legendre::real_spherical_harmonic(1, 1, x, phi),
        (3.0 / (4.0 * pi)).sqrt() * s * phi.cos(),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        legendre::real_spherical_harmonic(1, -1, x, phi),
        (3.0 / (4.0 * pi)).sqrt() * s * phi.sin(),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        legendre::real_spherical_harmonic(2, 0, x, phi),
        (5.0 / (16.0 * pi)).sqrt() * (3.0 * x * x - 1.0),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        legendre::real_spherical_harmonic(2, 1, x, phi),
        (15.0 / (4.0 * pi)).sqrt() * x * s * phi.cos(),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        legendre::real_spherical_harmonic(2, -2, x, phi),
        (15.0 / (16.0 * pi)).sqrt() * (1.0 - x * x) * (2.0 * phi).sin(),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        legendre::legendre_p_associated(2, -2, x),
        (1.0 / 24.0) * legendre::legendre_p_associated(2, 2, x),
        epsilon = 1e-12
    );

    // Poles (|x| == 1) with m != 0 and invalid/non-finite inputs must return 0.0, never NaN.
    for &l in &[1_u64, 2, 89, 151, 300] {
        let m = l as i64;
        assert_eq!(legendre::legendre_p_associated(l, -m, 1.0), 0.0);
        assert_eq!(legendre::legendre_p_associated(l, -m, -1.0), 0.0);
        assert_eq!(legendre::real_spherical_harmonic(l, m, 1.0, phi), 0.0);
        assert_eq!(legendre::real_spherical_harmonic(l, -m, -1.0, phi), 0.0);
    }
    assert_eq!(legendre::legendre_p_associated(2, -3, 0.4), 0.0);
    assert_eq!(legendre::legendre_p_associated(2, -1, f64::NAN), 0.0);
    assert_eq!(legendre::real_spherical_harmonic(2, 3, 0.4, 0.1), 0.0);
    assert_eq!(
        legendre::real_spherical_harmonic(2, 1, f64::INFINITY, 0.1),
        0.0
    );
    assert_eq!(legendre::real_spherical_harmonic(2, 1, 0.4, f64::NAN), 0.0);
}

#[test]
#[verified_engine::verified]
fn test_spherical_harmonics_and_negative_legendre_high_degree() {
    let pi = std::f64::consts::PI;

    for &l in &[89_u64, 90, 151, 300] {
        let l_f = l as f64;
        let m = l as i64;

        // Closed form at equator: Y_{l,l}(0, 0) = sqrt((2l+1)/(2pi)) * sqrt((2l)!) / (2^l * l!)
        let expected_y = (0.5 * ((2.0 * l_f + 1.0) / (2.0 * pi)).ln()
            + 0.5 * gamma_beta::ln_gamma(2.0 * l_f + 1.0)
            - l_f * std::f64::consts::LN_2
            - gamma_beta::ln_gamma(l_f + 1.0))
        .exp();
        let y_pos = legendre::real_spherical_harmonic(l, m, 0.0, 0.0);
        assert!(y_pos.is_finite() && y_pos > 0.0);
        assert!((y_pos - expected_y).abs() / expected_y < 1e-11);

        // Negative m sign via sin(|m| * phi)
        let phi_q = std::f64::consts::FRAC_PI_2 / l_f;
        let y_neg_pos = legendre::real_spherical_harmonic(l, -m, 0.0, phi_q);
        let y_neg_neg = legendre::real_spherical_harmonic(l, -m, 0.0, -phi_q);
        assert!((y_neg_pos - expected_y).abs() / expected_y < 1e-11);
        assert!((y_neg_neg + expected_y).abs() / expected_y < 1e-11);

        // m = 0 matches normalized Legendre P_l(x)
        let y_m0 = legendre::real_spherical_harmonic(l, 0, 0.4, 1.2);
        let expected_m0 = ((2.0 * l_f + 1.0) / (4.0 * pi)).sqrt() * legendre::legendre_p(l, 0.4);
        assert_abs_diff_eq!(y_m0, expected_m0, epsilon = 1e-11);

        // Negative-order diagonal: P_l^{-l}(0) = 1 / (2^l * l!)
        let p_neg_diag = legendre::legendre_p_associated(l, -m, 0.0);
        let expected_p_neg =
            (-l_f * std::f64::consts::LN_2 - gamma_beta::ln_gamma(l_f + 1.0)).exp();
        assert!(p_neg_diag.is_finite());
        if expected_p_neg > 0.0 {
            let tol = if expected_p_neg < f64::MIN_POSITIVE {
                1e-9
            } else {
                1e-11
            };
            assert!((p_neg_diag - expected_p_neg).abs() / expected_p_neg < tol);
        } else {
            assert_eq!(p_neg_diag, 0.0);
        }

        // Non-diagonal negative order cross-check: P_l^{-1}(0.4) = -P_l^1(0.4) / (l * (l + 1))
        let p_pos_1 = legendre::legendre_p_associated(l, 1, 0.4);
        let p_neg_1 = legendre::legendre_p_associated(l, -1, 0.4);
        let expected_neg_1 = -p_pos_1 / (l_f * (l_f + 1.0));
        assert!(p_neg_1.is_finite());
        assert_abs_diff_eq!(p_neg_1, expected_neg_1, epsilon = 1e-12);
    }
}
