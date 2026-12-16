// [cite:engine_opt]
use super::*;
use std::collections::HashSet;

#[test]
#[verified_engine::verified]
fn test_canonical_fit_model_hash_and_degree_bounds() {
    let mut set = HashSet::new();
    for preset in FitModel::MENU_PRESETS {
        assert!(set.insert(preset), "Duplicate preset in MENU_PRESETS");
    }
    assert_eq!(set.len(), 9);
    assert_eq!(FitModel::from_degree(1), Ok(FitModel::Linear));
    assert_eq!(FitModel::from_degree(2), Ok(FitModel::Quadratic));
    assert_eq!(FitModel::from_degree(3), Ok(FitModel::Cubic));
    assert_eq!(FitModel::from_degree(4), Ok(FitModel::Quartic));
    assert_eq!(
        FitModel::from_degree(0),
        Err(FitError::UnsupportedDegree { degree: 0 })
    );
    assert_eq!(
        FitModel::from_degree(5),
        Err(FitError::UnsupportedDegree { degree: 5 })
    );
}

#[test]
#[verified_engine::verified]
fn test_polynomial_regression_degrees_1_through_4() {
    let pts: Vec<[f64; 2]> = (-10..=10)
        .map(|i| {
            let x = i as f64 * 0.25;
            [
                x,
                1.5 - 2.0 * x + 0.75 * x * x - 0.2 * x.powi(3) + 0.05 * x.powi(4),
            ]
        })
        .collect();

    let fit = fit_polynomial(&pts, 4).expect("quartic fit");
    assert_eq!(fit.fit_model, FitModel::Quartic);
    assert!(fit.r_squared > 0.999_999);
    assert!((fit.coefficients()[0] - 1.5).abs() < 1e-8);
    assert!((fit.coefficients()[4] - 0.05).abs() < 1e-8);
    assert_eq!(
        fit_polynomial(&pts, 6),
        Err(FitError::UnsupportedDegree { degree: 6 })
    );

    let x0 = 1_000_000.0_f64;
    let shifted: Vec<[f64; 2]> = (0..=40)
        .map(|i| {
            let u = -2.0 + (i as f64) * 0.1;
            let x = x0 + u;
            let y = 1.5 - 0.8 * u + 2.2 * u * u - 0.35 * u.powi(3) + 0.12 * u.powi(4);
            [x, y]
        })
        .collect();
    let shifted_fit = fit_polynomial(&shifted, 4).expect("centered high-offset quartic");
    assert!(shifted_fit.r_squared > 0.999_999);
    assert!((shifted_fit.eval(x0) - 1.5).abs() < 1e-6);
}

#[test]
#[verified_engine::verified]
fn test_nonlinear_exponential_power_log_logistic_and_sinusoidal() {
    let exp_pts: Vec<(f64, f64)> = (0..=20)
        .map(|i| {
            let x = i as f64 * 0.2;
            (x, 2.5 * (-0.4 * x).exp())
        })
        .collect();
    let exp_fit = fit_model(&exp_pts, FitModel::Exponential, false).expect("exp fit");
    assert!((exp_fit.coefficients()[0] - 2.5).abs() < 1e-6);
    assert!((exp_fit.coefficients()[1] + 0.4).abs() < 1e-6);

    let log_pts: Vec<[f64; 2]> = (1..=30)
        .map(|i| {
            let x = i as f64 * 0.5;
            [x, 12.0 / (1.0 + (-0.8 * (x - 6.0)).exp())]
        })
        .collect();
    let logistic_fit = fit_model(&log_pts, FitModel::Logistic, false).expect("logistic fit");
    assert!((logistic_fit.coefficients()[0] - 12.0).abs() < 1e-4);
    assert!((logistic_fit.coefficients()[1] - 0.8).abs() < 1e-4);

    let xs: Vec<f64> = (0..=200).map(|i| i as f64 * 0.05).collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|&x| 3.2 * (1.7 * x + 0.4).sin() - 1.1)
        .collect();
    let sin_fit = fit_model(&(xs.as_slice(), ys.as_slice()), FitModel::Sinusoidal, false)
        .expect("sinusoidal fit");
    assert!((sin_fit.coefficients()[0] - 3.2).abs() < 1e-4);
    assert!((sin_fit.coefficients()[1] - 1.7).abs() < 1e-4);
    assert!((sin_fit.coefficients()[3] + 1.1).abs() < 1e-4);
}

#[test]
#[verified_engine::verified]
fn test_fit_error_on_invalid_domains_singular_and_non_convergence() {
    let neg = [[-2.0, -3.0], [-1.0, -1.0], [0.0, -0.5]];
    assert_eq!(
        fit_model(&neg, FitModel::PowerLaw, false),
        Err(FitError::InvalidDomain {
            reason: "power-law fit requires at least 2 points with x > 0 and y > 0"
        })
    );

    let dup_x = [[1.0, 2.0], [1.0, 4.0], [1.0, 6.0]];
    assert_eq!(fit_polynomial(&dup_x, 1), Err(FitError::SingularMatrix));

    let flat_pts = [[0.0, 1.0], [1.0, 2.0], [2.0, 5.0], [3.0, 10.0]];
    let stalled = levenberg_marquardt(&flat_pts, &[0.5, 0.5], |x, _p| (0.0, [1.0, x, 0.0, 0.0]));
    assert_eq!(
        stalled,
        Err(FitError::NonConvergence {
            iterations: MAX_LM_ITERATIONS
        })
    );
}

#[test]
#[verified_engine::verified]
fn test_six_parameter_levenberg_marquardt_numeric() {
    let true_p = [1.2, -0.35, 2.4, 0.6, 0.9, 1.7];
    let eval_wave = |x: f64, p: &[f64]| -> Option<f64> {
        if p.len() < 6 {
            return None;
        }
        let exp_arg = (-p[3] * x).clamp(-700.0, 700.0);
        let y = p[0] + p[1] * x + p[2] * exp_arg.exp() + p[4] * (p[5] * x).sin();
        y.is_finite().then_some(y)
    };
    let mut pts = [[0.0_f64; 2]; 61];
    for (i, slot) in pts.iter_mut().enumerate() {
        let x = (i as f64) * 0.15;
        *slot = [x, eval_wave(x, &true_p).expect("finite y")];
    }

    let seeds = [1.0, -0.2, 2.0, 0.4, 0.6, 1.5];
    let fitted = levenberg_marquardt_numeric(&pts, &seeds, eval_wave).expect("6-param numeric LM");
    let sse = sum_squared_errors_numeric(&pts, &fitted, eval_wave).expect("finite sse");
    assert!(sse < 1e-8, "expected SSE < 1e-8, got {sse}");
    assert_eq!(
        levenberg_marquardt_numeric(&pts, &[1.0; 7], eval_wave),
        Err(FitError::UnsupportedDegree { degree: 7 })
    );
}

#[test]
#[verified_engine::verified]
fn test_vandermonde_qr_conditioning_at_eps_1e8() {
    let eps = 1e-8_f64;
    let xs = [-1.0_f64, -1.0 + eps, 1.0, 1.0 + eps];
    let mut pts = [[0.0_f64; 2]; 4];
    for (i, &x) in xs.iter().enumerate() {
        pts[i] = [x, 1.2 - 0.7 * x + 0.4 * x * x];
    }
    let fit = fit_polynomial(&pts, 2).expect("quadratic QR fit at eps=1e-8");
    let c = fit.coefficients();
    let err_sq = (c[0] - 1.2).powi(2) + (c[1] + 0.7).powi(2) + (c[2] - 0.4).powi(2);
    let ref_sq = 1.2_f64.powi(2) + 0.7_f64.powi(2) + 0.4_f64.powi(2);
    let rel_l2 = (err_sq / ref_sq).sqrt();
    assert!(
        rel_l2 <= 1.7e-8,
        "Vandermonde QR relative L2 error {rel_l2:e} exceeded 1.7e-8"
    );
    assert!((c[2] - 0.4).abs() <= 2e-8);
    assert!(
        (eval_polynomial_horner(&[1.0_f32, 2.0_f32, 3.0_f32], 2.0_f32) - 17.0_f32).abs() < 1e-6
    );
}

#[test]
#[verified_engine::verified]
fn test_shifted_ols_logarithmic_and_power_law_seeds_at_1e8_and_1e9() {
    for shift in [1.0e8_f64, 1.0e9_f64] {
        let mut ols_samples = [[0.0_f64; 3]; 16];
        let mut log_pts = [[0.0_f64; 2]; 16];
        let mut pow_pts = [[0.0_f64; 2]; 16];
        let x_ref = shift;
        let y_pow_ref = 2.4 * x_ref.sqrt();
        for i in 0..16 {
            let dx = i as f64;
            let x = shift + dx;
            ols_samples[i] = [x, -1.75 + 3.25 * dx, 1.0 + 0.05 * dx];
            // Exact shifted logarithmic: y = 1.5 + 2.75 * ln(x)
            log_pts[i] = [x, 1.5 + 2.75 * (x_ref.ln() + (dx / x_ref).ln_1p())];
            // Exact shifted power-law: y = 2.4 * x^0.5
            pow_pts[i] = [x, y_pow_ref * (1.0 + dx / x_ref).sqrt()];
        }
        let (_, ols_slope) = weighted_ols_line(&ols_samples).expect("shifted weighted OLS");
        assert!((ols_slope - 3.25).abs() < 1e-11);

        let [log_a, log_b] = seed_logarithmic(&log_pts).expect("shifted seed_logarithmic");
        assert!(
            (log_b - 2.75).abs() < 1e-6,
            "log_b={log_b} at shift={shift:e}"
        );
        assert!(
            (log_a - 1.5).abs() < 2e-5,
            "log_a={log_a} at shift={shift:e}"
        );

        let [pow_a, pow_b] = seed_power_law(&pow_pts).expect("shifted seed_power_law");
        assert!(
            (pow_b - 0.5).abs() < 1e-6,
            "pow_b={pow_b} at shift={shift:e}"
        );
        assert!(
            (pow_a - 2.4).abs() < 1e-4,
            "pow_a={pow_a} at shift={shift:e}"
        );

        let pow_log_fit =
            fit_model(&pow_pts, FitModel::PowerLaw, true).expect("shifted power-law log mode");
        assert!((pow_log_fit.coefficients()[1] - 0.5).abs() < 1e-6);
    }
}

#[test]
#[verified_engine::verified]
fn test_micro_scale_1e_13_and_shifted_1e16_poly_and_lm() {
    let s = 1.0e-13_f64;
    let mut micro_poly = [[0.0_f64; 2]; 9];
    for (i, slot) in micro_poly.iter_mut().enumerate() {
        let u = (i as f64 - 4.0) * s;
        *slot = [u, 1.5 * s - 2.0 * u + (0.75 / s) * u * u];
    }
    let poly_fit = fit_polynomial(&micro_poly, 2).expect("1e-13 polynomial fit");
    assert!(poly_fit.centered_polynomial().is_some());
    assert!(poly_fit.r_squared > 0.999_999);
    assert!((poly_fit.eval(0.0) - 1.5 * s).abs() <= 1e-24);
    assert!((poly_fit.coefficients()[1] + 2.0).abs() < 1e-9);

    let mut micro_exp = [[0.0_f64; 2]; 15];
    for (i, slot) in micro_exp.iter_mut().enumerate() {
        let x = (i as f64) * 0.2;
        *slot = [x, 2.5 * s * (-0.4 * x).exp()];
    }
    let lm_params = levenberg_marquardt(&micro_exp, &[s, -0.1], |x, p| {
        let e = (-p[1] * x).exp();
        (p[0] * e, [e, -p[0] * x * e, 0.0, 0.0])
    })
    .expect("1e-13 Levenberg-Marquardt");
    assert!((lm_params[0] - 2.5 * s).abs() <= 1e-10 * s);
    assert!((lm_params[1] - 0.4).abs() <= 1e-9);

    let mut micro_sin = [[0.0_f64; 2]; 64];
    for (i, slot) in micro_sin.iter_mut().enumerate() {
        let x = (i as f64) * 0.1;
        *slot = [x, 3.2 * s * (1.7 * x + 0.4).sin() - 1.1 * s];
    }
    let sin_fit = fit_model(&micro_sin, FitModel::Sinusoidal, false).expect("1e-13 sinusoidal");
    assert!((sin_fit.coefficients()[0] - 3.2 * s).abs() <= 1e-5 * s);
    assert!((sin_fit.coefficients()[1] - 1.7).abs() <= 1e-5);

    let mut big_shift = [[0.0_f64; 2]; 9];
    let base = 1.0e16_f64;
    for (i, slot) in big_shift.iter_mut().enumerate() {
        let dx = (i as f64) * 4.0;
        *slot = [base + dx, base + 2.0 * dx];
    }
    let big_fit = fit_polynomial(&big_shift, 1).expect("1e16 shifted linear fit");
    assert!(big_fit.r_squared > 0.999_999);
    assert!((big_fit.eval(base + 8.0) - (base + 16.0)).abs() <= 8.0);
}

#[test]
#[verified_engine::verified]
fn test_curve_fit_new_clamps_and_try_new_rejects_excess_coeff_len() {
    let coeffs = [1.0, 2.0, 0.5, 0.0, 0.0];
    let clamped = CurveFit::new(
        FitModel::Quadratic,
        coeffs,
        99,
        1.0,
        0.0,
        2,
        5,
        false,
        false,
        false,
    )
    .with_centered_poly(0.0, 1.0, coeffs);
    assert_eq!(clamped.coefficients().len(), 5);
    assert_eq!(
        clamped.centered_polynomial().map(|(_, _, c)| c.len()),
        Some(5)
    );
    assert!((clamped.eval(2.0) - 7.0).abs() < 1e-12);

    assert_eq!(
        CurveFit::try_new(
            FitModel::Quadratic,
            coeffs,
            6,
            1.0,
            0.0,
            2,
            5,
            false,
            false,
            false,
        ),
        Err(FitError::InvalidDomain {
            reason: "CurveFit coeff_len exceeds stack capacity 5",
        })
    );
    let ok_fit = CurveFit::try_new(
        FitModel::Quadratic,
        coeffs,
        3,
        1.0,
        0.0,
        2,
        5,
        false,
        false,
        false,
    )
    .expect("coeff_len <= 5 must succeed");
    assert_eq!(ok_fit.coefficients(), &[1.0, 2.0, 0.5]);
    assert!((ok_fit.eval(2.0) - 7.0).abs() < 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_decreasing_and_flat_logistic_seeding_and_fit() {
    let mut dec_pts = [[0.0_f64; 2]; 25];
    for (i, slot) in dec_pts.iter_mut().enumerate() {
        let x = (i as f64) * 0.4;
        *slot = [x, 10.0 / (1.0 + (2.0 * (x - 5.0)).exp())];
    }
    let seed = seed_logistic(&dec_pts).expect("decreasing logistic seed");
    assert!(seed[1] < 0.0, "expected negative k seed, got {}", seed[1]);
    assert!(
        (seed[2] - 5.0).abs() < 1.0,
        "expected x0 near 5, got {}",
        seed[2]
    );

    let fit = fit_model(&dec_pts, FitModel::Logistic, false).expect("decreasing logistic fit");
    assert!(fit.r_squared > 0.999_999, "R^2 was {}", fit.r_squared);
    assert!((fit.coefficients()[0] - 10.0).abs() < 1e-4);
    assert!((fit.coefficients()[1] + 2.0).abs() < 1e-4);
    assert!((fit.coefficients()[2] - 5.0).abs() < 1e-4);

    let flat_pts = [[1.0, 4.0], [3.0, 4.0], [5.0, 4.0], [7.0, 4.0], [9.0, 4.0]];
    let flat_seed = seed_logistic(&flat_pts).expect("flat logistic seed");
    assert!(flat_seed.iter().all(|v| v.is_finite()));
    assert!(
        (flat_seed[2] - 5.0).abs() < 1e-12,
        "expected x_mid=5.0, got {}",
        flat_seed[2]
    );
}

#[test]
#[verified_engine::verified]
fn test_lm_rejects_rank_zero_jacobian_and_keeps_exact_or_partial_rank() {
    let pts = [[0.0, 2.0], [1.0, 4.0], [2.0, 6.0], [3.0, 8.0]];
    assert_eq!(
        levenberg_marquardt(&pts, &[1.0, 1.0], |_x, _p| (0.0, [0.0; 4])),
        Err(FitError::SingularMatrix)
    );
    assert_eq!(
        levenberg_marquardt_filtered(
            &pts,
            &[1.0, 1.0],
            |x, y| x.is_finite() && y.is_finite(),
            |_x, _p| (0.0, [0.0; 4])
        ),
        Err(FitError::SingularMatrix)
    );
    assert_eq!(
        levenberg_marquardt_numeric(&pts, &[1.0, 1.0], |_x, _p| Some(0.0)),
        Err(FitError::SingularMatrix)
    );

    let exact_pts = [[0.0, 3.0], [1.0, 3.0], [2.0, 3.0]];
    let exact_ok = levenberg_marquardt(&exact_pts, &[1.0, 2.0], |_x, _p| (3.0, [0.0; 4]))
        .expect("exact fit with zero Jacobian must still return Ok");
    assert_eq!(exact_ok[0], 1.0);

    let partial_pts = [[0.0, 5.0], [1.0, 5.0], [2.0, 5.0]];
    let partial_ok = levenberg_marquardt(&partial_pts, &[1.0, 2.0], |_x, p| {
        (p[0], [1.0, 0.0, 0.0, 0.0])
    })
    .expect("partial rank-deficient Jacobian with nonzero column must converge");
    assert!((partial_ok[0] - 5.0).abs() < 1e-8);
}
