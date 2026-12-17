//! Cross-module mathematical invariant, boundary, and property-based regression tests
//! for `domain_finance` pricing and risk solvers.

use approx::assert_abs_diff_eq;
use domain_finance::error::KellyError;
use domain_finance::finance::black_scholes::{BlackScholesParams, OptionType};
use domain_finance::finance::copula::{
    ClaytonCopula, CopulaFamily, StudentTCopula, equicorr_crash_probability,
};
use domain_finance::finance::kelly::{
    DrawdownConstraint, Odds, PortfolioHorizonSpec, SlateEvalMode, SlateScratch, SlateWager,
    UnitInterval, evaluate_portfolio_kelly_metrics, parametric_lognormal_tail_risk,
    solve_drawdown_constrained_slate_with_mode,
};
use domain_finance::finance::options::{BarrierType, barrier_option_price};
use domain_finance::finance::rough_vol::{
    RoughBergomiParams, RoughSmileConfig, RoughVolError, RoughVolWorkspace,
    rough_bergomi_smile_into, volterra_fft_buf_len,
};
use domain_finance::finance::yield_curves::{CirModel, HullWhiteModel};
use engine_linalg::DenseMatrix;
use pure_math::pure_math::special_functions::distributions::students_t_inverse_cdf;

#[test]
fn test_barrier_up_and_out_call_benchmark_and_boundary_convergence() {
    let params = BlackScholesParams::with_dividend_yield(100.0, 100.0, 0.05, 0.02, 0.25, 1.0)
        .expect("valid BSM");
    let uo_call = barrier_option_price(&params, OptionType::Call, 120.0, BarrierType::UpAndOut)
        .expect("up-and-out call");
    assert_abs_diff_eq!(uo_call, 0.673, epsilon = 1e-3);

    let cases = [
        (
            OptionType::Call,
            BarrierType::DownAndOut,
            85.0,
            85.001,
            100.0,
        ),
        (
            OptionType::Call,
            BarrierType::UpAndOut,
            120.0,
            119.999,
            100.0,
        ),
        (
            OptionType::Put,
            BarrierType::DownAndOut,
            85.0,
            85.001,
            100.0,
        ),
        (
            OptionType::Put,
            BarrierType::UpAndOut,
            120.0,
            119.999,
            100.0,
        ),
    ];
    for (opt, btype, barrier, near_spot, strike) in cases {
        let p = BlackScholesParams::with_dividend_yield(near_spot, strike, 0.05, 0.02, 0.25, 1.0)
            .expect("near-barrier BSM");
        let price = barrier_option_price(&p, opt, barrier, btype).expect("barrier price");
        assert!(
            (0.0..1e-2).contains(&price),
            "expected knock-out price -> 0 near barrier for {opt:?}/{btype:?}, got {price}"
        );
    }
}

#[test]
fn test_kelly_laplace_drawdown_solver_converges_across_lambda_regimes() {
    let wagers = [
        SlateWager::binary(
            UnitInterval::new(0.58).unwrap(),
            Odds::from_net_odds(1.0).unwrap(),
        ),
        SlateWager::binary(
            UnitInterval::new(0.55).unwrap(),
            Odds::from_net_odds(1.2).unwrap(),
        ),
        SlateWager::binary(
            UnitInterval::new(0.45).unwrap(),
            Odds::from_net_odds(1.6).unwrap(),
        ),
    ];
    let constraints = [
        DrawdownConstraint::new(0.10, 0.56).unwrap(), // lambda ~= 0.25
        DrawdownConstraint::new(0.50, 0.50).unwrap(), // lambda == 1.0
        DrawdownConstraint::new(0.75, 0.316).unwrap(), // lambda ~= 4.0
    ];
    let mut scratch_exact = SlateScratch::new();
    let mut scratch_lap = SlateScratch::new();
    for dc in constraints {
        let exact = solve_drawdown_constrained_slate_with_mode(
            &wagers,
            &dc,
            SlateEvalMode::ExactConvolution,
            &mut scratch_exact,
        )
        .expect("exact slate");
        let lap = solve_drawdown_constrained_slate_with_mode(
            &wagers,
            &dc,
            SlateEvalMode::LaplaceQuadrature,
            &mut scratch_lap,
        )
        .expect("laplace slate");
        assert!(
            lap.kkt_residual() < 1e-6,
            "Laplace solver stalled for lambda={}: kkt_residual={}",
            dc.lambda(),
            lap.kkt_residual()
        );
        for i in 0..wagers.len() {
            assert_abs_diff_eq!(lap.stakes()[i], exact.stakes()[i], epsilon = 1e-3);
        }
    }
}

#[test]
fn test_clayton_high_theta_converges_to_min_u_without_overflow() {
    let u = [0.23, 0.57, 0.81, 0.42];
    let expected_min = 0.23;
    for theta in [200.0, 500.0, 2_000.0] {
        let copula = ClaytonCopula::new(theta).expect("valid theta");
        let c = copula.cdf(&u).expect("clayton cdf");
        assert!(c.is_finite() && c > 0.0, "theta={theta} returned {c}");
        assert_abs_diff_eq!(c, expected_min, epsilon = 5e-3);

        let eq = equicorr_crash_probability(CopulaFamily::Clayton { theta }, 4, 0.5, 0.05)
            .expect("equicorr clayton");
        assert!(
            eq.is_finite() && eq > 0.0,
            "equicorr theta={theta} returned {eq}"
        );
        assert_abs_diff_eq!(eq, 0.05, epsilon = 1e-3);
    }
}

#[test]
fn test_student_t_low_dof_dim1_integration_and_unclamped_tail_quantile() {
    for nu in [1.1, 1.5] {
        let t_q = students_t_inverse_cdf(1e-6, nu);
        assert!(
            t_q.is_finite() && t_q < -200.0,
            "expected unclamped quantile < -200 for nu={nu}, got {t_q}"
        );
        let copula = StudentTCopula::new(nu, 0.4).expect("valid Student-t");
        for q in [0.01, 0.05, 0.25, 0.50] {
            let p = copula.equicorr_joint_crash(1, q).expect("dim=1 crash");
            assert_abs_diff_eq!(p, q, epsilon = 1e-3);
        }
    }
}

#[test]
fn test_rough_bergomi_rejects_every_undersized_workspace_slice() {
    let params = RoughBergomiParams::try_new(0.04, 1.5, -0.7, 0.1).expect("valid params");
    let cfg = RoughSmileConfig {
        spot: 100.0,
        rate: 0.02,
        expiry: 0.25,
        steps: 8,
        paths: 4,
        seed: 7,
    };
    let fft_len = volterra_fft_buf_len(cfg.steps);
    let strikes = [95.0, 100.0, 105.0];

    for bad_idx in 0..5 {
        let mut dw = vec![
            0.0;
            if bad_idx == 0 {
                cfg.steps - 1
            } else {
                cfg.steps
            }
        ];
        let mut dw_sing = vec![
            0.0;
            if bad_idx == 1 {
                cfg.steps - 1
            } else {
                cfg.steps
            }
        ];
        let mut volterra = vec![
            0.0;
            if bad_idx == 2 {
                cfg.steps - 1
            } else {
                cfg.steps
            }
        ];
        let mut fft_a = vec![0.0; if bad_idx == 3 { fft_len - 1 } else { fft_len }];
        let mut fft_b = vec![0.0; if bad_idx == 4 { fft_len - 1 } else { fft_len }];
        let mut ws = RoughVolWorkspace {
            dw: &mut dw,
            dw_sing: &mut dw_sing,
            volterra: &mut volterra,
            fft_a: &mut fft_a,
            fft_b: &mut fft_b,
        };
        let mut accum = [0.0; 3];
        let mut iv_out = [0.0; 3];
        let err =
            rough_bergomi_smile_into(&params, &cfg, &strikes, &mut ws, &mut accum, &mut iv_out)
                .expect_err("undersized slice must return Err");
        assert!(matches!(err, RoughVolError::BufferTooSmall { .. }));
    }
}

#[test]
fn test_kelly_metrics_and_tail_risk_reject_indefinite_covariances() {
    let cov_2x2 = DenseMatrix::from_row_slice(2, 2, &[0.04, 0.09, 0.09, 0.04]);
    let w2 = [1.0, -1.0];
    let mu2 = [0.10, 0.10];
    let spec = PortfolioHorizonSpec::new(0.02, 1_000.0, 1.0).expect("valid spec");

    assert_eq!(
        evaluate_portfolio_kelly_metrics(&w2, &mu2, &cov_2x2, 0.02),
        Err(KellyError::NotPositiveDefinite)
    );
    assert_eq!(
        parametric_lognormal_tail_risk(&w2, &mu2, &cov_2x2, spec),
        Err(KellyError::NotPositiveDefinite)
    );

    // 3x3 symmetric with positive diagonals and a negative eigenvalue
    let cov_3x3 =
        DenseMatrix::from_row_slice(3, 3, &[1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0]);
    let w3 = [0.3, 0.3, 0.3];
    let mu3 = [0.08, 0.09, 0.10];
    assert_eq!(
        evaluate_portfolio_kelly_metrics(&w3, &mu3, &cov_3x3, 0.02),
        Err(KellyError::NotPositiveDefinite)
    );
    assert_eq!(
        parametric_lognormal_tail_risk(&w3, &mu3, &cov_3x3, spec),
        Err(KellyError::NotPositiveDefinite)
    );

    // Large (20x20) indefinite matrix exercises heap fallback path
    let mut cov_20 = DenseMatrix::identity(20, 20);
    cov_20[(0, 1)] = 1.5;
    cov_20[(1, 0)] = 1.5;
    let w20 = [0.05; 20];
    let mu20 = [0.08; 20];
    assert_eq!(
        evaluate_portfolio_kelly_metrics(&w20, &mu20, &cov_20, 0.02),
        Err(KellyError::NotPositiveDefinite)
    );
}

#[test]
fn test_cir_and_hull_white_analytical_forward_rates_at_short_maturities() {
    let cir = CirModel::try_new(0.8, 0.04, 0.25).expect("valid CIR");
    let hw = HullWhiteModel::try_new(0.4, 0.015, 0.03, 0.05, 0.5).expect("valid HW");
    let r0 = 0.035;

    for tau in [1e-7 / 1.1, 1e-9] {
        let pt_cir = cir.curve_point(r0, tau).expect("CIR curve point");
        assert!(pt_cir.forward_rate.is_finite());
        assert_abs_diff_eq!(pt_cir.forward_rate, r0, epsilon = 1e-5);
        assert!(pt_cir.spot_yield.is_finite());
        assert_abs_diff_eq!(pt_cir.spot_yield, r0, epsilon = 1e-5);

        let pt_hw = hw.curve_point(0.5, tau, r0).expect("HW curve point");
        assert!(pt_hw.forward_rate.is_finite());
        assert_abs_diff_eq!(pt_hw.forward_rate, r0, epsilon = 1e-5);
        assert!(pt_hw.spot_yield.is_finite());
        assert_abs_diff_eq!(pt_hw.spot_yield, r0, epsilon = 1e-5);
    }

    // Verify analytical derivative matches central FD of -ln(P) at macroscopic tau = 2.0
    let eps = 1e-6;
    let tau = 2.0;
    let cir_pt = cir.curve_point(r0, tau).expect("CIR 2y");
    let (la_p, b_p) = cir.affine_coeffs(tau + eps).unwrap();
    let (la_m, b_m) = cir.affine_coeffs(tau - eps).unwrap();
    let cir_fd = -((la_p - b_p * r0) - (la_m - b_m * r0)) / (2.0 * eps);
    assert_abs_diff_eq!(cir_pt.forward_rate, cir_fd, epsilon = 1e-8);

    let hw_pt = hw.curve_point(0.5, tau, r0).expect("HW 2y");
    let p_p = hw.bond_price(0.5, 0.5 + tau + eps, r0).unwrap();
    let p_m = hw.bond_price(0.5, 0.5 + tau - eps, r0).unwrap();
    let hw_fd = -(p_p.ln() - p_m.ln()) / (2.0 * eps);
    assert_abs_diff_eq!(hw_pt.forward_rate, hw_fd, epsilon = 1e-8);
}

#[cfg(not(target_arch = "wasm32"))]
mod proptest_invariants {
    use super::*;
    use domain_finance::finance::black_scholes::black_scholes_merton;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn prop_barrier_bounds_and_parity(
            s in 60.0_f64..140.0,
            k in 60.0_f64..140.0,
            r in 0.0_f64..0.10,
            q in 0.0_f64..0.05,
            v in 0.10_f64..0.50,
            t in 0.25_f64..2.0,
            h_scale in 0.70_f64..1.35,
        ) {
            let h = s * h_scale;
            let params = BlackScholesParams::with_dividend_yield(s, k, r, q, v, t).unwrap();
            let bsm = black_scholes_merton(&params);
            for (opt, vanilla) in [(OptionType::Call, bsm.call.price), (OptionType::Put, bsm.put.price)] {
                let (b_out, b_in) = if h < s {
                    (BarrierType::DownAndOut, BarrierType::DownAndIn)
                } else {
                    (BarrierType::UpAndOut, BarrierType::UpAndIn)
                };
                let p_out = barrier_option_price(&params, opt, h, b_out).unwrap();
                let p_in = barrier_option_price(&params, opt, h, b_in).unwrap();
                prop_assert!(p_out >= 0.0 && p_out <= vanilla + 1e-12);
                prop_assert!(p_in >= 0.0 && p_in <= vanilla + 1e-12);
                prop_assert!((p_out + p_in - vanilla).abs() < 1e-9);
            }
        }

        #[test]
        fn prop_clayton_frechet_bounds_high_theta(
            u1 in 0.01_f64..0.99,
            u2 in 0.01_f64..0.99,
            u3 in 0.01_f64..0.99,
            theta in 0.05_f64..500.0,
        ) {
            let u = [u1, u2, u3];
            let copula = ClaytonCopula::new(theta).unwrap();
            let c = copula.cdf(&u).unwrap();
            let lower = (u1 + u2 + u3 - 2.0).max(0.0);
            let upper = u1.min(u2).min(u3);
            prop_assert!(c.is_finite());
            prop_assert!(c >= lower - 1e-12 && c <= upper + 1e-12);
        }

        #[test]
        fn prop_student_t_dim1_marginal_consistency(
            nu in 1.05_f64..2.0,
            rho in 0.0_f64..0.85,
            q in 0.02_f64..0.95,
        ) {
            let copula = StudentTCopula::new(nu, rho).unwrap();
            let p = copula.equicorr_joint_crash(1, q).unwrap();
            prop_assert!((p - q).abs() < 1e-3, "nu={nu}, rho={rho}, q={q}, p={p}");
        }

        #[test]
        fn prop_yield_curves_short_tau_convergence(
            kappa in 0.1_f64..2.0,
            theta in 0.01_f64..0.10,
            sigma in 0.01_f64..0.30,
            r0 in 0.005_f64..0.12,
            log_tau in -9.0_f64..-5.0,
        ) {
            let tau = 10.0_f64.powf(log_tau);
            let cir = CirModel::try_new(kappa, theta, sigma).unwrap();
            let pt_cir = cir.curve_point(r0, tau).unwrap();
            prop_assert!(pt_cir.forward_rate.is_finite());
            prop_assert!((pt_cir.forward_rate - r0).abs() < 1e-3);

            let hw = HullWhiteModel::try_new(kappa, sigma * 0.2, 0.03, theta, 0.5).unwrap();
            let pt_hw = hw.curve_point(0.25, tau, r0).unwrap();
            prop_assert!(pt_hw.forward_rate.is_finite());
            prop_assert!((pt_hw.forward_rate - r0).abs() < 1e-3);
        }

        #[test]
        fn prop_kelly_rejects_indefinite_2x2(
            d0 in 0.01_f64..1.0,
            d1 in 0.01_f64..1.0,
            excess in 0.05_f64..0.5,
        ) {
            let off = (d0 * d1).sqrt() + excess;
            let cov = DenseMatrix::from_row_slice(2, 2, &[d0, off, off, d1]);
            let res = evaluate_portfolio_kelly_metrics(&[0.5, -0.5], &[0.1, 0.1], &cov, 0.02);
            prop_assert_eq!(res, Err(KellyError::NotPositiveDefinite));
        }
    }
}
