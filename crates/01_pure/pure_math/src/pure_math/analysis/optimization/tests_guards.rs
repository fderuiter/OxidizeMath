//! Regression tests for `NaN` constraint propagation, line-search parameter validation,
//! and active-set rank / KKT singular-pivot regularization.

use super::*;
use approx::assert_relative_eq;
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

#[test]
fn test_aug_lagrangian_rejects_initial_nan_and_rolls_back_mid_solve_nan_constraints() {
    let bounds = BoxBounds::uniform(1, -2.0, 4.0).expect("bounds");
    let solver = AugmentedLagrangianSolver::default();

    // Non-finite inequality or equality at x0 must be rejected as InvalidInput
    let init_nan_g = solver.solve(
        |x, gf, gv, jg, _hv, _jh| {
            gf[0] = 2.0 * (x[0] - 2.0);
            gv[0] = f64::NAN;
            jg[(0, 0)] = 1.0;
            (x[0] - 2.0).powi(2)
        },
        &DVector::from_vec(vec![0.2]),
        &bounds,
        1,
        0,
    );
    assert!(matches!(
        init_nan_g,
        Err(OptimizationError::InvalidInput { .. })
    ));

    let init_nan_h = solver.solve(
        |x, gf, _gv, _jg, hv, jh| {
            gf[0] = 2.0 * (x[0] - 2.0);
            hv[0] = f64::NAN;
            jh[(0, 0)] = 1.0;
            (x[0] - 2.0).powi(2)
        },
        &DVector::from_vec(vec![0.2]),
        &bounds,
        0,
        1,
    );
    assert!(matches!(
        init_nan_h,
        Err(OptimizationError::InvalidInput { .. })
    ));

    // Mid-solve out-of-domain NaN inequality: g(x) = -ln(1 - x) - 1 <= 0 (NaN for x >= 1)
    let sol = solver
        .solve(
            |x, gf, gv, jg, _hv, _jh| {
                gf[0] = 2.0 * (x[0] - 2.0);
                let slack = 1.0 - x[0];
                if slack <= 0.0 {
                    gv[0] = f64::NAN;
                    jg[(0, 0)] = f64::NAN;
                } else {
                    gv[0] = -slack.ln() - 1.0;
                    jg[(0, 0)] = 1.0 / slack;
                }
                (x[0] - 2.0).powi(2)
            },
            &DVector::from_vec(vec![0.2]),
            &bounds,
            1,
            0,
        )
        .expect("mid-solve NaN rollback");
    let expected_x = 1.0 - (-1.0_f64).exp();
    assert!(sol.converged);
    assert_relative_eq!(sol.x[0], expected_x, epsilon = 1e-4);
    assert!(sol.max_violation.is_finite() && sol.max_violation < 1e-5);
    assert!(sol.inequality_multipliers[0].is_finite() && sol.inequality_multipliers[0] > 0.0);
}

#[test]
fn test_lbfgsb_and_projected_gradient_reject_invalid_line_search_configs() {
    let bounds = BoxBounds::uniform(1, -2.0, 2.0).expect("bounds");
    let x0 = DVector::from_vec(vec![0.5]);
    let bad_vals = [
        0.0,
        1.0,
        -0.1,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    for bad in bad_vals {
        for (c1, beta) in [(bad, 0.5), (1e-4, bad)] {
            let mut evals = 0_usize;
            let pg_cfg = ProjectedGradientConfig {
                armijo_c1: c1,
                backtrack_beta: beta,
                ..ProjectedGradientConfig::default()
            };
            let pg_res = ProjectedGradientSolver::new(pg_cfg).solve(
                |x, g| {
                    evals += 1;
                    g[0] = 2.0 * x[0];
                    x[0] * x[0]
                },
                &x0,
                &bounds,
            );
            assert!(matches!(
                pg_res,
                Err(OptimizationError::InvalidInput { .. })
            ));
            assert_eq!(evals, 0);

            let lbfgs_cfg = LbfgsBConfig {
                armijo_c1: c1,
                backtrack_beta: beta,
                ..LbfgsBConfig::default()
            };
            let lbfgs_res = LbfgsBSolver::new(lbfgs_cfg).solve(
                |x, g| {
                    evals += 1;
                    g[0] = 2.0 * x[0];
                    x[0] * x[0]
                },
                &x0,
                &bounds,
            );
            assert!(matches!(
                lbfgs_res,
                Err(OptimizationError::InvalidInput { .. })
            ));
            assert_eq!(evals, 0);
        }
    }
}

#[test]
fn test_qp_filters_dependent_active_inequalities_and_regularizes_dependent_equalities() {
    // 4 active/dependent inequalities at x0 = (0, 0) in R^2: -x0 <= 0, -2x0 <= 0, -x1 <= 0, -x0-x1 <= 0
    let qp_deg = QuadraticProgram::inequality_constrained(
        DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]),
        DVector::from_vec(vec![-2.0, -4.0]),
        DMatrix::from_row_slice(
            5,
            2,
            &[-1.0, 0.0, -2.0, 0.0, 0.0, -1.0, -1.0, -1.0, 1.0, 1.0],
        ),
        DVector::from_vec(vec![0.0, 0.0, 0.0, 0.0, 2.0]),
    )
    .expect("degenerate vertex QP");
    let sol_deg = qp_deg
        .solve(&QpConfig::default())
        .expect("degenerate solve");
    assert_eq!(sol_deg.status, QpStatus::Optimal);
    assert_relative_eq!(sol_deg.x[0], 0.5, epsilon = 1e-6);
    assert_relative_eq!(sol_deg.x[1], 1.5, epsilon = 1e-6);
    assert!(sol_deg.active_inequalities.len() <= 2);

    // Linearly dependent equality rows: x0 + x1 = 2 and 2*x0 + 2*x1 = 4
    let qp_dep_eq = QuadraticProgram::new(
        DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]),
        DVector::from_vec(vec![-2.0, -4.0]),
        DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 2.0, 2.0]),
        DVector::from_vec(vec![2.0, 4.0]),
        DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, -1.0]),
        DVector::from_vec(vec![0.0, 0.0]),
    )
    .expect("dependent eq QP");
    let sol_eq = qp_dep_eq
        .solve(&QpConfig::default())
        .expect("dependent eq solve");
    assert_eq!(sol_eq.status, QpStatus::Optimal);
    assert_relative_eq!(sol_eq.x[0], 0.5, epsilon = 1e-6);
    assert_relative_eq!(sol_eq.x[1], 1.5, epsilon = 1e-6);
    assert!(sol_eq.equality_multipliers.iter().all(|v| v.is_finite()));
}

// [cite:pure_math]
