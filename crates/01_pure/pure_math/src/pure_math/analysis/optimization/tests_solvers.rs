//! Unit tests for Active-Set `QP`, `ProjectedGradient`, `L-BFGS-B`, `AugmentedLagrangian`,
//! `NelderMead`, `BrentMinimizer`, and multi-objective `pareto` utilities.

use super::*;
use approx::assert_relative_eq;
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

#[test]
fn test_active_set_qp_equality_inequality_and_infeasible_detection() {
    // min 0.5 * ((x0 - 1)^2 + (x1 - 2.5)^2) = 0.5*(x0^2 + x1^2) - x0 - 2.5*x1 + const
    // s.t. -x0 + 2*x1 <= 2, x0 + 2*x1 <= 6, x0 - 2*x1 <= 2, -x0 <= 0, -x1 <= 0 (Nocedal & Wright Ex 16.4)
    let q = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]);
    let c = DVector::from_vec(vec![-2.0, -5.0]);
    let a_ineq = DMatrix::from_row_slice(
        5,
        2,
        &[1.0, -2.0, -1.0, -2.0, -1.0, 2.0, -1.0, 0.0, 0.0, -1.0],
    );
    // Flip to A x <= b: -x0 + 2 x1 <= 2 => [-1, 2] <= 2, x0 + 2 x1 <= 6, x0 - 2 x1 <= 2, -x0 <= 0, -x1 <= 0
    let a_le = DMatrix::from_row_slice(
        5,
        2,
        &[-1.0, 2.0, 1.0, 2.0, 1.0, -2.0, -1.0, 0.0, 0.0, -1.0],
    );
    let _ = a_ineq;
    let b_le = DVector::from_vec(vec![2.0, 6.0, 2.0, 0.0, 0.0]);
    let qp = QuadraticProgram::inequality_constrained(q, c, a_le, b_le).expect("valid NW QP");
    let sol = qp.solve(&QpConfig::default()).expect("NW QP solve");
    assert_eq!(sol.status, QpStatus::Optimal);
    // Unconstrained min is (1.0, 2.5); constraint 0 (-x0 + 2*x1 <= 2) blocks, optimal is (1.4, 1.7)
    assert_relative_eq!(sol.x[0], 1.4, epsilon = 1e-6);
    assert_relative_eq!(sol.x[1], 1.7, epsilon = 1e-6);
    assert_relative_eq!(sol.inequality_multipliers[0], 0.8, epsilon = 1e-6);
    assert_eq!(sol.active_inequalities, vec![0]);

    // Equality + inequality QP starting from infeasible zero vector
    let qp_eq = QuadraticProgram::new(
        DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 4.0]),
        DVector::zeros(2),
        DMatrix::from_row_slice(1, 2, &[1.0, 1.0]),
        DVector::from_vec(vec![3.0]),
        DMatrix::from_row_slice(1, 2, &[-1.0, 0.0]),
        DVector::from_vec(vec![-2.5]),
    )
    .expect("valid eq QP");
    let sol_eq = qp_eq.solve(&QpConfig::default()).expect("eq QP solve");
    assert_eq!(sol_eq.status, QpStatus::Optimal);
    assert_relative_eq!(sol_eq.x[0], 2.5, epsilon = 1e-6);
    assert_relative_eq!(sol_eq.x[1], 0.5, epsilon = 1e-6);

    // Infeasible QP: x0 = 3 and x0 <= 1
    let qp_infeas = QuadraticProgram::new(
        DMatrix::identity(1, 1),
        DVector::zeros(1),
        DMatrix::identity(1, 1),
        DVector::from_vec(vec![3.0]),
        DMatrix::identity(1, 1),
        DVector::from_vec(vec![1.0]),
    )
    .expect("infeas QP");
    assert_eq!(
        qp_infeas.solve(&QpConfig::default()).unwrap().status,
        QpStatus::Infeasible
    );
}

#[test]
fn test_projected_gradient_lbfgsb_and_augmented_lagrangian_nonlinear_solvers() {
    let bounds = BoxBounds::new(
        DVector::from_vec(vec![0.0, 0.0]),
        DVector::from_vec(vec![0.8, 2.0]),
    )
    .expect("bounds");
    let x0 = DVector::from_vec(vec![0.1, 1.5]);

    let pg_sol = ProjectedGradientSolver::default()
        .solve(
            |x, g| {
                g[0] = 2.0 * (x[0] - 1.5);
                g[1] = 4.0 * (x[1] - 0.5);
                (x[0] - 1.5).powi(2) + 2.0 * (x[1] - 0.5).powi(2)
            },
            &x0,
            &bounds,
        )
        .expect("PG solve");
    assert!(pg_sol.converged);
    assert_relative_eq!(pg_sol.x[0], 0.8, epsilon = 1e-6);
    assert_relative_eq!(pg_sol.x[1], 0.5, epsilon = 1e-6);

    let lbfgs_sol = LbfgsBSolver::default()
        .solve(
            |x, g| {
                g[0] = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]);
                g[1] = 200.0 * (x[1] - x[0] * x[0]);
                (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
            },
            &x0,
            &bounds,
        )
        .expect("L-BFGS-B solve");
    assert!(lbfgs_sol.converged);
    assert_relative_eq!(lbfgs_sol.x[0], 0.8, epsilon = 1e-6);
    assert_relative_eq!(lbfgs_sol.x[1], 0.64, epsilon = 1e-5);

    // Augmented Lagrangian: min (x0 - 2)^2 + (x1 - 2)^2 s.t. x0^2 + x1^2 <= 2, x0 - x1 = 0
    // Exact optimum: x* = (1, 1), mu* = 1.0, lambda* = 0.0
    let al_bounds = BoxBounds::uniform(2, -3.0, 3.0).expect("al bounds");
    let al_sol = AugmentedLagrangianSolver::default()
        .solve(
            |x, grad_f, g_val, jac_g, h_val, jac_h| {
                grad_f[0] = 2.0 * (x[0] - 2.0);
                grad_f[1] = 2.0 * (x[1] - 2.0);
                g_val[0] = x[0] * x[0] + x[1] * x[1] - 2.0;
                jac_g[(0, 0)] = 2.0 * x[0];
                jac_g[(0, 1)] = 2.0 * x[1];
                h_val[0] = x[0] - x[1];
                jac_h[(0, 0)] = 1.0;
                jac_h[(0, 1)] = -1.0;
                (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2)
            },
            &DVector::from_vec(vec![0.2, 0.8]),
            &al_bounds,
            1,
            1,
        )
        .expect("AL solve");
    assert!(al_sol.converged);
    assert_relative_eq!(al_sol.x[0], 1.0, epsilon = 1e-4);
    assert_relative_eq!(al_sol.x[1], 1.0, epsilon = 1e-4);
    assert!(al_sol.max_violation < 1e-5);
}

#[test]
fn test_nelder_mead_brent_1d_and_pareto_convex_and_nonconvex_frontiers() {
    let nm = NelderMeadSolver::default()
        .solve(
            |x| (x[0] * x[0] + x[1] - 11.0).powi(2) + (x[0] + x[1] * x[1] - 7.0).powi(2),
            &DVector::from_vec(vec![2.5, 1.8]),
        )
        .expect("Nelder-Mead Himmelblau");
    assert!(nm.converged);
    assert_relative_eq!(nm.x[0], 3.0, epsilon = 1e-4);
    assert_relative_eq!(nm.x[1], 2.0, epsilon = 1e-4);

    let brent = BrentMinimizer::default()
        .minimize(|x| (x - 0.75).powi(2) + 1.25, -2.0, 4.0)
        .expect("Brent 1D");
    assert!(brent.converged);
    assert_relative_eq!(brent.x_min, 0.75, epsilon = 1e-7);

    // Convex bi-objective: f0(x) = x^2, f1(x) = (x - 2)^2 on [0, 2]
    let bounds_1d = BoxBounds::uniform(1, 0.0, 2.0).expect("1d box");
    let weights = vec![vec![1.0, 0.0], vec![0.5, 0.5], vec![0.0, 1.0]];
    let ws_front = sweep_weighted_sum(
        |x, f, j| {
            f[0] = x[0] * x[0];
            f[1] = (x[0] - 2.0).powi(2);
            j[(0, 0)] = 2.0 * x[0];
            j[(1, 0)] = 2.0 * (x[0] - 2.0);
        },
        &DVector::from_vec(vec![1.0]),
        &bounds_1d,
        &weights,
        1e-7,
    )
    .expect("weighted sum sweep");
    assert_eq!(ws_front.len(), 3);
    assert_relative_eq!(ws_front[1].x[0], 1.0, epsilon = 1e-5);

    // Non-convex bi-objective: f0(x) = x, f1(x) = 1 - x^2 on [0, 1] (concave front f1 = 1 - f0^2!)
    // Epsilon-constraint recovers interior point x = 0.5 where f1 <= 0.75!
    let eps_front = sweep_epsilon_constraint_2d(
        |x, f, j| {
            f[0] = x[0];
            f[1] = 1.0 - x[0] * x[0];
            j[(0, 0)] = 1.0;
            j[(1, 0)] = -2.0 * x[0];
        },
        &DVector::from_vec(vec![0.8]),
        &BoxBounds::uniform(1, 0.0, 1.0).unwrap(),
        &[1.0, 0.75, 0.0],
        1e-6,
    )
    .expect("epsilon constraint sweep");
    assert_eq!(eps_front.len(), 3);
    assert_relative_eq!(eps_front[1].x[0], 0.5, epsilon = 1e-3);
}

#[test]
fn test_qp_rejects_asymmetric_indefinite_handles_unbounded_and_extreme_scales() {
    let asym = QuadraticProgram::inequality_constrained(
        DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 0.0, 2.0]),
        DVector::zeros(2),
        DMatrix::zeros(0, 2),
        DVector::zeros(0),
    );
    assert!(matches!(asym, Err(OptimizationError::InvalidInput { .. })));

    let neg_def = QuadraticProgram::inequality_constrained(
        DMatrix::from_row_slice(1, 1, &[-2.0]),
        DVector::zeros(1),
        DMatrix::from_row_slice(2, 1, &[1.0, -1.0]),
        DVector::from_vec(vec![1.0, 1.0]),
    );
    assert!(matches!(
        neg_def,
        Err(OptimizationError::InvalidInput { .. })
    ));

    // Unblocked zero-curvature descent ray -> QpStatus::Unbounded
    let qp_unb = QuadraticProgram::inequality_constrained(
        DMatrix::zeros(1, 1),
        DVector::from_vec(vec![-1.0]),
        DMatrix::from_row_slice(1, 1, &[-1.0]),
        DVector::from_vec(vec![0.0]),
    )
    .expect("psd zero Q");
    let unb_sol = qp_unb.solve(&QpConfig::default()).expect("unbounded solve");
    assert_eq!(unb_sol.status, QpStatus::Unbounded);
    assert_eq!(unb_sol.objective, f64::NEG_INFINITY);

    // Blocked zero-curvature descent ray -> QpStatus::Optimal at x = 5
    let qp_blk = QuadraticProgram::inequality_constrained(
        DMatrix::zeros(1, 1),
        DVector::from_vec(vec![-1.0]),
        DMatrix::from_row_slice(2, 1, &[-1.0, 1.0]),
        DVector::from_vec(vec![0.0, 5.0]),
    )
    .expect("blocked zero Q");
    let blk_sol = qp_blk.solve(&QpConfig::default()).expect("blocked solve");
    assert_eq!(blk_sol.status, QpStatus::Optimal);
    assert_relative_eq!(blk_sol.x[0], 5.0, epsilon = 1e-7);

    // Extreme tiny scale (1e-13) and large scale (1e12)
    let qp_tiny = QuadraticProgram::inequality_constrained(
        DMatrix::from_row_slice(2, 2, &[1e-13, 0.0, 0.0, 1e-13]),
        DVector::from_vec(vec![-2e-13, -4e-13]),
        DMatrix::zeros(0, 2),
        DVector::zeros(0),
    )
    .expect("tiny QP");
    let tiny_sol = qp_tiny.solve(&QpConfig::default()).expect("tiny solve");
    assert_eq!(tiny_sol.status, QpStatus::Optimal);
    assert_relative_eq!(tiny_sol.x[0], 2.0, epsilon = 1e-6);
    assert_relative_eq!(tiny_sol.x[1], 4.0, epsilon = 1e-6);

    let qp_huge = QuadraticProgram::inequality_constrained(
        DMatrix::from_row_slice(2, 2, &[2e12, 0.0, 0.0, 2e12]),
        DVector::from_vec(vec![-2e12, -5e12]),
        DMatrix::from_row_slice(1, 2, &[1.0, 1.0]),
        DVector::from_vec(vec![2.0]),
    )
    .expect("huge QP");
    let huge_sol = qp_huge.solve(&QpConfig::default()).expect("huge solve");
    assert_eq!(huge_sol.status, QpStatus::Optimal);
    assert_relative_eq!(huge_sol.x[0], 0.25, epsilon = 1e-6);
    assert_relative_eq!(huge_sol.x[1], 1.75, epsilon = 1e-6);
}

#[test]
fn test_aug_lagrangian_kkt_and_nelder_mead_parameter_guards() {
    let bounds = BoxBounds::uniform(1, -5.0, 5.0).expect("bounds");
    let bad_al = AugmentedLagrangianSolver::new(AugmentedLagrangianConfig {
        penalty_growth: 1.0,
        ..AugmentedLagrangianConfig::default()
    });
    let res = bad_al.solve(
        |x, gf, _gv, _jg, _hv, _jh| {
            gf[0] = 2.0 * x[0];
            x[0] * x[0]
        },
        &DVector::from_vec(vec![1.0]),
        &bounds,
        0,
        0,
    );
    assert!(matches!(res, Err(OptimizationError::InvalidInput { .. })));

    // Non-stationary outer-limit exit must report converged = false even if feasible
    let tight_al = AugmentedLagrangianSolver::new(AugmentedLagrangianConfig {
        max_outer_iterations: 1,
        max_inner_iterations: 0,
        ..AugmentedLagrangianConfig::default()
    });
    let non_stat = tight_al
        .solve(
            |x, gf, _gv, _jg, _hv, _jh| {
                gf[0] = 2.0 * (x[0] - 3.0);
                (x[0] - 3.0).powi(2)
            },
            &DVector::from_vec(vec![0.0]),
            &bounds,
            0,
            0,
        )
        .expect("al run");
    assert!(!non_stat.converged);

    // Nelder-Mead rejects invalid alpha/gamma/rho/sigma
    for bad_cfg in [
        NelderMeadConfig {
            alpha: f64::NAN,
            ..NelderMeadConfig::default()
        },
        NelderMeadConfig {
            gamma: 1.0,
            ..NelderMeadConfig::default()
        },
        NelderMeadConfig {
            rho: 1.0,
            ..NelderMeadConfig::default()
        },
        NelderMeadConfig {
            sigma: 0.0,
            ..NelderMeadConfig::default()
        },
    ] {
        let nm_res = NelderMeadSolver::new(bad_cfg).solve(|x| x[0] * x[0], &DVector::zeros(1));
        assert!(matches!(
            nm_res,
            Err(OptimizationError::InvalidInput { .. })
        ));
    }
}

#[test]
fn test_pareto_dominance_transitivity_and_lexicographic_dedup() {
    // Regression in any component forbids dominance even within tolerance
    assert!(!dominates(&[0.0, 1.0], &[0.5, 0.999], 0.01));
    assert!(dominates(&[0.0, 1.0], &[0.5, 1.0], 0.01));
    assert!(!dominates(&[0.0, 1.0], &[0.005, 1.0], 0.01));

    // Lexicographic sorting and Chebyshev deduplication keep anchors without duplicates
    let pts = vec![
        ParetoPoint {
            x: DVector::from_vec(vec![1.0]),
            objectives: vec![1.0, 0.0],
        },
        ParetoPoint {
            x: DVector::from_vec(vec![0.0]),
            objectives: vec![0.0, 1.0],
        },
        ParetoPoint {
            x: DVector::from_vec(vec![0.0]),
            objectives: vec![1e-6, 1.0 - 1e-6],
        },
        ParetoPoint {
            x: DVector::from_vec(vec![0.5]),
            objectives: vec![0.5, 0.5],
        },
    ];
    let front = extract_pareto_frontier(&pts, 1e-4).expect("frontier");
    assert_eq!(front.len(), 3);
    assert_relative_eq!(front[0].objectives[0], 0.0, epsilon = 1e-12);
    assert_relative_eq!(front[1].objectives[0], 0.5, epsilon = 1e-12);
    assert_relative_eq!(front[2].objectives[0], 1.0, epsilon = 1e-12);
}

// [cite:pure_math]
