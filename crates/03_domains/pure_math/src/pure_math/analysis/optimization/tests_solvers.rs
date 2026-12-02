//! Unit tests for Active-Set `QP`, `ProjectedGradient`, `L-BFGS-B`, `AugmentedLagrangian`,
//! `NelderMead`, `BrentMinimizer`, and multi-objective `pareto` utilities.

use super::*;
use approx::assert_relative_eq;
use nalgebra::{DMatrix, DVector};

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

// [cite:pure_math]
