//! Unit tests for `first_order`, `proximal` (ISTA/FISTA), and `lp` (Two-Phase Simplex with Bland's rule).

use super::super::evolution::{EvolutionEngine, EvolutionError};
use super::*;
use approx::assert_relative_eq;
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};
use oxidize_core::rng::OxidizeRng;

#[path = "tests_guards.rs"]
mod tests_guards;
#[path = "tests_solvers.rs"]
mod tests_solvers;

#[test]
fn test_sgd_optimizer_applies_configured_learning_rate_and_validates_inputs() {
    let mut sgd = SGD::new(0.1_f64);
    let mut params = DVector::from_vec(vec![2.0_f64, -1.0_f64]);
    let grads = DVector::from_vec(vec![0.5_f64, -0.25_f64]);

    sgd.update_vector(0_u64, &mut params, &grads)
        .expect("valid SGD vector step");
    assert_relative_eq!(params[0], 1.95, epsilon = 1e-12);
    assert_relative_eq!(params[1], -0.975, epsilon = 1e-12);

    let mut mat = DMatrix::from_row_slice(2, 2, &[2.0_f64, 4.0, -1.0, 0.5]);
    let mat_grad = DMatrix::from_row_slice(2, 2, &[0.5_f64, 1.0, -2.0, 0.25]);
    sgd.update_matrix(1_u64, &mut mat, &mat_grad)
        .expect("valid SGD matrix step");
    assert_relative_eq!(mat[(0, 0)], 1.95, epsilon = 1e-12);
    assert_relative_eq!(mat[(0, 1)], 3.9, epsilon = 1e-12);
    assert_relative_eq!(mat[(1, 0)], -0.8, epsilon = 1e-12);
    assert_relative_eq!(mat[(1, 1)], 0.475, epsilon = 1e-12);
}

#[test]
fn test_sgd_and_adam_return_dimension_mismatch_on_shape_errors() {
    let mut sgd = SGD::new(0.1_f64);
    let mut p_vec = DVector::from_vec(vec![1.0_f64, 2.0, 3.0]);
    let bad_vec_grad = DVector::from_vec(vec![0.5_f64, 0.5]);
    assert_eq!(
        sgd.update_vector(0_u64, &mut p_vec, &bad_vec_grad),
        Err(OptimizationError::DimensionMismatch {
            expected: 3,
            actual: 2,
        })
    );

    let mut p_mat = DMatrix::from_element(2, 3, 1.0_f64);
    let transposed_grad = DMatrix::from_element(3, 2, 0.5_f64);
    assert_eq!(
        sgd.update_matrix(1_u64, &mut p_mat, &transposed_grad),
        Err(OptimizationError::DimensionMismatch {
            expected: 2,
            actual: 3,
        })
    );

    let mut adam = Adam::<f64, u64>::new(0.05).expect("valid adam");
    assert_eq!(
        adam.update_vector(0_u64, &mut p_vec, &bad_vec_grad),
        Err(OptimizationError::DimensionMismatch {
            expected: 3,
            actual: 2,
        })
    );
    assert_eq!(
        adam.update_matrix(1_u64, &mut p_mat, &transposed_grad),
        Err(OptimizationError::DimensionMismatch {
            expected: 2,
            actual: 3,
        })
    );
}

#[test]
fn test_sgd_and_adam_reject_non_finite_or_non_positive_steps() {
    let mut params = DVector::from_vec(vec![2.0_f64, -1.0_f64]);
    let grads = DVector::from_vec(vec![0.5_f64, -0.25_f64]);

    for bad_lr in [-0.1_f64, 0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad_sgd = SGD::new(bad_lr);
        assert!(matches!(
            bad_sgd.update_vector(0_u64, &mut params, &grads),
            Err(OptimizationError::InvalidInput { .. })
        ));
        assert!(matches!(
            Adam::<f64, u64>::new(bad_lr),
            Err(OptimizationError::InvalidInput { .. })
        ));
    }
    assert_eq!(params[0], 2.0);

    let mut sgd = SGD::new(0.1_f64);
    let nan_grad = DVector::from_vec(vec![f64::NAN, 0.1]);
    assert!(matches!(
        sgd.update_vector(0_u64, &mut params, &nan_grad),
        Err(OptimizationError::InvalidInput { .. })
    ));

    let mut rng = OxidizeRng::new(42);
    let mut evo_grad = grads.clone();
    assert_eq!(
        sgd.step(&mut params, &mut evo_grad, &mut rng, -0.05),
        Err(EvolutionError::InvalidState)
    );
    assert_eq!(
        sgd.step(&mut params, &mut evo_grad, &mut rng, f64::NAN),
        Err(EvolutionError::InvalidState)
    );
}

#[test]
fn test_adam_optimizer_respects_configured_learning_rate() {
    let mut low_lr = Adam::<f64, usize>::new(0.001).expect("low adam");
    let mut high_lr = Adam::<f64, usize>::new(0.05).expect("high adam");

    let mut p_low = DMatrix::from_element(2, 2, 1.0_f64);
    let mut p_high = DMatrix::from_element(2, 2, 1.0_f64);
    let grad = DMatrix::from_element(2, 2, 0.5_f64);

    low_lr.update_matrix(0, &mut p_low, &grad).expect("low lr");
    high_lr
        .update_matrix(0, &mut p_high, &grad)
        .expect("high lr");
    assert!(((1.0 - p_high[(0, 0)]).abs() / (1.0 - p_low[(0, 0)]).abs() - 50.0).abs() < 1e-6);

    let mut v_low = DVector::from_element(2, 1.0);
    let mut v_high = DVector::from_element(2, 1.0);
    let v_grad = DVector::from_element(2, 0.5);
    low_lr
        .update_vector(1, &mut v_low, &v_grad)
        .expect("low vec");
    high_lr
        .update_vector(1, &mut v_high, &v_grad)
        .expect("high vec");
    assert!(((1.0 - v_high[0]).abs() / (1.0 - v_low[0]).abs() - 50.0).abs() < 1e-6);
}

#[test]
fn test_ista_and_fista_recover_exact_sparse_lasso_solution() {
    // Orthogonal design matrix A = diag(2, 1, 1) where closed-form LASSO solution is
    // x_i = S_{lambda}(a_i * y_i) / a_i^2.
    let a = DMatrix::from_row_slice(3, 3, &[2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let y = DVector::from_vec(vec![3.0, 0.15, -1.5]);
    let mut lasso = L1RegularizedLeastSquares::new(0.4);
    let x0 = DVector::zeros(3);
    let cfg = ProximalConfig {
        max_iterations: 2_000,
        tolerance: 1e-10,
        step_size: None,
    };

    let ista = lasso.solve_ista(&a, &y, &x0, &cfg).expect("ISTA solve");
    let fista = lasso.solve_fista(&a, &y, &x0, &cfg).expect("FISTA solve");

    assert!(ista.converged && fista.converged);
    assert!(fista.iterations <= ista.iterations);
    // x_0 = (6.0 - 0.4) / 4.0 = 1.4, x_1 = 0.0 (shrunk to zero!), x_2 = -(1.5 - 0.4) = -1.1
    for sol in [&ista, &fista] {
        assert_relative_eq!(sol.x[0], 1.4, epsilon = 1e-7);
        assert_relative_eq!(sol.x[1], 0.0, epsilon = 1e-10);
        assert_relative_eq!(sol.x[2], -1.1, epsilon = 1e-7);
        assert_relative_eq!(sol.objective, lasso.cost(&a, &sol.x, &y), epsilon = 1e-10);
    }
}

#[test]
fn test_simplex_lp_optimal_shadow_prices_infeasible_unbounded_and_bland_degeneracy() {
    // 1. Optimal LP with strong duality c^T x* == b^T y*
    let lp = LinearProgram::new(
        DVector::from_vec(vec![-3.0, -5.0]),
        DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 2.0, 3.0, 2.0]),
        DVector::from_vec(vec![4.0, 12.0, 18.0]),
        vec![LpConstraintSense::LessEqual; 3],
    )
    .expect("valid LP");
    let solver = SimplexSolver::new(SimplexConfig::default());
    let sol = solver.solve(&lp).expect("LP solve");
    assert_eq!(sol.status, LpStatus::Optimal);
    assert_relative_eq!(sol.x[0], 2.0, epsilon = 1e-9);
    assert_relative_eq!(sol.x[1], 6.0, epsilon = 1e-9);
    assert_relative_eq!(sol.objective, -36.0, epsilon = 1e-9);
    assert_relative_eq!(lp.b.dot(&sol.shadow_prices), sol.objective, epsilon = 1e-9);
    assert_eq!(sol.active_constraints, vec![1, 2]);

    // 2. Infeasible LP: x1 + x2 <= 1 and x1 + x2 >= 3
    let infeas = LinearProgram::new(
        DVector::from_vec(vec![1.0, 1.0]),
        DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 1.0, 1.0]),
        DVector::from_vec(vec![1.0, 3.0]),
        vec![
            LpConstraintSense::LessEqual,
            LpConstraintSense::GreaterEqual,
        ],
    )
    .expect("valid infeas LP");
    assert_eq!(
        solver.solve(&infeas).expect("infeas").status,
        LpStatus::Infeasible
    );

    // 3. Unbounded LP: min -x1 - x2 s.t. x1 - x2 <= 1
    let unb = LinearProgram::standard_le(
        DVector::from_vec(vec![-1.0, -1.0]),
        DMatrix::from_row_slice(1, 2, &[1.0, -1.0]),
        DVector::from_vec(vec![1.0]),
    )
    .expect("valid unbounded LP");
    assert_eq!(
        solver.solve(&unb).expect("unbounded").status,
        LpStatus::Unbounded
    );

    // 4. Beal's degenerate cycling benchmark (terminates finitely under Bland's rule)
    let beal = LinearProgram::standard_le(
        DVector::from_vec(vec![-0.75, 20.0, -0.5, 6.0]),
        DMatrix::from_row_slice(
            3,
            4,
            &[
                0.25, -8.0, -1.0, 9.0, 0.5, -12.0, -0.5, 3.0, 0.0, 0.0, 1.0, 0.0,
            ],
        ),
        DVector::from_vec(vec![0.0, 0.0, 1.0]),
    )
    .expect("valid Beal LP");
    let beal_sol = solver.solve(&beal).expect("Beal terminates");
    assert_eq!(beal_sol.status, LpStatus::Optimal);
    assert_relative_eq!(beal_sol.objective, -1.25, epsilon = 1e-8);
}

#[test]
fn test_proximal_backtracking_overflow_rollback_and_anisotropic_lasso() {
    // Anisotropic LASSO: small max_iterations must not falsely report convergence on step 1
    let a_aniso = DMatrix::from_row_slice(2, 2, &[1e3, 0.0, 0.0, 1.0]);
    let y_aniso = DVector::from_vec(vec![1e3, 2.0]);
    let lasso = L1RegularizedLeastSquares::new(0.1);
    let x0 = DVector::zeros(2);
    let short_cfg = ProximalConfig {
        max_iterations: 2,
        tolerance: 1e-8,
        step_size: None,
    };
    let ista_short = lasso
        .solve_ista(&a_aniso, &y_aniso, &x0, &short_cfg)
        .expect("aniso ista");
    let fista_short = lasso
        .solve_fista(&a_aniso, &y_aniso, &x0, &short_cfg)
        .expect("aniso fista");
    assert!(!ista_short.converged);
    assert!(!fista_short.converged);

    // Oversized explicit step causing index-0 overflow must roll back and report converged = false
    let overflow_cfg = ProximalConfig {
        max_iterations: 5,
        tolerance: 1e-6,
        step_size: Some(1e308),
    };
    let a_ovf = DMatrix::from_row_slice(1, 1, &[10.0]);
    let y_ovf = DVector::from_vec(vec![10.0]);
    let x0_ovf = DVector::from_vec(vec![0.0]);
    let ista_ovf = lasso
        .solve_ista(&a_ovf, &y_ovf, &x0_ovf, &overflow_cfg)
        .expect("overflow ista");
    let fista_ovf = lasso
        .solve_fista(&a_ovf, &y_ovf, &x0_ovf, &overflow_cfg)
        .expect("overflow fista");
    assert!(!ista_ovf.converged);
    assert!(!fista_ovf.converged);
    assert_eq!(ista_ovf.x[0], 0.0);
    assert_eq!(fista_ovf.x[0], 0.0);
}

#[test]
fn test_simplex_bland_ratio_ties_and_phase1_scaled_infeasibility() {
    // Closely spaced ratios where wide tie windows previously broke feasibility
    let lp_tight = LinearProgram::new(
        DVector::from_vec(vec![-1.0, -2.0]),
        DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 1.0, 1.0 + 1e-7]),
        DVector::from_vec(vec![1.0, 1.0]),
        vec![LpConstraintSense::LessEqual, LpConstraintSense::LessEqual],
    )
    .expect("tight ratio LP");
    let solver = SimplexSolver::new(SimplexConfig {
        max_iterations: 500,
        tolerance: 1e-6,
    });
    let sol = solver.solve(&lp_tight).expect("tight ratio solve");
    assert_eq!(sol.status, LpStatus::Optimal);
    assert!(sol.x[0] >= -1e-9 && sol.x[1] >= -1e-9);
    assert!(sol.x[0] + (1.0 + 1e-7) * sol.x[1] <= 1.0 + 1e-6);

    // Slightly infeasible equality/inequality LP at small scale
    let lp_infeas_small = LinearProgram::new(
        DVector::from_vec(vec![1.0]),
        DMatrix::from_row_slice(2, 1, &[1.0, 1.0]),
        DVector::from_vec(vec![1.0, 1.0 + 1e-5]),
        vec![
            LpConstraintSense::LessEqual,
            LpConstraintSense::GreaterEqual,
        ],
    )
    .expect("small infeas LP");
    let strict_solver = SimplexSolver::new(SimplexConfig {
        max_iterations: 500,
        tolerance: 1e-8,
    });
    assert_eq!(
        strict_solver
            .solve(&lp_infeas_small)
            .expect("small infeas")
            .status,
        LpStatus::Infeasible
    );
}

// [cite:pure_math]
