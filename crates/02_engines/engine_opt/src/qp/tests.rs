// [cite:engine_opt]
use super::*;
use verified_engine::engine::VerifiedEngine;

#[test]
fn test_qp_bounded_constrained_psd() {
    // min x0^2 - 2*x0 - x1  s.t. x0 + x1 + x2 = 3, x >= 0
    // Q = diag(2, 0, 0) is rank-1 PSD; unique optimum x* = (0.5, 2.5, 0), f* = -3.25.
    let q = DenseMatrix::from_row_slice(3, 3, &[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let c = DenseVector::from_vec(vec![-2.0, -1.0, 0.0]);
    let a_eq = DenseMatrix::from_row_slice(1, 3, &[1.0, 1.0, 1.0]);
    let b_eq = DenseVector::from_vec(vec![3.0]);
    let a_ineq =
        DenseMatrix::from_row_slice(3, 3, &[-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]);
    let b_ineq = DenseVector::from_vec(vec![0.0, 0.0, 0.0]);

    let qp = QuadraticProgram::new(q, c, a_eq, b_eq, a_ineq, b_ineq)
        .expect("valid bounded constrained PSD QP");
    let sol = qp
        .solve(&QpConfig::default())
        .expect("bounded constrained PSD solve");

    assert_eq!(sol.status, QpStatus::Optimal);
    assert!((sol.x[0] - 0.5).abs() < 1e-6, "x0 = {}", sol.x[0]);
    assert!((sol.x[1] - 2.5).abs() < 1e-6, "x1 = {}", sol.x[1]);
    assert!(sol.x[2].abs() < 1e-6, "x2 = {}", sol.x[2]);
    assert!(
        (sol.objective + 3.25).abs() < 1e-6,
        "obj = {}",
        sol.objective
    );
}

#[test]
fn test_qp_zero_hessian_lp_with_equality_constraint() {
    // min -x0 - 3*x1  s.t. x0 + x1 = 2, x0 >= 0, x1 >= 0
    // Q = 0 (LP-as-QP); unique optimum x* = (0, 2), f* = -6.
    let q = DenseMatrix::zeros(2, 2);
    let c = DenseVector::from_vec(vec![-1.0, -3.0]);
    let a_eq = DenseMatrix::from_row_slice(1, 2, &[1.0, 1.0]);
    let b_eq = DenseVector::from_vec(vec![2.0]);
    let a_ineq = DenseMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, -1.0]);
    let b_ineq = DenseVector::from_vec(vec![0.0, 0.0]);

    let qp = QuadraticProgram::new(q, c, a_eq, b_eq, a_ineq, b_ineq)
        .expect("valid zero-Hessian LP-as-QP");
    let sol = qp
        .solve(&QpConfig::default())
        .expect("zero-Hessian LP-as-QP solve");

    assert_eq!(sol.status, QpStatus::Optimal);
    assert!(sol.x[0].abs() < 1e-6, "x0 = {}", sol.x[0]);
    assert!((sol.x[1] - 2.0).abs() < 1e-6, "x1 = {}", sol.x[1]);
    assert!(
        (sol.objective + 6.0).abs() < 1e-6,
        "obj = {}",
        sol.objective
    );
}

#[test]
fn test_qp_unbounded_constrained_psd() {
    // min x0^2 - x1  s.t. x0 = 1, x1 >= 0
    // Q = diag(2, 0) is PSD; x1 -> +inf drives objective to -inf along feasible nullspace ray.
    let q = DenseMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 0.0]);
    let c = DenseVector::from_vec(vec![0.0, -1.0]);
    let a_eq = DenseMatrix::from_row_slice(1, 2, &[1.0, 0.0]);
    let b_eq = DenseVector::from_vec(vec![1.0]);
    let a_ineq = DenseMatrix::from_row_slice(1, 2, &[0.0, -1.0]);
    let b_ineq = DenseVector::from_vec(vec![0.0]);

    let qp = QuadraticProgram::new(q, c, a_eq, b_eq, a_ineq, b_ineq)
        .expect("valid unbounded constrained PSD QP");
    let sol = qp
        .solve(&QpConfig::default())
        .expect("unbounded constrained PSD solve");

    assert_eq!(sol.status, QpStatus::Unbounded);
    assert_eq!(sol.objective, f64::NEG_INFINITY);
}

#[test]
fn test_qp_constrained_psd_solve_with_workspace_zero_alloc() {
    let q = DenseMatrix::from_row_slice(3, 3, &[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let c = DenseVector::from_vec(vec![-2.0, -1.0, 0.0]);
    let a_eq = DenseMatrix::from_row_slice(1, 3, &[1.0, 1.0, 1.0]);
    let b_eq = DenseVector::from_vec(vec![3.0]);
    let a_ineq =
        DenseMatrix::from_row_slice(3, 3, &[-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]);
    let b_ineq = DenseVector::from_vec(vec![0.0, 0.0, 0.0]);

    let qp =
        QuadraticProgram::new(q, c, a_eq, b_eq, a_ineq, b_ineq).expect("valid constrained PSD QP");
    let cfg = QpConfig::default();
    let x0 = DenseVector::from_vec(vec![1.0, 1.0, 1.0]);
    let mut ws = QpWorkspace::new(3, 1, 3);
    let mut x_out = DenseVector::zeros(3);
    let mut eq_mult = DenseVector::zeros(1);
    let mut ineq_mult = DenseVector::zeros(3);

    let (stats, _) = VerifiedEngine::run_verified(|| {
        qp.solve_with_workspace(&x0, &cfg, &mut ws, &mut x_out, &mut eq_mult, &mut ineq_mult)
            .expect("zero-alloc constrained PSD solve")
    });

    assert_eq!(stats.status, QpStatus::Optimal);
    assert!((x_out[0] - 0.5).abs() < 1e-6, "x0 = {}", x_out[0]);
    assert!((x_out[1] - 2.5).abs() < 1e-6, "x1 = {}", x_out[1]);
    assert!(x_out[2].abs() < 1e-6, "x2 = {}", x_out[2]);
    assert!(
        (stats.objective + 3.25).abs() < 1e-6,
        "obj = {}",
        stats.objective
    );
}
