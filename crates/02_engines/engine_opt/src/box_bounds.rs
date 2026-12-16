// [cite:engine_opt]
//! `#![no_std]` box-constraint projection kernels and shared constrained-optimization types.

use crate::error::OptError;
#[cfg(feature = "alloc")]
use math_scalars::DenseVector;

/// Projects `x` onto the hyper-rectangle $[\mathbf{l}, \mathbf{u}]$ into caller-owned `out` with zero allocations.
///
/// Reference: Bertsekas (1999), *Nonlinear Programming* (2nd ed.), §2.3;
/// [`docs/math_specs/engine_opt.md`](../../../../docs/math_specs/engine_opt.md).
///
/// # Stability
/// Orthogonal projection onto a closed convex box is firmly non-expansive ($\|\Pi(\mathbf{x}) - \Pi(\mathbf{y})\|_2 \le \|\mathbf{x} - \mathbf{y}\|_2$).
///
/// # Domain of Validity
/// Requires `x.len() == lower.len() == upper.len() == out.len()` with $l_i \le u_i$ and finite `x[i]`.
#[verified_engine::verified]
pub fn project_box_slice(
    x: &[f64],
    lower: &[f64],
    upper: &[f64],
    out: &mut [f64],
) -> Result<(), OptError> {
    let n = lower.len();
    if x.len() != n || upper.len() != n || out.len() != n {
        return Err(OptError::InvalidDimension);
    }
    for i in 0..n {
        if !x[i].is_finite() || lower[i].is_nan() || upper[i].is_nan() || lower[i] > upper[i] {
            return Err(OptError::InvalidParameter);
        }
        out[i] = x[i].max(lower[i]).min(upper[i]);
        debug_assert!(out[i] >= lower[i] && out[i] <= upper[i]);
    }
    Ok(())
}

/// Clamps `x` onto $[\mathbf{l}, \mathbf{u}]$ in place with zero heap allocations.
#[verified_engine::verified]
pub fn project_box_in_place(x: &mut [f64], lower: &[f64], upper: &[f64]) -> Result<(), OptError> {
    let n = lower.len();
    if x.len() != n || upper.len() != n {
        return Err(OptError::InvalidDimension);
    }
    for i in 0..n {
        if !x[i].is_finite() || lower[i].is_nan() || upper[i].is_nan() || lower[i] > upper[i] {
            return Err(OptError::InvalidParameter);
        }
        x[i] = x[i].max(lower[i]).min(upper[i]);
        debug_assert!(x[i] >= lower[i] && x[i] <= upper[i]);
    }
    Ok(())
}

/// Validates Armijo sufficient-decrease and backtracking shrink parameters.
#[verified_engine::verified]
pub(crate) fn validate_line_search_params(
    armijo_c1: f64,
    backtrack_beta: f64,
) -> Result<(), OptError> {
    if !armijo_c1.is_finite()
        || armijo_c1 <= 0.0
        || armijo_c1 >= 1.0
        || !backtrack_beta.is_finite()
        || backtrack_beta <= 0.0
        || backtrack_beta >= 1.0
    {
        return Err(OptError::InvalidParameter);
    }
    debug_assert!(armijo_c1 > 0.0 && armijo_c1 < 1.0);
    debug_assert!(backtrack_beta > 0.0 && backtrack_beta < 1.0);
    Ok(())
}

/// Coordinate-wise hyper-rectangle bounds $\mathbf{l} \le \mathbf{x} \le \mathbf{u}$ (allowing $\pm\infty$).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct BoxBounds {
    /// Coordinate-wise lower bounds $l_i \in [-\infty, +\infty)$.
    pub lower: DenseVector<f64>,
    /// Coordinate-wise upper bounds $u_i \in (-\infty, +\infty]$ with $l_i \le u_i$.
    pub upper: DenseVector<f64>,
}

#[cfg(feature = "alloc")]
impl BoxBounds {
    /// Constructs validated box bounds $\mathbf{l} \le \mathbf{u}$.
    #[verified_engine::verified]
    pub fn new(lower: DenseVector<f64>, upper: DenseVector<f64>) -> Result<Self, OptError> {
        if lower.len() != upper.len() {
            return Err(OptError::InvalidDimension);
        }
        if lower.is_empty() {
            return Err(OptError::InvalidParameter);
        }
        for i in 0..lower.len() {
            let l = lower[i];
            let u = upper[i];
            if l.is_nan() || u.is_nan() || l == f64::INFINITY || u == f64::NEG_INFINITY || l > u {
                return Err(OptError::InvalidParameter);
            }
        }
        debug_assert_eq!(lower.len(), upper.len());
        debug_assert!(!lower.is_empty());
        Ok(Self { lower, upper })
    }

    /// Constructs uniform box bounds $[l, u]^n$ across `dim` coordinates.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn uniform(dim: usize, lower: f64, upper: f64) -> Result<Self, OptError> {
        Self::new(
            DenseVector::from_element(dim, lower),
            DenseVector::from_element(dim, upper),
        )
    }

    /// Constructs unbounded $(-\infty, +\infty)^n$ box bounds.
    #[verified_engine::verified]
    pub fn unbounded(dim: usize) -> Result<Self, OptError> {
        Self::uniform(dim, f64::NEG_INFINITY, f64::INFINITY)
    }

    /// Dimension $n$ of the box.
    #[must_use]
    #[verified_engine::verified]
    pub fn dim(&self) -> usize {
        debug_assert_eq!(self.lower.len(), self.upper.len());
        self.lower.len()
    }
}

/// Copy summary returned by zero-allocation box-constrained workspace solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstrainedStats {
    /// Final objective value $f(x^*)$.
    pub objective: f64,
    /// Projected-gradient infinity norm $\|x^* - \Pi_{[l, u]}(x^* - \nabla f(x^*))\|_\infty$.
    pub projected_grad_norm: f64,
    /// Iterations executed.
    pub iterations: usize,
    /// Whether convergence tolerance was satisfied.
    pub converged: bool,
}

/// Owned solution returned by allocating box-constrained solvers.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct ConstrainedSolution {
    /// Optimal point $x^* \in [l, u]$.
    pub x: DenseVector<f64>,
    /// Final objective value $f(x^*)$.
    pub objective: f64,
    /// Projected-gradient infinity norm at termination.
    pub projected_grad_norm: f64,
    /// Iterations executed.
    pub iterations: usize,
    /// Whether convergence tolerance was satisfied.
    pub converged: bool,
}

/// Computes the projected-gradient infinity norm $\|x - \Pi_{[l, u]}(x - g)\|_\infty$ over slices.
#[verified_engine::verified]
pub(crate) fn projected_gradient_inf_norm_slices(
    x: &[f64],
    grad: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> f64 {
    debug_assert_eq!(x.len(), grad.len());
    debug_assert_eq!(x.len(), lower.len());
    debug_assert_eq!(x.len(), upper.len());
    let mut max_pg = 0.0_f64;
    for i in 0..x.len() {
        let proj = (x[i] - grad[i]).max(lower[i]).min(upper[i]);
        max_pg = max_pg.max((x[i] - proj).abs());
    }
    debug_assert!(max_pg >= 0.0);
    max_pg
}

#[cfg(all(test, feature = "alloc"))]
mod promoted_kernel_tests {
    use super::*;
    use crate::lbfgsb::{LbfgsBConfig, LbfgsBSolver, LbfgsBWorkspace};
    use crate::lp::{LinearProgram, LpConstraintSense, LpStatus, SimplexConfig, SimplexSolver};
    use crate::nelder_mead::{NelderMeadConfig, NelderMeadSolver};
    use crate::proximal::{L1RegularizedLeastSquares, ProximalConfig, soft_threshold};
    use crate::qp::{QpConfig, QpStatus, QuadraticProgram};
    use math_scalars::{DenseMatrix, DenseVector};

    #[test]
    fn test_box_bounds_lp_and_qp_invariants() {
        let x = [-2.0, 0.5, 4.0];
        let lower = [0.0, 0.0, 0.0];
        let upper = [1.0, 2.0, 3.0];
        let mut out = [0.0; 3];
        assert!(project_box_slice(&x, &lower, &upper, &mut out).is_ok());
        assert_eq!(out, [0.0, 0.5, 3.0]);
        assert!(project_box_slice(&x, &lower[..2], &upper, &mut out).is_err());
        assert!(project_box_slice(&x, &[2.0, 0.0, 0.0], &upper, &mut out).is_err());
        assert!(project_box_slice(&x, &[f64::NAN, 0.0, 0.0], &upper, &mut out).is_err());

        let bounds = BoxBounds::uniform(3, -1.0, 2.0).expect("uniform bounds");
        assert_eq!(bounds.dim(), 3);
        assert_eq!(bounds.lower[0], -1.0);
        assert_eq!(bounds.upper[2], 2.0);
        assert!(BoxBounds::uniform(2, 2.0, 1.0).is_err());
        let unb = BoxBounds::unbounded(2).expect("unbounded");
        assert_eq!(unb.dim(), 2);
        assert!(unb.lower[0].is_infinite() && unb.lower[0].is_sign_negative());
        assert!(unb.upper[1].is_infinite() && unb.upper[1].is_sign_positive());
        let mut v = DenseVector::from_row_slice(&[-5.0, 0.5, 9.0]);
        assert!(
            project_box_in_place(
                v.as_mut_slice(),
                bounds.lower.as_slice(),
                bounds.upper.as_slice()
            )
            .is_ok()
        );
        assert_eq!(v[0], -1.0);
        assert_eq!(v[1], 0.5);
        assert_eq!(v[2], 2.0);
        assert_eq!(
            projected_gradient_inf_norm_slices(&[0.0], &[1.0], &[0.0], &[1.0]),
            0.0
        );
        assert_eq!(
            projected_gradient_inf_norm_slices(&[0.5], &[0.2], &[0.0], &[1.0]),
            0.2
        );
    }

    #[test]
    fn test_lp_and_qp_invariants() {
        let lp = LinearProgram::new(
            DenseVector::from_row_slice(&[-3.0, -2.0]),
            DenseMatrix::from_row_slice(2, 2, &[1.0, 1.0, 2.0, 1.0]),
            DenseVector::from_row_slice(&[4.0, 5.0]),
            alloc::vec![LpConstraintSense::LessEqual, LpConstraintSense::LessEqual],
        )
        .expect("lp");
        let lp_sol = SimplexSolver::new(SimplexConfig::default())
            .solve(&lp)
            .expect("lp solve");
        assert_eq!(lp_sol.status, LpStatus::Optimal);
        assert!((lp_sol.x[0] - 1.0).abs() < 1e-8);
        assert!((lp_sol.x[1] - 3.0).abs() < 1e-8);
        assert!((lp_sol.objective + 9.0).abs() < 1e-8);
        assert_eq!(lp_sol.shadow_prices.len(), 2);
        assert_eq!(lp_sol.active_constraints.len(), 2);
        assert!(lp_sol.active_constraints.contains(&0));
        assert!(lp_sol.active_constraints.contains(&1));

        let qp = QuadraticProgram::inequality_constrained(
            DenseMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]),
            DenseVector::from_row_slice(&[-2.0, -5.0]),
            DenseMatrix::from_row_slice(1, 2, &[1.0, 1.0]),
            DenseVector::from_row_slice(&[2.0]),
        )
        .expect("qp");
        let qp_sol = qp.solve(&QpConfig::default()).expect("qp solve");
        assert_eq!(qp_sol.status, QpStatus::Optimal);
        assert!((qp_sol.x[0] - 0.25).abs() < 1e-6);
        assert!((qp_sol.x[1] - 1.75).abs() < 1e-6);
        assert!(qp_sol.equality_multipliers.is_empty());
        assert_eq!(qp_sol.inequality_multipliers.len(), 1);
        assert!(qp_sol.inequality_multipliers[0] > 0.0);
        assert!(qp_sol.iterations > 0);
        assert!(qp_sol.objective.is_finite());
    }

    #[test]
    fn test_lbfgsb_proximal_and_nelder_mead_invariants() {
        assert_eq!(soft_threshold(2.5, 0.5), 2.0);
        assert_eq!(soft_threshold(-2.5, 0.5), -2.0);
        assert_eq!(soft_threshold(0.3, 0.5), 0.0);
        assert_eq!(soft_threshold(-0.3, 0.5), 0.0);
        assert_eq!(soft_threshold(1.0, -2.0), 1.0);

        let a = DenseMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let y = DenseVector::from_row_slice(&[2.0, 0.1]);
        let x0_p = DenseVector::zeros(2);
        let mut lasso = L1RegularizedLeastSquares::new(0.5);
        assert_eq!(lasso.lambda(), 0.5);
        let ista = lasso
            .solve_ista(&a, &y, &x0_p, &ProximalConfig::default())
            .expect("ista");
        let fista = lasso
            .solve_fista(&a, &y, &x0_p, &ProximalConfig::default())
            .expect("fista");
        assert!(ista.converged && fista.converged);
        assert!((ista.x[0] - 1.5).abs() < 1e-6 && ista.x[1].abs() < 1e-6);
        assert!((fista.x[0] - 1.5).abs() < 1e-6 && fista.x[1].abs() < 1e-6);
        assert!((ista.objective - fista.objective).abs() < 1e-6);
        assert!(lasso.cost(&a, &fista.x, &y).is_finite());
        assert!(ista.iterations > 0 && fista.iterations > 0);

        let bounds = BoxBounds::new(
            DenseVector::from_row_slice(&[0.5, 0.5]),
            DenseVector::from_row_slice(&[3.0, 3.0]),
        )
        .expect("lbfgsb bounds");
        let x0 = DenseVector::from_row_slice(&[2.5, 2.5]);
        let mut ws = LbfgsBWorkspace::new(2, 5);
        let mut x_out = DenseVector::zeros(2);
        let stats = LbfgsBSolver::new(LbfgsBConfig::default())
            .solve_with_workspace(
                |x: &[f64], g: &mut [f64]| {
                    g[0] = 2.0 * (x[0] - 0.1);
                    g[1] = 2.0 * (x[1] - 1.5);
                    (x[0] - 0.1).powi(2) + (x[1] - 1.5).powi(2)
                },
                &x0,
                &bounds,
                &mut ws,
                &mut x_out,
            )
            .expect("lbfgsb solve");
        assert!(stats.converged);
        assert!((x_out[0] - 0.5).abs() < 1e-5);
        assert!((x_out[1] - 1.5).abs() < 1e-5);
        assert!(stats.projected_grad_norm <= 1e-5);
        assert!(stats.objective.is_finite() && stats.iterations > 0);

        let nm_sol = NelderMeadSolver::new(NelderMeadConfig::default())
            .solve(
                |x: &[f64]| (x[0] - 1.25).powi(2) + (x[1] + 0.75).powi(2),
                &DenseVector::from_row_slice(&[0.0, 0.0]),
            )
            .expect("nelder mead");
        assert!(nm_sol.converged);
        assert!((nm_sol.x[0] - 1.25).abs() < 1e-4);
        assert!((nm_sol.x[1] + 0.75).abs() < 1e-4);
        assert!(nm_sol.objective < 1e-7);
        assert!(nm_sol.iterations > 0);
    }
}
