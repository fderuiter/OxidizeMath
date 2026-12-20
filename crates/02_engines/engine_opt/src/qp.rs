// [cite:engine_opt]
//! Primal active-set convex quadratic programming (`QP`) solver with preallocated KKT workspace,
//! `engine_linalg` LU factorization, Phase I linear feasibility initialization, and KKT multipliers.

use crate::error::OptError;
use crate::lp::{LpConstraintSense, SimplexWorkspace};
use alloc::vec;
use alloc::vec::Vec;
use math_scalars::{DenseMatrix, DenseVector};

mod kkt;
#[cfg(all(test, feature = "std"))]
mod tests;
mod validation;
use kkt::{
    compute_blocking_step, evaluate_qp_objective, solve_active_kkt, step_curvature_and_slope,
    try_append_independent_row,
};
use validation::{
    find_feasible_start_zero_alloc, is_feasible_point, matrix_inf_norm, validate_qp_inputs,
    verify_kkt_residuals,
};

/// Termination status of [`QuadraticProgram::solve_with_workspace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QpStatus {
    /// KKT primal/dual optimal point found.
    Optimal,
    /// Linear equality/inequality constraints are mutually inconsistent.
    Infeasible,
    /// Objective decreases without bound along a feasible zero-curvature descent ray.
    Unbounded,
    /// Stopped at `max_iterations` before full KKT convergence.
    MaxIterationsReached,
}

/// Solver parameters for [`QuadraticProgram`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QpConfig {
    /// Maximum active-set iterations.
    pub max_iterations: usize,
    /// Feasibility, step-norm, and dual multiplier tolerance $\tau > 0$.
    pub tolerance: f64,
}

impl Default for QpConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        Self {
            max_iterations: 500,
            tolerance: 1e-8,
        }
    }
}

/// Copy convergence summary returned by [`QuadraticProgram::solve_with_workspace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QpStats {
    /// Termination status.
    pub status: QpStatus,
    /// Objective value $\frac{1}{2} {x^*}^\top Q x^* + c^\top x^*$.
    pub objective: f64,
    /// Number of active-set KKT iterations executed.
    pub iterations: usize,
}

/// Owned solution returned by [`QuadraticProgram::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct QpSolution {
    /// Termination status.
    pub status: QpStatus,
    /// Primal minimizer $x^* \in \mathbb{R}^n$.
    pub x: DenseVector<f64>,
    /// Optimal objective value $\frac{1}{2} {x^*}^\top Q x^* + c^\top x^*$.
    pub objective: f64,
    /// Equality Lagrange multipliers $\nu^* \in \mathbb{R}^{m_{\text{eq}}}$.
    pub equality_multipliers: DenseVector<f64>,
    /// Inequality KKT multipliers $\mu^* \ge 0 \in \mathbb{R}^{m_{\text{ineq}}}$.
    pub inequality_multipliers: DenseVector<f64>,
    /// Indices of active inequality constraints at $x^*$.
    pub active_inequalities: Vec<usize>,
    /// Number of active-set iterations executed.
    pub iterations: usize,
}

/// Reusable preallocated workspace for zero-allocation active-set [`QuadraticProgram`] solves.
#[derive(Debug, Clone)]
pub struct QpWorkspace {
    pub(super) kkt_mat: DenseMatrix<f64>,
    pub(super) lu_mat: Vec<f64>,
    pub(super) lu_pivots: Vec<usize>,
    pub(super) kkt_rhs: DenseVector<f64>,
    pub(super) kkt_sol: DenseVector<f64>,
    pub(super) step_p: DenseVector<f64>,
    pub(super) working_set: Vec<usize>,
    pub(super) is_active: Vec<bool>,
    pub(super) lp_ws: SimplexWorkspace,
    pub(super) lp_c: DenseVector<f64>,
    pub(super) lp_a: DenseMatrix<f64>,
    pub(super) lp_b: DenseVector<f64>,
    pub(super) lp_senses: Vec<LpConstraintSense>,
    pub(super) lp_x: DenseVector<f64>,
    pub(super) lp_shadow: DenseVector<f64>,
    pub(super) max_vars: usize,
    pub(super) max_eq: usize,
    pub(super) max_ineq: usize,
}

impl QpWorkspace {
    /// Preallocates KKT, LU pivot, and Phase-I feasibility buffers.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(max_vars: usize, max_eq: usize, max_ineq: usize) -> Self {
        let max_kkt = max_vars + max_eq + max_ineq;
        let max_m = max_eq + max_ineq;
        let split_n = 2 * max_vars.max(1);
        Self {
            kkt_mat: DenseMatrix::zeros(max_kkt, max_kkt),
            lu_mat: vec![0.0; max_kkt * max_kkt],
            lu_pivots: vec![0; max_kkt],
            kkt_rhs: DenseVector::zeros(max_kkt),
            kkt_sol: DenseVector::zeros(max_kkt),
            step_p: DenseVector::zeros(max_vars),
            working_set: Vec::with_capacity(max_ineq),
            is_active: vec![false; max_ineq],
            lp_ws: SimplexWorkspace::new(split_n, max_m, 0),
            lp_c: DenseVector::zeros(split_n),
            lp_a: DenseMatrix::zeros(max_m, split_n),
            lp_b: DenseVector::zeros(max_m),
            lp_senses: vec![LpConstraintSense::LessEqual; max_m],
            lp_x: DenseVector::zeros(split_n),
            lp_shadow: DenseVector::zeros(max_m),
            max_vars,
            max_eq,
            max_ineq,
        }
    }

    /// Returns the active inequality indices at termination.
    #[must_use]
    #[verified_engine::verified]
    pub fn active_inequalities(&self) -> &[usize] {
        &self.working_set
    }

    /// Takes ownership of the active inequality indices, leaving an empty buffer.
    #[verified_engine::verified]
    pub fn take_active_inequalities(&mut self) -> Vec<usize> {
        core::mem::take(&mut self.working_set)
    }
}

/// Borrowed view of a [`QuadraticProgram`] for zero-allocation cross-crate delegation.
#[derive(Debug, Clone, Copy)]
pub struct QpRef<'a> {
    /// Symmetric positive semidefinite Hessian matrix $Q \in \mathbb{R}^{n \times n}$.
    pub q: &'a DenseMatrix<f64>,
    /// Linear cost vector $c \in \mathbb{R}^n$.
    pub c: &'a DenseVector<f64>,
    /// Equality constraint matrix $A_{\text{eq}} \in \mathbb{R}^{m_{\text{eq}} \times n}$.
    pub a_eq: &'a DenseMatrix<f64>,
    /// Equality right-hand side $b_{\text{eq}} \in \mathbb{R}^{m_{\text{eq}}}$.
    pub b_eq: &'a DenseVector<f64>,
    /// Inequality constraint matrix $A_{\text{ineq}} \in \mathbb{R}^{m_{\text{ineq}} \times n}$.
    pub a_ineq: &'a DenseMatrix<f64>,
    /// Inequality right-hand side $b_{\text{ineq}} \in \mathbb{R}^{m_{\text{ineq}}}$.
    pub b_ineq: &'a DenseVector<f64>,
}

/// Convex quadratic program solved via primal active-set KKT LU elimination.
///
/// Reference: Nocedal & Wright (2006), *Numerical Optimization* (2nd ed.), Ch. 16, Algorithm 16.3,
/// DOI: 10.1007/978-0-387-40065-5; [`docs/math_specs/engine_opt.md`](../../../../docs/math_specs/engine_opt.md).
///
/// # Stability
/// Solves each equality-constrained KKT subproblem via `engine_linalg::lu_factor_in_place` and
/// `lu_solve_factored`, falling back to symmetric primal-dual Tikhonov regularization (`+reg` on
/// primal diagonal entries and `-reg` on dual diagonal entries) on singular KKT subproblems.
///
/// # Domain of Validity
/// Requires symmetric positive semidefinite Hessian $Q \in \mathbb{R}^{n \times n}$ ($n \ge 1$)
/// and finite linear constraint data.
#[derive(Debug, Clone, PartialEq)]
pub struct QuadraticProgram {
    /// Symmetric positive semidefinite Hessian matrix $Q \in \mathbb{R}^{n \times n}$.
    pub q: DenseMatrix<f64>,
    /// Linear cost vector $c \in \mathbb{R}^n$.
    pub c: DenseVector<f64>,
    /// Equality constraint matrix $A_{\text{eq}} \in \mathbb{R}^{m_{\text{eq}} \times n}$.
    pub a_eq: DenseMatrix<f64>,
    /// Equality right-hand side $b_{\text{eq}} \in \mathbb{R}^{m_{\text{eq}}}$.
    pub b_eq: DenseVector<f64>,
    /// Inequality constraint matrix $A_{\text{ineq}} \in \mathbb{R}^{m_{\text{ineq}} \times n}$.
    pub a_ineq: DenseMatrix<f64>,
    /// Inequality right-hand side $b_{\text{ineq}} \in \mathbb{R}^{m_{\text{ineq}}}$.
    pub b_ineq: DenseVector<f64>,
}

impl QuadraticProgram {
    /// Constructs a general convex quadratic program with equality and inequality constraints.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(
        q: DenseMatrix<f64>,
        c: DenseVector<f64>,
        a_eq: DenseMatrix<f64>,
        b_eq: DenseVector<f64>,
        a_ineq: DenseMatrix<f64>,
        b_ineq: DenseVector<f64>,
    ) -> Result<Self, OptError> {
        validate_qp_inputs(&q, &c, &a_eq, &b_eq, &a_ineq, &b_ineq)?;
        Ok(Self {
            q,
            c,
            a_eq,
            b_eq,
            a_ineq,
            b_ineq,
        })
    }

    /// Constructs a quadratic program with only linear inequality constraints $A_{\text{ineq}} x \le b_{\text{ineq}}$.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn inequality_constrained(
        q: DenseMatrix<f64>,
        c: DenseVector<f64>,
        a_ineq: DenseMatrix<f64>,
        b_ineq: DenseVector<f64>,
    ) -> Result<Self, OptError> {
        let n = c.len();
        Self::new(
            q,
            c,
            DenseMatrix::zeros(0, n),
            DenseVector::zeros(0),
            a_ineq,
            b_ineq,
        )
    }

    /// Returns a borrowed [`QpRef`] view of this quadratic program.
    #[must_use]
    #[verified_engine::verified]
    pub fn as_ref(&self) -> QpRef<'_> {
        QpRef {
            q: &self.q,
            c: &self.c,
            a_eq: &self.a_eq,
            b_eq: &self.b_eq,
            a_ineq: &self.a_ineq,
            b_ineq: &self.b_ineq,
        }
    }

    /// Solves the convex QP in-place using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace(
        &self,
        x0: &DenseVector<f64>,
        config: &QpConfig,
        ws: &mut QpWorkspace,
        x_out: &mut DenseVector<f64>,
        eq_mult_out: &mut DenseVector<f64>,
        ineq_mult_out: &mut DenseVector<f64>,
    ) -> Result<QpStats, OptError> {
        self.as_ref()
            .solve_with_workspace(x0, config, ws, x_out, eq_mult_out, ineq_mult_out)
    }

    /// Convenience wrapper allocating a [`QpWorkspace`] and returning an owned [`QpSolution`].
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve(&self, config: &QpConfig) -> Result<QpSolution, OptError> {
        let n = self.c.len();
        let m_eq = self.b_eq.len();
        let m_ineq = self.b_ineq.len();
        let mut ws = QpWorkspace::new(n, m_eq, m_ineq);
        let x0 = DenseVector::zeros(n);
        let mut x = DenseVector::zeros(n);
        let mut eq_mult = DenseVector::zeros(m_eq);
        let mut ineq_mult = DenseVector::zeros(m_ineq);
        let stats =
            self.solve_with_workspace(&x0, config, &mut ws, &mut x, &mut eq_mult, &mut ineq_mult)?;
        Ok(QpSolution {
            status: stats.status,
            x,
            objective: stats.objective,
            equality_multipliers: eq_mult,
            inequality_multipliers: ineq_mult,
            active_inequalities: ws.working_set,
            iterations: stats.iterations,
        })
    }
}

impl QpRef<'_> {
    #[verified_engine::verified]
    fn init_working_set(self, x_out: &DenseVector<f64>, ws: &mut QpWorkspace, tol: f64) {
        let n = self.c.len();
        ws.working_set.clear();
        ws.is_active.fill(false);
        let mut basis_len = 0_usize;
        for r in 0..self.b_eq.len() {
            let _ = try_append_independent_row(self.a_eq, r, n, &mut basis_len, ws);
        }
        for r in 0..self.b_ineq.len() {
            if basis_len >= n {
                break;
            }
            let mut lhs = 0.0;
            for j in 0..n {
                lhs += self.a_ineq[(r, j)] * x_out[j];
            }
            if (self.b_ineq[r] - lhs).abs() <= 10.0 * tol
                && try_append_independent_row(self.a_ineq, r, n, &mut basis_len, ws)
            {
                ws.working_set.push(r);
                ws.is_active[r] = true;
            }
        }
    }

    #[verified_engine::verified]
    fn handle_zero_step(
        self,
        config: &QpConfig,
        ws: &mut QpWorkspace,
        x_out: &DenseVector<f64>,
        eq_mult_out: &DenseVector<f64>,
        ineq_mult_out: &mut DenseVector<f64>,
    ) -> Option<QpStatus> {
        let mut min_mu = -config.tolerance;
        let mut drop_pos: Option<usize> = None;
        for (pos, &ineq_idx) in ws.working_set.iter().enumerate() {
            if ineq_mult_out[ineq_idx] < min_mu {
                min_mu = ineq_mult_out[ineq_idx];
                drop_pos = Some(pos);
            }
        }
        if let Some(pos) = drop_pos {
            let removed = ws.working_set.remove(pos);
            ws.is_active[removed] = false;
            ineq_mult_out[removed] = 0.0;
            return None;
        }
        for mu in ineq_mult_out.iter_mut() {
            if *mu < 0.0 && *mu >= -10.0 * config.tolerance {
                *mu = 0.0;
            }
        }
        Some(
            if verify_kkt_residuals(self, x_out, eq_mult_out, ineq_mult_out, config.tolerance) {
                QpStatus::Optimal
            } else {
                QpStatus::MaxIterationsReached
            },
        )
    }

    #[verified_engine::verified]
    fn step_active_set_iteration(
        self,
        config: &QpConfig,
        q_inf: f64,
        ws: &mut QpWorkspace,
        x_out: &mut DenseVector<f64>,
        eq_mult_out: &mut DenseVector<f64>,
        ineq_mult_out: &mut DenseVector<f64>,
    ) -> Option<QpStatus> {
        let n = self.c.len();
        solve_active_kkt(self, x_out, ws, eq_mult_out, ineq_mult_out);
        let p_inf = ws.step_p.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if !p_inf.is_finite() {
            return Some(QpStatus::MaxIterationsReached);
        }
        if p_inf <= config.tolerance {
            return self.handle_zero_step(config, ws, x_out, eq_mult_out, ineq_mult_out);
        }
        let (p_q_p, g_dot_p) = step_curvature_and_slope(self, x_out, &ws.step_p);
        let zero_curv = p_q_p <= 1e-14 * q_inf * p_inf * p_inf;
        let (alpha, blocking) =
            compute_blocking_step(self, x_out, ws, config.tolerance, !zero_curv);
        if zero_curv && blocking.is_none() {
            return Some(if g_dot_p < -config.tolerance * p_inf {
                QpStatus::Unbounded
            } else {
                QpStatus::MaxIterationsReached
            });
        }
        for j in 0..n {
            x_out[j] += alpha * ws.step_p[j];
        }
        if let Some(block_idx) = blocking {
            ws.working_set.push(block_idx);
            ws.is_active[block_idx] = true;
        }
        None
    }

    /// Solves the borrowed convex QP in-place using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace(
        self,
        x0: &DenseVector<f64>,
        config: &QpConfig,
        ws: &mut QpWorkspace,
        x_out: &mut DenseVector<f64>,
        eq_mult_out: &mut DenseVector<f64>,
        ineq_mult_out: &mut DenseVector<f64>,
    ) -> Result<QpStats, OptError> {
        let n = self.c.len();
        let m_eq = self.b_eq.len();
        let m_ineq = self.b_ineq.len();
        if x0.len() != n
            || x_out.len() != n
            || eq_mult_out.len() != m_eq
            || ineq_mult_out.len() != m_ineq
            || ws.max_vars != n
            || ws.max_eq != m_eq
            || ws.max_ineq != m_ineq
        {
            return Err(OptError::InvalidDimension);
        }
        if !config.tolerance.is_finite()
            || config.tolerance <= 0.0
            || !x0.iter().all(|v| v.is_finite())
        {
            return Err(OptError::InvalidParameter);
        }
        x_out.copy_from(x0);
        eq_mult_out.fill(0.0);
        ineq_mult_out.fill(0.0);
        if !is_feasible_point(self, x_out, config.tolerance)
            && !find_feasible_start_zero_alloc(self, ws, x_out, config.tolerance)?
        {
            return Ok(QpStats {
                status: QpStatus::Infeasible,
                objective: f64::NAN,
                iterations: 0,
            });
        }
        self.init_working_set(x_out, ws, config.tolerance);
        let q_inf = matrix_inf_norm(self.q);
        for iter in 0..config.max_iterations {
            if let Some(status) =
                self.step_active_set_iteration(config, q_inf, ws, x_out, eq_mult_out, ineq_mult_out)
            {
                let objective = if status == QpStatus::Unbounded {
                    f64::NEG_INFINITY
                } else {
                    evaluate_qp_objective(self, x_out)
                };
                return Ok(QpStats {
                    status,
                    objective,
                    iterations: iter + 1,
                });
            }
        }
        Ok(QpStats {
            status: QpStatus::MaxIterationsReached,
            objective: evaluate_qp_objective(self, x_out),
            iterations: config.max_iterations,
        })
    }
}
