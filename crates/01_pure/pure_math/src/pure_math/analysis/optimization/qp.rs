//! Primal active-set convex quadratic programming (`QP`) solver with preallocated KKT workspace,
//! Phase I linear feasibility initialization, and exact KKT Lagrange multipliers.

use super::OptimizationError;
use super::lp::{LpConstraintSense, SimplexWorkspace};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

#[path = "qp_kkt.rs"]
mod qp_kkt;
#[path = "qp_validation.rs"]
mod qp_validation;
use qp_kkt::{
    compute_blocking_step, evaluate_qp_objective, solve_active_kkt, step_curvature_and_slope,
    try_append_independent_row,
};
use qp_validation::{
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
    pub x: DVector<f64>,
    /// Optimal objective value $\frac{1}{2} {x^*}^\top Q x^* + c^\top x^*$.
    pub objective: f64,
    /// Equality Lagrange multipliers $\nu^* \in \mathbb{R}^{m_{\text{eq}}}$.
    pub equality_multipliers: DVector<f64>,
    /// Inequality KKT multipliers $\mu^* \ge 0 \in \mathbb{R}^{m_{\text{ineq}}}$.
    pub inequality_multipliers: DVector<f64>,
    /// Indices of active inequality constraints at $x^*$.
    pub active_inequalities: Vec<usize>,
    /// Number of active-set iterations executed.
    pub iterations: usize,
}

/// Reusable preallocated workspace for zero-allocation active-set [`QuadraticProgram`] solves.
#[derive(Debug, Clone)]
pub struct QpWorkspace {
    pub(super) kkt_mat: DMatrix<f64>,
    pub(super) kkt_rhs: DVector<f64>,
    pub(super) kkt_sol: DVector<f64>,
    pub(super) step_p: DVector<f64>,
    pub(super) working_set: Vec<usize>,
    pub(super) is_active: Vec<bool>,
    pub(super) lp_ws: SimplexWorkspace,
    pub(super) lp_c: DVector<f64>,
    pub(super) lp_a: DMatrix<f64>,
    pub(super) lp_b: DVector<f64>,
    pub(super) lp_senses: Vec<LpConstraintSense>,
    pub(super) lp_x: DVector<f64>,
    pub(super) lp_shadow: DVector<f64>,
    pub(super) max_vars: usize,
    pub(super) max_eq: usize,
    pub(super) max_ineq: usize,
}

impl QpWorkspace {
    /// Preallocates KKT and Phase-I feasibility buffers for up to `max_vars` variables,
    /// `max_eq` equality constraints, and `max_ineq` inequality constraints.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(max_vars: usize, max_eq: usize, max_ineq: usize) -> Self {
        let max_kkt = max_vars + max_eq + max_ineq;
        let max_m = max_eq + max_ineq;
        let split_n = 2 * max_vars.max(1);
        Self {
            kkt_mat: DMatrix::zeros(max_kkt, max_kkt),
            kkt_rhs: DVector::zeros(max_kkt),
            kkt_sol: DVector::zeros(max_kkt),
            step_p: DVector::zeros(max_vars),
            working_set: Vec::with_capacity(max_ineq),
            is_active: vec![false; max_ineq],
            lp_ws: SimplexWorkspace::new(split_n, max_m, 0),
            lp_c: DVector::zeros(split_n),
            lp_a: DMatrix::zeros(max_m, split_n),
            lp_b: DVector::zeros(max_m),
            lp_senses: vec![LpConstraintSense::LessEqual; max_m],
            lp_x: DVector::zeros(split_n),
            lp_shadow: DVector::zeros(max_m),
            max_vars,
            max_eq,
            max_ineq,
        }
    }

    /// Returns the active inequality indices at termination.
    #[verified_engine::verified]
    pub fn active_inequalities(&self) -> &[usize] {
        &self.working_set
    }
}

/// Convex quadratic program solved via primal active-set KKT elimination:
///
/// $$
/// \min_{\mathbf{x} \in \mathbb{R}^n} \frac{1}{2}\mathbf{x}^\top Q \mathbf{x} + \mathbf{c}^\top \mathbf{x} \quad \text{s.t.} \quad A_{\text{eq}}\mathbf{x} = \mathbf{b}_{\text{eq}}, \;\; A_{\text{ineq}}\mathbf{x} \le \mathbf{b}_{\text{ineq}}
/// $$
///
/// Reference: Nocedal & Wright (2006), *Numerical Optimization* (2nd ed.), Ch. 16, Algorithm 16.3,
/// DOI: 10.1007/978-0-387-40065-5; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Solves each equality-constrained KKT subproblem via partial-pivoted Gaussian elimination with
/// Tikhonov dual regularization on rank-deficient active sets, preserving feasibility monotonically
/// and executing zero heap allocations inside [`QuadraticProgram::solve_with_workspace`].
///
/// # Domain of Validity
/// Requires symmetric positive semidefinite (or positive definite on constraint nullspaces) Hessian
/// $Q \in \mathbb{R}^{n \times n}$ ($n \ge 1$) and finite linear constraint data.
///
/// # Examples
///
/// ```
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::math_scalars::{DenseMatrix, DenseVector};
/// use math_explorer::pure_math::analysis::optimization::{QpConfig, QpStatus, QuadraticProgram};
///
/// let q = DenseMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]);
/// let c = DenseVector::from_vec(vec![-2.0, -5.0]);
/// let a_ineq = DenseMatrix::from_row_slice(1, 2, &[1.0, 1.0]);
/// let b_ineq = DenseVector::from_vec(vec![2.0]);
/// let qp = QuadraticProgram::inequality_constrained(q, c, a_ineq, b_ineq).unwrap();
/// let sol = qp.solve(&QpConfig::default()).unwrap();
/// assert_eq!(sol.status, QpStatus::Optimal);
/// assert!((sol.x[0] - 0.25).abs() < 1e-7);
/// assert!((sol.x[1] - 1.75).abs() < 1e-7);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct QuadraticProgram {
    /// Symmetric positive semidefinite Hessian matrix $Q \in \mathbb{R}^{n \times n}$.
    pub q: DMatrix<f64>,
    /// Linear cost vector $c \in \mathbb{R}^n$.
    pub c: DVector<f64>,
    /// Equality constraint matrix $A_{\text{eq}} \in \mathbb{R}^{m_{\text{eq}} \times n}$.
    pub a_eq: DMatrix<f64>,
    /// Equality right-hand side $b_{\text{eq}} \in \mathbb{R}^{m_{\text{eq}}}$.
    pub b_eq: DVector<f64>,
    /// Inequality constraint matrix $A_{\text{ineq}} \in \mathbb{R}^{m_{\text{ineq}} \times n}$.
    pub a_ineq: DMatrix<f64>,
    /// Inequality right-hand side $b_{\text{ineq}} \in \mathbb{R}^{m_{\text{ineq}}}$.
    pub b_ineq: DVector<f64>,
}

impl QuadraticProgram {
    /// Constructs a general convex quadratic program with equality and inequality constraints.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(
        q: DMatrix<f64>,
        c: DVector<f64>,
        a_eq: DMatrix<f64>,
        b_eq: DVector<f64>,
        a_ineq: DMatrix<f64>,
        b_ineq: DVector<f64>,
    ) -> Result<Self, OptimizationError> {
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
        q: DMatrix<f64>,
        c: DVector<f64>,
        a_ineq: DMatrix<f64>,
        b_ineq: DVector<f64>,
    ) -> Result<Self, OptimizationError> {
        let n = c.len();
        Self::new(
            q,
            c,
            DMatrix::zeros(0, n),
            DVector::zeros(0),
            a_ineq,
            b_ineq,
        )
    }

    #[verified_engine::verified]
    fn init_working_set(&self, x_out: &DVector<f64>, ws: &mut QpWorkspace, tol: f64) {
        let n = self.c.len();
        ws.working_set.clear();
        ws.is_active.fill(false);
        let mut basis_len = 0_usize;
        for r in 0..self.b_eq.len() {
            let _ = try_append_independent_row(&self.a_eq, r, n, &mut basis_len, ws);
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
                && try_append_independent_row(&self.a_ineq, r, n, &mut basis_len, ws)
            {
                ws.working_set.push(r);
                ws.is_active[r] = true;
            }
        }
    }

    #[verified_engine::verified]
    fn step_active_set_iteration(
        &self,
        config: &QpConfig,
        q_inf: f64,
        ws: &mut QpWorkspace,
        x_out: &mut DVector<f64>,
        eq_mult_out: &mut DVector<f64>,
        ineq_mult_out: &mut DVector<f64>,
    ) -> Option<QpStatus> {
        let n = self.c.len();
        solve_active_kkt(self, x_out, ws, eq_mult_out, ineq_mult_out);
        let p_inf = ws.step_p.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if !p_inf.is_finite() {
            return Some(QpStatus::MaxIterationsReached);
        }
        if p_inf <= config.tolerance {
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
            return Some(
                if verify_kkt_residuals(self, x_out, eq_mult_out, ineq_mult_out, config.tolerance) {
                    QpStatus::Optimal
                } else {
                    QpStatus::MaxIterationsReached
                },
            );
        }
        let (p_q_p, g_dot_p) = step_curvature_and_slope(self, x_out, &ws.step_p);
        let zero_curv = p_q_p <= 1e-14 * q_inf * p_inf * p_inf;
        let (alpha, blocking) =
            compute_blocking_step(self, x_out, ws, config.tolerance, !zero_curv);
        if zero_curv && blocking.is_none() {
            if g_dot_p < -config.tolerance * p_inf {
                return Some(QpStatus::Unbounded);
            }
            return Some(QpStatus::MaxIterationsReached);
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

    /// Solves the convex QP in-place using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace(
        &self,
        x0: &DVector<f64>,
        config: &QpConfig,
        ws: &mut QpWorkspace,
        x_out: &mut DVector<f64>,
        eq_mult_out: &mut DVector<f64>,
        ineq_mult_out: &mut DVector<f64>,
    ) -> Result<QpStats, OptimizationError> {
        let n = self.c.len();
        let m_eq = self.b_eq.len();
        let m_ineq = self.b_ineq.len();
        if x0.len() != n
            || x_out.len() != n
            || eq_mult_out.len() != m_eq
            || ineq_mult_out.len() != m_ineq
        {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: x0.len(),
            });
        }
        if ws.max_vars != n || ws.max_eq != m_eq || ws.max_ineq != m_ineq {
            return Err(OptimizationError::DimensionMismatch {
                expected: n + m_eq + m_ineq,
                actual: ws.max_vars + ws.max_eq + ws.max_ineq,
            });
        }
        if !config.tolerance.is_finite()
            || config.tolerance <= 0.0
            || !x0.iter().all(|v| v.is_finite())
        {
            return Err(OptimizationError::InvalidInput {
                reason: "QP initial point and tolerance must be finite with tolerance > 0"
                    .to_owned(),
            });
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
        let q_inf = matrix_inf_norm(&self.q);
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

    /// Convenience wrapper allocating a [`QpWorkspace`] and returning an owned [`QpSolution`].
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve(&self, config: &QpConfig) -> Result<QpSolution, OptimizationError> {
        let n = self.c.len();
        let m_eq = self.b_eq.len();
        let m_ineq = self.b_ineq.len();
        let mut ws = QpWorkspace::new(n, m_eq, m_ineq);
        let x0 = DVector::zeros(n);
        let mut x = DVector::zeros(n);
        let mut eq_mult = DVector::zeros(m_eq);
        let mut ineq_mult = DVector::zeros(m_ineq);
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

// [cite:pure_math]
