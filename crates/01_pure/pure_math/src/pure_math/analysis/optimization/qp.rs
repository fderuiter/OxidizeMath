//! Primal active-set convex quadratic programming (`QP`) solver with preallocated KKT workspace,
//! Phase I linear feasibility initialization, and exact KKT Lagrange multipliers.

use super::OptimizationError;
use super::lp::{
    LinearProgram, LpConstraintSense, LpStatus, SimplexConfig, SimplexSolver, SimplexWorkspace,
};
use nalgebra::{DMatrix, DVector};

#[path = "qp_kkt.rs"]
mod qp_kkt;
use qp_kkt::{compute_blocking_step, evaluate_qp_objective, solve_active_kkt};

/// Termination status of [`QuadraticProgram::solve_with_workspace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QpStatus {
    /// KKT primal/dual optimal point found.
    Optimal,
    /// Linear equality/inequality constraints are mutually inconsistent.
    Infeasible,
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
/// use math_explorer::nalgebra::{DMatrix, DVector};
/// use math_explorer::pure_math::analysis::optimization::{QpConfig, QpStatus, QuadraticProgram};
///
/// let q = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]);
/// let c = DVector::from_vec(vec![-2.0, -5.0]);
/// let a_ineq = DMatrix::from_row_slice(1, 2, &[1.0, 1.0]);
/// let b_ineq = DVector::from_vec(vec![2.0]);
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
    #[verified_engine::verified]
    pub fn new(
        q: DMatrix<f64>,
        c: DVector<f64>,
        a_eq: DMatrix<f64>,
        b_eq: DVector<f64>,
        a_ineq: DMatrix<f64>,
        b_ineq: DVector<f64>,
    ) -> Result<Self, OptimizationError> {
        let n = c.len();
        if q.nrows() != n || q.ncols() != n {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: if q.nrows() != n { q.nrows() } else { q.ncols() },
            });
        }
        if (!b_eq.is_empty() && a_eq.ncols() != n) || a_eq.nrows() != b_eq.len() {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: a_eq.ncols(),
            });
        }
        if (!b_ineq.is_empty() && a_ineq.ncols() != n) || a_ineq.nrows() != b_ineq.len() {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: a_ineq.ncols(),
            });
        }
        if n == 0
            || !q.iter().all(|v| v.is_finite())
            || !c.iter().all(|v| v.is_finite())
            || !a_eq.iter().all(|v| v.is_finite())
            || !b_eq.iter().all(|v| v.is_finite())
            || !a_ineq.iter().all(|v| v.is_finite())
            || !b_ineq.iter().all(|v| v.is_finite())
        {
            return Err(OptimizationError::InvalidInput {
                reason: "QP matrices and vectors must be non-empty and finite".to_owned(),
            });
        }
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
    fn is_feasible_point(&self, x: &DVector<f64>, tol: f64) -> bool {
        let n = self.c.len();
        for r in 0..self.b_eq.len() {
            let mut s = -self.b_eq[r];
            for j in 0..n {
                s += self.a_eq[(r, j)] * x[j];
            }
            if s.abs() > 100.0 * tol {
                return false;
            }
        }
        for r in 0..self.b_ineq.len() {
            let mut s = -self.b_ineq[r];
            for j in 0..n {
                s += self.a_ineq[(r, j)] * x[j];
            }
            if s > 100.0 * tol {
                return false;
            }
        }
        true
    }

    #[verified_engine::verified]
    fn find_feasible_start_zero_alloc(
        &self,
        ws: &mut QpWorkspace,
        x_out: &mut DVector<f64>,
        tol: f64,
    ) -> Result<bool, OptimizationError> {
        let n = self.c.len();
        let m_eq = self.b_eq.len();
        let m_ineq = self.b_ineq.len();
        let m_tot = m_eq + m_ineq;
        if m_tot == 0 {
            return Ok(true);
        }
        ws.lp_c.fill(1e-6);
        ws.lp_a.fill(0.0);
        for r in 0..m_eq {
            for j in 0..n {
                ws.lp_a[(r, j)] = self.a_eq[(r, j)];
                ws.lp_a[(r, n + j)] = -self.a_eq[(r, j)];
            }
            ws.lp_b[r] = self.b_eq[r];
            ws.lp_senses[r] = LpConstraintSense::Equal;
        }
        for r in 0..m_ineq {
            let row = m_eq + r;
            for j in 0..n {
                ws.lp_a[(row, j)] = self.a_ineq[(r, j)];
                ws.lp_a[(row, n + j)] = -self.a_ineq[(r, j)];
            }
            ws.lp_b[row] = self.b_ineq[r];
            ws.lp_senses[row] = LpConstraintSense::LessEqual;
        }
        let lp_ref = LinearProgram {
            c: std::mem::take(&mut ws.lp_c),
            a: std::mem::take(&mut ws.lp_a),
            b: std::mem::take(&mut ws.lp_b),
            senses: std::mem::take(&mut ws.lp_senses),
        };
        let solver = SimplexSolver::new(SimplexConfig {
            max_iterations: 2_000,
            tolerance: tol.min(1e-9),
        });
        let res =
            solver.solve_with_workspace(&lp_ref, &mut ws.lp_ws, &mut ws.lp_x, &mut ws.lp_shadow);
        ws.lp_c = lp_ref.c;
        ws.lp_a = lp_ref.a;
        ws.lp_b = lp_ref.b;
        ws.lp_senses = lp_ref.senses;
        let stats = res?;
        if stats.status == LpStatus::Infeasible {
            return Ok(false);
        }
        for j in 0..n {
            x_out[j] = ws.lp_x[j] - ws.lp_x[n + j];
        }
        Ok(true)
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
        if !self.is_feasible_point(x_out, config.tolerance)
            && !self.find_feasible_start_zero_alloc(ws, x_out, config.tolerance)?
        {
            return Ok(QpStats {
                status: QpStatus::Infeasible,
                objective: f64::NAN,
                iterations: 0,
            });
        }

        ws.working_set.clear();
        ws.is_active.fill(false);
        for r in 0..m_ineq {
            let mut lhs = 0.0;
            for j in 0..n {
                lhs += self.a_ineq[(r, j)] * x_out[j];
            }
            if (self.b_ineq[r] - lhs).abs() <= 10.0 * config.tolerance {
                ws.working_set.push(r);
                ws.is_active[r] = true;
            }
        }

        for iter in 0..config.max_iterations {
            solve_active_kkt(self, x_out, ws, eq_mult_out, ineq_mult_out);
            let mut p_inf = 0.0_f64;
            for j in 0..n {
                p_inf = p_inf.max(ws.step_p[j].abs());
            }
            if p_inf <= config.tolerance {
                let mut min_mu = -config.tolerance;
                let mut drop_pos: Option<usize> = None;
                for (pos, &ineq_idx) in ws.working_set.iter().enumerate() {
                    let mu = ineq_mult_out[ineq_idx];
                    if mu < min_mu {
                        min_mu = mu;
                        drop_pos = Some(pos);
                    }
                }
                if let Some(pos) = drop_pos {
                    let removed = ws.working_set.remove(pos);
                    ws.is_active[removed] = false;
                    ineq_mult_out[removed] = 0.0;
                } else {
                    for mu in ineq_mult_out.iter_mut() {
                        if *mu < 0.0 && *mu >= -10.0 * config.tolerance {
                            *mu = 0.0;
                        }
                    }
                    return Ok(QpStats {
                        status: QpStatus::Optimal,
                        objective: evaluate_qp_objective(self, x_out),
                        iterations: iter + 1,
                    });
                }
            } else {
                let (alpha, blocking) = compute_blocking_step(self, x_out, ws, config.tolerance);
                for j in 0..n {
                    x_out[j] += alpha * ws.step_p[j];
                }
                if let Some(block_idx) = blocking {
                    ws.working_set.push(block_idx);
                    ws.is_active[block_idx] = true;
                }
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
