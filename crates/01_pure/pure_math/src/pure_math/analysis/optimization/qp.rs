//! Primal active-set convex quadratic programming (`QP`) solver with preallocated KKT workspace,
//! Phase I linear feasibility initialization, and KKT multipliers.
//!
//! Delegates all active-set KKT linear solves (`engine_linalg` LU) and feasibility phases to
//! [`engine_opt::QuadraticProgram`].
// [cite:engine_opt]

use super::{OptimizationError, map_opt_error};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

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

impl From<engine_opt::QpStatus> for QpStatus {
    #[inline]
    fn from(s: engine_opt::QpStatus) -> Self {
        match s {
            engine_opt::QpStatus::Optimal => Self::Optimal,
            engine_opt::QpStatus::Infeasible => Self::Infeasible,
            engine_opt::QpStatus::Unbounded => Self::Unbounded,
            engine_opt::QpStatus::MaxIterationsReached => Self::MaxIterationsReached,
        }
    }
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
        let d = engine_opt::QpConfig::default();
        Self {
            max_iterations: d.max_iterations,
            tolerance: d.tolerance,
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
    inner: engine_opt::QpWorkspace,
}

impl QpWorkspace {
    /// Allocates KKT and Phase-I feasibility buffers for up to `max_vars` variables, `max_eq`
    /// equality constraints, and `max_ineq` inequality constraints.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(max_vars: usize, max_eq: usize, max_ineq: usize) -> Self {
        Self {
            inner: engine_opt::QpWorkspace::new(max_vars, max_eq, max_ineq),
        }
    }

    /// Returns the active inequality indices at termination.
    #[must_use]
    #[verified_engine::verified]
    pub fn active_inequalities(&self) -> &[usize] {
        self.inner.active_inequalities()
    }
}

/// Convex quadratic program solved via primal active-set KKT LU elimination.
///
/// Reference: Nocedal & Wright (2006), *Numerical Optimization* (2nd ed.), Ch. 16, Algorithm 16.3,
/// DOI: 10.1007/978-0-387-40065-5; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Delegates to [`engine_opt::QuadraticProgram`], solving each equality-constrained KKT subproblem
/// via `engine_linalg::{lu_factor_in_place, lu_solve_factored}`.
///
/// # Domain of Validity
/// Requires symmetric positive semidefinite Hessian $Q \in \mathbb{R}^{n \times n}$ ($n \ge 1$)
/// and finite linear constraint data.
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
        let eng = engine_opt::QuadraticProgram::new(q, c, a_eq, b_eq, a_ineq, b_ineq)
            .map_err(map_opt_error)?;
        Ok(Self {
            q: eng.q,
            c: eng.c,
            a_eq: eng.a_eq,
            b_eq: eng.b_eq,
            a_ineq: eng.a_ineq,
            b_ineq: eng.b_ineq,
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
        let eng = engine_opt::QuadraticProgram::inequality_constrained(q, c, a_ineq, b_ineq)
            .map_err(map_opt_error)?;
        Ok(Self {
            q: eng.q,
            c: eng.c,
            a_eq: eng.a_eq,
            b_eq: eng.b_eq,
            a_ineq: eng.a_ineq,
            b_ineq: eng.b_ineq,
        })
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
        let qp_ref = engine_opt::QpRef {
            q: &self.q,
            c: &self.c,
            a_eq: &self.a_eq,
            b_eq: &self.b_eq,
            a_ineq: &self.a_ineq,
            b_ineq: &self.b_ineq,
        };
        let eng_cfg = engine_opt::QpConfig {
            max_iterations: config.max_iterations,
            tolerance: config.tolerance,
        };
        let stats = qp_ref
            .solve_with_workspace(
                x0,
                &eng_cfg,
                &mut ws.inner,
                x_out,
                eq_mult_out,
                ineq_mult_out,
            )
            .map_err(map_opt_error)?;
        Ok(QpStats {
            status: QpStatus::from(stats.status),
            objective: stats.objective,
            iterations: stats.iterations,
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
            active_inequalities: ws.inner.take_active_inequalities(),
            iterations: stats.iterations,
        })
    }
}
