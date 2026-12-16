//! Two-phase Simplex linear programming solver with Bland's anti-cycling rule,
//! dual shadow prices, active constraint identification, and preallocated workspaces.
//!
//! Delegates all Simplex tableau and pivot computations to [`engine_opt::SimplexSolver`].
// [cite:engine_opt]

use super::{OptimizationError, map_opt_error};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Relational sense of an individual linear constraint row $a_i^\top x \;\bowtie\; b_i$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpConstraintSense {
    /// Upper-bound inequality $a_i^\top x \le b_i$.
    LessEqual,
    /// Exact linear equality $a_i^\top x = b_i$.
    Equal,
    /// Lower-bound inequality $a_i^\top x \ge b_i$.
    GreaterEqual,
}

impl LpConstraintSense {
    #[inline]
    const fn to_engine(self) -> engine_opt::LpConstraintSense {
        match self {
            Self::LessEqual => engine_opt::LpConstraintSense::LessEqual,
            Self::Equal => engine_opt::LpConstraintSense::Equal,
            Self::GreaterEqual => engine_opt::LpConstraintSense::GreaterEqual,
        }
    }
}

/// Explicit termination status of a two-phase Simplex solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpStatus {
    /// Primal and dual optimal vertex found.
    Optimal,
    /// Polyhedron $\{x \ge 0 : A x \bowtie b\}$ is empty (Phase I optimum $> \tau$).
    Infeasible,
    /// Objective decreases without bound along an extreme ray.
    Unbounded,
}

impl From<engine_opt::LpStatus> for LpStatus {
    #[inline]
    fn from(s: engine_opt::LpStatus) -> Self {
        match s {
            engine_opt::LpStatus::Optimal => Self::Optimal,
            engine_opt::LpStatus::Infeasible => Self::Infeasible,
            engine_opt::LpStatus::Unbounded => Self::Unbounded,
        }
    }
}

/// Recorded Simplex vertex/basis transition for visualization and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LpPivotStep {
    /// Cumulative pivot count.
    pub iteration: usize,
    /// Phase identifier (`1` or `2`).
    pub phase: u8,
    /// Entering variable column index (`usize::MAX` for initial vertex snapshot).
    pub entering_col: usize,
    /// Leaving basis row index (`usize::MAX` for initial vertex snapshot).
    pub leaving_row: usize,
    /// First two primal coordinates `(x_0, x_1)` at this basic feasible solution.
    pub vertex_2d: [f64; 2],
    /// Objective value $c^\top x$ at this vertex.
    pub objective: f64,
}

impl From<engine_opt::LpPivotStep> for LpPivotStep {
    #[inline]
    fn from(s: engine_opt::LpPivotStep) -> Self {
        Self {
            iteration: s.iteration,
            phase: s.phase,
            entering_col: s.entering_col,
            leaving_row: s.leaving_row,
            vertex_2d: s.vertex_2d,
            objective: s.objective,
        }
    }
}

/// Configuration for [`SimplexSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimplexConfig {
    /// Maximum cumulative Phase I + Phase II pivots.
    pub max_iterations: usize,
    /// Optimality, feasibility, and pivot magnitude tolerance $\tau > 0$.
    pub tolerance: f64,
}

impl Default for SimplexConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        let d = engine_opt::SimplexConfig::default();
        Self {
            max_iterations: d.max_iterations,
            tolerance: d.tolerance,
        }
    }
}

/// Copy summary returned by zero-allocation [`SimplexSolver::solve_with_workspace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LpStats {
    /// Termination status (`Optimal`, `Infeasible`, or `Unbounded`).
    pub status: LpStatus,
    /// Optimal objective value $c^\top x^*$ (`f64::NAN` if infeasible, `f64::NEG_INFINITY` if unbounded).
    pub objective: f64,
    /// Total Phase I + Phase II Simplex pivots executed.
    pub iterations: usize,
    /// Number of Phase II vertex snapshots recorded in `workspace.pivot_history()`.
    pub recorded_pivots: usize,
}

/// Owned solution returned by [`SimplexSolver::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct LpSolution {
    /// Termination status (`Optimal`, `Infeasible`, or `Unbounded`).
    pub status: LpStatus,
    /// Primal minimizer $x^* \in \mathbb{R}^n_{\ge 0}$.
    pub x: DVector<f64>,
    /// Optimal objective value $c^\top x^*$.
    pub objective: f64,
    /// Dual shadow prices $y^* \in \mathbb{R}^m$ corresponding to $\partial (c^\top x^*) / \partial b_i$.
    pub shadow_prices: DVector<f64>,
    /// Indices of constraints active ($|a_i^\top x^* - b_i| \le \tau$) at $x^*$.
    pub active_constraints: Vec<usize>,
    /// Phase II vertex trajectory visited by the Simplex method.
    pub pivot_path: Vec<LpPivotStep>,
    /// Total Phase I + Phase II Simplex pivots executed.
    pub iterations: usize,
}

/// Linear program $\min_{x \ge 0} c^\top x$ subject to $A x \bowtie b$.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearProgram {
    /// Objective cost vector $c \in \mathbb{R}^n$.
    pub c: DVector<f64>,
    /// Constraint matrix $A \in \mathbb{R}^{m \times n}$.
    pub a: DMatrix<f64>,
    /// Right-hand-side vector $b \in \mathbb{R}^m$.
    pub b: DVector<f64>,
    /// Relational sense of each constraint row.
    pub senses: Vec<LpConstraintSense>,
}

impl LinearProgram {
    /// Constructs a standard-form linear program $\min_{x \ge 0} c^\top x$ subject to $A x \le b$.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn standard_le(
        c: DVector<f64>,
        a: DMatrix<f64>,
        b: DVector<f64>,
    ) -> Result<Self, OptimizationError> {
        let senses = vec![LpConstraintSense::LessEqual; b.len()];
        Self::new(c, a, b, senses)
    }

    /// Constructs a general linear program $\min_{x \ge 0} c^\top x$ subject to $A x \bowtie b$.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(
        c: DVector<f64>,
        a: DMatrix<f64>,
        b: DVector<f64>,
        senses: Vec<LpConstraintSense>,
    ) -> Result<Self, OptimizationError> {
        let eng_senses: Vec<engine_opt::LpConstraintSense> =
            senses.iter().map(|s| s.to_engine()).collect();
        let validated =
            engine_opt::LinearProgram::new(c, a, b, eng_senses).map_err(map_opt_error)?;
        Ok(Self {
            c: validated.c,
            a: validated.a,
            b: validated.b,
            senses,
        })
    }
}

/// Reusable preallocated tableau workspace for zero-allocation [`SimplexSolver`] execution.
#[derive(Debug, Clone)]
pub struct SimplexWorkspace {
    inner: engine_opt::SimplexWorkspace,
    senses_buf: Vec<engine_opt::LpConstraintSense>,
    pivot_history: Vec<LpPivotStep>,
}

impl SimplexWorkspace {
    /// Preallocates a Simplex tableau supporting up to `max_vars` decision variables and
    /// `max_constraints` linear rows.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(max_vars: usize, max_constraints: usize, max_pivot_history: usize) -> Self {
        Self {
            inner: engine_opt::SimplexWorkspace::new(max_vars, max_constraints, max_pivot_history),
            senses_buf: vec![engine_opt::LpConstraintSense::LessEqual; max_constraints],
            pivot_history: Vec::with_capacity(max_pivot_history),
        }
    }

    /// Returns the Phase II pivot steps recorded during the most recent solve.
    #[must_use]
    #[verified_engine::verified]
    pub fn pivot_history(&self) -> &[LpPivotStep] {
        &self.pivot_history
    }
}

/// Two-phase Simplex linear programming solver with Bland's anti-cycling pivot rule.
///
/// Reference: Dantzig (1963), *Linear Programming and Extensions*; Bland (1977),
/// DOI: 10.1287/moor.2.2.103; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Delegates to [`engine_opt::SimplexSolver`], which uses Bland's smallest-subscript tie-break
/// rules to prevent degenerate cycling and preallocated tableau buffers for zero-allocation solves.
///
/// # Domain of Validity
/// Valid for finite real matrices $A \in \mathbb{R}^{m \times n}$, right-hand sides $\mathbf{b} \in \mathbb{R}^m$,
/// and costs $\mathbf{c} \in \mathbb{R}^n$ ($n \ge 1$) over non-negative decision variables $\mathbf{x} \ge \mathbf{0}$.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SimplexSolver {
    /// Solver iteration and tolerance configuration.
    pub config: SimplexConfig,
}

impl SimplexSolver {
    /// Constructs a two-phase [`SimplexSolver`] with the given [`SimplexConfig`].
    #[must_use]
    #[verified_engine::verified]
    pub const fn new(config: SimplexConfig) -> Self {
        Self { config }
    }

    #[inline]
    const fn to_engine(self) -> engine_opt::SimplexSolver {
        engine_opt::SimplexSolver::new(engine_opt::SimplexConfig {
            max_iterations: self.config.max_iterations,
            tolerance: self.config.tolerance,
        })
    }

    /// Solves `lp` using preallocated `ws`, writing primal $x^*$ into `x_out` and dual shadow
    /// prices $y^*$ into `shadow_out` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace(
        &self,
        lp: &LinearProgram,
        ws: &mut SimplexWorkspace,
        x_out: &mut DVector<f64>,
        shadow_out: &mut DVector<f64>,
    ) -> Result<LpStats, OptimizationError> {
        let m = lp.b.len();
        if m > ws.senses_buf.len() || lp.senses.len() != m {
            return Err(OptimizationError::DimensionMismatch {
                expected: m,
                actual: lp.senses.len(),
            });
        }
        for (dst, &src) in ws.senses_buf[..m].iter_mut().zip(lp.senses.iter()) {
            *dst = src.to_engine();
        }
        let lp_ref = engine_opt::LpRef {
            c: &lp.c,
            a: &lp.a,
            b: &lp.b,
            senses: &ws.senses_buf[..m],
        };
        let stats = self
            .to_engine()
            .solve_ref_with_workspace(lp_ref, &mut ws.inner, x_out, shadow_out)
            .map_err(map_opt_error)?;
        ws.pivot_history.clear();
        for &step in ws.inner.pivot_history() {
            if ws.pivot_history.len() < ws.pivot_history.capacity() {
                ws.pivot_history.push(LpPivotStep::from(step));
            }
        }
        Ok(LpStats {
            status: LpStatus::from(stats.status),
            objective: stats.objective,
            iterations: stats.iterations,
            recorded_pivots: stats.recorded_pivots,
        })
    }

    /// Convenience wrapper allocating workspace and owned [`LpSolution`] outputs.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve(&self, lp: &LinearProgram) -> Result<LpSolution, OptimizationError> {
        let eng_lp = engine_opt::LinearProgram {
            c: lp.c.clone(),
            a: lp.a.clone(),
            b: lp.b.clone(),
            senses: lp.senses.iter().map(|s| s.to_engine()).collect(),
        };
        let sol = self.to_engine().solve(&eng_lp).map_err(map_opt_error)?;
        Ok(LpSolution {
            status: LpStatus::from(sol.status),
            x: sol.x,
            objective: sol.objective,
            shadow_prices: sol.shadow_prices,
            active_constraints: sol.active_constraints,
            pivot_path: sol.pivot_path.into_iter().map(LpPivotStep::from).collect(),
            iterations: sol.iterations,
        })
    }
}
