//! Two-phase Simplex linear programming solver with Bland's anti-cycling rule,
//! dual shadow prices, active constraint identification, and preallocated workspaces.

use super::OptimizationError;
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

#[path = "lp_tableau.rs"]
mod lp_tableau;
use lp_tableau::{
    assemble_tableau, drive_artificials_from_basis, extract_lp_outputs,
    has_positive_basic_artificial, init_phase_one_costs, init_phase_two_costs, run_simplex_pivots,
    verify_lp_primal_feasibility,
};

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
        Self {
            max_iterations: 2_000,
            tolerance: 1e-9,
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
    /// Primal decision vector $x^* \ge 0$.
    pub x: DVector<f64>,
    /// Optimal objective value $c^\top x^*$.
    pub objective: f64,
    /// Dual shadow prices $y^*$ satisfying $\frac{\partial z^*}{\partial b_i} = y_i^*$ and strong duality $c^\top x^* = b^\top y^*$.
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
    /// Per-row relational senses (`<=`, `=`, `>=`).
    pub senses: Vec<LpConstraintSense>,
}

impl LinearProgram {
    /// Constructs a standard inequality linear program $\min_{x \ge 0} c^\top x$ s.t. $A x \le b$.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn standard_le(
        c: DVector<f64>,
        a: DMatrix<f64>,
        b: DVector<f64>,
    ) -> Result<Self, OptimizationError> {
        let m = a.nrows();
        Self::new(c, a, b, vec![LpConstraintSense::LessEqual; m])
    }

    /// Constructs a general non-negative linear program $\min_{x \ge 0} c^\top x$ s.t. $A x \bowtie b$.
    #[verified_engine::verified]
    pub fn new(
        c: DVector<f64>,
        a: DMatrix<f64>,
        b: DVector<f64>,
        senses: Vec<LpConstraintSense>,
    ) -> Result<Self, OptimizationError> {
        if a.ncols() != c.len() {
            return Err(OptimizationError::DimensionMismatch {
                expected: c.len(),
                actual: a.ncols(),
            });
        }
        if a.nrows() != b.len() || senses.len() != b.len() {
            return Err(OptimizationError::DimensionMismatch {
                expected: a.nrows(),
                actual: if a.nrows() != b.len() {
                    b.len()
                } else {
                    senses.len()
                },
            });
        }
        if c.is_empty()
            || !c.iter().all(|v| v.is_finite())
            || !a.iter().all(|v| v.is_finite())
            || !b.iter().all(|v| v.is_finite())
        {
            return Err(OptimizationError::InvalidInput {
                reason: "LP objective, matrix, and RHS entries must be non-empty and finite"
                    .to_owned(),
            });
        }
        Ok(Self { c, a, b, senses })
    }
}

/// Preallocated tableau, basis, and pivot-history workspace for zero-allocation Simplex solves.
#[derive(Debug, Clone)]
pub struct SimplexWorkspace {
    pub(super) tableau: DMatrix<f64>,
    pub(super) basis: Vec<usize>,
    pub(super) unit_cols: Vec<usize>,
    pub(super) row_flipped: Vec<bool>,
    pub(super) pivot_history: Vec<LpPivotStep>,
    pub(super) max_pivot_history: usize,
    pub(super) max_vars: usize,
    pub(super) max_constraints: usize,
}

impl SimplexWorkspace {
    /// Preallocates a Simplex workspace supporting up to `max_vars` decision variables and
    /// `max_constraints` linear constraints (accommodating slack, surplus, and artificial columns).
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(max_vars: usize, max_constraints: usize, max_pivot_history: usize) -> Self {
        let total_cols = max_vars + 2 * max_constraints + 1;
        let total_rows = max_constraints + 1;
        Self {
            tableau: DMatrix::zeros(total_rows, total_cols),
            basis: vec![0; max_constraints],
            unit_cols: vec![0; max_constraints],
            row_flipped: vec![false; max_constraints],
            pivot_history: Vec::with_capacity(max_pivot_history),
            max_pivot_history,
            max_vars,
            max_constraints,
        }
    }

    /// Returns the Phase II pivot steps recorded during the most recent solve.
    #[verified_engine::verified]
    pub fn pivot_history(&self) -> &[LpPivotStep] {
        &self.pivot_history
    }
}

/// Two-phase Simplex linear programming solver with Bland's anti-cycling pivot rule:
///
/// $$
/// \min_{\mathbf{x} \ge \mathbf{0}} \mathbf{c}^\top \mathbf{x} \quad \text{s.t.} \quad A \mathbf{x} \bowtie \mathbf{b}, \qquad \mathbf{c}^\top \mathbf{x}^* = \mathbf{b}^\top \mathbf{y}^*
/// $$
///
/// Reference: Dantzig (1963), *Linear Programming and Extensions*; Bland (1977),
/// *New Finite Pivoting Rules for the Simplex Method*, DOI: 10.1287/moor.2.2.103;
/// [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Bland's smallest-subscript entering and leaving tie-break rules prevent degenerate basis cycling,
/// Phase I artificial minimization detects infeasible polyhedra cleanly, and preallocated tableau
/// row operations execute without heap allocations inside [`SimplexSolver::solve_with_workspace`].
///
/// # Domain of Validity
/// Valid for finite real matrices $A \in \mathbb{R}^{m \times n}$, right-hand sides $\mathbf{b} \in \mathbb{R}^m$,
/// and costs $\mathbf{c} \in \mathbb{R}^n$ ($n \ge 1$) over non-negative decision variables $\mathbf{x} \ge \mathbf{0}$.
///
/// # Examples
///
/// ```
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::math_scalars::{DenseMatrix, DenseVector};
/// use math_explorer::pure_math::analysis::optimization::{
///     LinearProgram, LpStatus, SimplexConfig, SimplexSolver,
/// };
///
/// let c = DenseVector::from_vec(vec![-3.0, -2.0]);
/// let a = DenseMatrix::from_row_slice(2, 2, &[1.0, 1.0, 2.0, 1.0]);
/// let b = DenseVector::from_vec(vec![4.0, 6.0]);
/// let lp = LinearProgram::standard_le(c, a, b).unwrap();
/// let sol = SimplexSolver::new(SimplexConfig::default()).solve(&lp).unwrap();
/// assert_eq!(sol.status, LpStatus::Optimal);
/// assert!((sol.objective - (-10.0)).abs() < 1e-9);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SimplexSolver {
    /// Solver iteration and tolerance configuration.
    pub config: SimplexConfig,
}

impl SimplexSolver {
    /// Constructs a two-phase [`SimplexSolver`] with the given [`SimplexConfig`].
    #[verified_engine::verified]
    pub const fn new(config: SimplexConfig) -> Self {
        Self { config }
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
        let n = lp.c.len();
        let m = lp.b.len();
        if x_out.len() != n || shadow_out.len() != m {
            return Err(OptimizationError::DimensionMismatch {
                expected: if x_out.len() != n { n } else { m },
                actual: if x_out.len() != n {
                    x_out.len()
                } else {
                    shadow_out.len()
                },
            });
        }
        if n > ws.max_vars || m > ws.max_constraints {
            return Err(OptimizationError::DimensionMismatch {
                expected: ws.max_vars,
                actual: n.max(m),
            });
        }
        if !self.config.tolerance.is_finite() || self.config.tolerance <= 0.0 {
            return Err(OptimizationError::InvalidInput {
                reason: "Simplex tolerance must be finite and strictly positive".to_owned(),
            });
        }

        ws.pivot_history.clear();
        x_out.fill(0.0);
        shadow_out.fill(0.0);
        if m == 0 {
            if lp.c.iter().any(|&ci| ci < -self.config.tolerance) {
                return Ok(LpStats {
                    status: LpStatus::Unbounded,
                    objective: f64::NEG_INFINITY,
                    iterations: 0,
                    recorded_pivots: 0,
                });
            }
            return Ok(LpStats {
                status: LpStatus::Optimal,
                objective: 0.0,
                iterations: 0,
                recorded_pivots: 0,
            });
        }

        let dims = assemble_tableau(lp, ws, self.config.tolerance);
        let mut total_iters = 0;
        if dims.num_artificial > 0 {
            init_phase_one_costs(&dims, ws);
            let p1 = run_simplex_pivots(
                &dims,
                ws,
                dims.total_vars,
                1,
                self.config.max_iterations,
                self.config.tolerance,
                &lp.c,
            )?;
            total_iters += p1.iterations;
            let phase1_obj = -ws.tableau[(m, dims.rhs_col)];
            let b_inf = lp.b.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            let phase1_tol = self.config.tolerance * (1.0 + b_inf);
            if phase1_obj > phase1_tol || has_positive_basic_artificial(&dims, ws, phase1_tol) {
                return Ok(LpStats {
                    status: LpStatus::Infeasible,
                    objective: f64::NAN,
                    iterations: total_iters,
                    recorded_pivots: 0,
                });
            }
            drive_artificials_from_basis(&dims, ws, self.config.tolerance);
        }

        init_phase_two_costs(&dims, &lp.c, ws);
        let rem_iters = self.config.max_iterations.saturating_sub(total_iters);
        let p2 = run_simplex_pivots(
            &dims,
            ws,
            dims.num_real,
            2,
            rem_iters,
            self.config.tolerance,
            &lp.c,
        )?;
        total_iters += p2.iterations;
        if p2.unbounded {
            return Ok(LpStats {
                status: LpStatus::Unbounded,
                objective: f64::NEG_INFINITY,
                iterations: total_iters,
                recorded_pivots: ws.pivot_history.len(),
            });
        }

        let objective = extract_lp_outputs(&dims, &lp.c, ws, x_out, shadow_out);
        if !verify_lp_primal_feasibility(lp, &dims, ws, x_out, self.config.tolerance) {
            return Ok(LpStats {
                status: LpStatus::Infeasible,
                objective: f64::NAN,
                iterations: total_iters,
                recorded_pivots: ws.pivot_history.len(),
            });
        }
        Ok(LpStats {
            status: LpStatus::Optimal,
            objective,
            iterations: total_iters,
            recorded_pivots: ws.pivot_history.len(),
        })
    }

    /// Convenience wrapper allocating workspace and owned [`LpSolution`] outputs.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve(&self, lp: &LinearProgram) -> Result<LpSolution, OptimizationError> {
        let n = lp.c.len();
        let m = lp.b.len();
        let mut ws = SimplexWorkspace::new(n, m, 128);
        let mut x = DVector::zeros(n);
        let mut shadow_prices = DVector::zeros(m);
        let stats = self.solve_with_workspace(lp, &mut ws, &mut x, &mut shadow_prices)?;
        let mut active_constraints = Vec::new();
        if stats.status == LpStatus::Optimal {
            for r in 0..m {
                let mut lhs = 0.0;
                for c in 0..n {
                    lhs += lp.a[(r, c)] * x[c];
                }
                if (lhs - lp.b[r]).abs() <= 100.0 * self.config.tolerance.max(1e-9) {
                    active_constraints.push(r);
                }
            }
        }
        Ok(LpSolution {
            status: stats.status,
            x,
            objective: stats.objective,
            shadow_prices,
            active_constraints,
            pivot_path: ws.pivot_history,
            iterations: stats.iterations,
        })
    }
}

// [cite:pure_math]
