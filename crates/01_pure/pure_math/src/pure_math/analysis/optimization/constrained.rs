//! Constrained nonlinear optimization: [`BoxBounds`], Euclidean box projection,
//! [`ProjectedGradientSolver`], [`LbfgsBSolver`], and [`AugmentedLagrangianSolver`].

use super::OptimizationError;
use math_scalars::DenseVector as DVector;

#[path = "aug_lagrangian.rs"]
mod aug_lagrangian;
#[path = "lbfgsb.rs"]
mod lbfgsb;

pub use aug_lagrangian::{
    AugmentedLagrangianConfig, AugmentedLagrangianSolution, AugmentedLagrangianSolver,
    AugmentedLagrangianStats, AugmentedLagrangianWorkspace,
};
pub use lbfgsb::{LbfgsBConfig, LbfgsBSolver, LbfgsBWorkspace};

/// Coordinate-wise hyper-rectangle bounds $\mathbf{l} \le \mathbf{x} \le \mathbf{u}$ (allowing $\pm\infty$ for unbounded coordinates).
#[derive(Debug, Clone, PartialEq)]
pub struct BoxBounds {
    /// Coordinate-wise lower bounds $l_i \in [-\infty, +\infty)$.
    pub lower: DVector<f64>,
    /// Coordinate-wise upper bounds $u_i \in (-\infty, +\infty]$ with $l_i \le u_i$.
    pub upper: DVector<f64>,
}

impl BoxBounds {
    /// Constructs validated box bounds $\mathbf{l} \le \mathbf{u}$.
    #[verified_engine::verified]
    pub fn new(lower: DVector<f64>, upper: DVector<f64>) -> Result<Self, OptimizationError> {
        if lower.len() != upper.len() {
            return Err(OptimizationError::DimensionMismatch {
                expected: lower.len(),
                actual: upper.len(),
            });
        }
        if lower.is_empty() {
            return Err(OptimizationError::InvalidInput {
                reason: "BoxBounds must have at least one dimension".to_owned(),
            });
        }
        for i in 0..lower.len() {
            let l = lower[i];
            let u = upper[i];
            if l.is_nan() || u.is_nan() || l == f64::INFINITY || u == f64::NEG_INFINITY || l > u {
                return Err(OptimizationError::InvalidInput {
                    reason: format!("invalid box bound at coordinate {i}: [{l}, {u}]"),
                });
            }
        }
        Ok(Self { lower, upper })
    }

    /// Constructs uniform box bounds $[l, u]^n$ across `dim` coordinates.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn uniform(dim: usize, lower: f64, upper: f64) -> Result<Self, OptimizationError> {
        Self::new(
            DVector::from_element(dim, lower),
            DVector::from_element(dim, upper),
        )
    }

    /// Constructs unbounded $(-\infty, +\infty)^n$ box bounds.
    #[verified_engine::verified]
    pub fn unbounded(dim: usize) -> Result<Self, OptimizationError> {
        Self::uniform(dim, f64::NEG_INFINITY, f64::INFINITY)
    }

    /// Dimension $n$ of the box.
    #[verified_engine::verified]
    pub fn dim(&self) -> usize {
        self.lower.len()
    }
}

/// Projects `x` onto the hyper-rectangle $[\mathbf{l}, \mathbf{u}]$ into caller-owned `out` with zero allocations:
///
/// $$
/// \bigl[\Pi_{[\mathbf{l}, \mathbf{u}]}(\mathbf{x})\bigr]_i = \min\!\bigl(u_i, \max(l_i, x_i)\bigr)
/// $$
///
/// Reference: Bertsekas (1999), *Nonlinear Programming* (2nd ed.), §2.3;
/// [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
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
) -> Result<(), OptimizationError> {
    let n = lower.len();
    if x.len() != n || upper.len() != n || out.len() != n {
        return Err(OptimizationError::DimensionMismatch {
            expected: n,
            actual: x.len(),
        });
    }
    for i in 0..n {
        if !x[i].is_finite() || lower[i].is_nan() || upper[i].is_nan() || lower[i] > upper[i] {
            return Err(OptimizationError::InvalidInput {
                reason: "box projection received non-finite point or inverted bounds".to_owned(),
            });
        }
        out[i] = x[i].max(lower[i]).min(upper[i]);
    }
    Ok(())
}

/// Clamps `x` onto $[\mathbf{l}, \mathbf{u}]$ in place with zero heap allocations.
#[verified_engine::verified]
pub fn project_box_in_place(
    x: &mut [f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<(), OptimizationError> {
    let n = lower.len();
    if x.len() != n || upper.len() != n {
        return Err(OptimizationError::DimensionMismatch {
            expected: n,
            actual: x.len(),
        });
    }
    for i in 0..n {
        if !x[i].is_finite() || lower[i].is_nan() || upper[i].is_nan() || lower[i] > upper[i] {
            return Err(OptimizationError::InvalidInput {
                reason: "in-place box projection received non-finite point or inverted bounds"
                    .to_owned(),
            });
        }
        x[i] = x[i].max(lower[i]).min(upper[i]);
    }
    Ok(())
}

#[verified_engine::verified]
fn validate_line_search_params(
    armijo_c1: f64,
    backtrack_beta: f64,
) -> Result<(), OptimizationError> {
    if !armijo_c1.is_finite()
        || armijo_c1 <= 0.0
        || armijo_c1 >= 1.0
        || !backtrack_beta.is_finite()
        || backtrack_beta <= 0.0
        || backtrack_beta >= 1.0
    {
        return Err(OptimizationError::InvalidInput {
            reason: "line-search armijo_c1 and backtrack_beta must be finite and in (0, 1)"
                .to_owned(),
        });
    }
    Ok(())
}

#[verified_engine::verified]
pub(super) fn projected_gradient_inf_norm(x: &[f64], grad: &[f64], bounds: &BoxBounds) -> f64 {
    let mut max_pg = 0.0_f64;
    for i in 0..x.len() {
        let proj = (x[i] - grad[i]).max(bounds.lower[i]).min(bounds.upper[i]);
        max_pg = max_pg.max((x[i] - proj).abs());
    }
    max_pg
}

/// Copy convergence summary returned by workspace box-constrained solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstrainedStats {
    /// Final objective value $f(x^*)$.
    pub objective: f64,
    /// Infinity norm of the projected gradient $\|x^* - \Pi_{l, u}(x^* - \nabla f(x^*))\|_\infty$.
    pub projected_grad_norm: f64,
    /// Outer iterations executed.
    pub iterations: usize,
    /// Whether stationarity tolerance was satisfied.
    pub converged: bool,
}

/// Owned solution returned by [`ProjectedGradientSolver::solve`] and [`LbfgsBSolver::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConstrainedSolution {
    /// Optimal decision vector $x^* \in [l, u]$.
    pub x: DVector<f64>,
    /// Final objective value $f(x^*)$.
    pub objective: f64,
    /// Projected gradient stationarity norm.
    pub projected_grad_norm: f64,
    /// Outer iterations executed.
    pub iterations: usize,
    /// Whether convergence tolerance was met.
    pub converged: bool,
}

/// Configuration for [`ProjectedGradientSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedGradientConfig {
    /// Maximum outer iterations.
    pub max_iterations: usize,
    /// Projected-gradient infinity-norm tolerance $\tau > 0$.
    pub tolerance: f64,
    /// Initial trial step size $\alpha_0 > 0$ per Armijo line search.
    pub initial_step: f64,
    /// Armijo sufficient-decrease constant $c_1 \in (0, 1)$.
    pub armijo_c1: f64,
    /// Backtracking contraction factor $\beta \in (0, 1)$.
    pub backtrack_beta: f64,
}

impl Default for ProjectedGradientConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        Self {
            max_iterations: 500,
            tolerance: 1e-7,
            initial_step: 1.0,
            armijo_c1: 1e-4,
            backtrack_beta: 0.5,
        }
    }
}

/// Reusable preallocated workspace for zero-allocation [`ProjectedGradientSolver`] runs.
#[derive(Debug, Clone)]
pub struct ProjectedGradientWorkspace {
    grad: DVector<f64>,
    grad_trial: DVector<f64>,
    x_trial: DVector<f64>,
}

impl ProjectedGradientWorkspace {
    /// Preallocates vectors of dimension `dim`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(dim: usize) -> Self {
        Self {
            grad: DVector::zeros(dim),
            grad_trial: DVector::zeros(dim),
            x_trial: DVector::zeros(dim),
        }
    }
}

/// Box-constrained projected gradient solver with Armijo backtracking along the projection arc:
///
/// $$
/// \mathbf{x}_{k+1} = \Pi_{[\mathbf{l}, \mathbf{u}]}\bigl(\mathbf{x}_k - \alpha_k \nabla f(\mathbf{x}_k)\bigr), \quad
/// f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) + c_1 \nabla f(\mathbf{x}_k)^\top (\mathbf{x}_{k+1} - \mathbf{x}_k)
/// $$
///
/// Reference: Bertsekas (1976), *On the Goldstein-Levitin-Polyak Gradient Projection Method*,
/// DOI: 10.1109/TAC.1976.1101194; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Guarantees feasible iterates $\mathbf{x}_k \in [\mathbf{l}, \mathbf{u}]$, monotone objective decrease,
/// non-finite step rejection/rollback, and zero heap allocations inside [`ProjectedGradientSolver::solve_with_workspace`].
///
/// # Domain of Validity
/// Valid for continuously differentiable objectives $f: [\mathbf{l}, \mathbf{u}] \to \mathbb{R}$ over
/// non-empty closed hyper-rectangles.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ProjectedGradientSolver {
    /// Solver hyperparameters.
    pub config: ProjectedGradientConfig,
}

impl ProjectedGradientSolver {
    /// Creates a new [`ProjectedGradientSolver`].
    #[verified_engine::verified]
    pub const fn new(config: ProjectedGradientConfig) -> Self {
        Self { config }
    }

    /// Minimizes `f_and_grad` over `bounds` in place with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace<F>(
        &self,
        mut f_and_grad: F,
        x0: &DVector<f64>,
        bounds: &BoxBounds,
        ws: &mut ProjectedGradientWorkspace,
        x_out: &mut DVector<f64>,
    ) -> Result<ConstrainedStats, OptimizationError>
    where
        F: FnMut(&[f64], &mut [f64]) -> f64,
    {
        let n = bounds.dim();
        if x0.len() != n || x_out.len() != n || ws.grad.len() != n {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: x0.len(),
            });
        }
        if !self.config.tolerance.is_finite()
            || self.config.tolerance <= 0.0
            || !self.config.initial_step.is_finite()
            || self.config.initial_step <= 0.0
        {
            return Err(OptimizationError::InvalidInput {
                reason: "ProjectedGradient tolerance and initial_step must be positive".to_owned(),
            });
        }
        validate_line_search_params(self.config.armijo_c1, self.config.backtrack_beta)?;
        project_box_slice(
            x0.as_slice(),
            bounds.lower.as_slice(),
            bounds.upper.as_slice(),
            x_out.as_mut_slice(),
        )?;
        let mut fx = f_and_grad(x_out.as_slice(), ws.grad.as_mut_slice());
        if !fx.is_finite() || !ws.grad.iter().all(|v| v.is_finite()) {
            return Err(OptimizationError::InvalidInput {
                reason: "initial objective or gradient evaluated to non-finite".to_owned(),
            });
        }

        for iter in 0..self.config.max_iterations {
            let pg = projected_gradient_inf_norm(x_out.as_slice(), ws.grad.as_slice(), bounds);
            if pg <= self.config.tolerance {
                return Ok(ConstrainedStats {
                    objective: fx,
                    projected_grad_norm: pg,
                    iterations: iter,
                    converged: true,
                });
            }
            let mut alpha = self.config.initial_step;
            let mut accepted = false;
            for _ in 0..40 {
                let mut dir_dot = 0.0;
                for i in 0..n {
                    let cand = (x_out[i] - alpha * ws.grad[i])
                        .max(bounds.lower[i])
                        .min(bounds.upper[i]);
                    ws.x_trial[i] = cand;
                    dir_dot += ws.grad[i] * (cand - x_out[i]);
                }
                let f_trial = f_and_grad(ws.x_trial.as_slice(), ws.grad_trial.as_mut_slice());
                if f_trial.is_finite()
                    && ws.grad_trial.iter().all(|v| v.is_finite())
                    && f_trial <= fx + self.config.armijo_c1 * dir_dot
                {
                    x_out.copy_from(&ws.x_trial);
                    ws.grad.copy_from(&ws.grad_trial);
                    fx = f_trial;
                    accepted = true;
                    break;
                }
                alpha *= self.config.backtrack_beta;
            }
            if !accepted {
                let pg_end =
                    projected_gradient_inf_norm(x_out.as_slice(), ws.grad.as_slice(), bounds);
                return Ok(ConstrainedStats {
                    objective: fx,
                    projected_grad_norm: pg_end,
                    iterations: iter + 1,
                    converged: pg_end <= 10.0 * self.config.tolerance,
                });
            }
        }
        let pg_end = projected_gradient_inf_norm(x_out.as_slice(), ws.grad.as_slice(), bounds);
        Ok(ConstrainedStats {
            objective: fx,
            projected_grad_norm: pg_end,
            iterations: self.config.max_iterations,
            converged: pg_end <= self.config.tolerance,
        })
    }

    /// Convenience wrapper allocating [`ProjectedGradientWorkspace`] and returning [`ConstrainedSolution`].
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve<F>(
        &self,
        f_and_grad: F,
        x0: &DVector<f64>,
        bounds: &BoxBounds,
    ) -> Result<ConstrainedSolution, OptimizationError>
    where
        F: FnMut(&[f64], &mut [f64]) -> f64,
    {
        let mut ws = ProjectedGradientWorkspace::new(bounds.dim());
        let mut x = DVector::zeros(bounds.dim());
        let stats = self.solve_with_workspace(f_and_grad, x0, bounds, &mut ws, &mut x)?;
        Ok(ConstrainedSolution {
            x,
            objective: stats.objective,
            projected_grad_norm: stats.projected_grad_norm,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }
}

// [cite:pure_math]
