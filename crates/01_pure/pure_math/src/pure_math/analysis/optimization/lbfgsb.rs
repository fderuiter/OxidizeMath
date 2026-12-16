//! Limited-memory BFGS with box bounds (`L-BFGS-B`) delegating to [`engine_opt::LbfgsBSolver`].
// [cite:engine_opt]

use super::{BoxBounds, ConstrainedSolution, ConstrainedStats};
use crate::pure_math::analysis::optimization::{OptimizationError, map_opt_error};
use math_scalars::DenseVector as DVector;

/// Configuration for [`LbfgsBSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbfgsBConfig {
    /// Maximum outer L-BFGS-B iterations.
    pub max_iterations: usize,
    /// Projected-gradient infinity-norm convergence tolerance $\tau > 0$.
    pub tolerance: f64,
    /// Number of curvature pairs $(s_k, y_k)$ retained in the circular memory buffer.
    pub memory: usize,
    /// Armijo sufficient-decrease constant $c_1 \in (0, 1)$.
    pub armijo_c1: f64,
    /// Line-search backtracking contraction factor $\beta \in (0, 1)$.
    pub backtrack_beta: f64,
}

impl Default for LbfgsBConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        let d = engine_opt::LbfgsBConfig::default();
        Self {
            max_iterations: d.max_iterations,
            tolerance: d.tolerance,
            memory: d.memory,
            armijo_c1: d.armijo_c1,
            backtrack_beta: d.backtrack_beta,
        }
    }
}

/// Reusable preallocated workspace for zero-allocation [`LbfgsBSolver`] solves.
#[derive(Debug, Clone)]
pub struct LbfgsBWorkspace {
    inner: engine_opt::LbfgsBWorkspace,
}

impl LbfgsBWorkspace {
    /// Allocates circular curvature buffers for dimension `dim` and history size `memory`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(dim: usize, memory: usize) -> Self {
        Self {
            inner: engine_opt::LbfgsBWorkspace::new(dim, memory),
        }
    }
}

/// Limited-memory BFGS solver with box bounds (`L-BFGS-B`).
///
/// Reference: Byrd, Lu, Nocedal & Zhu (1995), *A Limited Memory Algorithm for Bound Constrained
/// Optimization*, DOI: 10.1137/0916069; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Delegates to [`engine_opt::LbfgsBSolver`] with preallocated circular curvature memory.
///
/// # Domain of Validity
/// Twice-continuously-differentiable objectives over finite or half-infinite box bounds `l <= u`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LbfgsBSolver {
    /// Solver configuration.
    pub config: LbfgsBConfig,
}

impl LbfgsBSolver {
    /// Creates an [`LbfgsBSolver`] with the given [`LbfgsBConfig`].
    #[must_use]
    #[verified_engine::verified]
    pub const fn new(config: LbfgsBConfig) -> Self {
        Self { config }
    }

    #[inline]
    const fn to_engine(self) -> engine_opt::LbfgsBSolver {
        engine_opt::LbfgsBSolver::new(engine_opt::LbfgsBConfig {
            max_iterations: self.config.max_iterations,
            tolerance: self.config.tolerance,
            memory: self.config.memory,
            armijo_c1: self.config.armijo_c1,
            backtrack_beta: self.config.backtrack_beta,
        })
    }

    /// Minimizes `f_and_grad` over `bounds` using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace<F>(
        &self,
        f_and_grad: F,
        x0: &DVector<f64>,
        bounds: &BoxBounds,
        ws: &mut LbfgsBWorkspace,
        x_out: &mut DVector<f64>,
    ) -> Result<ConstrainedStats, OptimizationError>
    where
        F: FnMut(&[f64], &mut [f64]) -> f64,
    {
        let stats = self
            .to_engine()
            .solve_slices_with_workspace(
                f_and_grad,
                x0,
                bounds.lower.as_slice(),
                bounds.upper.as_slice(),
                &mut ws.inner,
                x_out,
            )
            .map_err(map_opt_error)?;
        Ok(ConstrainedStats {
            objective: stats.objective,
            projected_grad_norm: stats.projected_grad_norm,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }

    /// Convenience wrapper allocating [`LbfgsBWorkspace`] and returning [`ConstrainedSolution`].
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
        let mut ws = LbfgsBWorkspace::new(bounds.dim(), self.config.memory.max(1));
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
