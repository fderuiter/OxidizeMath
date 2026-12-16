//! Derivative-free $n$-dimensional [`NelderMeadSolver`] delegating to [`engine_opt::NelderMeadSolver`].
// [cite:engine_opt]

use super::{OptimizationError, map_opt_error};
use math_scalars::DenseVector as DVector;

/// Configuration for [`NelderMeadSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NelderMeadConfig {
    /// Maximum simplex iterations.
    pub max_iterations: usize,
    /// Convergence tolerance on simplex function spread and vertex diameter.
    pub tolerance: f64,
    /// Reflection coefficient $\alpha > 0$ (default `1.0`).
    pub alpha: f64,
    /// Expansion coefficient $\gamma > 1$ (default `2.0`).
    pub gamma: f64,
    /// Contraction coefficient $\rho \in (0, 1)$ (default `0.5`).
    pub rho: f64,
    /// Shrink coefficient $\sigma \in (0, 1)$ (default `0.5`).
    pub sigma: f64,
    /// Initial simplex perturbation scale relative to $|x_0|$ (default `0.05`).
    pub initial_step: f64,
}

impl Default for NelderMeadConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        let d = engine_opt::NelderMeadConfig::default();
        Self {
            max_iterations: d.max_iterations,
            tolerance: d.tolerance,
            alpha: d.alpha,
            gamma: d.gamma,
            rho: d.rho,
            sigma: d.sigma,
            initial_step: d.initial_step,
        }
    }
}

/// Copy convergence summary returned by zero-allocation [`NelderMeadSolver::solve_with_workspace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NelderMeadStats {
    /// Best objective value $f(x^*)$.
    pub objective: f64,
    /// Simplex iterations executed.
    pub iterations: usize,
    /// Whether both function spread and simplex diameter fell below `config.tolerance`.
    pub converged: bool,
}

/// Owned solution returned by [`NelderMeadSolver::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct NelderMeadSolution {
    /// Best vertex $x^* \in \mathbb{R}^n$.
    pub x: DVector<f64>,
    /// Best objective value $f(x^*)$.
    pub objective: f64,
    /// Simplex iterations executed.
    pub iterations: usize,
    /// Whether convergence tolerances were satisfied.
    pub converged: bool,
}

/// Reusable preallocated simplex workspace for zero-allocation [`NelderMeadSolver`] solves.
#[derive(Debug, Clone)]
pub struct NelderMeadWorkspace {
    inner: engine_opt::NelderMeadWorkspace,
}

impl NelderMeadWorkspace {
    /// Preallocates $(n + 1) \times n$ simplex vertex storage and scratch buffers for dimension `dim`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(dim: usize) -> Self {
        Self {
            inner: engine_opt::NelderMeadWorkspace::new(dim),
        }
    }
}

/// Derivative-free $n$-dimensional Nelder-Mead simplex minimizer.
///
/// Reference: Nelder & Mead (1965), *A Simplex Method for Function Minimization*,
/// DOI: 10.1093/comjnl/7.4.308; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Delegates to [`engine_opt::NelderMeadSolver`] with preallocated simplex vertex storage.
///
/// # Domain of Validity
/// Derivative-free unconstrained optimization over $\mathbb{R}^n$ ($n \ge 1$) with finite objective values.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NelderMeadSolver {
    /// Simplex parameters and tolerances.
    pub config: NelderMeadConfig,
}

impl NelderMeadSolver {
    /// Creates a [`NelderMeadSolver`] with the given [`NelderMeadConfig`].
    #[must_use]
    #[verified_engine::verified]
    pub const fn new(config: NelderMeadConfig) -> Self {
        Self { config }
    }

    #[inline]
    const fn to_engine(self) -> engine_opt::NelderMeadSolver {
        engine_opt::NelderMeadSolver::new(engine_opt::NelderMeadConfig {
            max_iterations: self.config.max_iterations,
            tolerance: self.config.tolerance,
            alpha: self.config.alpha,
            gamma: self.config.gamma,
            rho: self.config.rho,
            sigma: self.config.sigma,
            initial_step: self.config.initial_step,
        })
    }

    /// Minimizes `f` starting from `x0` using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace<F>(
        &self,
        f: F,
        x0: &DVector<f64>,
        ws: &mut NelderMeadWorkspace,
        x_out: &mut DVector<f64>,
    ) -> Result<NelderMeadStats, OptimizationError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let stats = self
            .to_engine()
            .solve_with_workspace(f, x0, &mut ws.inner, x_out)
            .map_err(map_opt_error)?;
        Ok(NelderMeadStats {
            objective: stats.objective,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }

    /// Convenience wrapper allocating a [`NelderMeadWorkspace`] and returning [`NelderMeadSolution`].
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve<F>(&self, f: F, x0: &DVector<f64>) -> Result<NelderMeadSolution, OptimizationError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let sol = self.to_engine().solve(f, x0).map_err(map_opt_error)?;
        Ok(NelderMeadSolution {
            x: sol.x,
            objective: sol.objective,
            iterations: sol.iterations,
            converged: sol.converged,
        })
    }
}
