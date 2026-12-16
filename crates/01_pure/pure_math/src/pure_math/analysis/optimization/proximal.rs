//! Proximal gradient optimization (`ISTA`, `FISTA`) and soft-thresholding operators
//! delegating to [`engine_opt::L1RegularizedLeastSquares`].
// [cite:engine_opt]

use super::{OptimizationError, map_opt_error};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Configuration for iterative soft-thresholding (`ISTA` / `FISTA`) proximal solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProximalConfig {
    /// Maximum proximal gradient iterations.
    pub max_iterations: usize,
    /// Stopping tolerance on the proximal gradient mapping norm $\|\mathcal{G}_\eta(x)\|_\infty$.
    pub tolerance: f64,
    /// Optional fixed step size $\eta > 0$. When `None`, estimated via power iteration on $A^\top A$
    /// and safeguarded with backtracking Lipschitz line search.
    pub step_size: Option<f64>,
}

impl Default for ProximalConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        let d = engine_opt::ProximalConfig::default();
        Self {
            max_iterations: d.max_iterations,
            tolerance: d.tolerance,
            step_size: d.step_size,
        }
    }
}

impl ProximalConfig {
    #[inline]
    const fn to_engine(self) -> engine_opt::ProximalConfig {
        engine_opt::ProximalConfig {
            max_iterations: self.max_iterations,
            tolerance: self.tolerance,
            step_size: self.step_size,
        }
    }
}

/// Zero-allocation convergence summary returned by workspace proximal solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProximalStats {
    /// Final objective value $\frac{1}{2}\|A x^* - y\|_2^2 + \lambda \|x^*\|_1$.
    pub objective: f64,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Whether the proximal gradient residual dropped below `config.tolerance`.
    pub converged: bool,
}

/// Owned solution returned by [`L1RegularizedLeastSquares::solve_ista`] and [`L1RegularizedLeastSquares::solve_fista`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProximalSolution {
    /// Optimal sparse parameter vector $x^* \in \mathbb{R}^n$.
    pub x: DVector<f64>,
    /// Final objective value $\frac{1}{2}\|A x^* - y\|_2^2 + \lambda \|x^*\|_1$.
    pub objective: f64,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Whether the convergence criterion was satisfied.
    pub converged: bool,
}

/// Reusable preallocated workspace for zero-allocation `ISTA` and `FISTA` solves.
#[derive(Debug, Clone)]
pub struct ProximalWorkspace {
    inner: engine_opt::ProximalWorkspace,
}

impl ProximalWorkspace {
    /// Allocates residual and gradient scratch buffers for a design matrix of size `nrows x ncols`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            inner: engine_opt::ProximalWorkspace::new(nrows, ncols),
        }
    }
}

/// Scalar $L_1$ proximal (soft-thresholding) operator delegating to [`engine_opt::soft_threshold`].
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn soft_threshold(value: f64, threshold: f64) -> f64 {
    engine_opt::soft_threshold(value, threshold)
}

/// L1-regularized least squares (LASSO) proximal splitting solver (`ISTA` / `FISTA`).
///
/// Minimizes the composite convex objective
/// $$\min_{x \in \mathbb{R}^n} \frac{1}{2}\|A x - y\|_2^2 + \lambda \|x\|_1$$
/// via proximal gradient descent (`ISTA`) or Nesterov-accelerated proximal splitting (`FISTA`).
///
/// Reference: Beck & Teboulle (2009), *A Fast Iterative Shrinkage-Thresholding Algorithm*,
/// DOI: 10.1137/080716542; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Delegates to [`engine_opt::L1RegularizedLeastSquares`], which estimates the Lipschitz constant
/// $L = \|A^\top A\|_2$ via power iteration and adapts step sizes with backtracking and gradient
/// restart, executing with zero heap allocations inside workspace-backed solve routines.
///
/// # Domain of Validity
/// Requires finite design matrix $A \in \mathbb{R}^{m \times n}$, finite target vector
/// $y \in \mathbb{R}^m$, non-negative penalty $\lambda \ge 0$, and non-empty dimensions.
///
/// # Examples
/// ```
/// use math_scalars::{DenseMatrix, DenseVector};
/// use pure_math::pure_math::analysis::optimization::proximal::{
///     L1RegularizedLeastSquares, ProximalConfig,
/// };
///
/// let a = DenseMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
/// let y = DenseVector::from_row_slice(&[2.0, 0.1]);
/// let x0 = DenseVector::zeros(2);
/// let sol = L1RegularizedLeastSquares::new(0.5)
///     .solve_fista(&a, &y, &x0, &ProximalConfig::default())
///     .unwrap();
/// assert!((sol.x[0] - 1.5).abs() < 1e-6);
/// assert!(sol.x[1].abs() < 1e-6);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L1RegularizedLeastSquares {
    lambda: f64,
}

impl L1RegularizedLeastSquares {
    /// Constructs an $L_1$-regularized least-squares objective with penalty weight `lambda`.
    #[must_use]
    #[verified_engine::verified]
    pub fn new(lambda: f64) -> Self {
        Self { lambda }
    }

    /// Returns the configured $L_1$ regularization penalty $\lambda$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Evaluates $\frac{1}{2}\|A x - y\|_2^2 + \lambda \|x\|_1$ without heap allocations.
    #[verified_engine::verified]
    pub fn cost(&mut self, a: &DMatrix<f64>, x: &DVector<f64>, y: &DVector<f64>) -> f64 {
        engine_opt::L1RegularizedLeastSquares::new(self.lambda).cost(a, x, y)
    }

    /// Solves the LASSO problem via `ISTA` using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_ista_with_workspace(
        &self,
        a: &DMatrix<f64>,
        y: &DVector<f64>,
        x0: &DVector<f64>,
        config: &ProximalConfig,
        ws: &mut ProximalWorkspace,
        x_out: &mut DVector<f64>,
    ) -> Result<ProximalStats, OptimizationError> {
        let stats = engine_opt::L1RegularizedLeastSquares::new(self.lambda)
            .solve_ista_with_workspace(a, y, x0, &config.to_engine(), &mut ws.inner, x_out)
            .map_err(map_opt_error)?;
        Ok(ProximalStats {
            objective: stats.objective,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }

    /// Solves the LASSO problem via accelerated `FISTA` using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_fista_with_workspace(
        &self,
        a: &DMatrix<f64>,
        y: &DVector<f64>,
        x0: &DVector<f64>,
        config: &ProximalConfig,
        ws: &mut ProximalWorkspace,
        x_out: &mut DVector<f64>,
    ) -> Result<ProximalStats, OptimizationError> {
        let stats = engine_opt::L1RegularizedLeastSquares::new(self.lambda)
            .solve_fista_with_workspace(a, y, x0, &config.to_engine(), &mut ws.inner, x_out)
            .map_err(map_opt_error)?;
        Ok(ProximalStats {
            objective: stats.objective,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }

    /// Convenience wrapper allocating a [`ProximalWorkspace`] and solving via `ISTA`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve_ista(
        &self,
        a: &DMatrix<f64>,
        y: &DVector<f64>,
        x0: &DVector<f64>,
        config: &ProximalConfig,
    ) -> Result<ProximalSolution, OptimizationError> {
        let sol = engine_opt::L1RegularizedLeastSquares::new(self.lambda)
            .solve_ista(a, y, x0, &config.to_engine())
            .map_err(map_opt_error)?;
        Ok(ProximalSolution {
            x: sol.x,
            objective: sol.objective,
            iterations: sol.iterations,
            converged: sol.converged,
        })
    }

    /// Convenience wrapper allocating a [`ProximalWorkspace`] and solving via `FISTA`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve_fista(
        &self,
        a: &DMatrix<f64>,
        y: &DVector<f64>,
        x0: &DVector<f64>,
        config: &ProximalConfig,
    ) -> Result<ProximalSolution, OptimizationError> {
        let sol = engine_opt::L1RegularizedLeastSquares::new(self.lambda)
            .solve_fista(a, y, x0, &config.to_engine())
            .map_err(map_opt_error)?;
        Ok(ProximalSolution {
            x: sol.x,
            objective: sol.objective,
            iterations: sol.iterations,
            converged: sol.converged,
        })
    }
}
