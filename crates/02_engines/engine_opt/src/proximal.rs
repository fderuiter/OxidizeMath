// [cite:engine_opt]
//! Proximal splitting solvers (`ISTA` and `FISTA`) with `#![no_std]` soft-thresholding and
//! preallocated zero-allocation workspaces for [`L1RegularizedLeastSquares`].

#[cfg(feature = "alloc")]
use crate::error::OptError;
#[cfg(feature = "alloc")]
use math_scalars::{ComplexField, DenseMatrix, DenseVector};

#[cfg(feature = "alloc")]
mod kernels;
#[cfg(feature = "alloc")]
use kernels::{
    ProximalStepInput, compute_ax_minus_y_and_grad, estimate_lipschitz_bound,
    evaluate_lasso_cost_in_place, proximal_grad_inf_norm, proximal_step_with_backtracking,
    validate_proximal_inputs,
};

/// Evaluates the scalar proximal soft-thresholding operator $\mathcal{S}_\tau(z) = \operatorname{sign}(z)\max(|z| - \tau, 0)$.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn soft_threshold(value: f64, threshold: f64) -> f64 {
    let thresh = threshold.max(0.0);
    if value > thresh {
        value - thresh
    } else if value < -thresh {
        value + thresh
    } else {
        0.0
    }
}

/// Configuration for [`L1RegularizedLeastSquares`] proximal gradient solvers (`ISTA` / `FISTA`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProximalConfig {
    /// Maximum number of proximal iterations.
    pub max_iterations: usize,
    /// Infinity-norm iterate change tolerance $\|x_{k+1} - x_k\|_\infty \le \tau$.
    pub tolerance: f64,
    /// Optional explicit step size $\eta \in (0, 1/L]$; when `None`, estimated via power iteration.
    pub step_size: Option<f64>,
}

impl Default for ProximalConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        Self {
            max_iterations: 1_000,
            tolerance: 1e-8,
            step_size: None,
        }
    }
}

/// Copy convergence summary returned by zero-allocation workspace proximal solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProximalStats {
    /// Final objective value $\frac{1}{2}\|A x^* - y\|_2^2 + \lambda \|x^*\|_1$.
    pub objective: f64,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Whether the stopping criterion was reached within `max_iterations`.
    pub converged: bool,
}

/// Owned solution returned by [`L1RegularizedLeastSquares::solve_ista`] and [`L1RegularizedLeastSquares::solve_fista`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct ProximalSolution {
    /// Optimal sparse parameter vector $x^*$.
    pub x: DenseVector<f64>,
    /// Final objective value.
    pub objective: f64,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Whether the solver converged within `max_iterations`.
    pub converged: bool,
}

/// Reusable preallocated scratch buffers for zero-allocation `ISTA` and `FISTA` solves.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct ProximalWorkspace {
    pub(super) residual: DenseVector<f64>,
    pub(super) grad: DenseVector<f64>,
    pub(super) x_prev: DenseVector<f64>,
    pub(super) x_cand: DenseVector<f64>,
    pub(super) y_extrap: DenseVector<f64>,
    pub(super) power_v: DenseVector<f64>,
}

#[cfg(feature = "alloc")]
impl ProximalWorkspace {
    /// Allocates reusable buffers sized for an `nrows x ncols` design matrix $A$.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            residual: DenseVector::zeros(nrows),
            grad: DenseVector::zeros(ncols),
            x_prev: DenseVector::zeros(ncols),
            x_cand: DenseVector::zeros(ncols),
            y_extrap: DenseVector::zeros(ncols),
            power_v: DenseVector::zeros(ncols),
        }
    }
}

/// L1-regularized least squares (LASSO) proximal splitting solver (`ISTA` / `FISTA`).
///
/// Minimizes the composite convex objective
/// $$\min_{x \in \mathbb{R}^n} \frac{1}{2}\|A x - y\|_2^2 + \lambda \|x\|_1$$
/// via proximal gradient descent (`ISTA`) or Nesterov-accelerated proximal splitting (`FISTA`).
///
/// Reference: Beck & Teboulle (2009), *A Fast Iterative Shrinkage-Thresholding Algorithm*,
/// DOI: 10.1137/080716542; [`docs/math_specs/engine_opt.md`](../../../../docs/math_specs/engine_opt.md).
///
/// # Stability
/// Estimates the Lipschitz constant $L = \|A^\top A\|_2$ via power iteration and adapts step
/// size via backtracking line search with gradient-based adaptive restart for `FISTA`, executing
/// with zero heap allocations inside workspace-backed solve routines.
///
/// # Domain of Validity
/// Requires finite design matrix $A \in \mathbb{R}^{m \times n}$, finite target vector
/// $y \in \mathbb{R}^m$, non-negative penalty $\lambda \ge 0$, and non-empty dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L1RegularizedLeastSquares {
    lambda: f64,
}

impl L1RegularizedLeastSquares {
    /// Constructs an $L_1$-regularized least-squares objective with penalty weight `lambda`.
    #[must_use]
    #[verified_engine::verified]
    pub const fn new(lambda: f64) -> Self {
        Self { lambda }
    }

    /// Returns the configured $L_1$ regularization penalty $\lambda$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }
}

#[cfg(feature = "alloc")]
impl L1RegularizedLeastSquares {
    /// Evaluates $\frac{1}{2}\|A x - y\|_2^2 + \lambda \|x\|_1$ without heap allocations.
    #[verified_engine::verified]
    pub fn cost(
        &mut self,
        a: &DenseMatrix<f64>,
        x: &DenseVector<f64>,
        y: &DenseVector<f64>,
    ) -> f64 {
        let nrows = y.len().min(a.nrows());
        let ncols = x.len().min(a.ncols());
        let mut l2_sq = 0.0_f64;
        for r in 0..nrows {
            let mut ax_r = 0.0_f64;
            for c in 0..ncols {
                ax_r += a[(r, c)] * x[c];
            }
            let diff = y[r] - ax_r;
            l2_sq += diff * diff;
        }
        let l1_term = x.iter().map(|v| v.abs()).sum::<f64>();
        0.5 * l2_sq + self.lambda * l1_term
    }

    #[verified_engine::verified]
    fn initial_lipschitz(
        a: &DenseMatrix<f64>,
        config: &ProximalConfig,
        ws: &mut ProximalWorkspace,
    ) -> f64 {
        match config.step_size {
            Some(eta) => 1.0 / eta,
            None => estimate_lipschitz_bound(a, ws),
        }
    }

    /// Solves $\min_x \frac{1}{2}\|A x - y\|_2^2 + \lambda \|x\|_1$ using `ISTA` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_ista_with_workspace(
        &self,
        a: &DenseMatrix<f64>,
        y: &DenseVector<f64>,
        x0: &DenseVector<f64>,
        config: &ProximalConfig,
        ws: &mut ProximalWorkspace,
        x_out: &mut DenseVector<f64>,
    ) -> Result<ProximalStats, OptError> {
        validate_proximal_inputs(self.lambda, a, y, x0, config, ws, x_out)?;
        let backtrack = config.step_size.is_none();
        let mut l_curr = Self::initial_lipschitz(a, config, ws);
        x_out.copy_from(x0);
        let mut converged = false;
        let mut iter_done = 0;

        for iter in 0..config.max_iterations {
            ws.x_prev.copy_from(x_out);
            let f_z = compute_ax_minus_y_and_grad(
                a,
                ws.x_prev.as_slice(),
                y.as_slice(),
                ws.residual.as_mut_slice(),
                ws.grad.as_mut_slice(),
            );
            let step_in = ProximalStepInput {
                lambda: self.lambda,
                a,
                y: y.as_slice(),
                z: ws.x_prev.as_slice(),
                f_z,
                grad_z: ws.grad.as_slice(),
                backtrack,
            };
            let Some(eta) = proximal_step_with_backtracking(
                &step_in,
                &mut l_curr,
                ws.residual.as_mut_slice(),
                ws.x_cand.as_mut_slice(),
            ) else {
                x_out.copy_from(&ws.x_prev);
                iter_done = iter + 1;
                break;
            };
            x_out.copy_from(&ws.x_cand);
            let inv_eta = 1.0 / eta;
            let mut prox_grad_inf = 0.0_f64;
            for i in 0..x_out.len() {
                prox_grad_inf = prox_grad_inf.max((ws.x_prev[i] - x_out[i]).abs() * inv_eta);
            }
            iter_done = iter + 1;
            if prox_grad_inf <= config.tolerance {
                converged = true;
                break;
            }
        }
        let objective = evaluate_lasso_cost_in_place(
            self.lambda,
            a,
            x_out.as_slice(),
            y.as_slice(),
            ws.residual.as_mut_slice(),
        );
        Ok(ProximalStats {
            objective,
            iterations: iter_done,
            converged,
        })
    }

    #[verified_engine::verified]
    fn fista_extrapolate(
        ws: &mut ProximalWorkspace,
        x_out: &DenseVector<f64>,
        t_curr: f64,
        restart_dot: f64,
    ) -> f64 {
        let (t_next, beta) = if restart_dot > 0.0 {
            (1.0, 0.0)
        } else {
            let tn = 0.5 * (1.0 + ComplexField::sqrt(1.0 + 4.0 * t_curr * t_curr));
            (tn, (t_curr - 1.0) / tn)
        };
        for i in 0..x_out.len() {
            ws.y_extrap[i] = x_out[i] + beta * (x_out[i] - ws.x_prev[i]);
        }
        t_next
    }

    /// Solves $\min_x \frac{1}{2}\|A x - y\|_2^2 + \lambda \|x\|_1$ using `FISTA` with adaptive gradient restart.
    #[verified_engine::verified]
    pub fn solve_fista_with_workspace(
        &self,
        a: &DenseMatrix<f64>,
        y: &DenseVector<f64>,
        x0: &DenseVector<f64>,
        config: &ProximalConfig,
        ws: &mut ProximalWorkspace,
        x_out: &mut DenseVector<f64>,
    ) -> Result<ProximalStats, OptError> {
        validate_proximal_inputs(self.lambda, a, y, x0, config, ws, x_out)?;
        let backtrack = config.step_size.is_none();
        let mut l_curr = Self::initial_lipschitz(a, config, ws);
        x_out.copy_from(x0);
        ws.y_extrap.copy_from(x0);
        let mut t_curr = 1.0_f64;
        let mut converged = false;
        let mut iter_done = 0;

        for iter in 0..config.max_iterations {
            ws.x_prev.copy_from(x_out);
            let f_y = compute_ax_minus_y_and_grad(
                a,
                ws.y_extrap.as_slice(),
                y.as_slice(),
                ws.residual.as_mut_slice(),
                ws.grad.as_mut_slice(),
            );
            let step_in = ProximalStepInput {
                lambda: self.lambda,
                a,
                y: y.as_slice(),
                z: ws.y_extrap.as_slice(),
                f_z: f_y,
                grad_z: ws.grad.as_slice(),
                backtrack,
            };
            let Some(eta) = proximal_step_with_backtracking(
                &step_in,
                &mut l_curr,
                ws.residual.as_mut_slice(),
                ws.x_cand.as_mut_slice(),
            ) else {
                x_out.copy_from(&ws.x_prev);
                iter_done = iter + 1;
                break;
            };
            let mut restart_dot = 0.0_f64;
            for i in 0..x_out.len() {
                let x_new = ws.x_cand[i];
                restart_dot += (ws.y_extrap[i] - x_new) * (x_new - ws.x_prev[i]);
                x_out[i] = x_new;
            }
            iter_done = iter + 1;
            let prox_grad_inf = proximal_grad_inf_norm(
                self.lambda,
                a,
                y.as_slice(),
                x_out.as_slice(),
                eta,
                ws.residual.as_mut_slice(),
                ws.grad.as_mut_slice(),
            );
            if prox_grad_inf <= config.tolerance {
                converged = true;
                break;
            }
            t_curr = Self::fista_extrapolate(ws, x_out, t_curr, restart_dot);
        }
        let objective = evaluate_lasso_cost_in_place(
            self.lambda,
            a,
            x_out.as_slice(),
            y.as_slice(),
            ws.residual.as_mut_slice(),
        );
        Ok(ProximalStats {
            objective,
            iterations: iter_done,
            converged,
        })
    }

    /// Convenience wrapper allocating a [`ProximalWorkspace`] and solving via `ISTA`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve_ista(
        &self,
        a: &DenseMatrix<f64>,
        y: &DenseVector<f64>,
        x0: &DenseVector<f64>,
        config: &ProximalConfig,
    ) -> Result<ProximalSolution, OptError> {
        let mut ws = ProximalWorkspace::new(a.nrows(), a.ncols());
        let mut x = DenseVector::zeros(a.ncols());
        let stats = self.solve_ista_with_workspace(a, y, x0, config, &mut ws, &mut x)?;
        Ok(ProximalSolution {
            x,
            objective: stats.objective,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }

    /// Convenience wrapper allocating a [`ProximalWorkspace`] and solving via `FISTA`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve_fista(
        &self,
        a: &DenseMatrix<f64>,
        y: &DenseVector<f64>,
        x0: &DenseVector<f64>,
        config: &ProximalConfig,
    ) -> Result<ProximalSolution, OptError> {
        let mut ws = ProximalWorkspace::new(a.nrows(), a.ncols());
        let mut x = DenseVector::zeros(a.ncols());
        let stats = self.solve_fista_with_workspace(a, y, x0, config, &mut ws, &mut x)?;
        Ok(ProximalSolution {
            x,
            objective: stats.objective,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }
}
