//! Proximal splitting solvers (`ISTA` and `FISTA`) with soft-thresholding and
//! preallocated zero-allocation workspaces for [`L1RegularizedLeastSquares`].

use super::OptimizationError;
use nalgebra::{DMatrix, DVector};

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
#[derive(Debug, Clone, PartialEq)]
pub struct ProximalSolution {
    /// Optimal sparse parameter vector $x^*$.
    pub x: DVector<f64>,
    /// Final objective value.
    pub objective: f64,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Whether the solver converged within `max_iterations`.
    pub converged: bool,
}

/// Reusable preallocated scratch buffers for zero-allocation `ISTA` and `FISTA` solves.
#[derive(Debug, Clone)]
pub struct ProximalWorkspace {
    residual: DVector<f64>,
    grad: DVector<f64>,
    x_prev: DVector<f64>,
    y_extrap: DVector<f64>,
    power_v: DVector<f64>,
}

impl ProximalWorkspace {
    /// Allocates reusable buffers sized for an `nrows x ncols` design matrix $A$.
    #[verified_engine::verified]
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            residual: DVector::zeros(nrows),
            grad: DVector::zeros(ncols),
            x_prev: DVector::zeros(ncols),
            y_extrap: DVector::zeros(ncols),
            power_v: DVector::zeros(ncols),
        }
    }
}

/// Evaluates the scalar proximal soft-thresholding operator $\mathcal{S}_\tau(z) = \operatorname{sign}(z)\max(|z| - \tau, 0)$.
#[inline]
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

#[doc = include_str!("../../../../../../../docs/math_specs/snippets/opt_l1_lsq.md")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L1RegularizedLeastSquares {
    lambda: f64,
}

#[verified_engine::verified]
fn mat_vec_residual(a: &DMatrix<f64>, x: &[f64], y: &[f64], residual: &mut [f64]) {
    residual.copy_from_slice(y);
    for (c, &xc) in x.iter().enumerate() {
        if xc != 0.0 {
            let col = a.column(c);
            for (r, res) in residual.iter_mut().enumerate() {
                *res -= col[r] * xc;
            }
        }
    }
}

#[verified_engine::verified]
fn compute_ax_minus_y_and_grad(
    a: &DMatrix<f64>,
    x: &[f64],
    y: &[f64],
    residual: &mut [f64],
    grad: &mut [f64],
) {
    for (r, res) in residual.iter_mut().enumerate() {
        *res = -y[r];
    }
    for (c, &xc) in x.iter().enumerate() {
        if xc != 0.0 {
            let col = a.column(c);
            for (r, res) in residual.iter_mut().enumerate() {
                *res += col[r] * xc;
            }
        }
    }
    for (c, g) in grad.iter_mut().enumerate() {
        let col = a.column(c);
        let mut acc = 0.0;
        for (r, &res) in residual.iter().enumerate() {
            acc += col[r] * res;
        }
        *g = acc;
    }
}

#[verified_engine::verified]
fn estimate_lipschitz_bound(a: &DMatrix<f64>, ws: &mut ProximalWorkspace) -> f64 {
    let ncols = a.ncols();
    if ncols == 0 || a.nrows() == 0 {
        return 1.0;
    }
    let mut v_norm_sq = 0.0;
    for c in 0..ncols {
        let val = 0.5 + (((c + 1) as f64) * 0.618_033_988_749_894_9).fract();
        ws.power_v[c] = val;
        v_norm_sq += val * val;
    }
    let inv_norm = 1.0 / v_norm_sq.sqrt().max(1e-15);
    for c in 0..ncols {
        ws.power_v[c] *= inv_norm;
    }
    let mut rayleigh = 0.0;
    for _ in 0..32 {
        ws.residual.fill(0.0);
        for c in 0..ncols {
            let vc = ws.power_v[c];
            let col = a.column(c);
            for r in 0..a.nrows() {
                ws.residual[r] += col[r] * vc;
            }
        }
        for c in 0..ncols {
            let col = a.column(c);
            let mut acc = 0.0;
            for r in 0..a.nrows() {
                acc += col[r] * ws.residual[r];
            }
            ws.grad[c] = acc;
        }
        let norm = ws.grad.norm();
        if norm <= 1e-15 || !norm.is_finite() {
            break;
        }
        rayleigh = norm;
        for c in 0..ncols {
            ws.power_v[c] = ws.grad[c] / norm;
        }
    }
    let frob_sq: f64 = a.iter().map(|v| v * v).sum();
    let base = if rayleigh > 1e-15 {
        (1.02 * rayleigh).min(frob_sq.max(rayleigh))
    } else {
        frob_sq
    };
    base.max(1e-12)
}

#[verified_engine::verified]
fn validate_proximal_inputs(
    lambda: f64,
    a: &DMatrix<f64>,
    y: &DVector<f64>,
    x0: &DVector<f64>,
    config: &ProximalConfig,
    ws: &ProximalWorkspace,
    x_out: &DVector<f64>,
) -> Result<(), OptimizationError> {
    if a.nrows() != y.len() {
        return Err(OptimizationError::DimensionMismatch {
            expected: a.nrows(),
            actual: y.len(),
        });
    }
    if a.ncols() != x0.len() || x_out.len() != a.ncols() {
        return Err(OptimizationError::DimensionMismatch {
            expected: a.ncols(),
            actual: if a.ncols() != x0.len() {
                x0.len()
            } else {
                x_out.len()
            },
        });
    }
    if ws.residual.len() != a.nrows() || ws.grad.len() != a.ncols() {
        return Err(OptimizationError::DimensionMismatch {
            expected: a.ncols(),
            actual: ws.grad.len(),
        });
    }
    if !lambda.is_finite()
        || lambda < 0.0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.0
        || !a.iter().all(|v| v.is_finite())
        || !y.iter().all(|v| v.is_finite())
        || !x0.iter().all(|v| v.is_finite())
    {
        return Err(OptimizationError::InvalidInput {
            reason: "proximal inputs must be finite with lambda >= 0 and tolerance > 0".to_owned(),
        });
    }
    if let Some(eta) = config.step_size
        && (!eta.is_finite() || eta <= 0.0)
    {
        return Err(OptimizationError::InvalidInput {
            reason: "explicit proximal step_size must be finite and strictly positive".to_owned(),
        });
    }
    Ok(())
}

#[verified_engine::verified]
fn evaluate_lasso_cost_in_place(
    lambda: f64,
    a: &DMatrix<f64>,
    x: &[f64],
    y: &[f64],
    residual: &mut [f64],
) -> f64 {
    for (r, res) in residual.iter_mut().enumerate() {
        *res = -y[r];
    }
    for (c, &xc) in x.iter().enumerate() {
        if xc != 0.0 {
            let col = a.column(c);
            for (r, res) in residual.iter_mut().enumerate() {
                *res += col[r] * xc;
            }
        }
    }
    let l2_sq: f64 = residual.iter().map(|v| v * v).sum();
    let l1: f64 = x.iter().map(|v| v.abs()).sum();
    0.5 * l2_sq + lambda * l1
}

impl L1RegularizedLeastSquares {
    /// Constructs an $L_1$-regularized least-squares objective with penalty weight `lambda`.
    #[verified_engine::verified]
    pub fn new(lambda: f64) -> Self {
        Self { lambda }
    }

    /// Returns the configured $L_1$ regularization penalty $\lambda$.
    #[verified_engine::verified]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Evaluates $\frac{1}{2}\|A x - y\|_2^2 + \lambda \|x\|_1$.
    #[verified_engine::verified]
    pub fn cost(&mut self, a: &DMatrix<f64>, x: &DVector<f64>, y: &DVector<f64>) -> f64 {
        let mut residual = DVector::zeros(y.len());
        mat_vec_residual(a, x.as_slice(), y.as_slice(), residual.as_mut_slice());
        let l2_term = 0.5 * residual.norm_squared();
        let l1_term = x.iter().map(|v| v.abs()).sum::<f64>();
        l2_term + self.lambda * l1_term
    }

    /// Solves $\min_x \frac{1}{2}\|A x - y\|_2^2 + \lambda \|x\|_1$ using Iterative Shrinkage-Thresholding (`ISTA`)
    /// with zero heap allocations inside the solver loop.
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
        validate_proximal_inputs(self.lambda, a, y, x0, config, ws, x_out)?;
        let eta = config
            .step_size
            .unwrap_or_else(|| 1.0 / estimate_lipschitz_bound(a, ws));
        let thresh = eta * self.lambda;
        x_out.copy_from(x0);
        let mut converged = false;
        let mut iter_done = 0;

        for iter in 0..config.max_iterations {
            ws.x_prev.copy_from(x_out);
            compute_ax_minus_y_and_grad(
                a,
                x_out.as_slice(),
                y.as_slice(),
                ws.residual.as_mut_slice(),
                ws.grad.as_mut_slice(),
            );
            let mut max_diff = 0.0_f64;
            for (i, xi) in x_out.as_mut_slice().iter_mut().enumerate() {
                let candidate = soft_threshold(*xi - eta * ws.grad[i], thresh);
                if !candidate.is_finite() {
                    x_out.copy_from(&ws.x_prev);
                    break;
                }
                max_diff = max_diff.max((candidate - *xi).abs());
                *xi = candidate;
            }
            iter_done = iter + 1;
            if max_diff <= config.tolerance {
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

    /// Solves $\min_x \frac{1}{2}\|A x - y\|_2^2 + \lambda \|x\|_1$ using Fast Iterative Shrinkage-Thresholding (`FISTA`,
    /// Beck & Teboulle 2009) with adaptive gradient restart and zero heap allocations inside the loop.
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
        validate_proximal_inputs(self.lambda, a, y, x0, config, ws, x_out)?;
        let eta = config
            .step_size
            .unwrap_or_else(|| 1.0 / estimate_lipschitz_bound(a, ws));
        let thresh = eta * self.lambda;
        x_out.copy_from(x0);
        ws.y_extrap.copy_from(x0);
        let mut t_curr = 1.0_f64;
        let mut converged = false;
        let mut iter_done = 0;

        for iter in 0..config.max_iterations {
            ws.x_prev.copy_from(x_out);
            compute_ax_minus_y_and_grad(
                a,
                ws.y_extrap.as_slice(),
                y.as_slice(),
                ws.residual.as_mut_slice(),
                ws.grad.as_mut_slice(),
            );
            let mut max_diff = 0.0_f64;
            let mut restart_dot = 0.0_f64;
            for i in 0..x_out.len() {
                let x_new = soft_threshold(ws.y_extrap[i] - eta * ws.grad[i], thresh);
                if !x_new.is_finite() {
                    x_out.copy_from(&ws.x_prev);
                    break;
                }
                let dx = x_new - ws.x_prev[i];
                max_diff = max_diff.max(dx.abs());
                restart_dot += (ws.y_extrap[i] - x_new) * dx;
                x_out[i] = x_new;
            }
            iter_done = iter + 1;
            if max_diff <= config.tolerance {
                converged = true;
                break;
            }
            let t_next = if restart_dot > 0.0 {
                1.0
            } else {
                0.5 * (1.0 + (1.0 + 4.0 * t_curr * t_curr).sqrt())
            };
            let beta = if restart_dot > 0.0 {
                0.0
            } else {
                (t_curr - 1.0) / t_next
            };
            for i in 0..x_out.len() {
                ws.y_extrap[i] = x_out[i] + beta * (x_out[i] - ws.x_prev[i]);
            }
            t_curr = t_next;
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
    #[verified_engine::verified]
    pub fn solve_ista(
        &self,
        a: &DMatrix<f64>,
        y: &DVector<f64>,
        x0: &DVector<f64>,
        config: &ProximalConfig,
    ) -> Result<ProximalSolution, OptimizationError> {
        let mut ws = ProximalWorkspace::new(a.nrows(), a.ncols());
        let mut x = DVector::zeros(a.ncols());
        let stats = self.solve_ista_with_workspace(a, y, x0, config, &mut ws, &mut x)?;
        Ok(ProximalSolution {
            x,
            objective: stats.objective,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }

    /// Convenience wrapper allocating a [`ProximalWorkspace`] and solving via `FISTA`.
    #[verified_engine::verified]
    pub fn solve_fista(
        &self,
        a: &DMatrix<f64>,
        y: &DVector<f64>,
        x0: &DVector<f64>,
        config: &ProximalConfig,
    ) -> Result<ProximalSolution, OptimizationError> {
        let mut ws = ProximalWorkspace::new(a.nrows(), a.ncols());
        let mut x = DVector::zeros(a.ncols());
        let stats = self.solve_fista_with_workspace(a, y, x0, config, &mut ws, &mut x)?;
        Ok(ProximalSolution {
            x,
            objective: stats.objective,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }
}

// [cite:pure_math]
