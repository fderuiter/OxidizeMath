//! Limited-memory BFGS with box bounds (`L-BFGS-B`) using preallocated circular curvature
//! buffers and active-bound subspace masking.

use super::{
    BoxBounds, ConstrainedSolution, ConstrainedStats, OptimizationError, project_box_slice,
    projected_gradient_inf_norm, validate_line_search_params,
};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Configuration for [`LbfgsBSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbfgsBConfig {
    /// Maximum outer quasi-Newton iterations.
    pub max_iterations: usize,
    /// Projected-gradient infinity-norm convergence tolerance $\tau > 0$.
    pub tolerance: f64,
    /// Number of stored $(s_k, y_k)$ curvature pairs ($m \ge 1$).
    pub memory: usize,
    /// Armijo sufficient-decrease factor $c_1 \in (0, 1)$.
    pub armijo_c1: f64,
    /// Backtracking step shrink factor $\beta \in (0, 1)$.
    pub backtrack_beta: f64,
}

impl Default for LbfgsBConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        Self {
            max_iterations: 500,
            tolerance: 1e-7,
            memory: 8,
            armijo_c1: 1e-4,
            backtrack_beta: 0.5,
        }
    }
}

/// Reusable preallocated workspace for zero-allocation [`LbfgsBSolver`] runs.
#[derive(Debug, Clone)]
pub struct LbfgsBWorkspace {
    s_hist: DMatrix<f64>,
    y_hist: DMatrix<f64>,
    alpha_hist: Vec<f64>,
    rho_free: Vec<f64>,
    grad: DVector<f64>,
    grad_trial: DVector<f64>,
    x_trial: DVector<f64>,
    q_vec: DVector<f64>,
    dir: DVector<f64>,
    clamped: Vec<bool>,
    hist_len: usize,
    hist_head: usize,
}

impl LbfgsBWorkspace {
    /// Preallocates curvature history and scratch vectors for `dim` variables and `memory` pairs.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(dim: usize, memory: usize) -> Self {
        let cap = memory.max(1);
        Self {
            s_hist: DMatrix::zeros(dim, cap),
            y_hist: DMatrix::zeros(dim, cap),
            alpha_hist: vec![0.0; cap],
            rho_free: vec![0.0; cap],
            grad: DVector::zeros(dim),
            grad_trial: DVector::zeros(dim),
            x_trial: DVector::zeros(dim),
            q_vec: DVector::zeros(dim),
            dir: DVector::zeros(dim),
            clamped: vec![false; dim],
            hist_len: 0,
            hist_head: 0,
        }
    }

    #[verified_engine::verified]
    fn reset_history(&mut self) {
        self.hist_len = 0;
        self.hist_head = 0;
    }

    #[verified_engine::verified]
    fn push_trial_pair(&mut self, x_prev: &[f64]) {
        let cap = self.s_hist.ncols();
        let mut sy = 0.0;
        let mut s_norm_sq = 0.0;
        let mut y_norm_sq = 0.0;
        for (i, &xp) in x_prev.iter().enumerate() {
            let si = self.x_trial[i] - xp;
            let yi = self.grad_trial[i] - self.grad[i];
            sy += si * yi;
            s_norm_sq += si * si;
            y_norm_sq += yi * yi;
        }
        if sy <= 1e-10 * (s_norm_sq * y_norm_sq).sqrt() {
            return;
        }
        let slot = if self.hist_len < cap {
            let idx = (self.hist_head + self.hist_len) % cap;
            self.hist_len += 1;
            idx
        } else {
            let idx = self.hist_head;
            self.hist_head = (self.hist_head + 1) % cap;
            idx
        };
        for (i, &xp) in x_prev.iter().enumerate() {
            self.s_hist[(i, slot)] = self.x_trial[i] - xp;
            self.y_hist[(i, slot)] = self.grad_trial[i] - self.grad[i];
        }
    }
}

#[verified_engine::verified]
fn scale_steepest_descent(n: usize, ws: &mut LbfgsBWorkspace) {
    let mut norm_sq = 0.0;
    for i in 0..n {
        let g = if ws.clamped[i] { 0.0 } else { ws.grad[i] };
        ws.dir[i] = -g;
        norm_sq += g * g;
    }
    let scale = norm_sq.sqrt();
    if scale > 1.0 {
        let inv = 1.0 / scale;
        for i in 0..n {
            ws.dir[i] *= inv;
        }
    }
}

#[verified_engine::verified]
fn lbfgs_two_loop_backward(n: usize, ws: &mut LbfgsBWorkspace) -> f64 {
    let cap = ws.s_hist.ncols();
    for k in (0..ws.hist_len).rev() {
        let slot = (ws.hist_head + k) % cap;
        let mut sy = 0.0;
        let mut sq = 0.0;
        let mut ss = 0.0;
        let mut yy = 0.0;
        for i in 0..n {
            if !ws.clamped[i] {
                let si = ws.s_hist[(i, slot)];
                let yi = ws.y_hist[(i, slot)];
                sy += si * yi;
                sq += si * ws.q_vec[i];
                ss += si * si;
                yy += yi * yi;
            }
        }
        if sy > 1e-10 * (ss * yy).sqrt().max(1e-14) {
            let rho = 1.0 / sy;
            ws.rho_free[k] = rho;
            let alpha = rho * sq;
            ws.alpha_hist[k] = alpha;
            for i in 0..n {
                if !ws.clamped[i] {
                    ws.q_vec[i] -= alpha * ws.y_hist[(i, slot)];
                }
            }
        } else {
            ws.rho_free[k] = 0.0;
            ws.alpha_hist[k] = 0.0;
        }
    }
    let last_slot = (ws.hist_head + ws.hist_len - 1) % cap;
    let mut sy_last = 0.0;
    let mut yy_last = 0.0;
    for i in 0..n {
        if !ws.clamped[i] {
            sy_last += ws.s_hist[(i, last_slot)] * ws.y_hist[(i, last_slot)];
            yy_last += ws.y_hist[(i, last_slot)].powi(2);
        }
    }
    if sy_last > 1e-14 && yy_last > 1e-14 {
        (sy_last / yy_last).clamp(1e-8, 1e8)
    } else {
        1.0
    }
}

#[verified_engine::verified]
fn compute_masked_lbfgs_direction(x: &[f64], bounds: &BoxBounds, ws: &mut LbfgsBWorkspace) {
    let n = x.len();
    let cap = ws.s_hist.ncols();
    let bound_eps = 1e-12;
    for (i, &xi) in x.iter().enumerate() {
        let at_low = xi <= bounds.lower[i] + bound_eps && ws.grad[i] >= 0.0;
        let at_high = xi >= bounds.upper[i] - bound_eps && ws.grad[i] <= 0.0;
        ws.clamped[i] = at_low || at_high;
        ws.q_vec[i] = if ws.clamped[i] { 0.0 } else { ws.grad[i] };
    }
    if ws.hist_len == 0 {
        scale_steepest_descent(n, ws);
        return;
    }

    let gamma = lbfgs_two_loop_backward(n, ws);
    for i in 0..n {
        ws.dir[i] = if ws.clamped[i] {
            0.0
        } else {
            gamma * ws.q_vec[i]
        };
    }
    for k in 0..ws.hist_len {
        let rho = ws.rho_free[k];
        if rho == 0.0 {
            continue;
        }
        let slot = (ws.hist_head + k) % cap;
        let mut yr = 0.0;
        for i in 0..n {
            if !ws.clamped[i] {
                yr += ws.y_hist[(i, slot)] * ws.dir[i];
            }
        }
        let diff = ws.alpha_hist[k] - rho * yr;
        for i in 0..n {
            if !ws.clamped[i] {
                ws.dir[i] += ws.s_hist[(i, slot)] * diff;
            }
        }
    }

    let mut gd = 0.0;
    for i in 0..n {
        ws.dir[i] = -ws.dir[i];
        gd += ws.grad[i] * ws.dir[i];
    }
    if gd >= -1e-14 {
        ws.reset_history();
        scale_steepest_descent(n, ws);
    }
}

/// Box-constrained limited-memory quasi-Newton solver (`L-BFGS-B`):
///
/// $$
/// \min_{\mathbf{l} \le \mathbf{x} \le \mathbf{u}} f(\mathbf{x}), \qquad
/// H_k = \bigl(I - \rho_{k-1}\mathbf{s}_{k-1}\mathbf{y}_{k-1}^\top\bigr)^\top H_{k-1} \bigl(I - \rho_{k-1}\mathbf{s}_{k-1}\mathbf{y}_{k-1}^\top\bigr) + \rho_{k-1}\mathbf{s}_{k-1}\mathbf{s}_{k-1}^\top
/// $$
///
/// Reference: Byrd, Lu, Nocedal & Zhu (1995), *A Limited Memory Algorithm for Bound Constrained
/// Optimization*, DOI: 10.1137/0916069; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Masks active bound constraints before two-loop inverse-Hessian recursion, enforces cautious
/// positive curvature $\mathbf{s}_k^\top \mathbf{y}_k > 10^{-10}\|\mathbf{s}_k\|\|\mathbf{y}_k\|$,
/// falls back to projected steepest descent on non-descent directions, and performs zero heap
/// allocations inside [`LbfgsBSolver::solve_with_workspace`].
///
/// # Domain of Validity
/// Requires smooth $C^1$ objectives $f: [\mathbf{l}, \mathbf{u}] \to \mathbb{R}$ with finite initial
/// function and gradient evaluations.
///
/// # Examples
///
/// ```
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::math_scalars::DenseVector;
/// use math_explorer::pure_math::analysis::optimization::{BoxBounds, LbfgsBConfig, LbfgsBSolver};
///
/// let bounds = BoxBounds::uniform(2, 0.0, 0.75).unwrap();
/// let x0 = DenseVector::from_vec(vec![0.1, 0.1]);
/// let sol = LbfgsBSolver::new(LbfgsBConfig::default())
///     .solve(
///         |x, g| {
///             g[0] = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]);
///             g[1] = 200.0 * (x[1] - x[0] * x[0]);
///             (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
///         },
///         &x0,
///         &bounds,
///     )
///     .unwrap();
/// assert!(sol.converged);
/// assert!((sol.x[0] - 0.75).abs() < 1e-6);
/// assert!((sol.x[1] - 0.5625).abs() < 1e-5);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LbfgsBSolver {
    /// Solver configuration.
    pub config: LbfgsBConfig,
}

impl LbfgsBSolver {
    /// Constructs a new [`LbfgsBSolver`].
    #[verified_engine::verified]
    pub const fn new(config: LbfgsBConfig) -> Self {
        Self { config }
    }

    /// Minimizes `f_and_grad` over `bounds` using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace<F>(
        &self,
        mut f_and_grad: F,
        x0: &DVector<f64>,
        bounds: &BoxBounds,
        ws: &mut LbfgsBWorkspace,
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
            || self.config.memory == 0
        {
            return Err(OptimizationError::InvalidInput {
                reason: "L-BFGS-B tolerance and memory must be strictly positive".to_owned(),
            });
        }
        validate_line_search_params(self.config.armijo_c1, self.config.backtrack_beta)?;
        ws.reset_history();
        project_box_slice(
            x0.as_slice(),
            bounds.lower.as_slice(),
            bounds.upper.as_slice(),
            x_out.as_mut_slice(),
        )?;
        let mut fx = f_and_grad(x_out.as_slice(), ws.grad.as_mut_slice());
        if !fx.is_finite() || !ws.grad.iter().all(|v| v.is_finite()) {
            return Err(OptimizationError::InvalidInput {
                reason: "initial L-BFGS-B objective or gradient is non-finite".to_owned(),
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
            compute_masked_lbfgs_direction(x_out.as_slice(), bounds, ws);
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for _ in 0..42 {
                let mut dir_dot = 0.0;
                for i in 0..n {
                    let cand = (x_out[i] + alpha * ws.dir[i])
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
                    ws.push_trial_pair(x_out.as_slice());
                    x_out.copy_from(&ws.x_trial);
                    ws.grad.copy_from(&ws.grad_trial);
                    fx = f_trial;
                    accepted = true;
                    break;
                }
                alpha *= self.config.backtrack_beta;
            }
            if !accepted {
                ws.reset_history();
                let pg_end =
                    projected_gradient_inf_norm(x_out.as_slice(), ws.grad.as_slice(), bounds);
                if pg_end <= 10.0 * self.config.tolerance {
                    return Ok(ConstrainedStats {
                        objective: fx,
                        projected_grad_norm: pg_end,
                        iterations: iter + 1,
                        converged: true,
                    });
                }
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

// [cite:pure_math]
