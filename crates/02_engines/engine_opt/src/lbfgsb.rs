// [cite:engine_opt]
//! Limited-memory BFGS with box bounds (`L-BFGS-B`) using preallocated circular curvature
//! buffers and active-bound subspace masking.

use crate::box_bounds::{
    BoxBounds, ConstrainedSolution, ConstrainedStats, project_box_slice,
    projected_gradient_inf_norm_slices, validate_line_search_params,
};
use crate::error::OptError;
use alloc::vec;
use alloc::vec::Vec;
use math_scalars::{ComplexField, DenseMatrix, DenseVector};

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
    s_hist: DenseMatrix<f64>,
    y_hist: DenseMatrix<f64>,
    alpha_hist: Vec<f64>,
    rho_free: Vec<f64>,
    grad: DenseVector<f64>,
    grad_trial: DenseVector<f64>,
    x_trial: DenseVector<f64>,
    q_vec: DenseVector<f64>,
    dir: DenseVector<f64>,
    clamped: Vec<bool>,
    hist_len: usize,
    hist_head: usize,
}

impl LbfgsBWorkspace {
    /// Preallocates curvature history and scratch vectors for `dim` variables and `memory` pairs.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(dim: usize, memory: usize) -> Self {
        let cap = memory.max(1);
        Self {
            s_hist: DenseMatrix::zeros(dim, cap),
            y_hist: DenseMatrix::zeros(dim, cap),
            alpha_hist: vec![0.0; cap],
            rho_free: vec![0.0; cap],
            grad: DenseVector::zeros(dim),
            grad_trial: DenseVector::zeros(dim),
            x_trial: DenseVector::zeros(dim),
            q_vec: DenseVector::zeros(dim),
            dir: DenseVector::zeros(dim),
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
        if sy <= 1e-10 * ComplexField::sqrt(s_norm_sq * y_norm_sq) {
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
    let scale = ComplexField::sqrt(norm_sq);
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
        let (mut sy, mut sq, mut ss, mut yy) = (0.0, 0.0, 0.0, 0.0);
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
        if sy > 1e-10 * ComplexField::sqrt(ss * yy).max(1e-14) {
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
    let (mut sy_last, mut yy_last) = (0.0, 0.0);
    for i in 0..n {
        if !ws.clamped[i] {
            let yi = ws.y_hist[(i, last_slot)];
            sy_last += ws.s_hist[(i, last_slot)] * yi;
            yy_last += yi * yi;
        }
    }
    if sy_last > 1e-14 && yy_last > 1e-14 {
        (sy_last / yy_last).clamp(1e-8, 1e8)
    } else {
        1.0
    }
}

#[verified_engine::verified]
fn compute_masked_lbfgs_direction(
    x: &[f64],
    lower: &[f64],
    upper: &[f64],
    ws: &mut LbfgsBWorkspace,
) {
    let n = x.len();
    let cap = ws.s_hist.ncols();
    let bound_eps = 1e-12;
    for (i, &xi) in x.iter().enumerate() {
        let at_low = xi <= lower[i] + bound_eps && ws.grad[i] >= 0.0;
        let at_high = xi >= upper[i] - bound_eps && ws.grad[i] <= 0.0;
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

#[verified_engine::verified]
fn armijo_projected_line_search<F: FnMut(&[f64], &mut [f64]) -> f64>(
    f_and_grad: &mut F,
    cfg: &LbfgsBConfig,
    lower: &[f64],
    upper: &[f64],
    ws: &mut LbfgsBWorkspace,
    x_out: &mut DenseVector<f64>,
    fx: &mut f64,
) -> bool {
    let n = lower.len();
    let mut alpha = 1.0_f64;
    for _ in 0..42 {
        let mut dir_dot = 0.0;
        for i in 0..n {
            let cand = (x_out[i] + alpha * ws.dir[i]).max(lower[i]).min(upper[i]);
            ws.x_trial[i] = cand;
            dir_dot += ws.grad[i] * (cand - x_out[i]);
        }
        let f_trial = f_and_grad(ws.x_trial.as_slice(), ws.grad_trial.as_mut_slice());
        if f_trial.is_finite()
            && ws.grad_trial.iter().all(|v| v.is_finite())
            && f_trial <= *fx + cfg.armijo_c1 * dir_dot
        {
            ws.push_trial_pair(x_out.as_slice());
            x_out.copy_from(&ws.x_trial);
            ws.grad.copy_from(&ws.grad_trial);
            *fx = f_trial;
            return true;
        }
        alpha *= cfg.backtrack_beta;
    }
    false
}

/// Box-constrained limited-memory quasi-Newton solver (`L-BFGS-B`).
///
/// Reference: Byrd, Lu, Nocedal & Zhu (1995), *A Limited Memory Algorithm for Bound Constrained
/// Optimization*, DOI: 10.1137/0916069; [`docs/math_specs/engine_opt.md`](../../../../docs/math_specs/engine_opt.md).
///
/// # Stability
/// Masks active bound constraints before two-loop inverse-Hessian recursion, enforces cautious
/// positive curvature, falls back to projected steepest descent on non-descent directions, and
/// executes zero heap allocations inside [`LbfgsBSolver::solve_with_workspace`].
///
/// # Domain of Validity
/// Requires smooth $C^1$ objectives $f: [\mathbf{l}, \mathbf{u}] \to \mathbb{R}$ with finite initial
/// function and gradient evaluations.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LbfgsBSolver {
    /// Solver configuration.
    pub config: LbfgsBConfig,
}

impl LbfgsBSolver {
    /// Constructs a new [`LbfgsBSolver`].
    #[must_use]
    #[verified_engine::verified]
    pub const fn new(config: LbfgsBConfig) -> Self {
        Self { config }
    }

    /// Minimizes `f_and_grad` over `bounds` using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace<F>(
        &self,
        f_and_grad: F,
        x0: &DenseVector<f64>,
        bounds: &BoxBounds,
        ws: &mut LbfgsBWorkspace,
        x_out: &mut DenseVector<f64>,
    ) -> Result<ConstrainedStats, OptError>
    where
        F: FnMut(&[f64], &mut [f64]) -> f64,
    {
        self.solve_slices_with_workspace(
            f_and_grad,
            x0,
            bounds.lower.as_slice(),
            bounds.upper.as_slice(),
            ws,
            x_out,
        )
    }

    /// Minimizes `f_and_grad` over raw `[lower, upper]` slices using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_slices_with_workspace<F>(
        &self,
        mut f_and_grad: F,
        x0: &DenseVector<f64>,
        lower: &[f64],
        upper: &[f64],
        ws: &mut LbfgsBWorkspace,
        x_out: &mut DenseVector<f64>,
    ) -> Result<ConstrainedStats, OptError>
    where
        F: FnMut(&[f64], &mut [f64]) -> f64,
    {
        let n = lower.len();
        if upper.len() != n || x0.len() != n || x_out.len() != n || ws.grad.len() != n {
            return Err(OptError::InvalidDimension);
        }
        if !self.config.tolerance.is_finite()
            || self.config.tolerance <= 0.0
            || self.config.memory == 0
        {
            return Err(OptError::InvalidParameter);
        }
        validate_line_search_params(self.config.armijo_c1, self.config.backtrack_beta)?;
        ws.reset_history();
        project_box_slice(x0.as_slice(), lower, upper, x_out.as_mut_slice())?;
        let mut fx = f_and_grad(x_out.as_slice(), ws.grad.as_mut_slice());
        if !fx.is_finite() || !ws.grad.iter().all(|v| v.is_finite()) {
            return Err(OptError::NonFiniteInput);
        }

        for iter in 0..self.config.max_iterations {
            let pg = projected_gradient_inf_norm_slices(
                x_out.as_slice(),
                ws.grad.as_slice(),
                lower,
                upper,
            );
            if pg <= self.config.tolerance {
                return Ok(ConstrainedStats {
                    objective: fx,
                    projected_grad_norm: pg,
                    iterations: iter,
                    converged: true,
                });
            }
            compute_masked_lbfgs_direction(x_out.as_slice(), lower, upper, ws);
            if !armijo_projected_line_search(
                &mut f_and_grad,
                &self.config,
                lower,
                upper,
                ws,
                x_out,
                &mut fx,
            ) {
                ws.reset_history();
                let pg_end = projected_gradient_inf_norm_slices(
                    x_out.as_slice(),
                    ws.grad.as_slice(),
                    lower,
                    upper,
                );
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
        let pg_end =
            projected_gradient_inf_norm_slices(x_out.as_slice(), ws.grad.as_slice(), lower, upper);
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
        x0: &DenseVector<f64>,
        bounds: &BoxBounds,
    ) -> Result<ConstrainedSolution, OptError>
    where
        F: FnMut(&[f64], &mut [f64]) -> f64,
    {
        let mut ws = LbfgsBWorkspace::new(bounds.dim(), self.config.memory.max(1));
        let mut x = DenseVector::zeros(bounds.dim());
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
