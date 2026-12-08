//! Derivative-free n-dimensional Nelder-Mead simplex minimization with preallocated
//! vertex buffers and zero heap allocations inside [`NelderMeadSolver::solve_with_workspace`].

use super::OptimizationError;
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Configuration for [`NelderMeadSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NelderMeadConfig {
    /// Maximum simplex iterations.
    pub max_iterations: usize,
    /// Simplex diameter and function-value spread tolerance $\tau > 0$.
    pub tolerance: f64,
    /// Initial coordinate perturbation $\delta > 0$ used to build the $(n+1)$-vertex simplex around $x_0$.
    pub initial_step: f64,
    /// Reflection coefficient $\alpha > 0$ (standard `1.0`).
    pub alpha: f64,
    /// Expansion coefficient $\gamma > 1$ (standard `2.0`).
    pub gamma: f64,
    /// Contraction coefficient $\rho \in (0, 1)$ (standard `0.5`).
    pub rho: f64,
    /// Shrink coefficient $\sigma \in (0, 1)$ (standard `0.5`).
    pub sigma: f64,
}

impl Default for NelderMeadConfig {
    #[verified_engine::verified]
    fn default() -> Self {
        Self {
            max_iterations: 2_000,
            tolerance: 1e-8,
            initial_step: 0.25,
            alpha: 1.0,
            gamma: 2.0,
            rho: 0.5,
            sigma: 0.5,
        }
    }
}

/// Copy convergence summary returned by [`NelderMeadSolver::solve_with_workspace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NelderMeadStats {
    /// Best objective value $f(x^*)$.
    pub objective: f64,
    /// Number of simplex iterations executed.
    pub iterations: usize,
    /// Whether simplex diameter and value spread dropped below `tolerance`.
    pub converged: bool,
}

/// Owned solution returned by [`NelderMeadSolver::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct NelderMeadSolution {
    /// Best vertex $x^* \in \mathbb{R}^n$.
    pub x: DVector<f64>,
    /// Objective value $f(x^*)$.
    pub objective: f64,
    /// Simplex iterations executed.
    pub iterations: usize,
    /// Whether convergence criteria were satisfied.
    pub converged: bool,
}

/// Preallocated $(n + 1) \times n$ simplex workspace for zero-allocation [`NelderMeadSolver`] runs.
#[derive(Debug, Clone)]
pub struct NelderMeadWorkspace {
    vertices: DMatrix<f64>,
    f_vals: Vec<f64>,
    order: Vec<usize>,
    centroid: DVector<f64>,
    x_refl: DVector<f64>,
    x_trial: DVector<f64>,
    x_buf: DVector<f64>,
}

impl NelderMeadWorkspace {
    /// Preallocates simplex vertices and trial points for dimension `dim`.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(dim: usize) -> Self {
        let nv = dim + 1;
        Self {
            vertices: DMatrix::zeros(dim, nv),
            f_vals: vec![0.0; nv],
            order: (0..nv).collect(),
            centroid: DVector::zeros(dim),
            x_refl: DVector::zeros(dim),
            x_trial: DVector::zeros(dim),
            x_buf: DVector::zeros(dim),
        }
    }

    #[verified_engine::verified]
    fn sort_order(&mut self) {
        for i in 1..self.order.len() {
            let key = self.order[i];
            let f_key = self.f_vals[key];
            let mut j = i;
            while j > 0 && self.f_vals[self.order[j - 1]] > f_key {
                self.order[j] = self.order[j - 1];
                j -= 1;
            }
            self.order[j] = key;
        }
    }
}

#[verified_engine::verified]
fn eval_finite_guarded<F: FnMut(&[f64]) -> f64>(f: &mut F, x: &[f64]) -> f64 {
    if !x.iter().all(|v| v.is_finite()) {
        return 1e300;
    }
    let val = f(x);
    if val.is_finite() { val } else { 1e300 }
}

#[verified_engine::verified]
fn step_nelder_mead_simplex<F: FnMut(&[f64]) -> f64>(
    f: &mut F,
    cfg: &NelderMeadConfig,
    ws: &mut NelderMeadWorkspace,
) {
    let n = ws.centroid.len();
    let best = ws.order[0];
    let second_worst = ws.order[n - 1];
    let worst = ws.order[n];

    ws.centroid.fill(0.0);
    for &idx in &ws.order[..n] {
        for d in 0..n {
            ws.centroid[d] += ws.vertices[(d, idx)];
        }
    }
    let inv_n = 1.0 / (n as f64);
    for d in 0..n {
        ws.centroid[d] *= inv_n;
        ws.x_refl[d] = ws.centroid[d] + cfg.alpha * (ws.centroid[d] - ws.vertices[(d, worst)]);
    }
    let f_refl = eval_finite_guarded(f, ws.x_refl.as_slice());

    if f_refl >= ws.f_vals[best] && f_refl < ws.f_vals[second_worst] {
        for d in 0..n {
            ws.vertices[(d, worst)] = ws.x_refl[d];
        }
        ws.f_vals[worst] = f_refl;
        return;
    }

    if f_refl < ws.f_vals[best] {
        for d in 0..n {
            ws.x_trial[d] = ws.centroid[d] + cfg.gamma * (ws.x_refl[d] - ws.centroid[d]);
        }
        let f_exp = eval_finite_guarded(f, ws.x_trial.as_slice());
        if f_exp < f_refl {
            for d in 0..n {
                ws.vertices[(d, worst)] = ws.x_trial[d];
            }
            ws.f_vals[worst] = f_exp;
        } else {
            for d in 0..n {
                ws.vertices[(d, worst)] = ws.x_refl[d];
            }
            ws.f_vals[worst] = f_refl;
        }
        return;
    }

    if f_refl < ws.f_vals[worst] {
        for d in 0..n {
            ws.x_trial[d] = ws.centroid[d] + cfg.rho * (ws.x_refl[d] - ws.centroid[d]);
        }
        let f_oc = eval_finite_guarded(f, ws.x_trial.as_slice());
        if f_oc <= f_refl {
            for d in 0..n {
                ws.vertices[(d, worst)] = ws.x_trial[d];
            }
            ws.f_vals[worst] = f_oc;
            return;
        }
    } else {
        for d in 0..n {
            ws.x_trial[d] = ws.centroid[d] - cfg.rho * (ws.centroid[d] - ws.vertices[(d, worst)]);
        }
        let f_ic = eval_finite_guarded(f, ws.x_trial.as_slice());
        if f_ic < ws.f_vals[worst] {
            for d in 0..n {
                ws.vertices[(d, worst)] = ws.x_trial[d];
            }
            ws.f_vals[worst] = f_ic;
            return;
        }
    }

    for k in 1..=n {
        let v_idx = ws.order[k];
        for d in 0..n {
            let shrunk = ws.vertices[(d, best)]
                + cfg.sigma * (ws.vertices[(d, v_idx)] - ws.vertices[(d, best)]);
            ws.vertices[(d, v_idx)] = shrunk;
            ws.x_buf[d] = shrunk;
        }
        ws.f_vals[v_idx] = eval_finite_guarded(f, ws.x_buf.as_slice());
    }
}

/// Derivative-free Nelder-Mead amoeba simplex minimizer on $\mathbb{R}^n$:
///
/// $$
/// \mathbf{x}_r = \bar{\mathbf{x}} + \alpha(\bar{\mathbf{x}} - \mathbf{x}_{n+1}), \quad
/// \mathbf{x}_e = \bar{\mathbf{x}} + \gamma(\mathbf{x}_r - \bar{\mathbf{x}}), \quad
/// \mathbf{x}_c = \bar{\mathbf{x}} \pm \rho(\mathbf{x}_r - \bar{\mathbf{x}})
/// $$
///
/// Reference: Nelder & Mead (1965), *A Simplex Method for Function Minimization*,
/// DOI: 10.1093/comjnl/7.4.308; Lagarias et al. (1998), DOI: 10.1137/S1052623496303470;
/// [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Non-finite objective evaluations are penalized cleanly ($10^{300}$) without corrupting simplex
/// vertices, and in-place insertion sorting over $(n+1)$ vertex indices executes with zero heap
/// allocations inside [`NelderMeadSolver::solve_with_workspace`].
///
/// # Domain of Validity
/// Designed for low-to-moderate dimensional ($1 \le n \le 32$) continuous, possibly non-smooth
/// scalar objectives where analytical gradients are unavailable.
///
/// # Examples
///
/// ```
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::math_scalars::DenseVector;
/// use math_explorer::pure_math::analysis::optimization::{NelderMeadConfig, NelderMeadSolver};
///
/// let x0 = DenseVector::from_vec(vec![-1.2, 1.0]);
/// let sol = NelderMeadSolver::new(NelderMeadConfig::default())
///     .solve(|x| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2), &x0)
///     .unwrap();
/// assert!(sol.converged);
/// assert!((sol.x[0] - 1.0).abs() < 1e-4);
/// assert!((sol.x[1] - 1.0).abs() < 1e-4);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NelderMeadSolver {
    /// Simplex reflection, expansion, contraction, and tolerance configuration.
    pub config: NelderMeadConfig,
}

impl NelderMeadSolver {
    /// Creates a new [`NelderMeadSolver`].
    #[verified_engine::verified]
    pub const fn new(config: NelderMeadConfig) -> Self {
        Self { config }
    }

    /// Minimizes `f` starting from `x0` using preallocated `ws` with zero heap allocations.
    #[verified_engine::verified]
    pub fn solve_with_workspace<F>(
        &self,
        mut f: F,
        x0: &DVector<f64>,
        ws: &mut NelderMeadWorkspace,
        x_out: &mut DVector<f64>,
    ) -> Result<NelderMeadStats, OptimizationError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let n = x0.len();
        if n == 0 || x_out.len() != n || ws.centroid.len() != n {
            return Err(OptimizationError::DimensionMismatch {
                expected: ws.centroid.len().max(1),
                actual: n,
            });
        }
        if !self.config.tolerance.is_finite()
            || self.config.tolerance <= 0.0
            || !self.config.initial_step.is_finite()
            || self.config.initial_step <= 0.0
            || !self.config.alpha.is_finite()
            || self.config.alpha <= 0.0
            || !self.config.gamma.is_finite()
            || self.config.gamma <= 1.0
            || !self.config.rho.is_finite()
            || self.config.rho <= 0.0
            || self.config.rho >= 1.0
            || !self.config.sigma.is_finite()
            || self.config.sigma <= 0.0
            || self.config.sigma >= 1.0
            || !x0.iter().all(|v| v.is_finite())
        {
            return Err(OptimizationError::InvalidInput {
                reason: "Nelder-Mead x0 and simplex coefficients must be finite and within domain"
                    .to_owned(),
            });
        }

        for (i, slot) in ws.order.iter_mut().enumerate() {
            *slot = i;
        }
        for d in 0..n {
            ws.vertices[(d, 0)] = x0[d];
            ws.x_buf[d] = x0[d];
        }
        let f0 = f(ws.x_buf.as_slice());
        if !f0.is_finite() {
            return Err(OptimizationError::InvalidInput {
                reason: "initial Nelder-Mead objective evaluation is non-finite".to_owned(),
            });
        }
        ws.f_vals[0] = f0;

        for k in 1..=n {
            for d in 0..n {
                let mut val = x0[d];
                if d + 1 == k {
                    let scale = if val.abs() > 1.0 { val.abs() } else { 1.0 };
                    val += self.config.initial_step * scale;
                }
                ws.vertices[(d, k)] = val;
                ws.x_buf[d] = val;
            }
            ws.f_vals[k] = eval_finite_guarded(&mut f, ws.x_buf.as_slice());
        }
        ws.sort_order();

        let mut converged = false;
        let mut iters = 0;
        for iter in 0..self.config.max_iterations {
            let best = ws.order[0];
            let worst = ws.order[n];
            let f_spread = (ws.f_vals[worst] - ws.f_vals[best]).abs();
            let mut max_diam = 0.0_f64;
            for k in 1..=n {
                let vk = ws.order[k];
                for d in 0..n {
                    max_diam = max_diam.max((ws.vertices[(d, vk)] - ws.vertices[(d, best)]).abs());
                }
            }
            if f_spread <= self.config.tolerance && max_diam <= self.config.tolerance {
                converged = true;
                iters = iter;
                break;
            }
            step_nelder_mead_simplex(&mut f, &self.config, ws);
            ws.sort_order();
            iters = iter + 1;
        }

        let best = ws.order[0];
        for d in 0..n {
            x_out[d] = ws.vertices[(d, best)];
        }
        Ok(NelderMeadStats {
            objective: ws.f_vals[best],
            iterations: iters,
            converged,
        })
    }

    /// Convenience wrapper allocating [`NelderMeadWorkspace`] and returning [`NelderMeadSolution`].
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn solve<F>(&self, f: F, x0: &DVector<f64>) -> Result<NelderMeadSolution, OptimizationError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let n = x0.len();
        let mut ws = NelderMeadWorkspace::new(n);
        let mut x = DVector::zeros(n);
        let stats = self.solve_with_workspace(f, x0, &mut ws, &mut x)?;
        Ok(NelderMeadSolution {
            x,
            objective: stats.objective,
            iterations: stats.iterations,
            converged: stats.converged,
        })
    }
}

// [cite:pure_math]
