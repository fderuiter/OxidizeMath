// [cite:engine_diffeq]
use crate::error::{DiffeqError, carve_real, carve_scalars};
use math_commons::math_kernel::types::{Scalar, flatten_2d_index};
use math_memory::SolverWorkspace;
use math_scalars::{RealField, mat_idx};

/// Deterministic first-order ordinary differential equation $\frac{dy}{dt} = f(t, y)$.
///
/// Reference: Hairer, Nørsett & Wanner (1993), *Solving Ordinary Differential Equations I*,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Evaluates $f(t, y)$ into caller-owned slices with zero heap allocation so explicit, adaptive,
/// and implicit steppers can control local truncation error deterministically.
///
/// # Domain of Validity
/// Valid for locally Lipschitz right-hand sides $f: \mathbb{R} \times \mathbb{R}^d \to \mathbb{R}^d$
/// with `y.len() >= state_dim()` and `out.len() >= state_dim()`.
///
/// # Example
///
/// ```
/// use engine_diffeq::{OdeSystem, Rk4Stepper, ScalarWorkspace};
///
/// struct Decay;
/// impl OdeSystem<f64> for Decay {
///     fn state_dim(&self) -> usize { 1 }
///     fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
///         out[0] = -y[0];
///     }
/// }
///
/// let mut y = [1.0_f64];
/// let mut buf = [0.0_f64; 16];
/// let mut ws = ScalarWorkspace::new(&mut buf);
/// let out = Rk4Stepper::new().try_step(&Decay, 0.0, 0.1, &mut y, &mut ws).unwrap();
/// assert!(out.accepted && (y[0] - (-0.1_f64).exp()).abs() < 1e-6);
/// ```
pub trait OdeSystem<T: RealField> {
    /// Dimension $d$ of the state vector $y \in \mathbb{R}^d$.
    fn state_dim(&self) -> usize;

    /// Evaluates $f(t, y) \in \mathbb{R}^d$ into `out` (`len >= state_dim()`).
    fn rhs(&self, t: T, y: &[T], out: &mut [T]);
}

/// Deterministic ODE system supplying an analytical row-major Jacobian $J_{ij} = \partial f_i / \partial y_j$.
///
/// Reference: Hairer & Wanner (1996), *Solving Ordinary Differential Equations II: Stiff and
/// Differential-Algebraic Problems*, DOI: 10.1007/978-3-642-05221-7;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Exact Jacobians preserve quadratic Newton convergence in stiff and symplectic implicit steppers.
///
/// # Domain of Validity
/// Requires `y.len() >= state_dim()` and `out_jac.len() >= state_dim() * state_dim()` in row-major
/// layout indexed via [`math_scalars::mat_idx`].
///
/// # Example
///
/// ```
/// use engine_diffeq::{OdeJacobian, OdeSystem};
/// use math_scalars::mat_idx;
///
/// struct LinearDecay(f64);
/// impl OdeSystem<f64> for LinearDecay {
///     fn state_dim(&self) -> usize { 1 }
///     fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) { out[0] = -self.0 * y[0]; }
/// }
/// impl OdeJacobian<f64> for LinearDecay {
///     fn jacobian(&self, _t: f64, _y: &[f64], out_jac: &mut [f64]) {
///         out_jac[mat_idx(0, 0, 1)] = -self.0;
///     }
/// }
///
/// let mut jac = [0.0_f64; 1];
/// LinearDecay(5.0).jacobian(0.0, &[1.0], &mut jac);
/// assert_eq!(jac[0], -5.0);
/// ```
pub trait OdeJacobian<T: RealField>: OdeSystem<T> {
    /// Evaluates the row-major $d \times d$ Jacobian $J(t, y)$ into `out_jac`.
    fn jacobian(&self, t: T, y: &[T], out_jac: &mut [T]);
}

/// Diagnostic outcome returned by deterministic ODE steppers after attempting one step.
///
/// Reference: Hairer, Nørsett & Wanner (1993), DOI: 10.1007/978-3-540-78862-1;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Reports accepted step size, PI-controller suggested next step size, scaled error norm, and RHS evaluation count.
///
/// # Domain of Validity
/// Returned by fixed-step and adaptive ODE steppers in `engine_diffeq`.
///
/// # Example
///
/// ```
/// use engine_diffeq::StepOutcome;
/// let outcome = StepOutcome { dt_used: 0.05_f64, dt_next: 0.05, error_norm: 0.0, accepted: true, evals: 4 };
/// assert!(outcome.accepted);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StepOutcome<T> {
    /// Actual step size $\Delta t$ applied to advance the state.
    pub dt_used: T,
    /// Recommended step size for the subsequent step.
    pub dt_next: T,
    /// Scaled local error norm (`<= 1.0` when accepted by adaptive steppers; `0.0` for fixed steppers).
    pub error_norm: T,
    /// Whether the step was accepted.
    pub accepted: bool,
    /// Number of RHS evaluations performed during the step.
    pub evals: usize,
}

/// Returns the scratch capacity (`3 * d`) required by [`try_finite_difference_jacobian`].
#[inline]
pub const fn fd_jacobian_scratch_len(state_dim: usize) -> usize {
    3 * state_dim
}

/// Approximates the row-major $d \times d$ Jacobian $J(t, y) = \partial f / \partial y$ via
/// forward finite differences using zero heap allocations.
///
/// Reference: Hairer & Wanner (1996), *Solving Ordinary Differential Equations II*,
/// DOI: 10.1007/978-3-642-05221-7; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Uses column perturbation $h_j = \sqrt{\varepsilon_{\text{mach}}} \max(|y_j|, 1)$, balancing
/// truncation error $O(h)$ and rounding error $O(\varepsilon / h)$ to $O(\sqrt{\varepsilon})$.
///
/// # Domain of Validity
/// Requires `y.len() >= d`, `out_jac.len() >= d * d`, and `workspace` capacity `>= 3 * d`.
///
/// # Errors
/// Returns [`DiffeqError::BufferTooSmall`] or [`DiffeqError::Math`] if buffers or workspace are undersized.
///
/// # Example
///
/// ```
/// use engine_diffeq::{OdeSystem, ScalarWorkspace, try_finite_difference_jacobian};
///
/// struct Linear;
/// impl OdeSystem<f64> for Linear {
///     fn state_dim(&self) -> usize { 2 }
///     fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
///         out[0] = 2.0 * y[0] - y[1];
///         out[1] = 3.0 * y[0] + 4.0 * y[1];
///     }
/// }
///
/// let mut jac = [0.0_f64; 4];
/// let mut buf = [0.0_f64; 16];
/// let mut ws = ScalarWorkspace::new(&mut buf);
/// try_finite_difference_jacobian(&Linear, 0.0, &[1.0, 2.0], &mut jac, &mut ws).unwrap();
/// assert!((jac[0] - 2.0).abs() < 1e-6 && (jac[3] - 4.0).abs() < 1e-6);
/// ```
#[verified_engine::verified]
pub fn try_finite_difference_jacobian<T: RealField, S: OdeSystem<T> + ?Sized>(
    system: &S,
    t: T,
    y: &[T],
    out_jac: &mut [T],
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), DiffeqError> {
    let d = system.state_dim();
    if y.len() < d {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "y",
            required: d,
            actual: y.len(),
        });
    }
    let dd = d.saturating_mul(d);
    if out_jac.len() < dd {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "out_jac",
            required: dd,
            actual: out_jac.len(),
        });
    }
    let mut ws = workspace.reborrow();
    let mut cur = ws.cursor();
    let f0 = carve_real::<T>(&mut cur, d)?;
    let f1 = carve_real::<T>(&mut cur, d)?;
    let y_pert = carve_real::<T>(&mut cur, d)?;

    system.rhs(t, &y[..d], f0);
    y_pert.copy_from_slice(&y[..d]);
    let sqrt_eps = T::EPSILON.sqrt();

    for j in 0..d {
        let h = sqrt_eps * y[j].abs().max(T::ONE);
        let orig = y_pert[j];
        y_pert[j] = orig + h;
        system.rhs(t, y_pert, f1);
        y_pert[j] = orig;
        let inv_h = T::ONE / h;
        for i in 0..d {
            out_jac[mat_idx(i, j, d)] = (f1[i] - f0[i]) * inv_h;
        }
    }
    Ok(())
}

/// Stochastic integral interpretation governing drift-diffusion coupling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StochasticCalculus {
    /// Non-anticipating left-point Itô integral $\int G(t, X_t) \, dW_t$.
    #[default]
    Ito,
    /// Midpoint Stratonovich integral $\int G(t, X_t) \circ dW_t$ obeying the classical chain rule.
    Stratonovich,
}

/// Multivariate stochastic differential equation $dX_t = f(t, X_t)\,dt + G(t, X_t)\,dW_t$
/// (or $\circ dW_t$ under [`StochasticCalculus::Stratonovich`]).
pub trait SdeSystem<T: Scalar> {
    /// Dimension $d$ of the state vector $X_t \in \mathbb{R}^d$.
    fn state_dim(&self) -> usize;

    /// Dimension $m$ of the driving Wiener process $W_t \in \mathbb{R}^m$.
    fn wiener_dim(&self) -> usize;

    /// Evaluates the drift vector $f(t, x) \in \mathbb{R}^d$ into `out_drift` (`len == state_dim()`).
    fn drift(&self, t: T, x: &[T], out_drift: &mut [T]);

    /// Evaluates the row-major $d \times m$ diffusion matrix $G(t, x)$ into `out_diffusion`
    /// (`out_diffusion[i * wiener_dim() + j] = G_{i, j}(t, x)`).
    fn diffusion(&self, t: T, x: &[T], out_diffusion: &mut [T]);

    /// Evaluates the directional derivative $(D_x G_{\cdot, \text{col}})(t, x) \cdot \text{direction} \in \mathbb{R}^d$
    /// of column `col` of $G(t, x)$ along `direction` into `out_dg`.
    ///
    /// By default, uses a second-order central finite-difference quotient with caller-provided scratch
    /// slices (`scratch_x` of length $d$, `scratch_g_plus` and `scratch_g_minus` of length $d \times m$).
    /// Systems with known analytical diffusion derivatives may override this method.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    fn diffusion_jacobian_action(
        &self,
        t: T,
        x: &[T],
        col: usize,
        direction: &[T],
        out_dg: &mut [T],
        scratch_x: &mut [T],
        scratch_g_plus: &mut [T],
        scratch_g_minus: &mut [T],
    ) {
        let d = self.state_dim();
        let m = self.wiener_dim();
        debug_assert!(x.len() >= d && direction.len() >= d && out_dg.len() >= d);
        debug_assert!(col < m);

        let mut norm_sq = T::ZERO;
        for &v in &direction[..d] {
            norm_sq += v * v;
        }
        if norm_sq <= T::ZERO {
            out_dg[..d].fill(T::ZERO);
            return;
        }

        let eps_base = T::from_f64(1e-6);
        let inv_two_eps = T::HALF / eps_base;
        for i in 0..d {
            scratch_x[i] = x[i] + eps_base * direction[i];
        }
        self.diffusion(t, &scratch_x[..d], scratch_g_plus);

        for i in 0..d {
            scratch_x[i] = x[i] - eps_base * direction[i];
        }
        self.diffusion(t, &scratch_x[..d], scratch_g_minus);

        for (i, out_i) in out_dg.iter_mut().enumerate().take(d) {
            let idx = flatten_2d_index(col, i, m);
            *out_i = (scratch_g_plus[idx] - scratch_g_minus[idx]) * inv_two_eps;
        }
    }
}

/// Potential energy gradient contract $\nabla V(q)$ for multivariate underdamped Langevin dynamics.
pub trait LangevinSystem<T: Scalar> {
    /// Configuration dimension $d$ ($q, p \in \mathbb{R}^d$).
    fn dim(&self) -> usize;

    /// Evaluates $\nabla V(q) \in \mathbb{R}^d$ into `out_grad` (`len >= dim()`).
    fn grad_potential(&self, q: &[T], out_grad: &mut [T]);
}

/// Returns the scratch capacity (`3 * d * m + 3 * d`) required by [`eval_ito_effective_drift`].
#[inline]
pub const fn ito_drift_scratch_len(state_dim: usize, wiener_dim: usize) -> usize {
    3 * state_dim * wiener_dim + 3 * state_dim
}

/// Fallibly evaluates the equivalent Itô drift $f_{\text{Itô}}(t, x)$ into `out_drift`.
///
/// # Errors
/// Returns [`DiffeqError::BufferTooSmall`] if `x` or `out_drift` is shorter than `system.state_dim()`,
/// or [`DiffeqError::Math`] if `workspace` lacks [`ito_drift_scratch_len`] scalars under Stratonovich calculus.
#[verified_engine::verified]
pub fn try_eval_ito_effective_drift<T: Scalar, S: SdeSystem<T> + ?Sized>(
    system: &S,
    calculus: StochasticCalculus,
    t: T,
    x: &[T],
    out_drift: &mut [T],
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), DiffeqError> {
    let d = system.state_dim();
    let m = system.wiener_dim();
    if x.len() < d {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "x",
            required: d,
            actual: x.len(),
        });
    }
    if out_drift.len() < d {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "out_drift",
            required: d,
            actual: out_drift.len(),
        });
    }
    system.drift(t, x, out_drift);
    if calculus == StochasticCalculus::Ito || m == 0 {
        debug_assert!(out_drift.len() >= d);
        return Ok(());
    }

    let dm = d * m;
    let mut ws = workspace.reborrow();
    let mut cur = ws.cursor();
    let g_base = carve_scalars::<T>(&mut cur, dm)?;
    let g_plus = carve_scalars::<T>(&mut cur, dm)?;
    let g_minus = carve_scalars::<T>(&mut cur, dm)?;
    let col_vec = carve_scalars::<T>(&mut cur, d)?;
    let dg_vec = carve_scalars::<T>(&mut cur, d)?;
    let x_tmp = carve_scalars::<T>(&mut cur, d)?;

    system.diffusion(t, x, g_base);
    for j in 0..m {
        for i in 0..d {
            col_vec[i] = g_base[flatten_2d_index(j, i, m)];
        }
        system.diffusion_jacobian_action(t, x, j, col_vec, dg_vec, x_tmp, g_plus, g_minus);
        for i in 0..d {
            out_drift[i] += T::HALF * dg_vec[i];
        }
    }
    debug_assert!(out_drift.len() >= d);
    Ok(())
}

/// Evaluates the equivalent Itô drift $f_{\text{Itô}}(t, x)$ into `out_drift`.
///
/// Under [`StochasticCalculus::Ito`], evaluates `system.drift(t, x, out_drift)` directly.
/// Under [`StochasticCalculus::Stratonovich`], adds the Wong-Zakai correction
/// $\frac{1}{2} \sum_{j=0}^{m-1} (D_x G_{\cdot, j}(t, x)) G_{\cdot, j}(t, x)$.
///
/// # Panics
/// Panics if `x`, `out_drift`, or `workspace` is undersized; prefer [`try_eval_ito_effective_drift`].
#[verified_engine::verified]
pub fn eval_ito_effective_drift<T: Scalar, S: SdeSystem<T> + ?Sized>(
    system: &S,
    calculus: StochasticCalculus,
    t: T,
    x: &[T],
    out_drift: &mut [T],
    workspace: &mut (impl SolverWorkspace + ?Sized),
) {
    try_eval_ito_effective_drift(system, calculus, t, x, out_drift, workspace)
        .expect("eval_ito_effective_drift preconditions violated");
}
