// [cite:engine_diffeq]
//! `#![no_std]` zero-allocation stiff Backward Differentiation Formula (`BDF1`–`BDF5`)
//! stepper with Nordsieck history representation over [`SolverWorkspace`].

use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::ode_implicit::{
    build_linear_system, inf_norm, pivot_scratch_scalars, validate_implicit_args,
};
use crate::system::{OdeJacobian, OdeSystem, StepOutcome, try_finite_difference_jacobian};
use engine_linalg::{lu_factor_in_place, lu_solve_factored};
use math_memory::SolverWorkspace;
use math_scalars::{RealField as Scalar, ScalarWorkspace};

/// Maximum supported BDF order (BDF6 is not zero-stable).
pub const MAX_BDF_ORDER: usize = 5;

/// Gear Nordsieck corrector multiplier vectors $l^{(k)}$ normalized to $l_0 = 1$.
/// Leading coefficient $\beta_k = 1 / l_1^{(k)}$.
pub(crate) const NORDSIECK_L: [[f64; 6]; 5] = [
    [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 1.5, 0.5, 0.0, 0.0, 0.0],
    [1.0, 11.0 / 6.0, 1.0, 1.0 / 6.0, 0.0, 0.0],
    [1.0, 25.0 / 12.0, 35.0 / 24.0, 5.0 / 12.0, 1.0 / 24.0, 0.0],
    [
        1.0,
        137.0 / 60.0,
        15.0 / 8.0,
        17.0 / 24.0,
        1.0 / 8.0,
        1.0 / 120.0,
    ],
];

/// Returns the BDF-$k$ leading coefficient $\beta_k = 1 / l_1^{(k)}$ for $1 \le k \le 5$.
#[inline]
pub(crate) fn bdf_beta<T: Scalar>(order: usize) -> T {
    let idx = order.clamp(1, MAX_BDF_ORDER) - 1;
    T::ONE / T::from_f64(NORDSIECK_L[idx][1])
}

/// Rescales Nordsieck history columns $1 \dots \text{order}$ by $(dt / dt_{\text{prev}})^j$.
#[verified_engine::verified]
pub(crate) fn nordsieck_rescale<T: Scalar>(history: &mut [T], d: usize, order: usize, ratio: T) {
    let mut scale = ratio;
    for j in 1..=order {
        let start = j * d;
        for v in &mut history[start..start + d] {
            *v *= scale;
        }
        scale *= ratio;
    }
}

/// Applies the upper-triangular Pascal matrix $P_k$ in place to predict $z_n^{(0)} = P_k z_{n-1}$.
#[verified_engine::verified]
pub(crate) fn nordsieck_predict<T: Scalar>(history: &mut [T], d: usize, order: usize) {
    for j in 0..order {
        for i in (j..order).rev() {
            let dst = i * d;
            let src = (i + 1) * d;
            for k in 0..d {
                history[dst + k] += history[src + k];
            }
        }
    }
}

/// Applies the Nordsieck corrector update $z_{n,j} = z_{n,j}^{(0)} + l_j^{(k)} e_n$.
#[verified_engine::verified]
pub(crate) fn nordsieck_correct<T: Scalar>(history: &mut [T], corr: &[T], d: usize, order: usize) {
    let coeffs = &NORDSIECK_L[order.clamp(1, MAX_BDF_ORDER) - 1];
    for (j, &lj_f64) in coeffs.iter().enumerate().take(order + 1) {
        let lj = T::from_f64(lj_f64);
        let start = j * d;
        for k in 0..d {
            history[start + k] += lj * corr[k];
        }
    }
}

/// Initializes the next Nordsieck column when ramping order from `order` to `order + 1`.
#[verified_engine::verified]
pub(crate) fn nordsieck_seed_next_order<T: Scalar>(
    history: &mut [T],
    corr: &[T],
    d: usize,
    order: usize,
) {
    let coeffs = &NORDSIECK_L[order.clamp(1, MAX_BDF_ORDER) - 1];
    let scale = T::from_f64(coeffs[order]) / T::from_f64((order + 1) as f64);
    let next_start = (order + 1) * d;
    for k in 0..d {
        history[next_start + k] = scale * corr[k];
    }
}

/// Computes the RMS scaled error norm of `corr` against `atol + rtol * |y|`.
#[verified_engine::verified]
pub(crate) fn scaled_rms_norm<T: Scalar>(y: &[T], corr: &[T], rtol: T, atol: T) -> T {
    let d = y.len();
    if d == 0 {
        return T::ZERO;
    }
    let mut sum_sq = T::ZERO;
    for i in 0..d {
        let sc = atol + rtol * y[i].abs();
        let ratio = corr[i] / sc;
        sum_sq += ratio * ratio;
    }
    (sum_sq / T::from_f64(d as f64)).sqrt()
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn solve_bdf_newton<T: Scalar, S: OdeSystem<T> + ?Sized, J>(
    system: &S,
    eval_jac: J,
    t_next: T,
    dt: T,
    beta: T,
    y_pred: &[T],
    z1_pred: &[T],
    y_curr: &mut [T],
    tol: T,
    max_iters: usize,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, DiffeqError>
where
    J: Fn(&S, T, &[T], &mut [T], &mut ScalarWorkspace<'_, T>) -> Result<(), DiffeqError>,
{
    let d = y_pred.len();
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let rhs_val = carve_scalars::<T>(&mut cur, d)?;
    let res = carve_scalars::<T>(&mut cur, d)?;
    let delta = carve_scalars::<T>(&mut cur, d)?;
    let jac = carve_scalars::<T>(&mut cur, d * d)?;
    let mat = carve_scalars::<T>(&mut cur, d * d)?;
    let pivots = cur.alloc_slice::<usize>(d)?;
    let fd_buf = carve_scalars::<T>(&mut cur, 3 * d)?;
    let mut fd_ws = ScalarWorkspace::new(fd_buf);
    let beta_dt = beta * dt;

    for iter in 1..=max_iters {
        system.rhs(t_next, y_curr, rhs_val);
        for i in 0..d {
            res[i] = y_curr[i] - y_pred[i] - beta * (dt * rhs_val[i] - z1_pred[i]);
        }
        let y_norm = inf_norm(y_curr);
        let res_norm = inf_norm(res);
        let threshold = tol * (T::ONE + y_norm);
        if !y_norm.is_finite() || !res_norm.is_finite() || !threshold.is_finite() {
            return Err(DiffeqError::ConvergenceFailed { iterations: iter });
        }
        if res_norm <= threshold {
            return Ok(iter);
        }
        eval_jac(system, t_next, y_curr, jac, &mut fd_ws)?;
        build_linear_system(jac, beta_dt, d, mat);
        lu_factor_in_place(mat, d, pivots, T::EPSILON * T::from_f64(16.0))
            .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
        for r in res.iter_mut() {
            *r = -*r;
        }
        lu_solve_factored(mat, d, pivots, res, delta)
            .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
        for i in 0..d {
            y_curr[i] += delta[i];
        }
        if !inf_norm(delta).is_finite() || !inf_norm(y_curr).is_finite() {
            return Err(DiffeqError::ConvergenceFailed { iterations: iter });
        }
        if inf_norm(delta) <= threshold {
            return Ok(iter);
        }
    }
    Err(DiffeqError::ConvergenceFailed {
        iterations: max_iters,
    })
}

/// Zero-allocation stiff Backward Differentiation Formula (`BDF1`–`BDF5`) ODE stepper
/// using a caller-owned Nordsieck history slice and [`SolverWorkspace`].
///
/// Reference: Gear (1971), *Numerical Initial Value Problems in Ordinary Differential Equations*;
/// Hairer & Wanner (1996), *Solving Ordinary Differential Equations II*, Ch. III.5 & V.2,
/// DOI: 10.1007/978-3-642-05221-7; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Orders 1–2 are A-stable and L-stable; orders 3–5 are $A(\alpha)$-stable
/// ($\alpha = 86^\circ, 73^\circ, 51^\circ$) and zero-stable.
///
/// # Domain of Validity
/// Smooth stiff ODEs with `1 <= max_order <= 5`, `dt > 0`, `tol > 0`, `history.len() >= (max_order + 1) * d`,
/// and workspace capacity `>= Self::scratch_len(d)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BdfStepper<T> {
    max_order: usize,
    order: usize,
    tol: T,
    rtol: T,
    atol: T,
    max_iters: usize,
    last_dt: T,
    initialized: bool,
}

impl<T: Scalar> BdfStepper<T> {
    /// Fallibly constructs a [`BdfStepper`] with `max_order` in `1..=5`, Newton tolerance `tol`,
    /// and iteration cap `max_iters`.
    pub fn try_new(max_order: usize, tol: T, max_iters: usize) -> Result<Self, DiffeqError> {
        if max_order == 0 || max_order > MAX_BDF_ORDER {
            return Err(DiffeqError::InvalidParameter {
                parameter: "max_order",
            });
        }
        if !(tol > T::ZERO && tol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "tol" });
        }
        Ok(Self {
            max_order,
            order: 1,
            tol,
            rtol: T::from_f64(1e-6),
            atol: T::from_f64(1e-9),
            max_iters: max_iters.max(1),
            last_dt: T::ZERO,
            initialized: false,
        })
    }

    /// Configures relative and absolute tolerances used for scaled local error norm reporting.
    pub fn with_error_tolerances(mut self, rtol: T, atol: T) -> Result<Self, DiffeqError> {
        if !(rtol > T::ZERO && rtol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "rtol" });
        }
        if !(atol > T::ZERO && atol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "atol" });
        }
        self.rtol = rtol;
        self.atol = atol;
        Ok(self)
    }

    /// Required caller-owned Nordsieck history slice length `(max_order + 1) * state_dim`.
    #[inline]
    pub const fn history_len(state_dim: usize, max_order: usize) -> usize {
        (max_order + 1) * state_dim
    }

    /// Minimum [`SolverWorkspace`] scalar capacity including alignment-aware `usize` pivot storage.
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        2 * state_dim * state_dim + 10 * state_dim + pivot_scratch_scalars::<T>(state_dim)
    }

    /// Active BDF order (`1..=max_order`).
    #[inline]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Configured maximum BDF order (`1..=5`).
    #[inline]
    pub const fn max_order(&self) -> usize {
        self.max_order
    }

    /// Resets internal Nordsieck state so the next step re-initializes from order 1.
    #[inline]
    pub fn reset(&mut self) {
        self.order = 1;
        self.last_dt = T::ZERO;
        self.initialized = false;
    }

    /// Marks a caller-populated Nordsieck `history` buffer as initialized at `order` (`1..=max_order`)
    /// with step size `dt`.
    pub fn try_set_initialized(&mut self, order: usize, dt: T) -> Result<(), DiffeqError> {
        if order == 0 || order > self.max_order {
            return Err(DiffeqError::InvalidParameter {
                parameter: "max_order",
            });
        }
        if !(dt > T::ZERO && dt.is_finite()) {
            return Err(DiffeqError::InvalidStepSize);
        }
        self.order = order;
        self.last_dt = dt;
        self.initialized = true;
        Ok(())
    }

    /// Initializes the caller-owned Nordsieck `history` buffer from `(t0, y0)` and initial `dt`.
    #[verified_engine::verified]
    pub fn try_init_history<S: OdeSystem<T> + ?Sized>(
        &mut self,
        system: &S,
        t0: T,
        dt: T,
        y0: &[T],
        history: &mut [T],
    ) -> Result<(), DiffeqError> {
        let d = system.state_dim();
        validate_implicit_args(dt, y0.len(), d)?;
        let req = Self::history_len(d, self.max_order);
        if history.len() < req {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "history",
                required: req,
                actual: history.len(),
            });
        }
        history[..req].fill(T::ZERO);
        history[..d].copy_from_slice(&y0[..d]);
        system.rhs(t0, &y0[..d], &mut history[d..2 * d]);
        for v in &mut history[d..2 * d] {
            *v *= dt;
        }
        self.order = 1;
        self.last_dt = dt;
        self.initialized = true;
        Ok(())
    }

    /// Advances `y` and `history` by `dt` using finite-difference Jacobians with zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step<S: OdeSystem<T> + ?Sized>(
        &mut self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        history: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        self.step_impl(
            system,
            t,
            dt,
            y,
            history,
            workspace,
            |sys, ts, ys, j, ws| try_finite_difference_jacobian(sys, ts, ys, j, ws),
        )
    }

    /// Advances `y` and `history` by `dt` using an analytical [`OdeJacobian`] with zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step_with_jacobian<S: OdeJacobian<T> + ?Sized>(
        &mut self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        history: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        self.step_impl(system, t, dt, y, history, workspace, |sys, ts, ys, j, _| {
            sys.jacobian(ts, ys, j);
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    fn step_impl<S: OdeSystem<T> + ?Sized, J>(
        &mut self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        history: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
        eval_jac: J,
    ) -> Result<StepOutcome<T>, DiffeqError>
    where
        J: Fn(&S, T, &[T], &mut [T], &mut ScalarWorkspace<'_, T>) -> Result<(), DiffeqError>,
    {
        let d = system.state_dim();
        validate_implicit_args(dt, y.len(), d)?;
        let req = Self::history_len(d, self.max_order);
        if history.len() < req {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "history",
                required: req,
                actual: history.len(),
            });
        }
        if !self.initialized {
            self.try_init_history(system, t, dt, y, history)?;
        } else if self.last_dt > T::ZERO && (dt - self.last_dt).abs() > T::EPSILON * self.last_dt {
            nordsieck_rescale(history, d, self.order, dt / self.last_dt);
            self.last_dt = dt;
        }

        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let y_pred = carve_scalars::<T>(&mut cur, d)?;
        let z1_pred = carve_scalars::<T>(&mut cur, d)?;
        let y_curr = carve_scalars::<T>(&mut cur, d)?;
        let corr = carve_scalars::<T>(&mut cur, d)?;
        let newton_len = 2 * d * d + 6 * d + pivot_scratch_scalars::<T>(d);
        let newton_buf = carve_scalars::<T>(&mut cur, newton_len)?;
        let mut newton_ws = ScalarWorkspace::new(newton_buf);

        nordsieck_predict(history, d, self.order);
        y_pred.copy_from_slice(&history[..d]);
        z1_pred.copy_from_slice(&history[d..2 * d]);
        y_curr.copy_from_slice(y_pred);

        let beta = bdf_beta::<T>(self.order);
        let iters = solve_bdf_newton(
            system,
            eval_jac,
            t + dt,
            dt,
            beta,
            y_pred,
            z1_pred,
            y_curr,
            self.tol,
            self.max_iters,
            &mut newton_ws,
        )?;
        for i in 0..d {
            corr[i] = y_curr[i] - y_pred[i];
        }
        nordsieck_correct(history, corr, d, self.order);
        if self.order < self.max_order {
            nordsieck_seed_next_order(history, corr, d, self.order);
            self.order += 1;
        }
        y[..d].copy_from_slice(&history[..d]);
        let error_norm = scaled_rms_norm(&y[..d], corr, self.rtol, self.atol);
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm,
            accepted: true,
            evals: iters,
        })
    }
}
