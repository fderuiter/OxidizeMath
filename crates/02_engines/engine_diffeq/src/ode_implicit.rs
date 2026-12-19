// [cite:engine_diffeq]
//! `#![no_std]` zero-allocation stiff (`SDIRK2`) and Newton-converged symplectic
//! (`ImplicitMidpointStepper`) ODE steppers over [`SolverWorkspace`].

use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::system::{OdeJacobian, OdeSystem, StepOutcome, try_finite_difference_jacobian};
use engine_linalg::{lu_factor_in_place, lu_solve_factored, mat_idx};
use math_memory::SolverWorkspace;
use math_scalars::{RealField as Scalar, ScalarWorkspace};

const SDIRK2_GAMMA: f64 = 0.292_893_218_813_452_5; // 1 - sqrt(2)/2

#[inline]
#[verified_engine::verified]
pub(crate) fn validate_implicit_args<T: Scalar>(
    dt: T,
    len: usize,
    d: usize,
) -> Result<(), DiffeqError> {
    if !(dt > T::ZERO && dt.is_finite()) {
        return Err(DiffeqError::InvalidStepSize);
    }
    if len < d {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "y",
            required: d,
            actual: len,
        });
    }
    Ok(())
}

#[inline]
pub(crate) const fn pivot_scratch_scalars<T>(count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    let elem_size = core::mem::size_of::<T>();
    let elem_align = core::mem::align_of::<T>();
    let pivot_bytes = count * core::mem::size_of::<usize>();
    let pad_bytes = core::mem::align_of::<usize>().saturating_sub(elem_align);
    (pivot_bytes + pad_bytes).div_ceil(elem_size)
}

#[inline]
const fn single_stage_scratch_len<T>(state_dim: usize) -> usize {
    2 * state_dim * state_dim + 6 * state_dim + pivot_scratch_scalars::<T>(state_dim)
}

#[inline]
#[verified_engine::verified]
pub(crate) fn inf_norm<T: Scalar>(v: &[T]) -> T {
    let mut m = T::ZERO;
    for &x in v {
        let a = x.abs();
        if !a.is_finite() {
            return T::INFINITY;
        }
        if a > m {
            m = a;
        }
    }
    m
}

#[verified_engine::verified]
pub(crate) fn build_linear_system<T: Scalar>(jac: &[T], coeff: T, d: usize, mat: &mut [T]) {
    for i in 0..d {
        for j in 0..d {
            let idx = mat_idx(i, j, d);
            mat[idx] = if i == j {
                T::ONE - coeff * jac[idx]
            } else {
                -coeff * jac[idx]
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn solve_single_stage_newton<T: Scalar, S: OdeSystem<T> + ?Sized, J>(
    system: &S,
    eval_jac: J,
    t_stage: T,
    alpha_dt: T,
    base: &[T],
    stage: &mut [T],
    tol: T,
    max_iters: usize,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, DiffeqError>
where
    J: Fn(&S, T, &[T], &mut [T], &mut ScalarWorkspace<'_, T>) -> Result<(), DiffeqError>,
{
    let d = base.len();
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

    for iter in 1..=max_iters {
        system.rhs(t_stage, stage, rhs_val);
        for i in 0..d {
            res[i] = stage[i] - base[i] - alpha_dt * rhs_val[i];
        }
        let stage_norm = inf_norm(stage);
        let res_norm = inf_norm(res);
        let scale = T::ONE + stage_norm;
        let threshold = tol * scale;
        if !stage_norm.is_finite() || !res_norm.is_finite() || !threshold.is_finite() {
            return Err(DiffeqError::ConvergenceFailed { iterations: iter });
        }
        if res_norm <= threshold {
            return Ok(iter);
        }
        eval_jac(system, t_stage, stage, jac, &mut fd_ws)?;
        build_linear_system(jac, alpha_dt, d, mat);
        lu_factor_in_place(mat, d, pivots, T::EPSILON * T::from_f64(16.0))
            .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
        for r in res.iter_mut() {
            *r = -*r;
        }
        lu_solve_factored(mat, d, pivots, res, delta)
            .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
        for i in 0..d {
            stage[i] += delta[i];
        }
        let delta_norm = inf_norm(delta);
        let updated_stage_norm = inf_norm(stage);
        if !delta_norm.is_finite() || !updated_stage_norm.is_finite() {
            return Err(DiffeqError::ConvergenceFailed { iterations: iter });
        }
        if delta_norm <= threshold {
            return Ok(iter);
        }
    }
    Err(DiffeqError::ConvergenceFailed {
        iterations: max_iters,
    })
}

/// Two-stage 2nd-order L-stable Alexander Singly Diagonally Implicit Runge-Kutta (`SDIRK2`) stepper.
///
/// Reference: Alexander (1977), *SIAM J. Numer. Anal.* 14(6):1006-1021, DOI: 10.1137/0714068;
/// Hairer & Wanner (1996), *Solving ODEs II*, DOI: 10.1007/978-3-642-05221-7;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Stiffly accurate with $\gamma = 1 - \sqrt{2}/2$, unconditionally A-stable and L-stable
/// ($\lim_{\operatorname{Re}(z) \to -\infty} R(z) = 0$) with 2nd-order global accuracy.
///
/// # Domain of Validity
/// Smooth stiff or non-stiff ODEs with `dt > 0`, `tol > 0`, `max_iters >= 1`, and workspace
/// capacity at least [`Self::scratch_len`]`(state_dim)`.
///
/// # Example
///
/// ```
/// use engine_diffeq::{OdeJacobian, OdeSystem, ScalarWorkspace, Sdirk2Stepper};
///
/// struct StiffDecay;
/// impl OdeSystem<f64> for StiffDecay {
///     fn state_dim(&self) -> usize { 1 }
///     fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) { out[0] = -1000.0 * y[0]; }
/// }
/// impl OdeJacobian<f64> for StiffDecay {
///     fn jacobian(&self, _t: f64, _y: &[f64], out_jac: &mut [f64]) { out_jac[0] = -1000.0; }
/// }
///
/// let solver = Sdirk2Stepper::try_new(1e-12_f64, 12).unwrap();
/// let mut y = [1.0_f64];
/// let mut buf = [0.0_f64; 64];
/// let mut ws = ScalarWorkspace::new(&mut buf);
/// solver.try_step_with_jacobian(&StiffDecay, 0.0, 0.05, &mut y, &mut ws).unwrap();
/// assert!(y[0].abs() < 0.1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sdirk2Stepper<T> {
    tol: T,
    max_iters: usize,
}

impl<T: Scalar> Sdirk2Stepper<T> {
    /// Fallibly constructs an [`Sdirk2Stepper`] with Newton tolerance `tol` and iteration cap `max_iters`.
    pub fn try_new(tol: T, max_iters: usize) -> Result<Self, DiffeqError> {
        if !(tol > T::ZERO && tol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "tol" });
        }
        Ok(Self {
            tol,
            max_iters: max_iters.max(1),
        })
    }

    /// Minimum [`SolverWorkspace`] scalar capacity including alignment-aware `usize` pivot storage.
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        4 * state_dim + single_stage_scratch_len::<T>(state_dim)
    }

    /// Advances `y` by `dt` using an analytical [`OdeJacobian`] with zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step_with_jacobian<S: OdeJacobian<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        self.step_impl(system, t, dt, y, workspace, |sys, ts, ys, out_j, _| {
            sys.jacobian(ts, ys, out_j);
            Ok(())
        })
    }

    /// Advances `y` by `dt` using finite-difference Jacobians with zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step<S: OdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        self.step_impl(system, t, dt, y, workspace, |sys, ts, ys, out_j, ws| {
            try_finite_difference_jacobian(sys, ts, ys, out_j, ws)
        })
    }

    #[verified_engine::verified]
    fn step_impl<S: OdeSystem<T> + ?Sized, J>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
        eval_jac: J,
    ) -> Result<StepOutcome<T>, DiffeqError>
    where
        J: Fn(&S, T, &[T], &mut [T], &mut ScalarWorkspace<'_, T>) -> Result<(), DiffeqError> + Copy,
    {
        let d = system.state_dim();
        validate_implicit_args(dt, y.len(), d)?;
        let gamma = T::from_f64(SDIRK2_GAMMA);
        let one_m_gamma = T::ONE - gamma;

        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let y1 = carve_scalars::<T>(&mut cur, d)?;
        let f1 = carve_scalars::<T>(&mut cur, d)?;
        let base2 = carve_scalars::<T>(&mut cur, d)?;
        let y2 = carve_scalars::<T>(&mut cur, d)?;
        let stage_buf = carve_scalars::<T>(&mut cur, single_stage_scratch_len::<T>(d))?;
        let mut stage_ws = ScalarWorkspace::new(stage_buf);

        y1.copy_from_slice(&y[..d]);
        let it1 = solve_single_stage_newton(
            system,
            eval_jac,
            t + gamma * dt,
            gamma * dt,
            &y[..d],
            y1,
            self.tol,
            self.max_iters,
            &mut stage_ws,
        )?;
        system.rhs(t + gamma * dt, y1, f1);
        for i in 0..d {
            base2[i] = y[i] + one_m_gamma * dt * f1[i];
            y2[i] = y1[i];
        }
        let it2 = solve_single_stage_newton(
            system,
            eval_jac,
            t + dt,
            gamma * dt,
            base2,
            y2,
            self.tol,
            self.max_iters,
            &mut stage_ws,
        )?;
        y[..d].copy_from_slice(y2);
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm: T::ZERO,
            accepted: true,
            evals: it1 + it2 + 1,
        })
    }
}

/// Newton-converged 1-stage 2nd-order symplectic Implicit Midpoint stepper over [`SolverWorkspace`].
///
/// Reference: Hairer, Lubich & Wanner (2006), *Geometric Numerical Integration*,
/// DOI: 10.1007/3-540-30666-8; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Unconditionally A-stable, B-stable, symmetric, and canonical symplectic ($dq \wedge dp$ invariant)
/// when Newton converges to tight residual tolerance.
///
/// # Domain of Validity
/// General stiff or non-separable Hamiltonian ODEs with `dt > 0`, `tol > 0`, and workspace
/// capacity at least [`Self::scratch_len`]`(state_dim)`.
///
/// # Example
///
/// ```
/// use engine_diffeq::{ImplicitMidpointStepper, OdeSystem, ScalarWorkspace};
///
/// struct Harmonic;
/// impl OdeSystem<f64> for Harmonic {
///     fn state_dim(&self) -> usize { 2 }
///     fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) {
///         out[0] = y[1];
///         out[1] = -y[0];
///     }
/// }
///
/// let solver = ImplicitMidpointStepper::try_new(1e-13_f64, 12).unwrap();
/// let mut y = [1.0_f64, 0.0];
/// let mut buf = [0.0_f64; 128];
/// let mut ws = ScalarWorkspace::new(&mut buf);
/// solver.try_step(&Harmonic, 0.0, 0.05, &mut y, &mut ws).unwrap();
/// assert!((y[0] * y[0] + y[1] * y[1] - 1.0).abs() < 1e-13);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImplicitMidpointStepper<T> {
    tol: T,
    max_iters: usize,
}

impl<T: Scalar> ImplicitMidpointStepper<T> {
    /// Fallibly constructs an [`ImplicitMidpointStepper`].
    pub fn try_new(tol: T, max_iters: usize) -> Result<Self, DiffeqError> {
        if !(tol > T::ZERO && tol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "tol" });
        }
        Ok(Self {
            tol,
            max_iters: max_iters.max(1),
        })
    }

    /// Minimum [`SolverWorkspace`] scalar capacity including alignment-aware `usize` pivot storage.
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        state_dim + single_stage_scratch_len::<T>(state_dim)
    }

    /// Advances `y` by `dt` using finite-difference Newton iteration with zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step<S: OdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        self.step_impl(system, t, dt, y, workspace, |sys, ts, ys, out_j, ws| {
            try_finite_difference_jacobian(sys, ts, ys, out_j, ws)
        })
    }

    /// Advances `y` by `dt` using an analytical [`OdeJacobian`] with zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step_with_jacobian<S: OdeJacobian<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        self.step_impl(system, t, dt, y, workspace, |sys, ts, ys, out_j, _| {
            sys.jacobian(ts, ys, out_j);
            Ok(())
        })
    }

    #[verified_engine::verified]
    fn step_impl<S: OdeSystem<T> + ?Sized, J>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
        eval_jac: J,
    ) -> Result<StepOutcome<T>, DiffeqError>
    where
        J: Fn(&S, T, &[T], &mut [T], &mut ScalarWorkspace<'_, T>) -> Result<(), DiffeqError>,
    {
        let d = system.state_dim();
        validate_implicit_args(dt, y.len(), d)?;
        let half_dt = T::HALF * dt;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let stage = carve_scalars::<T>(&mut cur, d)?;
        let stage_buf = carve_scalars::<T>(&mut cur, single_stage_scratch_len::<T>(d))?;
        let mut stage_ws = ScalarWorkspace::new(stage_buf);

        stage.copy_from_slice(&y[..d]);
        let iters = solve_single_stage_newton(
            system,
            eval_jac,
            t + half_dt,
            half_dt,
            &y[..d],
            stage,
            self.tol,
            self.max_iters,
            &mut stage_ws,
        )?;
        let two = T::from_f64(2.0);
        for i in 0..d {
            stage[i] = two * stage[i] - y[i];
        }
        if !inf_norm(stage).is_finite() {
            return Err(DiffeqError::ConvergenceFailed { iterations: iters });
        }
        y[..d].copy_from_slice(stage);
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm: T::ZERO,
            accepted: true,
            evals: iters,
        })
    }
}
