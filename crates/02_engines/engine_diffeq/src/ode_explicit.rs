// [cite:engine_diffeq]
//! `#![no_std]` zero-allocation explicit ODE steppers (`EulerStepper`, `HeunStepper`, `Rk4Stepper`)
//! and cubic Hermite dense output over [`SolverWorkspace`].

use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::system::{OdeSystem, StepOutcome};
use math_memory::SolverWorkspace;
use math_scalars::RealField as Scalar;

#[inline]
#[verified_engine::verified]
pub(crate) fn validate_ode_args<T: Scalar>(
    dt: T,
    state_len: usize,
    dim: usize,
) -> Result<(), DiffeqError> {
    if !(dt > T::ZERO && dt.is_finite()) {
        return Err(DiffeqError::InvalidStepSize);
    }
    if state_len < dim {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "y",
            required: dim,
            actual: state_len,
        });
    }
    Ok(())
}

/// First-order explicit Forward Euler ODE stepper $y_{n+1} = y_n + \Delta t\,f(t_n, y_n)$.
///
/// Reference: Hairer, Nørsett & Wanner (1993), *Solving Ordinary Differential Equations I*,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Global order $O(\Delta t)$; linear stability region $|1 + \lambda \Delta t| \le 1$.
///
/// # Domain of Validity
/// Non-stiff smooth ODEs with `dt > 0`, `y.len() >= dim`, and workspace capacity `>= dim`.
///
/// # Example
///
/// ```
/// use engine_diffeq::{EulerStepper, OdeSystem, ScalarWorkspace};
///
/// struct Decay;
/// impl OdeSystem<f64> for Decay {
///     fn state_dim(&self) -> usize { 1 }
///     fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) { out[0] = -y[0]; }
/// }
///
/// let mut y = [1.0_f64];
/// let mut buf = [0.0_f64; 4];
/// let mut ws = ScalarWorkspace::new(&mut buf);
/// let out = EulerStepper::new().try_step(&Decay, 0.0, 0.1, &mut y, &mut ws).unwrap();
/// assert!(out.accepted && (y[0] - 0.9).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EulerStepper;

impl EulerStepper {
    /// Creates an [`EulerStepper`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Minimum [`SolverWorkspace`] scalar capacity (`state_dim`).
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        state_dim
    }

    /// Fallibly advances `y` by `dt` using zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step<T: Scalar, S: OdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        let d = system.state_dim();
        validate_ode_args(dt, y.len(), d)?;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let k1 = carve_scalars::<T>(&mut cur, d)?;
        system.rhs(t, &y[..d], k1);
        for i in 0..d {
            y[i] += dt * k1[i];
        }
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm: T::ZERO,
            accepted: true,
            evals: 1,
        })
    }
}

/// Second-order explicit Heun (RK2 predictor-corrector) ODE stepper.
///
/// Reference: Hairer, Nørsett & Wanner (1993), *Solving Ordinary Differential Equations I*,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Global order $O(\Delta t^2)$; linear stability region $|1 + z + \tfrac{1}{2}z^2| \le 1$.
///
/// # Domain of Validity
/// Non-stiff smooth ODEs with `dt > 0`, `y.len() >= dim`, and workspace capacity `>= 3 * dim`.
///
/// # Example
///
/// ```
/// use engine_diffeq::{HeunStepper, OdeSystem, ScalarWorkspace};
///
/// struct Decay;
/// impl OdeSystem<f64> for Decay {
///     fn state_dim(&self) -> usize { 1 }
///     fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) { out[0] = -y[0]; }
/// }
///
/// let mut y = [1.0_f64];
/// let mut buf = [0.0_f64; 8];
/// let mut ws = ScalarWorkspace::new(&mut buf);
/// let out = HeunStepper::new().try_step(&Decay, 0.0, 0.1, &mut y, &mut ws).unwrap();
/// assert!(out.accepted && (y[0] - (-0.1_f64).exp()).abs() < 2e-4);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeunStepper;

impl HeunStepper {
    /// Creates a [`HeunStepper`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Minimum [`SolverWorkspace`] scalar capacity (`3 * state_dim`).
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        3 * state_dim
    }

    /// Fallibly advances `y` by `dt` using zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step<T: Scalar, S: OdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        let d = system.state_dim();
        validate_ode_args(dt, y.len(), d)?;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let k1 = carve_scalars::<T>(&mut cur, d)?;
        let k2 = carve_scalars::<T>(&mut cur, d)?;
        let y_tmp = carve_scalars::<T>(&mut cur, d)?;

        system.rhs(t, &y[..d], k1);
        for i in 0..d {
            y_tmp[i] = y[i] + dt * k1[i];
        }
        system.rhs(t + dt, y_tmp, k2);
        let half_dt = T::HALF * dt;
        for i in 0..d {
            y[i] += half_dt * (k1[i] + k2[i]);
        }
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm: T::ZERO,
            accepted: true,
            evals: 2,
        })
    }
}

/// Classical 4-stage 4th-order explicit Runge-Kutta (`RK4`) ODE stepper.
///
/// Reference: Hairer, Nørsett & Wanner (1993), *Solving Ordinary Differential Equations I*,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Global order $O(\Delta t^4)$; real stability interval $[-2.785, 0]$.
///
/// # Domain of Validity
/// Non-stiff smooth ODEs with `dt > 0`, `y.len() >= dim`, and workspace capacity `>= 5 * dim`.
///
/// # Example
///
/// ```
/// use engine_diffeq::{OdeSystem, Rk4Stepper, ScalarWorkspace};
///
/// struct Decay;
/// impl OdeSystem<f64> for Decay {
///     fn state_dim(&self) -> usize { 1 }
///     fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) { out[0] = -y[0]; }
/// }
///
/// let mut y = [1.0_f64];
/// let mut buf = [0.0_f64; 16];
/// let mut ws = ScalarWorkspace::new(&mut buf);
/// let out = Rk4Stepper::new().try_step(&Decay, 0.0, 0.1, &mut y, &mut ws).unwrap();
/// assert!(out.accepted && (y[0] - (-0.1_f64).exp()).abs() < 1e-6);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rk4Stepper;

impl Rk4Stepper {
    /// Creates an [`Rk4Stepper`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Minimum [`SolverWorkspace`] scalar capacity (`5 * state_dim`).
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        5 * state_dim
    }

    /// Fallibly advances `y` by `dt` using zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step<T: Scalar, S: OdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        let d = system.state_dim();
        validate_ode_args(dt, y.len(), d)?;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let k1 = carve_scalars::<T>(&mut cur, d)?;
        let k2 = carve_scalars::<T>(&mut cur, d)?;
        let k3 = carve_scalars::<T>(&mut cur, d)?;
        let k4 = carve_scalars::<T>(&mut cur, d)?;
        let y_tmp = carve_scalars::<T>(&mut cur, d)?;

        let half_dt = T::HALF * dt;
        let two = T::from_f64(2.0);
        let sixth_dt = dt / T::from_f64(6.0);

        system.rhs(t, &y[..d], k1);
        for i in 0..d {
            y_tmp[i] = y[i] + half_dt * k1[i];
        }
        system.rhs(t + half_dt, y_tmp, k2);
        for i in 0..d {
            y_tmp[i] = y[i] + half_dt * k2[i];
        }
        system.rhs(t + half_dt, y_tmp, k3);
        for i in 0..d {
            y_tmp[i] = y[i] + dt * k3[i];
        }
        system.rhs(t + dt, y_tmp, k4);
        for i in 0..d {
            y[i] += sixth_dt * (k1[i] + two * (k2[i] + k3[i]) + k4[i]);
        }
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm: T::ZERO,
            accepted: true,
            evals: 4,
        })
    }
}

/// Evaluates the cubic Hermite dense-output interpolant on `[t0, t0 + dt]` at normalized $\theta \in [0, 1]$.
///
/// Reference: Hairer, Nørsett & Wanner (1993), *Solving Ordinary Differential Equations I*, Ch. II.6,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Preserves $C^1$ endpoint continuity ($y(0) = y_0$, $y(1) = y_1$, $y'(0) = f_0$, $y'(1) = f_1$)
/// with local interpolation error $O(\Delta t^4)$.
///
/// # Domain of Validity
/// Requires equal-length slices `y0`, `f0`, `y1`, `f1`, `out`, finite `dt`, and $\theta \in [0, 1]$.
///
/// # Errors
/// Returns [`DiffeqError::InvalidParameter`] if `theta` is non-finite or outside `[0, 1]`,
/// [`DiffeqError::InvalidStepSize`] if `dt` is non-finite, or [`DiffeqError::BufferTooSmall`].
///
/// # Example
///
/// ```
/// use engine_diffeq::try_hermite_interpolate;
/// let mut out = [0.0_f64; 1];
/// try_hermite_interpolate(&[0.0], &[1.0], &[1.0], &[1.0], 1.0, 0.5, &mut out).unwrap();
/// assert!((out[0] - 0.5).abs() < 1e-14);
/// ```
#[verified_engine::verified]
pub fn try_hermite_interpolate<T: Scalar>(
    y0: &[T],
    f0: &[T],
    y1: &[T],
    f1: &[T],
    dt: T,
    theta: T,
    out: &mut [T],
) -> Result<(), DiffeqError> {
    if !dt.is_finite() {
        return Err(DiffeqError::InvalidStepSize);
    }
    if !(theta >= T::ZERO && theta <= T::ONE && theta.is_finite()) {
        return Err(DiffeqError::InvalidParameter { parameter: "theta" });
    }
    let d = y0.len();
    for (name, len) in [
        ("f0", f0.len()),
        ("y1", y1.len()),
        ("f1", f1.len()),
        ("out", out.len()),
    ] {
        if len < d {
            return Err(DiffeqError::BufferTooSmall {
                buffer: name,
                required: d,
                actual: len,
            });
        }
    }
    let one_m_th = T::ONE - theta;
    let th_m_1 = theta - T::ONE;
    let one_m_2th = T::ONE - T::from_f64(2.0) * theta;
    let th_prod = theta * th_m_1;
    for i in 0..d {
        let diff = y1[i] - y0[i];
        out[i] = one_m_th * y0[i]
            + theta * y1[i]
            + th_prod * (one_m_2th * diff + th_m_1 * dt * f0[i] + theta * dt * f1[i]);
    }
    Ok(())
}
