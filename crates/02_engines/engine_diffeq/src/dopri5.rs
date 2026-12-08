// [cite:engine_diffeq]
//! `#![no_std]` zero-allocation embedded 5(4) Dormand-Prince (`DOPRI5`) adaptive ODE stepper.

use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::ode_explicit::validate_ode_args;
use crate::system::{OdeSystem, StepOutcome};
use math_memory::SolverWorkspace;
use math_scalars::RealField as Scalar;

#[inline]
fn pow_real<T: Scalar>(base: T, exp: T) -> T {
    (base.ln() * exp).exp()
}

/// Embedded 7-stage 5(4) Dormand-Prince (`DOPRI5`) adaptive ODE stepper with PI step-size control.
///
/// Reference: Dormand & Prince (1980), *J. Comput. Appl. Math.* 6(1):19-26,
/// DOI: 10.1016/0771-050X(80)90013-3; Hairer, Nørsett & Wanner (1993), DOI: 10.1007/978-3-540-78862-1;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// 5th-order local extrapolation with 4th-order embedded error estimator and Gustafsson PI controller
/// ($\alpha = 0.7/5$, $\beta = 0.4/5$, safety $0.9$).
///
/// # Domain of Validity
/// Non-stiff smooth ODEs with `rtol > 0`, `atol > 0`, `0 < min_dt <= max_dt`, and workspace
/// capacity at least [`Self::scratch_len`]`(state_dim)`.
///
/// # Example
///
/// ```
/// use engine_diffeq::{Dopri5Stepper, OdeSystem, ScalarWorkspace};
///
/// struct Decay;
/// impl OdeSystem<f64> for Decay {
///     fn state_dim(&self) -> usize { 1 }
///     fn rhs(&self, _t: f64, y: &[f64], out: &mut [f64]) { out[0] = -y[0]; }
/// }
///
/// let mut stepper = Dopri5Stepper::try_new(1e-9_f64, 1e-12_f64).unwrap();
/// let mut y = [1.0_f64];
/// let mut buf = [0.0_f64; 32];
/// let mut ws = ScalarWorkspace::new(&mut buf);
/// let out = stepper.try_step(&Decay, 0.0, 0.2, &mut y, &mut ws).unwrap();
/// assert!(out.accepted && (y[0] - (-out.dt_used).exp()).abs() < 1e-8);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dopri5Stepper<T> {
    rtol: T,
    atol: T,
    min_dt: T,
    max_dt: T,
    safety: T,
    max_rejections: usize,
    prev_error_norm: T,
}

impl<T: Scalar> Dopri5Stepper<T> {
    /// Fallibly constructs a [`Dopri5Stepper`] with relative/absolute tolerances.
    pub fn try_new(rtol: T, atol: T) -> Result<Self, DiffeqError> {
        if !(rtol > T::ZERO && rtol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "rtol" });
        }
        if !(atol > T::ZERO && atol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "atol" });
        }
        Ok(Self {
            rtol,
            atol,
            min_dt: T::from_f64(1e-12),
            max_dt: T::from_f64(1e6),
            safety: T::from_f64(0.9),
            max_rejections: 32,
            prev_error_norm: T::ONE,
        })
    }

    /// Configures step-size bounds `[min_dt, max_dt]`.
    pub fn with_dt_bounds(mut self, min_dt: T, max_dt: T) -> Result<Self, DiffeqError> {
        if !(min_dt > T::ZERO && min_dt.is_finite() && max_dt >= min_dt && max_dt.is_finite()) {
            return Err(DiffeqError::InvalidParameter {
                parameter: "min_dt",
            });
        }
        self.min_dt = min_dt;
        self.max_dt = max_dt;
        Ok(self)
    }

    /// Resets PI controller history between independent trajectories.
    #[inline]
    pub fn reset_controller(&mut self) {
        self.prev_error_norm = T::ONE;
    }

    /// Minimum [`SolverWorkspace`] scalar capacity (`9 * state_dim`).
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        9 * state_dim
    }

    /// Executes a single fixed-size Dopri5 stage evaluation without rejection retries.
    #[verified_engine::verified]
    pub fn try_step_fixed<S: OdeSystem<T> + ?Sized>(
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
        let (y_cand, err_norm) = self.eval_stages(system, t, dt, &y[..d], &mut cur)?;
        y[..d].copy_from_slice(y_cand);
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm: err_norm,
            accepted: true,
            evals: 7,
        })
    }

    /// Advances `y` by one accepted adaptive step using PI control and zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step<S: OdeSystem<T> + ?Sized>(
        &mut self,
        system: &S,
        t: T,
        dt_init: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        let d = system.state_dim();
        validate_ode_args(dt_init, y.len(), d)?;
        let mut dt = dt_init.clamp(self.min_dt, self.max_dt);
        let mut total_evals = 0_usize;

        for _ in 0..=self.max_rejections {
            let mut ws = workspace.reborrow();
            let mut cur = ws.cursor();
            let (y_cand, err_norm) = self.eval_stages(system, t, dt, &y[..d], &mut cur)?;
            total_evals += 7;
            if err_norm <= T::ONE && err_norm.is_finite() {
                y[..d].copy_from_slice(y_cand);
                let dt_next = self.compute_next_dt(dt, err_norm);
                self.prev_error_norm = err_norm.max(T::from_f64(1e-4));
                return Ok(StepOutcome {
                    dt_used: dt,
                    dt_next,
                    error_norm: err_norm,
                    accepted: true,
                    evals: total_evals,
                });
            }
            let factor = if err_norm.is_finite() && err_norm > T::ZERO {
                (self.safety * pow_real(err_norm, T::from_f64(-0.2)))
                    .clamp(T::from_f64(0.1), T::from_f64(0.5))
            } else {
                T::from_f64(0.25)
            };
            let next_dt = dt * factor;
            if next_dt < self.min_dt {
                return Err(DiffeqError::StepRejected);
            }
            dt = next_dt;
        }
        Err(DiffeqError::StepRejected)
    }

    #[inline]
    fn compute_next_dt(&self, dt: T, err_norm: T) -> T {
        let clamped_err = err_norm.max(T::from_f64(1e-10));
        let pi_fac = self.safety
            * pow_real(clamped_err, T::from_f64(-0.14))
            * pow_real(self.prev_error_norm, T::from_f64(0.08));
        (dt * pi_fac.clamp(T::from_f64(0.2), T::from_f64(5.0))).clamp(self.min_dt, self.max_dt)
    }

    #[verified_engine::verified]
    fn eval_stages<'a, S: OdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &[T],
        cur: &mut math_memory::ByteCursor<'a>,
    ) -> Result<(&'a mut [T], T), DiffeqError> {
        let d = y.len();
        let k1 = carve_scalars::<T>(cur, d)?;
        let k2 = carve_scalars::<T>(cur, d)?;
        let k3 = carve_scalars::<T>(cur, d)?;
        let k4 = carve_scalars::<T>(cur, d)?;
        let k5 = carve_scalars::<T>(cur, d)?;
        let k6 = carve_scalars::<T>(cur, d)?;
        let k7 = carve_scalars::<T>(cur, d)?;
        let y_tmp = carve_scalars::<T>(cur, d)?;
        let y_out = carve_scalars::<T>(cur, d)?;

        system.rhs(t, y, k1);
        for i in 0..d {
            y_tmp[i] = y[i] + dt * T::from_f64(0.2) * k1[i];
        }
        system.rhs(t + dt * T::from_f64(0.2), y_tmp, k2);
        for i in 0..d {
            y_tmp[i] =
                y[i] + dt * (T::from_f64(3.0 / 40.0) * k1[i] + T::from_f64(9.0 / 40.0) * k2[i]);
        }
        system.rhs(t + dt * T::from_f64(0.3), y_tmp, k3);
        for i in 0..d {
            y_tmp[i] = y[i]
                + dt * (T::from_f64(44.0 / 45.0) * k1[i] - T::from_f64(56.0 / 15.0) * k2[i]
                    + T::from_f64(32.0 / 9.0) * k3[i]);
        }
        system.rhs(t + dt * T::from_f64(0.8), y_tmp, k4);
        eval_dopri5_tail(
            system,
            t,
            dt,
            y,
            [k1, k2, k3, k4],
            [k5, k6, k7],
            y_tmp,
            y_out,
        );
        let err_norm =
            dopri5_error_norm(y, y_out, dt, [k1, k3, k4, k5, k6, k7], self.atol, self.rtol);
        Ok((y_out, err_norm))
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn eval_dopri5_tail<T: Scalar, S: OdeSystem<T> + ?Sized>(
    system: &S,
    t: T,
    dt: T,
    y: &[T],
    k14: [&[T]; 4],
    k57: [&mut [T]; 3],
    y_tmp: &mut [T],
    y_out: &mut [T],
) {
    let d = y.len();
    let [k1, k2, k3, k4] = k14;
    let [k5, k6, k7] = k57;
    for i in 0..d {
        y_tmp[i] = y[i]
            + dt * (T::from_f64(19372.0 / 6561.0) * k1[i] - T::from_f64(25360.0 / 2187.0) * k2[i]
                + T::from_f64(64448.0 / 6561.0) * k3[i]
                - T::from_f64(212.0 / 729.0) * k4[i]);
    }
    system.rhs(t + dt * T::from_f64(8.0 / 9.0), y_tmp, k5);
    for i in 0..d {
        y_tmp[i] = y[i]
            + dt * (T::from_f64(9017.0 / 3168.0) * k1[i] - T::from_f64(355.0 / 33.0) * k2[i]
                + T::from_f64(46732.0 / 5247.0) * k3[i]
                + T::from_f64(49.0 / 176.0) * k4[i]
                - T::from_f64(5103.0 / 18656.0) * k5[i]);
    }
    system.rhs(t + dt, y_tmp, k6);
    for i in 0..d {
        y_out[i] = y[i]
            + dt * (T::from_f64(35.0 / 384.0) * k1[i]
                + T::from_f64(500.0 / 1113.0) * k3[i]
                + T::from_f64(125.0 / 192.0) * k4[i]
                - T::from_f64(2187.0 / 6784.0) * k5[i]
                + T::from_f64(11.0 / 84.0) * k6[i]);
    }
    system.rhs(t + dt, y_out, k7);
}

#[verified_engine::verified]
fn dopri5_error_norm<T: Scalar>(y: &[T], y_out: &[T], dt: T, ks: [&[T]; 6], atol: T, rtol: T) -> T {
    let d = y.len();
    if d == 0 {
        return T::ZERO;
    }
    let [k1, k3, k4, k5, k6, k7] = ks;
    let mut sum_sq = T::ZERO;
    for i in 0..d {
        let err = dt
            * (T::from_f64(71.0 / 57600.0) * k1[i] - T::from_f64(71.0 / 16695.0) * k3[i]
                + T::from_f64(71.0 / 1920.0) * k4[i]
                - T::from_f64(17253.0 / 339200.0) * k5[i]
                + T::from_f64(22.0 / 525.0) * k6[i]
                - T::from_f64(1.0 / 40.0) * k7[i]);
        let scale = atol + rtol * y[i].abs().max(y_out[i].abs());
        let ratio = err / scale;
        sum_sq += ratio * ratio;
    }
    (sum_sq / T::from_usize(d)).sqrt()
}
