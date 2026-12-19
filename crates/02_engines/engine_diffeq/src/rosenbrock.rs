// [cite:engine_diffeq]
//! `#![no_std]` zero-allocation 2-stage 2nd-order L-stable Rosenbrock-W (`ROS2`)
//! stiff ODE stepper over [`SolverWorkspace`].

use crate::bdf::scaled_rms_norm;
use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::ode_implicit::{
    build_linear_system, inf_norm, pivot_scratch_scalars, validate_implicit_args,
};
use crate::system::{OdeJacobian, OdeSystem, StepOutcome, try_finite_difference_jacobian};
use engine_linalg::{lu_factor_in_place, lu_solve_factored};
use math_memory::SolverWorkspace;
use math_scalars::{RealField as Scalar, ScalarWorkspace};

/// L-stable ROS2 diagonal coefficient $\gamma = 1 - \sqrt{2}/2$.
const ROS2_GAMMA: f64 = 0.292_893_218_813_452_5;

#[verified_engine::verified]
fn approx_time_derivative<T: Scalar, S: OdeSystem<T> + ?Sized>(
    system: &S,
    t: T,
    dt: T,
    y: &[T],
    f0: &[T],
    f_tmp: &mut [T],
    out_ft: &mut [T],
) {
    let d = y.len();
    let eps_t = T::EPSILON.sqrt() * (T::ONE + t.abs()).max(dt);
    system.rhs(t + eps_t, y, f_tmp);
    let inv_eps = T::ONE / eps_t;
    for i in 0..d {
        out_ft[i] = (f_tmp[i] - f0[i]) * inv_eps;
    }
}

/// Two-stage 2nd-order L-stable linearly implicit Rosenbrock-W (`ROS2`) stiff ODE stepper.
///
/// Reference: Verwer, Spee, Blom & Hundsdorfer (1999), *SIAM J. Sci. Comput.* 20(4):1456-1480,
/// DOI: 10.1137/S1064827597326651; Hairer & Wanner (1996), *Solving Ordinary Differential Equations II*,
/// Ch. IV.7, DOI: 10.1007/978-3-642-05221-7; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Unconditionally A-stable and L-stable ($R(\infty) = 0$) with $\gamma = 1 - \sqrt{2}/2$,
/// requiring a single LU factorization of $I - \gamma \Delta t\,J$ per step and retaining 2nd-order
/// accuracy even for approximate Jacobians (W-method property).
///
/// # Domain of Validity
/// Smooth stiff ODEs with `dt > 0`, `y.len() >= state_dim`, and workspace capacity at least
/// [`Self::scratch_len`]`(state_dim)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RosenbrockW2Stepper<T> {
    rtol: T,
    atol: T,
}

impl<T: Scalar> RosenbrockW2Stepper<T> {
    /// Fallibly constructs a [`RosenbrockW2Stepper`] with error-norm tolerances `rtol` and `atol`.
    pub fn try_new(rtol: T, atol: T) -> Result<Self, DiffeqError> {
        if !(rtol > T::ZERO && rtol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "rtol" });
        }
        if !(atol > T::ZERO && atol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "atol" });
        }
        Ok(Self { rtol, atol })
    }

    /// Minimum [`SolverWorkspace`] scalar capacity including alignment-aware `usize` pivot storage.
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        2 * state_dim * state_dim + 10 * state_dim + pivot_scratch_scalars::<T>(state_dim)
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
        if !inf_norm(&y[..d]).is_finite() {
            return Err(DiffeqError::ConvergenceFailed { iterations: 1 });
        }

        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let f0 = carve_scalars::<T>(&mut cur, d)?;
        let ft = carve_scalars::<T>(&mut cur, d)?;
        let rhs = carve_scalars::<T>(&mut cur, d)?;
        let k1 = carve_scalars::<T>(&mut cur, d)?;
        let k2 = carve_scalars::<T>(&mut cur, d)?;
        let y_stage = carve_scalars::<T>(&mut cur, d)?;
        let err_vec = carve_scalars::<T>(&mut cur, d)?;
        let jac = carve_scalars::<T>(&mut cur, d * d)?;
        let mat = carve_scalars::<T>(&mut cur, d * d)?;
        let pivots = cur.alloc_slice::<usize>(d)?;
        let fd_buf = carve_scalars::<T>(&mut cur, 3 * d)?;
        let mut fd_ws = ScalarWorkspace::new(fd_buf);

        let gamma_dt = T::from_f64(ROS2_GAMMA) * dt;
        system.rhs(t, &y[..d], f0);
        approx_time_derivative(system, t, dt, &y[..d], f0, y_stage, ft);
        eval_jac(system, t, &y[..d], jac, &mut fd_ws)?;
        build_linear_system(jac, gamma_dt, d, mat);
        lu_factor_in_place(mat, d, pivots, T::EPSILON * T::from_f64(16.0))
            .map_err(|_| DiffeqError::ConvergenceFailed { iterations: 1 })?;

        for i in 0..d {
            rhs[i] = f0[i] + gamma_dt * ft[i];
        }
        lu_solve_factored(mat, d, pivots, rhs, k1)
            .map_err(|_| DiffeqError::ConvergenceFailed { iterations: 1 })?;

        for i in 0..d {
            y_stage[i] = y[i] + dt * k1[i];
        }
        system.rhs(t + dt, y_stage, rhs);
        let two = T::from_f64(2.0);
        for i in 0..d {
            rhs[i] = rhs[i] - two * k1[i] - gamma_dt * ft[i];
        }
        lu_solve_factored(mat, d, pivots, rhs, k2)
            .map_err(|_| DiffeqError::ConvergenceFailed { iterations: 1 })?;

        let three_halves = T::from_f64(1.5);
        for i in 0..d {
            y_stage[i] = y[i] + dt * (three_halves * k1[i] + T::HALF * k2[i]);
            err_vec[i] = T::HALF * dt * (k1[i] + k2[i]);
        }
        if !inf_norm(y_stage).is_finite() {
            return Err(DiffeqError::ConvergenceFailed { iterations: 1 });
        }
        y[..d].copy_from_slice(y_stage);
        let error_norm = scaled_rms_norm(&y[..d], err_vec, self.rtol, self.atol);
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm,
            accepted: true,
            evals: 3,
        })
    }
}
