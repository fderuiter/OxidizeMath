// [cite:engine_diffeq]
mod stages;

use crate::error::{DiffeqError, carve_scalars};
use crate::system::{SdeSystem, StochasticCalculus, ito_drift_scratch_len};
use math_commons::math_kernel::types::{Scalar, sample_standard_normal_pair};
use math_memory::{ByteArena, SolverWorkspace};
use rand_core::RngCore;
use stages::{
    accumulate_sriw1_diffusion, carve_sriw1_work, eval_sriw1_drift_stages, validate_sriw1_inputs,
};

/// Correlated Gaussian increments $(\Delta W_j, \Delta Z_j)$ for strong-order-1.5 Stochastic Runge-Kutta,
/// where $\Delta W_j = \int_{t_n}^{t_{n+1}} dW_s^j$ and $\Delta Z_j = \int_{t_n}^{t_{n+1}} (W_s^j - W_{t_n}^j)\,ds$.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CorrelatedWienerIncrement<T: Scalar> {
    /// First-order Wiener increment $\Delta W_j \sim \mathcal{N}(0, \Delta t)$.
    pub dw: T,
    /// Coupled time-Wiener integral $\Delta Z_j$ with $\mathbb{E}[\Delta W_j \Delta Z_j] = \frac{1}{2}\Delta t^2$
    /// and $\mathbb{E}[\Delta Z_j^2] = \frac{1}{3}\Delta t^3$.
    pub dz: T,
}

impl<T: Scalar> CorrelatedWienerIncrement<T> {
    /// Samples a correlated pair $(\Delta W, \Delta Z)$ for step size `dt` from `rng`.
    #[inline]
    #[verified_engine::verified]
    pub fn sample<R: RngCore + ?Sized>(dt: T, rng: &mut R) -> Self {
        debug_assert!(dt >= T::ZERO);
        let (z1, z2) = sample_standard_normal_pair::<T, R>(rng);
        let sqrt_dt = dt.sqrt();
        let inv_sqrt_three = T::ONE / T::from_f64(3.0).sqrt();
        let dw = sqrt_dt * z1;
        let dz = T::HALF * dt * sqrt_dt * (z1 + inv_sqrt_three * z2);
        Self { dw, dz }
    }
}

/// Derivative-free strong-order-1.5 Rössler-type Stochastic Runge-Kutta (`SRIW1`) solver for
/// multivariate SDEs $dX_t = f(t, X_t)\,dt + G(t, X_t)\,dW_t$ under Itô or Stratonovich calculus.
///
/// Reference: Rössler (2010), *SIAM J. Numer. Anal.* 48(3), DOI: 10.1137/09076636X;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Supporting-value Runge-Kutta stages avoid explicit Jacobian evaluations while attaining strong
/// order $1.5$ for scalar/diagonal/commutative noise under explicit RK mean-square step bounds.
///
/// # Domain of Validity
/// Requires smooth ($C^2$/$C^3$) drift and commutative/diagonal diffusion for order $1.5$ (reduces to
/// strong order $0.5$ on non-commutative multi-channel noise without Lévy areas), `dt >= 0`,
/// `state.len() >= state_dim`, and `SolverWorkspace` capacity [`Self::scratch_len`]`(state_dim, wiener_dim)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sriw1Solver {
    calculus: StochasticCalculus,
}

impl Sriw1Solver {
    /// Creates an [`Sriw1Solver`] configured for `calculus`.
    #[inline]
    pub const fn new(calculus: StochasticCalculus) -> Self {
        Self { calculus }
    }

    /// Returns the configured [`StochasticCalculus`].
    #[inline]
    pub const fn calculus(&self) -> StochasticCalculus {
        self.calculus
    }

    /// Returns the minimum [`SolverWorkspace`] length required for `(state_dim, wiener_dim)`.
    #[inline]
    pub const fn scratch_len(&self, state_dim: usize, wiener_dim: usize) -> usize {
        let dm = state_dim * wiener_dim;
        let drift_sub = ito_drift_scratch_len(state_dim, wiener_dim);
        2 * wiener_dim + 7 * state_dim + 4 * dm + drift_sub
    }

    /// Fallibly advances `state` by one step `dt` drawing correlated $(\Delta W, \Delta Z)$ pairs from `rng`.
    ///
    /// # Errors
    /// Returns [`DiffeqError`] if `dt < 0` or non-finite, `state` is undersized, or `workspace`
    /// lacks [`Self::scratch_len`] elements.
    #[verified_engine::verified]
    pub fn try_step<T: Scalar, S: SdeSystem<T> + ?Sized, R: RngCore + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        state: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
        rng: &mut R,
    ) -> Result<(), DiffeqError> {
        let d = system.state_dim();
        let m = system.wiener_dim();
        if !(dt >= T::ZERO && dt.is_finite()) {
            return Err(DiffeqError::InvalidStepSize);
        }
        if state.len() < d {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "state",
                required: d,
                actual: state.len(),
            });
        }
        if dt <= T::ZERO || !(T::ONE / dt).is_finite() {
            return Ok(());
        }

        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let dw = carve_scalars::<T>(&mut cur, m)?;
        let dz = carve_scalars::<T>(&mut cur, m)?;
        let mut inner_ws = ByteArena::new(cur.into_bytes());
        for j in 0..m {
            let inc = CorrelatedWienerIncrement::sample(dt, rng);
            dw[j] = inc.dw;
            dz[j] = inc.dz;
        }
        debug_assert_eq!(dw.len(), m);
        self.try_step_with_correlated_increments(system, t, dt, dw, dz, state, &mut inner_ws)
    }

    /// Advances `state` by one step `dt` drawing correlated $(\Delta W, \Delta Z)$ pairs from `rng`.
    ///
    /// # Panics
    /// Panics if `dt < 0`, `state` is undersized, or `workspace` is too small; prefer [`Self::try_step`].
    #[verified_engine::verified]
    pub fn step<T: Scalar, S: SdeSystem<T> + ?Sized, R: RngCore + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        state: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
        rng: &mut R,
    ) {
        self.try_step(system, t, dt, state, workspace, rng)
            .expect("Sriw1Solver::step preconditions violated");
    }

    /// Fallibly advances `state` by one step `dt` using caller-supplied correlated slices `dw` and `dz`.
    ///
    /// # Errors
    /// Returns [`DiffeqError`] if `dt < 0` or non-finite, `state`/`dw`/`dz` are undersized,
    /// or `workspace` lacks sufficient scratch capacity.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn try_step_with_correlated_increments<T: Scalar, S: SdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        dw: &[T],
        dz: &[T],
        state: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<(), DiffeqError> {
        let d = system.state_dim();
        let m = system.wiener_dim();
        validate_sriw1_inputs(dt, d, m, state, dw, dz)?;
        if dt <= T::ZERO || !(T::ONE / dt).is_finite() {
            return Ok(());
        }

        let dm = d * m;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let mut work = carve_sriw1_work::<T>(&mut cur, d, dm)?;
        let mut drift_ws = ByteArena::new(cur.into_bytes());

        eval_sriw1_drift_stages(
            system,
            self.calculus,
            t,
            dt,
            dz,
            state,
            &mut work,
            &mut drift_ws,
        )?;
        accumulate_sriw1_diffusion(system, t, dt, dw, dz, state, &mut work);
        for (st_i, &dx_i) in state.iter_mut().zip(work.delta_x.iter()).take(d) {
            *st_i += dx_i;
        }
        debug_assert!(state.len() >= d);
        Ok(())
    }

    /// Advances `state` by one step `dt` using caller-supplied correlated slices `dw` ($\Delta W$) and `dz` ($\Delta Z$).
    ///
    /// # Panics
    /// Panics if `dt < 0`, `state`/`dw`/`dz` are undersized, or `workspace` is too small;
    /// prefer [`Self::try_step_with_correlated_increments`].
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn step_with_correlated_increments<T: Scalar, S: SdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        dw: &[T],
        dz: &[T],
        state: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) {
        self.try_step_with_correlated_increments(system, t, dt, dw, dz, state, workspace)
            .expect("Sriw1Solver::step_with_correlated_increments preconditions violated");
    }
}
