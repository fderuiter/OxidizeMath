// [cite:engine_diffeq]
//! `#![no_std]` zero-allocation index-1 mass-matrix Differential-Algebraic Equation (`DAE`)
//! solver ($M y' = f(t, y)$) with consistent algebraic initialization and Newton-converged BDF steps.

use crate::bdf::MAX_BDF_ORDER;
use crate::dae_kernels::{fd_dae_jacobian, is_algebraic_row, solve_dae_bdf_newton};
use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::nordsieck::{bdf_beta, nordsieck_commit_step, nordsieck_predict_y_z1, scaled_rms_norm};
use crate::ode_implicit::{inf_norm, pivot_scratch_scalars, validate_implicit_args};
use crate::system::StepOutcome;
use engine_linalg::{lu_factor_in_place, lu_solve_factored};
use math_memory::SolverWorkspace;
use math_scalars::{RealField as Scalar, ScalarWorkspace};

/// Constant mass-matrix index-1 Differential-Algebraic Equation $M y' = f(t, y)$.
///
/// Reference: Hairer & Wanner (1996), *Solving Ordinary Differential Equations II: Stiff and
/// Differential-Algebraic Problems*, Ch. VI–VII, DOI: 10.1007/978-3-642-05221-7;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
pub trait DaeSystem<T: Scalar> {
    /// Dimension $d$ of the combined differential-algebraic state vector $y \in \mathbb{R}^d$.
    fn state_dim(&self) -> usize;

    /// Writes the constant row-major $d \times d$ mass matrix $M$ into `out_mass`.
    /// Zero rows correspond to algebraic constraint equations $0 = f_i(t, y)$.
    fn mass_matrix(&self, out_mass: &mut [T]);

    /// Evaluates $f(t, y) \in \mathbb{R}^d$ into `out`.
    fn rhs(&self, t: T, y: &[T], out: &mut [T]);
}

/// Mass-matrix DAE system supplying an analytical row-major Jacobian $J_{ij} = \partial f_i / \partial y_j$.
pub trait DaeJacobian<T: Scalar>: DaeSystem<T> {
    /// Evaluates the row-major $d \times d$ Jacobian $J(t, y)$ into `out_jac`.
    fn jacobian(&self, t: T, y: &[T], out_jac: &mut [T]);
}

/// Zero-allocation index-1 mass-matrix DAE solver ($M y' = f(t, y)$) supporting consistent
/// algebraic initialization and Newton-converged BDF1–BDF5 integration over [`SolverWorkspace`].
///
/// Reference: Hairer & Wanner (1996), *Solving Ordinary Differential Equations II*, Ch. VI–VII,
/// DOI: 10.1007/978-3-642-05221-7; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Uses stiffly accurate BDF formulas (orders 1–5) so algebraic constraints $f_{\text{alg}}(t_n, y_n) = 0$
/// are enforced to Newton tolerance at every accepted step.
///
/// # Domain of Validity
/// Index-1 constant mass-matrix DAEs with non-singular algebraic Jacobian block $\partial f_{\text{alg}}/\partial y_{\text{alg}}$,
/// `1 <= max_order <= 5`, `dt > 0`, `tol > 0`, `history.len() >= (max_order + 1) * d`, and workspace
/// capacity `>= Self::scratch_len(d)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DaeSolver<T> {
    max_order: usize,
    order: usize,
    tol: T,
    rtol: T,
    atol: T,
    max_iters: usize,
    last_dt: T,
    initialized: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    slope_initialized: bool,
}

impl<T: Scalar> DaeSolver<T> {
    /// Fallibly constructs a [`DaeSolver`] with `max_order` in `1..=5`, Newton tolerance `tol`,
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
            slope_initialized: false,
        })
    }

    /// Required caller-owned Nordsieck history slice length `(max_order + 1) * state_dim`.
    #[inline]
    pub const fn history_len(state_dim: usize, max_order: usize) -> usize {
        (max_order + 1) * state_dim
    }

    /// Minimum [`SolverWorkspace`] scalar capacity including alignment-aware `usize` pivot storage.
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        3 * state_dim * state_dim + 11 * state_dim + pivot_scratch_scalars::<T>(state_dim)
    }

    /// Active BDF order (`1..=max_order`).
    #[inline]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Resets internal Nordsieck history state.
    #[inline]
    pub fn reset(&mut self) {
        self.order = 1;
        self.last_dt = T::ZERO;
        self.initialized = false;
        self.slope_initialized = false;
    }

    /// Projects `y` onto the index-1 algebraic manifold $f_{\text{alg}}(t_0, y) = 0$ while holding
    /// differential components fixed, using finite-difference Jacobians.
    #[verified_engine::verified]
    pub fn try_initialize_consistent<S: DaeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t0: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<usize, DiffeqError> {
        self.init_consistent_impl(system, t0, y, workspace, |sys, ts, ys, j, ws| {
            fd_dae_jacobian(sys, ts, ys, j, ws)
        })
    }

    /// Projects `y` onto the index-1 algebraic manifold $f_{\text{alg}}(t_0, y) = 0$ using an
    /// analytical [`DaeJacobian`].
    #[verified_engine::verified]
    pub fn try_initialize_consistent_with_jacobian<S: DaeJacobian<T> + ?Sized>(
        &self,
        system: &S,
        t0: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<usize, DiffeqError> {
        self.init_consistent_impl(system, t0, y, workspace, |sys, ts, ys, j, _| {
            sys.jacobian(ts, ys, j);
            Ok(())
        })
    }

    #[verified_engine::verified]
    fn init_consistent_impl<S: DaeSystem<T> + ?Sized, J>(
        &self,
        system: &S,
        t0: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
        eval_jac: J,
    ) -> Result<usize, DiffeqError>
    where
        J: Fn(&S, T, &[T], &mut [T], &mut ScalarWorkspace<'_, T>) -> Result<(), DiffeqError>,
    {
        let d = system.state_dim();
        if !t0.is_finite() {
            return Err(DiffeqError::InvalidStepSize);
        }
        if y.len() < d {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "y",
                required: d,
                actual: y.len(),
            });
        }
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let mass = carve_scalars::<T>(&mut cur, d * d)?;
        let jac = carve_scalars::<T>(&mut cur, d * d)?;
        let mat = carve_scalars::<T>(&mut cur, d * d)?;
        let rhs_val = carve_scalars::<T>(&mut cur, d)?;
        let delta = carve_scalars::<T>(&mut cur, d)?;
        let y_work = carve_scalars::<T>(&mut cur, d)?;
        let pivots = cur.alloc_slice::<usize>(d)?;
        let fd_buf = carve_scalars::<T>(&mut cur, 3 * d)?;
        let mut fd_ws = ScalarWorkspace::new(fd_buf);

        system.mass_matrix(mass);
        y_work.copy_from_slice(&y[..d]);

        for iter in 1..=self.max_iters {
            system.rhs(t0, y_work, rhs_val);
            for (i, r) in rhs_val.iter_mut().enumerate().take(d) {
                if !is_algebraic_row(mass, i, d) {
                    *r = T::ZERO;
                }
            }
            let res_norm = inf_norm(rhs_val);
            let threshold = self.tol * (T::ONE + inf_norm(y_work));
            if !res_norm.is_finite() || !threshold.is_finite() {
                return Err(DiffeqError::ConvergenceFailed { iterations: iter });
            }
            if res_norm <= threshold {
                y[..d].copy_from_slice(y_work);
                return Ok(iter);
            }
            eval_jac(system, t0, y_work, jac, &mut fd_ws)?;
            build_consistent_init_matrix(mass, jac, d, mat, iter)?;
            lu_factor_in_place(mat, d, pivots, T::EPSILON * T::from_f64(16.0))
                .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
            for r in rhs_val.iter_mut() {
                *r = -*r;
            }
            lu_solve_factored(mat, d, pivots, rhs_val, delta)
                .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
            for i in 0..d {
                y_work[i] += delta[i];
            }
            if !inf_norm(delta).is_finite() || !inf_norm(y_work).is_finite() {
                return Err(DiffeqError::ConvergenceFailed { iterations: iter });
            }
        }
        Err(DiffeqError::ConvergenceFailed {
            iterations: self.max_iters,
        })
    }

    /// Initializes the caller-owned Nordsieck `history` buffer from consistent initial state `y0`.
    #[verified_engine::verified]
    pub fn try_init_history<S: DaeSystem<T> + ?Sized>(
        &mut self,
        system: &S,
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
        self.order = 1;
        self.last_dt = dt;
        self.initialized = true;
        self.slope_initialized = false;
        Ok(())
    }

    /// Advances DAE state `y` and `history` by `dt` using finite-difference Jacobians.
    #[verified_engine::verified]
    pub fn try_step<S: DaeSystem<T> + ?Sized>(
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
            |sys, ts, ys, j, ws| fd_dae_jacobian(sys, ts, ys, j, ws),
        )
    }

    /// Advances DAE state `y` and `history` by `dt` using an analytical [`DaeJacobian`].
    #[verified_engine::verified]
    pub fn try_step_with_jacobian<S: DaeJacobian<T> + ?Sized>(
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
    fn step_impl<S: DaeSystem<T> + ?Sized, J>(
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
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let mass = carve_scalars::<T>(&mut cur, d * d)?;
        let y_pred = carve_scalars::<T>(&mut cur, d)?;
        let z1_pred = carve_scalars::<T>(&mut cur, d)?;
        let y_curr = carve_scalars::<T>(&mut cur, d)?;
        let corr = carve_scalars::<T>(&mut cur, d)?;
        let newton_len = 2 * d * d + 6 * d + pivot_scratch_scalars::<T>(d);
        let newton_buf = carve_scalars::<T>(&mut cur, newton_len)?;
        let mut newton_ws = ScalarWorkspace::new(newton_buf);

        system.mass_matrix(mass);
        let needs_rescale = self.initialized
            && self.last_dt > T::ZERO
            && (dt - self.last_dt).abs() > T::EPSILON * self.last_dt;
        let ratio = if needs_rescale {
            dt / self.last_dt
        } else {
            T::ONE
        };
        let active_order = if !self.initialized {
            y_pred.copy_from_slice(&y[..d]);
            z1_pred.fill(T::ZERO);
            1
        } else {
            nordsieck_predict_y_z1(history, d, self.order, ratio, y_pred, z1_pred);
            self.order
        };
        y_curr.copy_from_slice(y_pred);

        let beta = bdf_beta::<T>(active_order);
        let iters = solve_dae_bdf_newton(
            system,
            eval_jac,
            mass,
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
        let had_slope = self.slope_initialized;
        nordsieck_commit_step(
            &mut self.initialized,
            &mut self.order,
            self.max_order,
            had_slope,
            &mut self.last_dt,
            d,
            req,
            dt,
            needs_rescale,
            ratio,
            y_pred,
            z1_pred,
            y_curr,
            corr,
            history,
            y,
        );
        self.slope_initialized = true;
        let error_norm = if had_slope {
            scaled_rms_norm(&y[..d], corr, self.rtol, self.atol)
        } else {
            T::ZERO
        };
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm,
            accepted: true,
            evals: iters,
        })
    }
}

#[verified_engine::verified]
fn build_consistent_init_matrix<T: Scalar>(
    mass: &[T],
    jac: &[T],
    d: usize,
    mat: &mut [T],
    iter: usize,
) -> Result<(), DiffeqError> {
    for i in 0..d {
        let row = i * d;
        if is_algebraic_row(mass, i, d) {
            mat[row..row + d].copy_from_slice(&jac[row..row + d]);
        } else {
            let row_norm = inf_norm(&mass[row..row + d]);
            if !row_norm.is_finite() || row_norm <= T::ZERO {
                return Err(DiffeqError::ConvergenceFailed { iterations: iter });
            }
            for j in 0..d {
                mat[row + j] = mass[row + j] / row_norm;
            }
        }
    }
    Ok(())
}
