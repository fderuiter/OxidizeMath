// [cite:engine_diffeq]
//! `#![no_std]` zero-allocation 2-stage 4th-order Newton-converged symplectic Gauss-Legendre (`GL4`) stepper.

use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::ode_implicit::{inf_norm, pivot_scratch_scalars, validate_implicit_args};
use crate::system::{OdeSystem, StepOutcome, try_finite_difference_jacobian};
use engine_linalg::{lu_factor_in_place, lu_solve_factored, mat_idx};
use math_memory::{ByteCursor, SolverWorkspace};
use math_scalars::{RealField as Scalar, ScalarWorkspace};

const SQRT_3_OVER_6: f64 = 0.288_675_134_594_812_87;
const GL4_C1: f64 = 0.5 - SQRT_3_OVER_6;
const GL4_C2: f64 = 0.5 + SQRT_3_OVER_6;
const GL4_A11: f64 = 0.25;
const GL4_A12: f64 = 0.25 - SQRT_3_OVER_6;
const GL4_A21: f64 = 0.25 + SQRT_3_OVER_6;
const GL4_A22: f64 = 0.25;

/// Newton-converged 2-stage 4th-order symplectic Gauss-Legendre (`GL4`) stepper over [`SolverWorkspace`].
///
/// Reference: Hairer, Lubich & Wanner (2006), *Geometric Numerical Integration*, Ch. II.1 & VI.4,
/// DOI: 10.1007/3-540-30666-8; [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Unconditionally A-stable, B-stable, symmetric, and canonical symplectic ($O(\Delta t^4)$)
/// solved via coupled $2d \times 2d$ Newton-LU iteration.
///
/// # Domain of Validity
/// General stiff or non-separable Hamiltonian ODEs with `dt > 0`, `tol > 0`, and workspace
/// capacity at least [`Self::scratch_len`]`(state_dim)`.
///
/// # Example
///
/// ```
/// use engine_diffeq::{GaussLegendre4Stepper, OdeSystem, ScalarWorkspace};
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
/// let solver = GaussLegendre4Stepper::try_new(1e-13_f64, 12).unwrap();
/// let mut y = [1.0_f64, 0.0];
/// let mut buf = [0.0_f64; 256];
/// let mut ws = ScalarWorkspace::new(&mut buf);
/// solver.try_step(&Harmonic, 0.0, 0.05, &mut y, &mut ws).unwrap();
/// assert!((y[0] * y[0] + y[1] * y[1] - 1.0).abs() < 1e-13);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaussLegendre4Stepper<T> {
    tol: T,
    max_iters: usize,
}

impl<T: Scalar> GaussLegendre4Stepper<T> {
    /// Fallibly constructs a [`GaussLegendre4Stepper`].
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
        6 * state_dim * state_dim + 13 * state_dim + pivot_scratch_scalars::<T>(2 * state_dim)
    }

    /// Advances `y` by `dt` using coupled $2d \times 2d$ Newton iteration with zero heap allocations.
    #[verified_engine::verified]
    pub fn try_step<S: OdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<StepOutcome<T>, DiffeqError> {
        let d = system.state_dim();
        validate_implicit_args(dt, y.len(), d)?;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let (k1, k2, evals) = self.solve_gl4_stages(system, t, dt, &y[..d], &mut cur)?;
        let half_dt = T::HALF * dt;
        for i in 0..d {
            let next = y[i] + half_dt * (k1[i] + k2[i]);
            if !next.is_finite() {
                return Err(DiffeqError::ConvergenceFailed {
                    iterations: self.max_iters,
                });
            }
            k1[i] = next;
        }
        y[..d].copy_from_slice(k1);
        Ok(StepOutcome {
            dt_used: dt,
            dt_next: dt,
            error_norm: T::ZERO,
            accepted: true,
            evals,
        })
    }

    #[verified_engine::verified]
    fn solve_gl4_stages<'a, S: OdeSystem<T> + ?Sized>(
        &self,
        system: &S,
        t: T,
        dt: T,
        y: &[T],
        cur: &mut ByteCursor<'a>,
    ) -> Result<(&'a mut [T], &'a mut [T], usize), DiffeqError> {
        let d = y.len();
        let d2 = 2 * d;
        let k1 = carve_scalars::<T>(cur, d)?;
        let k2 = carve_scalars::<T>(cur, d)?;
        let y1 = carve_scalars::<T>(cur, d)?;
        let y2 = carve_scalars::<T>(cur, d)?;
        let f1 = carve_scalars::<T>(cur, d)?;
        let f2 = carve_scalars::<T>(cur, d)?;
        let res = carve_scalars::<T>(cur, d2)?;
        let delta = carve_scalars::<T>(cur, d2)?;
        let j1 = carve_scalars::<T>(cur, d * d)?;
        let j2 = carve_scalars::<T>(cur, d * d)?;
        let mat = carve_scalars::<T>(cur, d2 * d2)?;
        let pivots = cur.alloc_slice::<usize>(d2)?;
        let fd_buf = carve_scalars::<T>(cur, 3 * d)?;
        let mut fd_ws = ScalarWorkspace::new(fd_buf);

        system.rhs(t, y, k1);
        k2.copy_from_slice(k1);
        let t1 = t + T::from_f64(GL4_C1) * dt;
        let t2 = t + T::from_f64(GL4_C2) * dt;

        for iter in 1..=self.max_iters {
            for i in 0..d {
                y1[i] = y[i] + dt * (T::from_f64(GL4_A11) * k1[i] + T::from_f64(GL4_A12) * k2[i]);
                y2[i] = y[i] + dt * (T::from_f64(GL4_A21) * k1[i] + T::from_f64(GL4_A22) * k2[i]);
            }
            system.rhs(t1, y1, f1);
            system.rhs(t2, y2, f2);
            for i in 0..d {
                res[i] = k1[i] - f1[i];
                res[d + i] = k2[i] - f2[i];
            }
            let y_stage_norm = inf_norm(y1).max(inf_norm(y2));
            let k_norm = inf_norm(k1).max(inf_norm(k2));
            let res_norm = inf_norm(res);
            let scale = T::ONE + k_norm;
            let threshold = self.tol * scale;
            if !y_stage_norm.is_finite()
                || !k_norm.is_finite()
                || !res_norm.is_finite()
                || !threshold.is_finite()
            {
                return Err(DiffeqError::ConvergenceFailed { iterations: iter });
            }
            if res_norm <= threshold {
                return Ok((k1, k2, 2 * iter + 1));
            }
            try_finite_difference_jacobian(system, t1, y1, j1, &mut fd_ws)?;
            try_finite_difference_jacobian(system, t2, y2, j2, &mut fd_ws)?;
            assemble_gl4_matrix(j1, j2, dt, d, mat);
            lu_factor_in_place(mat, d2, pivots, T::EPSILON * T::from_f64(16.0))
                .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
            for r in res.iter_mut() {
                *r = -*r;
            }
            lu_solve_factored(mat, d2, pivots, res, delta)
                .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
            for i in 0..d {
                k1[i] += delta[i];
                k2[i] += delta[d + i];
            }
            let delta_norm = inf_norm(delta);
            let updated_k_norm = inf_norm(k1).max(inf_norm(k2));
            if !delta_norm.is_finite() || !updated_k_norm.is_finite() {
                return Err(DiffeqError::ConvergenceFailed { iterations: iter });
            }
            if delta_norm <= threshold {
                return Ok((k1, k2, 2 * iter + 1));
            }
        }
        Err(DiffeqError::ConvergenceFailed {
            iterations: self.max_iters,
        })
    }
}

#[verified_engine::verified]
fn assemble_gl4_matrix<T: Scalar>(j1: &[T], j2: &[T], dt: T, d: usize, mat: &mut [T]) {
    let d2 = 2 * d;
    let a11 = T::from_f64(GL4_A11) * dt;
    let a12 = T::from_f64(GL4_A12) * dt;
    let a21 = T::from_f64(GL4_A21) * dt;
    let a22 = T::from_f64(GL4_A22) * dt;
    for i in 0..d {
        for j in 0..d {
            let j1_ij = j1[mat_idx(i, j, d)];
            let j2_ij = j2[mat_idx(i, j, d)];
            let diag = if i == j { T::ONE } else { T::ZERO };
            mat[mat_idx(i, j, d2)] = diag - a11 * j1_ij;
            mat[mat_idx(i, d + j, d2)] = -a12 * j1_ij;
            mat[mat_idx(d + i, j, d2)] = -a21 * j2_ij;
            mat[mat_idx(d + i, d + j, d2)] = diag - a22 * j2_ij;
        }
    }
}
