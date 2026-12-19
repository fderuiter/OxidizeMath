// [cite:engine_diffeq]
//! `#![no_std]` zero-allocation two-point Boundary Value Problem (`BVP`) solver supporting
//! single shooting (`Rk4Stepper` + Newton) and trapezoidal / 2-stage Lobatto IIIA collocation
//! over [`SolverWorkspace`].

use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::ode_explicit::Rk4Stepper;
use crate::ode_implicit::{inf_norm, pivot_scratch_scalars};
use crate::system::OdeSystem;
use engine_linalg::{lu_factor_in_place, lu_solve_factored, mat_idx};
use math_memory::SolverWorkspace;
use math_scalars::{RealField as Scalar, ScalarWorkspace};

/// Two-point Boundary Value Problem $y' = f(t, y)$ on $[a, b]$ subject to $g(y(a), y(b)) = 0$.
///
/// Reference: Ascher, Mattheij & Russell (1995), *Numerical Solution of Boundary Value Problems
/// for Ordinary Differential Equations*, SIAM, DOI: 10.1137/1.9781611971231;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
pub trait BvpSystem<T: Scalar>: OdeSystem<T> {
    /// Evaluates the boundary residual $g(y(a), y(b)) \in \mathbb{R}^d$ into `out_res`.
    fn boundary_residual(&self, ya: &[T], yb: &[T], out_res: &mut [T]);
}

/// Convergence report returned by [`BvpSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BvpReport<T> {
    /// Number of Newton iterations performed.
    pub iterations: usize,
    /// Final infinity norm of the BVP residual vector.
    pub residual_norm: T,
    /// Whether the residual converged below tolerance.
    pub converged: bool,
}

#[verified_engine::verified]
fn shoot_rk4<T: Scalar, S: OdeSystem<T> + ?Sized>(
    system: &S,
    a: T,
    b: T,
    num_steps: usize,
    ya: &[T],
    yb_out: &mut [T],
    rk4_ws: &mut ScalarWorkspace<'_, T>,
) -> Result<(), DiffeqError> {
    let d = system.state_dim();
    yb_out[..d].copy_from_slice(&ya[..d]);
    let dt = (b - a) / T::from_f64(num_steps as f64);
    let rk4 = Rk4Stepper::new();
    for step in 0..num_steps {
        let t = a + T::from_f64(step as f64) * dt;
        rk4.try_step(system, t, dt, &mut yb_out[..d], rk4_ws)?;
    }
    Ok(())
}

#[verified_engine::verified]
fn eval_collocation_residual<T: Scalar, S: BvpSystem<T> + ?Sized>(
    system: &S,
    t_mesh: &[T],
    y_mesh: &[T],
    f_prev: &mut [T],
    f_curr: &mut [T],
    out_res: &mut [T],
) {
    let d = system.state_dim();
    let n_intervals = t_mesh.len() - 1;
    system.rhs(t_mesh[0], &y_mesh[..d], f_prev);
    for k in 0..n_intervals {
        let h = t_mesh[k + 1] - t_mesh[k];
        let half_h = T::HALF * h;
        let yk = &y_mesh[k * d..(k + 1) * d];
        let yk1 = &y_mesh[(k + 1) * d..(k + 2) * d];
        system.rhs(t_mesh[k + 1], yk1, f_curr);
        let res_k = &mut out_res[k * d..(k + 1) * d];
        for i in 0..d {
            res_k[i] = yk1[i] - yk[i] - half_h * (f_prev[i] + f_curr[i]);
        }
        f_prev.copy_from_slice(f_curr);
    }
    let y_last = &y_mesh[n_intervals * d..(n_intervals + 1) * d];
    system.boundary_residual(&y_mesh[..d], y_last, &mut out_res[n_intervals * d..]);
}

#[verified_engine::verified]
fn validate_bvp_mesh<T: Scalar>(
    t_mesh: &[T],
    y_mesh_len: usize,
    d: usize,
) -> Result<usize, DiffeqError> {
    if t_mesh.len() < 2 {
        return Err(DiffeqError::InvalidParameter {
            parameter: "t_mesh",
        });
    }
    for w in t_mesh.windows(2) {
        if !(w[0].is_finite() && w[1].is_finite() && w[1] > w[0]) {
            return Err(DiffeqError::InvalidParameter {
                parameter: "t_mesh",
            });
        }
    }
    let m = t_mesh.len().saturating_mul(d);
    if y_mesh_len < m {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "y_mesh",
            required: m,
            actual: y_mesh_len,
        });
    }
    Ok(m)
}

/// Zero-allocation two-point Boundary Value Problem solver supporting single shooting and
/// trapezoidal / 2-stage Lobatto IIIA collocation over [`SolverWorkspace`].
///
/// Reference: Ascher, Mattheij & Russell (1995), SIAM, DOI: 10.1137/1.9781611971231;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Uses damped Newton iteration with partial-pivoting LU solves from `engine_linalg` and
/// finite-difference Jacobians. Collocation handles mildly stiff or sensitive BVPs where
/// initial-value shooting amplifies errors exponentially.
///
/// # Domain of Validity
/// Well-posed two-point BVPs on finite $[a, b]$ ($b > a$) with `tol > 0`, `max_iters >= 1`,
/// and workspace capacity at least [`Self::shooting_scratch_len`] or [`Self::collocation_scratch_len`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BvpSolver<T> {
    tol: T,
    max_iters: usize,
}

impl<T: Scalar> BvpSolver<T> {
    /// Fallibly constructs a [`BvpSolver`] with residual tolerance `tol` and Newton cap `max_iters`.
    pub fn try_new(tol: T, max_iters: usize) -> Result<Self, DiffeqError> {
        if !(tol > T::ZERO && tol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "tol" });
        }
        Ok(Self {
            tol,
            max_iters: max_iters.max(1),
        })
    }

    /// Minimum [`SolverWorkspace`] scalar capacity for [`Self::try_solve_shooting`].
    #[inline]
    pub const fn shooting_scratch_len(state_dim: usize) -> usize {
        state_dim * state_dim + 10 * state_dim + pivot_scratch_scalars::<T>(state_dim)
    }

    /// Minimum [`SolverWorkspace`] scalar capacity for [`Self::try_solve_collocation`].
    #[inline]
    pub const fn collocation_scratch_len(state_dim: usize, num_nodes: usize) -> usize {
        let m = state_dim * num_nodes;
        m * m + 4 * m + 2 * state_dim + pivot_scratch_scalars::<T>(m)
    }

    /// Solves the BVP via single shooting with `Rk4Stepper` and damped Newton iteration.
    /// Updates `ya` in place with the converged left boundary state and writes $y(b)$ to `yb_out`.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn try_solve_shooting<S: BvpSystem<T> + ?Sized>(
        &self,
        system: &S,
        a: T,
        b: T,
        num_steps: usize,
        ya: &mut [T],
        yb_out: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<BvpReport<T>, DiffeqError> {
        let d = system.state_dim();
        if !(a.is_finite() && b.is_finite() && b > a) {
            return Err(DiffeqError::InvalidStepSize);
        }
        if num_steps == 0 {
            return Err(DiffeqError::InvalidParameter {
                parameter: "num_steps",
            });
        }
        if ya.len() < d {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "ya",
                required: d,
                actual: ya.len(),
            });
        }
        if yb_out.len() < d {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "yb",
                required: d,
                actual: yb_out.len(),
            });
        }

        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let res = carve_scalars::<T>(&mut cur, d)?;
        let res_pert = carve_scalars::<T>(&mut cur, d)?;
        let delta = carve_scalars::<T>(&mut cur, d)?;
        let ya_trial = carve_scalars::<T>(&mut cur, d)?;
        let yb_trial = carve_scalars::<T>(&mut cur, d)?;
        let jac = carve_scalars::<T>(&mut cur, d * d)?;
        let pivots = cur.alloc_slice::<usize>(d)?;
        let rk4_buf = carve_scalars::<T>(&mut cur, Rk4Stepper::scratch_len(d))?;
        let mut rk4_ws = ScalarWorkspace::new(rk4_buf);
        let sqrt_eps = T::EPSILON.sqrt();

        for iter in 1..=self.max_iters {
            shoot_rk4(
                system,
                a,
                b,
                num_steps,
                &ya[..d],
                &mut yb_out[..d],
                &mut rk4_ws,
            )?;
            system.boundary_residual(&ya[..d], &yb_out[..d], res);
            let res_norm = inf_norm(res);
            if !res_norm.is_finite() {
                return Err(DiffeqError::ConvergenceFailed { iterations: iter });
            }
            if res_norm <= self.tol {
                return Ok(BvpReport {
                    iterations: iter,
                    residual_norm: res_norm,
                    converged: true,
                });
            }
            ya_trial.copy_from_slice(&ya[..d]);
            for j in 0..d {
                let h = sqrt_eps * ya[j].abs().max(T::ONE);
                let orig = ya_trial[j];
                ya_trial[j] = orig + h;
                shoot_rk4(system, a, b, num_steps, ya_trial, yb_trial, &mut rk4_ws)?;
                system.boundary_residual(ya_trial, yb_trial, res_pert);
                ya_trial[j] = orig;
                let inv_h = T::ONE / h;
                for i in 0..d {
                    jac[mat_idx(i, j, d)] = (res_pert[i] - res[i]) * inv_h;
                }
            }
            lu_factor_in_place(jac, d, pivots, T::EPSILON * T::from_f64(16.0))
                .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
            for r in res.iter_mut() {
                *r = -*r;
            }
            lu_solve_factored(jac, d, pivots, res, delta)
                .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
            self.apply_shooting_update(
                system,
                a,
                b,
                num_steps,
                ya,
                delta,
                ya_trial,
                yb_trial,
                res_pert,
                res_norm,
                &mut rk4_ws,
            )?;
        }
        Err(DiffeqError::ConvergenceFailed {
            iterations: self.max_iters,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    fn apply_shooting_update<S: BvpSystem<T> + ?Sized>(
        &self,
        system: &S,
        a: T,
        b: T,
        num_steps: usize,
        ya: &mut [T],
        delta: &[T],
        ya_trial: &mut [T],
        yb_trial: &mut [T],
        res_trial: &mut [T],
        prev_norm: T,
        rk4_ws: &mut ScalarWorkspace<'_, T>,
    ) -> Result<(), DiffeqError> {
        let d = system.state_dim();
        let mut alpha = T::ONE;
        for _ in 0..8 {
            for i in 0..d {
                ya_trial[i] = ya[i] + alpha * delta[i];
            }
            shoot_rk4(system, a, b, num_steps, ya_trial, yb_trial, rk4_ws)?;
            system.boundary_residual(ya_trial, yb_trial, res_trial);
            let trial_norm = inf_norm(res_trial);
            if trial_norm.is_finite() && (trial_norm < prev_norm || trial_norm <= self.tol) {
                ya[..d].copy_from_slice(ya_trial);
                return Ok(());
            }
            alpha *= T::HALF;
        }
        for i in 0..d {
            ya[i] += alpha * delta[i];
        }
        Ok(())
    }

    /// Solves the BVP via 2-stage Lobatto IIIA (trapezoidal) collocation on `t_mesh`.
    /// Updates the flat nodal state array `y_mesh` (length `t_mesh.len() * state_dim`) in place.
    #[verified_engine::verified]
    pub fn try_solve_collocation<S: BvpSystem<T> + ?Sized>(
        &self,
        system: &S,
        t_mesh: &[T],
        y_mesh: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<BvpReport<T>, DiffeqError> {
        let d = system.state_dim();
        let m = validate_bvp_mesh(t_mesh, y_mesh.len(), d)?;
        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let res = carve_scalars::<T>(&mut cur, m)?;
        let res_pert = carve_scalars::<T>(&mut cur, m)?;
        let delta = carve_scalars::<T>(&mut cur, m)?;
        let y_trial = carve_scalars::<T>(&mut cur, m)?;
        let jac = carve_scalars::<T>(&mut cur, m * m)?;
        let f_prev = carve_scalars::<T>(&mut cur, d)?;
        let f_curr = carve_scalars::<T>(&mut cur, d)?;
        let pivots = cur.alloc_slice::<usize>(m)?;
        let sqrt_eps = T::EPSILON.sqrt();

        for iter in 1..=self.max_iters {
            eval_collocation_residual(system, t_mesh, &y_mesh[..m], f_prev, f_curr, res);
            let res_norm = inf_norm(res);
            if !res_norm.is_finite() {
                return Err(DiffeqError::ConvergenceFailed { iterations: iter });
            }
            if res_norm <= self.tol {
                return Ok(BvpReport {
                    iterations: iter,
                    residual_norm: res_norm,
                    converged: true,
                });
            }
            y_trial.copy_from_slice(&y_mesh[..m]);
            for j in 0..m {
                let h = sqrt_eps * y_mesh[j].abs().max(T::ONE);
                let orig = y_trial[j];
                y_trial[j] = orig + h;
                eval_collocation_residual(system, t_mesh, y_trial, f_prev, f_curr, res_pert);
                y_trial[j] = orig;
                let inv_h = T::ONE / h;
                for i in 0..m {
                    jac[mat_idx(i, j, m)] = (res_pert[i] - res[i]) * inv_h;
                }
            }
            lu_factor_in_place(jac, m, pivots, T::EPSILON * T::from_f64(16.0))
                .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
            for r in res.iter_mut() {
                *r = -*r;
            }
            lu_solve_factored(jac, m, pivots, res, delta)
                .map_err(|_| DiffeqError::ConvergenceFailed { iterations: iter })?;
            self.apply_collocation_update(
                system,
                t_mesh,
                &mut y_mesh[..m],
                delta,
                y_trial,
                res_pert,
                f_prev,
                f_curr,
                res_norm,
            );
        }
        Err(DiffeqError::ConvergenceFailed {
            iterations: self.max_iters,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    fn apply_collocation_update<S: BvpSystem<T> + ?Sized>(
        &self,
        system: &S,
        t_mesh: &[T],
        y_mesh: &mut [T],
        delta: &[T],
        y_trial: &mut [T],
        res_trial: &mut [T],
        f_prev: &mut [T],
        f_curr: &mut [T],
        prev_norm: T,
    ) {
        let m = y_mesh.len();
        let mut alpha = T::ONE;
        for _ in 0..8 {
            for i in 0..m {
                y_trial[i] = y_mesh[i] + alpha * delta[i];
            }
            eval_collocation_residual(system, t_mesh, y_trial, f_prev, f_curr, res_trial);
            let trial_norm = inf_norm(res_trial);
            if trial_norm.is_finite() && (trial_norm < prev_norm || trial_norm <= self.tol) {
                y_mesh.copy_from_slice(y_trial);
                return;
            }
            alpha *= T::HALF;
        }
        for i in 0..m {
            y_mesh[i] += alpha * delta[i];
        }
    }
}
