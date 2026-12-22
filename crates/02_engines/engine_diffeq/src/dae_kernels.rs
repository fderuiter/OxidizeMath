// [cite:engine_diffeq]
//! Internal Newton and finite-difference kernels for [`crate::dae::DaeSolver`].

use crate::dae::DaeSystem;
use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::ode_implicit::inf_norm;
use engine_linalg::{lu_factor_in_place, lu_solve_factored, mat_idx};
use math_memory::SolverWorkspace;
use math_scalars::{RealField as Scalar, ScalarWorkspace};

#[verified_engine::verified]
pub(crate) fn fd_dae_jacobian<T: Scalar, S: DaeSystem<T> + ?Sized>(
    system: &S,
    t: T,
    y: &[T],
    out_jac: &mut [T],
    ws: &mut ScalarWorkspace<'_, T>,
) -> Result<(), DiffeqError> {
    let d = system.state_dim();
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let f0 = carve_scalars::<T>(&mut cur, d)?;
    let f1 = carve_scalars::<T>(&mut cur, d)?;
    let y_pert = carve_scalars::<T>(&mut cur, d)?;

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

#[inline]
pub(crate) fn is_algebraic_row<T: Scalar>(mass: &[T], row: usize, d: usize) -> bool {
    let start = row * d;
    for &m in &mass[start..start + d] {
        if m.abs() > T::ZERO {
            return false;
        }
    }
    true
}

#[verified_engine::verified]
fn build_dae_matrix<T: Scalar>(mass: &[T], jac: &[T], coeff: T, d: usize, mat: &mut [T]) {
    for i in 0..d {
        let row = i * d;
        if is_algebraic_row(mass, i, d) {
            mat[row..row + d].copy_from_slice(&jac[row..row + d]);
        } else {
            for j in 0..d {
                let idx = row + j;
                mat[idx] = mass[idx] - coeff * jac[idx];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn eval_dae_residual<T: Scalar>(
    mass: &[T],
    rhs_val: &[T],
    y_curr: &[T],
    y_pred: &[T],
    z1_pred: &[T],
    beta: T,
    beta_dt: T,
    res: &mut [T],
) {
    let d = y_curr.len();
    for i in 0..d {
        if is_algebraic_row(mass, i, d) {
            res[i] = rhs_val[i];
        } else {
            let mut m_dot = T::ZERO;
            let row = i * d;
            for j in 0..d {
                let diff = y_curr[j] - y_pred[j] + beta * z1_pred[j];
                m_dot += mass[row + j] * diff;
            }
            res[i] = m_dot - beta_dt * rhs_val[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn check_post_update_residual<T: Scalar, S: DaeSystem<T> + ?Sized>(
    system: &S,
    mass: &[T],
    t_next: T,
    y_curr: &[T],
    y_pred: &[T],
    z1_pred: &[T],
    beta: T,
    beta_dt: T,
    tol: T,
    rhs_val: &mut [T],
    res: &mut [T],
    iter: usize,
) -> Result<bool, DiffeqError> {
    system.rhs(t_next, y_curr, rhs_val);
    eval_dae_residual(mass, rhs_val, y_curr, y_pred, z1_pred, beta, beta_dt, res);
    let res_norm = inf_norm(res);
    let threshold = tol * (T::ONE + inf_norm(y_curr));
    if !res_norm.is_finite() || !threshold.is_finite() {
        return Err(DiffeqError::ConvergenceFailed { iterations: iter });
    }
    Ok(res_norm <= threshold)
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(crate) fn solve_dae_bdf_newton<T: Scalar, S: DaeSystem<T> + ?Sized, J>(
    system: &S,
    eval_jac: J,
    mass: &[T],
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
        eval_dae_residual(mass, rhs_val, y_curr, y_pred, z1_pred, beta, beta_dt, res);
        let y_norm = inf_norm(y_curr);
        let res_norm = inf_norm(res);
        let threshold = tol * (T::ONE + y_norm);
        if !y_norm.is_finite() || !res_norm.is_finite() || !threshold.is_finite() {
            return Err(DiffeqError::ConvergenceFailed { iterations: iter });
        }
        if iter > 1 && res_norm <= threshold {
            return Ok(iter);
        }
        eval_jac(system, t_next, y_curr, jac, &mut fd_ws)?;
        build_dae_matrix(mass, jac, beta_dt, d, mat);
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
        let delta_norm = inf_norm(delta);
        if !delta_norm.is_finite() || !inf_norm(y_curr).is_finite() {
            return Err(DiffeqError::ConvergenceFailed { iterations: iter });
        }
        if delta_norm <= threshold
            && check_post_update_residual(
                system, mass, t_next, y_curr, y_pred, z1_pred, beta, beta_dt, tol, rhs_val, res,
                iter,
            )?
        {
            return Ok(iter);
        }
    }
    Err(DiffeqError::ConvergenceFailed {
        iterations: max_iters,
    })
}
