//! Damped Newton-Raphson stage solver for Tier 1 `ImplicitMidpoint` and shared linear algebra helpers.

use math_commons::math_kernel::types::flatten_2d_index;

use super::traits::{OdeSystem, VectorOperations};

pub(super) const MAX_STACK_N: usize = 16;
pub(super) const FD_EPS: f64 = 1e-7;
pub(super) const NEWTON_TOL: f64 = 1e-12;
pub(super) const NEWTON_ACCEPT_TOL: f64 = 1e-9;
const PIVOT_EPS: f64 = 1e-15;

#[inline]
#[verified_engine::verified]
pub(super) fn mat_at(row: usize, col: usize, n: usize) -> usize {
    flatten_2d_index(col, row, n)
}

#[verified_engine::verified]
pub(super) fn slice_is_finite(xs: &[f64]) -> bool {
    xs.iter().all(|v| v.is_finite())
}

#[verified_engine::verified]
pub(super) fn max_abs(xs: &[f64]) -> f64 {
    xs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
}

#[verified_engine::verified]
pub(super) fn solve_linear_in_place(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_val = a[mat_at(col, col, n)].abs();
        for row in (col + 1)..n {
            let v = a[mat_at(row, col, n)].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = row;
            }
        }
        if !pivot_val.is_finite() || pivot_val < PIVOT_EPS {
            return false;
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(mat_at(col, k, n), mat_at(pivot_row, k, n));
            }
            b.swap(col, pivot_row);
        }
        eliminate_below(a, b, n, col);
    }
    back_substitute(a, b, n)
}

#[verified_engine::verified]
fn eliminate_below(a: &mut [f64], b: &mut [f64], n: usize, col: usize) {
    let diag = a[mat_at(col, col, n)];
    for row in (col + 1)..n {
        let factor = a[mat_at(row, col, n)] / diag;
        a[mat_at(row, col, n)] = 0.0;
        for k in (col + 1)..n {
            let pivot_k = a[mat_at(col, k, n)];
            a[mat_at(row, k, n)] -= factor * pivot_k;
        }
        b[row] -= factor * b[col];
    }
}

#[verified_engine::verified]
fn back_substitute(a: &[f64], b: &mut [f64], n: usize) -> bool {
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n {
            sum -= a[mat_at(row, k, n)] * b[k];
        }
        let val = sum / a[mat_at(row, row, n)];
        if !val.is_finite() {
            return false;
        }
        b[row] = val;
    }
    true
}

#[verified_engine::verified]
pub(super) fn fill_fd_jacobian<State, S>(
    system: &S,
    t_eval: f64,
    stage: &mut State,
    f_base: &[f64],
    f_pert: &mut State,
    jac_out: &mut [f64],
) -> bool
where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let d = f_base.len();
    for j in 0..d {
        let Some(orig) = stage.as_f64_slice().map(|s| s[j]) else {
            return false;
        };
        let eps = FD_EPS * (1.0 + orig.abs());
        if let Some(s) = stage.as_f64_slice_mut() {
            s[j] = orig + eps;
        }
        system.derivative_in_place(t_eval, stage, f_pert);
        if let Some(s) = stage.as_f64_slice_mut() {
            s[j] = orig;
        }
        let Some(fp) = f_pert.as_f64_slice().filter(|s| slice_is_finite(s)) else {
            return false;
        };
        for i in 0..d {
            jac_out[mat_at(i, j, d)] = (fp[i] - f_base[i]) / eps;
        }
    }
    true
}

struct MidpointScratch<'a, State> {
    initial: &'a State,
    stage: &'a mut State,
    k: &'a mut State,
    f_eval: &'a mut State,
    mat: &'a mut [f64],
    rhs: &'a mut [f64],
    f_base: &'a mut [f64],
    k_saved: &'a mut [f64],
}

#[verified_engine::verified]
fn eval_midpoint_res<State, S>(
    system: &S,
    t_mid: f64,
    half_dt: f64,
    sc: &mut MidpointScratch<'_, State>,
    use_f_base_out: bool,
) -> Option<f64>
where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    sc.stage.copy_from_scaled(sc.initial, sc.k, half_dt);
    system.derivative_in_place(t_mid, sc.stage, sc.f_eval);
    let (k_s, f_s) = (sc.k.as_f64_slice()?, sc.f_eval.as_f64_slice()?);
    if !slice_is_finite(k_s) || !slice_is_finite(f_s) {
        return None;
    }
    let out: &mut [f64] = if use_f_base_out { sc.f_base } else { sc.rhs };
    let mut norm = 0.0_f64;
    for i in 0..out.len() {
        let r = k_s[i] - f_s[i];
        out[i] = r;
        norm = norm.max(r.abs());
    }
    norm.is_finite().then_some(norm)
}

#[verified_engine::verified]
fn apply_midpoint_damping<State, S>(
    system: &S,
    t_mid: f64,
    half_dt: f64,
    sc: &mut MidpointScratch<'_, State>,
    r_norm: f64,
    scale: f64,
) where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let d = sc.rhs.len();
    let mut alpha = 1.0_f64;
    for _ in 0..4 {
        if let Some(ks_mut) = sc.k.as_f64_slice_mut() {
            for (i, slot) in ks_mut.iter_mut().enumerate().take(d) {
                *slot = sc.k_saved[i] + alpha * sc.rhs[i];
            }
        }
        if let Some(trial) = eval_midpoint_res(system, t_mid, half_dt, sc, true)
            && (trial < r_norm || trial <= NEWTON_TOL * scale)
        {
            return;
        }
        alpha *= 0.5;
    }
    if let Some(ks_mut) = sc.k.as_f64_slice_mut() {
        for (i, slot) in ks_mut.iter_mut().enumerate().take(d) {
            *slot = sc.k_saved[i] + sc.rhs[i];
        }
    }
}

#[verified_engine::verified]
fn midpoint_newton_core<State, S>(
    system: &S,
    t_mid: f64,
    half_dt: f64,
    max_iters: usize,
    sc: &mut MidpointScratch<'_, State>,
) -> bool
where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let d = sc.rhs.len();
    let y_scale = sc.initial.as_f64_slice().map_or(1.0, max_abs);
    for _ in 0..max_iters {
        let Some(r_norm) = eval_midpoint_res(system, t_mid, half_dt, sc, false) else {
            return false;
        };
        let scale = 1.0 + y_scale + sc.k.as_f64_slice().map_or(0.0, max_abs);
        if r_norm <= NEWTON_TOL * scale {
            return true;
        }
        let Some(fs) = sc.f_eval.as_f64_slice() else {
            return false;
        };
        sc.f_base.copy_from_slice(fs);
        if !fill_fd_jacobian(system, t_mid, sc.stage, sc.f_base, sc.f_eval, sc.mat) {
            return false;
        }
        for i in 0..d {
            for j in 0..d {
                let idx = mat_at(i, j, d);
                sc.mat[idx] = if i == j { 1.0 } else { 0.0 } - half_dt * sc.mat[idx];
            }
            sc.rhs[i] = -sc.rhs[i];
        }
        if !solve_linear_in_place(sc.mat, sc.rhs, d) {
            return false;
        }
        let Some(ks) = sc.k.as_f64_slice() else {
            return false;
        };
        sc.k_saved.copy_from_slice(ks);
        apply_midpoint_damping(system, t_mid, half_dt, sc, r_norm, scale);
    }
    let Some(final_norm) = eval_midpoint_res(system, t_mid, half_dt, sc, false) else {
        return false;
    };
    let scale = 1.0 + y_scale + sc.k.as_f64_slice().map_or(0.0, max_abs);
    final_norm <= NEWTON_ACCEPT_TOL * scale
}

/// Solves the Implicit Midpoint stage equation via damped Newton-Raphson when slice access exists.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified(alloc_ok = "large_dim_fallback")]
pub(super) fn newton_implicit_midpoint<State, S>(
    system: &S,
    t_mid: f64,
    half_dt: f64,
    max_iters: usize,
    initial: &State,
    stage: &mut State,
    k: &mut State,
    f_eval: &mut State,
) -> Option<bool>
where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let d = initial.as_f64_slice()?.len();
    if d == 0 {
        return Some(true);
    }
    if d <= MAX_STACK_N {
        let mut mat = [0.0_f64; MAX_STACK_N * MAX_STACK_N];
        let mut rhs = [0.0_f64; MAX_STACK_N];
        let mut f_base = [0.0_f64; MAX_STACK_N];
        let mut k_saved = [0.0_f64; MAX_STACK_N];
        let mut sc = MidpointScratch {
            initial,
            stage,
            k,
            f_eval,
            mat: &mut mat[..d * d],
            rhs: &mut rhs[..d],
            f_base: &mut f_base[..d],
            k_saved: &mut k_saved[..d],
        };
        Some(midpoint_newton_core(
            system, t_mid, half_dt, max_iters, &mut sc,
        ))
    } else {
        let mut mat = vec![0.0_f64; d * d];
        let mut rhs = vec![0.0_f64; d];
        let mut f_base = vec![0.0_f64; d];
        let mut k_saved = vec![0.0_f64; d];
        let mut sc = MidpointScratch {
            initial,
            stage,
            k,
            f_eval,
            mat: &mut mat,
            rhs: &mut rhs,
            f_base: &mut f_base,
            k_saved: &mut k_saved,
        };
        Some(midpoint_newton_core(
            system, t_mid, half_dt, max_iters, &mut sc,
        ))
    }
}
