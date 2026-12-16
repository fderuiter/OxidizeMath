//! Coupled 2-stage damped Newton-Raphson solver for Tier 1 `GaussLegendre4`.

use super::implicit_newton::{
    MAX_STACK_N, NEWTON_ACCEPT_TOL, NEWTON_TOL, fill_fd_jacobian, mat_at, max_abs, slice_is_finite,
    solve_linear_in_place,
};
use super::traits::{OdeSystem, VectorOperations};

const SQRT_3_OVER_6: f64 = 0.288_675_134_594_812_87;
const GL4_C1: f64 = 0.5 - SQRT_3_OVER_6;
const GL4_C2: f64 = 0.5 + SQRT_3_OVER_6;
const GL4_A11: f64 = 0.25;
const GL4_A12: f64 = 0.25 - SQRT_3_OVER_6;
const GL4_A21: f64 = 0.25 + SQRT_3_OVER_6;
const GL4_A22: f64 = 0.25;

struct Gl4Scratch<'a, State> {
    base: &'a State,
    stage: &'a mut State,
    k1: &'a mut State,
    k2: &'a mut State,
    k1_eval: &'a mut State,
    k2_eval: &'a mut State,
    mat: &'a mut [f64],
    j1: &'a mut [f64],
    j2: &'a mut [f64],
    rhs: &'a mut [f64],
    saved: &'a mut [f64],
    f_base: &'a mut [f64],
    pivots: &'a mut [usize],
    sol: &'a mut [f64],
}

#[verified_engine::verified]
fn eval_gl4_res<State, S>(
    system: &S,
    t: f64,
    dt: f64,
    sc: &mut Gl4Scratch<'_, State>,
    use_f_base_out: bool,
) -> Option<f64>
where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let d = sc.rhs.len() / 2;
    sc.stage.copy_from_scaled(sc.base, sc.k1, GL4_A11 * dt);
    sc.stage.scale_add(sc.k2, GL4_A12 * dt);
    system.derivative_in_place(t + GL4_C1 * dt, sc.stage, sc.k1_eval);

    sc.stage.copy_from_scaled(sc.base, sc.k1, GL4_A21 * dt);
    sc.stage.scale_add(sc.k2, GL4_A22 * dt);
    system.derivative_in_place(t + GL4_C2 * dt, sc.stage, sc.k2_eval);

    let (k1s, k2s) = (sc.k1.as_f64_slice()?, sc.k2.as_f64_slice()?);
    let (f1s, f2s) = (sc.k1_eval.as_f64_slice()?, sc.k2_eval.as_f64_slice()?);
    if !slice_is_finite(k1s)
        || !slice_is_finite(k2s)
        || !slice_is_finite(f1s)
        || !slice_is_finite(f2s)
    {
        return None;
    }
    let out: &mut [f64] = if use_f_base_out { sc.f_base } else { sc.rhs };
    let mut norm = 0.0_f64;
    for i in 0..d {
        let r1 = k1s[i] - f1s[i];
        let r2 = k2s[i] - f2s[i];
        out[i] = r1;
        out[d + i] = r2;
        norm = norm.max(r1.abs()).max(r2.abs());
    }
    norm.is_finite().then_some(norm)
}

#[verified_engine::verified]
fn assemble_gl4_block_jacobian(dt: f64, d: usize, j1: &[f64], j2: &[f64], mat: &mut [f64]) {
    let n2 = 2 * d;
    for i in 0..d {
        for j in 0..d {
            let delta = if i == j { 1.0 } else { 0.0 };
            let v1 = j1[mat_at(i, j, d)];
            let v2 = j2[mat_at(i, j, d)];
            mat[mat_at(i, j, n2)] = delta - GL4_A11 * dt * v1;
            mat[mat_at(i, d + j, n2)] = -GL4_A12 * dt * v1;
            mat[mat_at(d + i, j, n2)] = -GL4_A21 * dt * v2;
            mat[mat_at(d + i, d + j, n2)] = delta - GL4_A22 * dt * v2;
        }
    }
}

#[verified_engine::verified]
fn apply_gl4_damping<State, S>(
    system: &S,
    t: f64,
    dt: f64,
    sc: &mut Gl4Scratch<'_, State>,
    r_norm: f64,
    scale: f64,
) where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let d = sc.rhs.len() / 2;
    let mut alpha = 1.0_f64;
    for _ in 0..4 {
        if let (Some(k1m), Some(k2m)) = (sc.k1.as_f64_slice_mut(), sc.k2.as_f64_slice_mut()) {
            for i in 0..d {
                k1m[i] = sc.saved[i] + alpha * sc.rhs[i];
                k2m[i] = sc.saved[d + i] + alpha * sc.rhs[d + i];
            }
        }
        if let Some(trial) = eval_gl4_res(system, t, dt, sc, true)
            && (trial < r_norm || trial <= NEWTON_TOL * scale)
        {
            return;
        }
        alpha *= 0.5;
    }
    if let (Some(k1m), Some(k2m)) = (sc.k1.as_f64_slice_mut(), sc.k2.as_f64_slice_mut()) {
        for i in 0..d {
            k1m[i] = sc.saved[i] + sc.rhs[i];
            k2m[i] = sc.saved[d + i] + sc.rhs[d + i];
        }
    }
}

#[verified_engine::verified]
fn gl4_newton_step<State, S>(
    system: &S,
    t: f64,
    dt: f64,
    sc: &mut Gl4Scratch<'_, State>,
    r_norm: f64,
    scale: f64,
) -> bool
where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let n2 = sc.rhs.len();
    let d = n2 / 2;
    let (Some(f1s), Some(f2s)) = (sc.k1_eval.as_f64_slice(), sc.k2_eval.as_f64_slice()) else {
        return false;
    };
    sc.f_base[..d].copy_from_slice(f1s);
    sc.f_base[d..].copy_from_slice(f2s);

    sc.stage.copy_from_scaled(sc.base, sc.k1, GL4_A11 * dt);
    sc.stage.scale_add(sc.k2, GL4_A12 * dt);
    if !fill_fd_jacobian(
        system,
        t + GL4_C1 * dt,
        sc.stage,
        &sc.f_base[..d],
        sc.k1_eval,
        sc.j1,
    ) {
        return false;
    }
    sc.stage.copy_from_scaled(sc.base, sc.k1, GL4_A21 * dt);
    sc.stage.scale_add(sc.k2, GL4_A22 * dt);
    if !fill_fd_jacobian(
        system,
        t + GL4_C2 * dt,
        sc.stage,
        &sc.f_base[d..],
        sc.k2_eval,
        sc.j2,
    ) {
        return false;
    }
    assemble_gl4_block_jacobian(dt, d, sc.j1, sc.j2, sc.mat);
    for v in sc.rhs.iter_mut() {
        *v = -*v;
    }
    if !solve_linear_in_place(sc.mat, sc.rhs, sc.pivots, sc.sol, n2) {
        return false;
    }
    let (Some(k1s), Some(k2s)) = (sc.k1.as_f64_slice(), sc.k2.as_f64_slice()) else {
        return false;
    };
    sc.saved[..d].copy_from_slice(k1s);
    sc.saved[d..].copy_from_slice(k2s);
    apply_gl4_damping(system, t, dt, sc, r_norm, scale);
    true
}

#[verified_engine::verified]
fn gl4_newton_core<State, S>(
    system: &S,
    t: f64,
    dt: f64,
    max_iters: usize,
    sc: &mut Gl4Scratch<'_, State>,
) -> bool
where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let y_scale = sc.base.as_f64_slice().map_or(1.0, max_abs);
    for _ in 0..max_iters {
        let Some(r_norm) = eval_gl4_res(system, t, dt, sc, false) else {
            return false;
        };
        let k_scale = sc
            .k1
            .as_f64_slice()
            .map_or(0.0, max_abs)
            .max(sc.k2.as_f64_slice().map_or(0.0, max_abs));
        let scale = 1.0 + y_scale + k_scale;
        if r_norm <= NEWTON_TOL * scale {
            return true;
        }
        if !gl4_newton_step(system, t, dt, sc, r_norm, scale) {
            return false;
        }
    }
    let Some(final_norm) = eval_gl4_res(system, t, dt, sc, false) else {
        return false;
    };
    let k_scale = sc
        .k1
        .as_f64_slice()
        .map_or(0.0, max_abs)
        .max(sc.k2.as_f64_slice().map_or(0.0, max_abs));
    final_norm <= NEWTON_ACCEPT_TOL * (1.0 + y_scale + k_scale)
}

/// Solves the coupled 2-stage Gauss-Legendre 4 system via damped Newton-Raphson when slice access exists.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub(super) fn newton_gauss_legendre4<State, S>(
    system: &S,
    t: f64,
    dt: f64,
    max_iters: usize,
    base: &State,
    stage: &mut State,
    k1: &mut State,
    k2: &mut State,
    k1_eval: &mut State,
    k2_eval: &mut State,
) -> Option<bool>
where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let d = base.as_f64_slice()?.len();
    if d == 0 {
        return Some(true);
    }
    let n2 = 2 * d;
    if n2 <= MAX_STACK_N {
        let mut mat = [0.0_f64; MAX_STACK_N * MAX_STACK_N];
        let mut j1 = [0.0_f64; (MAX_STACK_N / 2) * (MAX_STACK_N / 2)];
        let mut j2 = [0.0_f64; (MAX_STACK_N / 2) * (MAX_STACK_N / 2)];
        let mut rhs = [0.0_f64; MAX_STACK_N];
        let mut saved = [0.0_f64; MAX_STACK_N];
        let mut f_base = [0.0_f64; MAX_STACK_N];
        let mut pivots = [0_usize; MAX_STACK_N];
        let mut sol = [0.0_f64; MAX_STACK_N];
        let mut sc = Gl4Scratch {
            base,
            stage,
            k1,
            k2,
            k1_eval,
            k2_eval,
            mat: &mut mat[..n2 * n2],
            j1: &mut j1[..d * d],
            j2: &mut j2[..d * d],
            rhs: &mut rhs[..n2],
            saved: &mut saved[..n2],
            f_base: &mut f_base[..n2],
            pivots: &mut pivots[..n2],
            sol: &mut sol[..n2],
        };
        Some(gl4_newton_core(system, t, dt, max_iters, &mut sc))
    } else {
        let mut mat = vec![0.0_f64; n2 * n2];
        let mut j1 = vec![0.0_f64; d * d];
        let mut j2 = vec![0.0_f64; d * d];
        let mut rhs = vec![0.0_f64; n2];
        let mut saved = vec![0.0_f64; n2];
        let mut f_base = vec![0.0_f64; n2];
        let mut pivots = vec![0_usize; n2];
        let mut sol = vec![0.0_f64; n2];
        let mut sc = Gl4Scratch {
            base,
            stage,
            k1,
            k2,
            k1_eval,
            k2_eval,
            mat: &mut mat,
            j1: &mut j1,
            j2: &mut j2,
            rhs: &mut rhs,
            saved: &mut saved,
            f_base: &mut f_base,
            pivots: &mut pivots,
            sol: &mut sol,
        };
        Some(gl4_newton_core(system, t, dt, max_iters, &mut sc))
    }
}
