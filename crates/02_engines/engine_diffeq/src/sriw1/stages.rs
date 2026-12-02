// [cite:engine_diffeq]
use crate::error::{DiffeqError, carve_scalars};
use crate::system::{SdeSystem, StochasticCalculus, try_eval_ito_effective_drift};
use math_commons::math_kernel::types::{Scalar, flatten_2d_index};
use math_memory::{ByteCursor, SolverWorkspace};

pub(super) struct Sriw1WorkSlices<'a, T> {
    pub(super) a1: &'a mut [T],
    pub(super) a2: &'a mut [T],
    pub(super) h0: &'a mut [T],
    pub(super) y_plus: &'a mut [T],
    pub(super) y_minus: &'a mut [T],
    pub(super) psi_plus: &'a mut [T],
    pub(super) delta_x: &'a mut [T],
    pub(super) g1: &'a mut [T],
    pub(super) g_yp: &'a mut [T],
    pub(super) g_ym: &'a mut [T],
    pub(super) g_phi: &'a mut [T],
}

#[verified_engine::verified]
pub(super) fn validate_sriw1_inputs<T: Scalar>(
    dt: T,
    d: usize,
    m: usize,
    state: &[T],
    dw: &[T],
    dz: &[T],
) -> Result<(), DiffeqError> {
    if !dt.is_finite() || dt < T::ZERO {
        return Err(DiffeqError::InvalidStepSize);
    }
    if state.len() < d {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "state",
            required: d,
            actual: state.len(),
        });
    }
    if dw.len() < m {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "dw",
            required: m,
            actual: dw.len(),
        });
    }
    if dz.len() < m {
        return Err(DiffeqError::BufferTooSmall {
            buffer: "dz",
            required: m,
            actual: dz.len(),
        });
    }
    debug_assert!(state.len() >= d && dw.len() >= m && dz.len() >= m);
    Ok(())
}

#[verified_engine::verified]
pub(super) fn carve_sriw1_work<'a, T: Scalar>(
    cur: &mut ByteCursor<'a>,
    d: usize,
    dm: usize,
) -> Result<Sriw1WorkSlices<'a, T>, DiffeqError> {
    let a1 = carve_scalars::<T>(cur, d)?;
    let a2 = carve_scalars::<T>(cur, d)?;
    let h0 = carve_scalars::<T>(cur, d)?;
    let y_plus = carve_scalars::<T>(cur, d)?;
    let y_minus = carve_scalars::<T>(cur, d)?;
    let psi_plus = carve_scalars::<T>(cur, d)?;
    let delta_x = carve_scalars::<T>(cur, d)?;
    let g1 = carve_scalars::<T>(cur, dm)?;
    let g_yp = carve_scalars::<T>(cur, dm)?;
    let g_ym = carve_scalars::<T>(cur, dm)?;
    let g_phi = carve_scalars::<T>(cur, dm)?;
    debug_assert_eq!(delta_x.len(), d);
    Ok(Sriw1WorkSlices {
        a1,
        a2,
        h0,
        y_plus,
        y_minus,
        psi_plus,
        delta_x,
        g1,
        g_yp,
        g_ym,
        g_phi,
    })
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(super) fn eval_sriw1_drift_stages<T: Scalar, S: SdeSystem<T> + ?Sized>(
    system: &S,
    calculus: StochasticCalculus,
    t: T,
    dt: T,
    dz: &[T],
    state: &[T],
    work: &mut Sriw1WorkSlices<'_, T>,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), DiffeqError> {
    let d = system.state_dim();
    let m = system.wiener_dim();
    debug_assert!(dt > T::ZERO && state.len() >= d);
    try_eval_ito_effective_drift(system, calculus, t, state, work.a1, ws)?;
    if m > 0 {
        system.diffusion(t, state, work.g1);
    }

    let three_quarters = T::from_f64(0.75);
    let three_halves_inv_dt = T::from_f64(1.5) / dt;
    for (i, &s_i) in state.iter().enumerate().take(d) {
        let mut b_dz = T::ZERO;
        for (j, &dz_j) in dz.iter().enumerate().take(m) {
            b_dz += work.g1[flatten_2d_index(j, i, m)] * dz_j;
        }
        work.h0[i] = s_i + three_quarters * work.a1[i] * dt + three_halves_inv_dt * b_dz;
    }
    try_eval_ito_effective_drift(
        system,
        calculus,
        t + three_quarters * dt,
        work.h0,
        work.a2,
        ws,
    )?;

    let one_third = T::ONE / T::from_f64(3.0);
    let two_thirds = T::TWO * one_third;
    for ((dx_i, &a1_i), &a2_i) in work
        .delta_x
        .iter_mut()
        .zip(work.a1.iter())
        .zip(work.a2.iter())
        .take(d)
    {
        *dx_i = (one_third * a1_i + two_thirds * a2_i) * dt;
    }
    Ok(())
}

#[verified_engine::verified]
pub(super) fn accumulate_sriw1_diffusion<T: Scalar, S: SdeSystem<T> + ?Sized>(
    system: &S,
    t: T,
    dt: T,
    dw: &[T],
    dz: &[T],
    state: &[T],
    work: &mut Sriw1WorkSlices<'_, T>,
) {
    let d = system.state_dim();
    let m = system.wiener_dim();
    if d == 0 || m == 0 {
        return;
    }
    debug_assert!(state.len() >= d && work.delta_x.len() >= d);

    accumulate_linear_and_drift_diffusion(system, t, dt, dw, dz, state, work);

    let mut dw_norm_sq = T::ZERO;
    for &w in &dw[..m] {
        dw_norm_sq += w * w;
    }
    let has_wiener_dir = dw_norm_sq > T::ZERO && dw_norm_sq.is_finite();

    for k in 0..m {
        accumulate_channel_stage(system, t, dt, dw, dz, state, k, has_wiener_dir, work);
    }

    if has_wiener_dir {
        accumulate_directional_triple_stage(system, t, dt, dw, dw_norm_sq, state, work);
    }
}

#[verified_engine::verified]
fn accumulate_linear_and_drift_diffusion<T: Scalar, S: SdeSystem<T> + ?Sized>(
    system: &S,
    t: T,
    dt: T,
    dw: &[T],
    dz: &[T],
    state: &[T],
    work: &mut Sriw1WorkSlices<'_, T>,
) {
    let d = system.state_dim();
    let m = system.wiener_dim();
    let inv_dt = T::ONE / dt;
    for ((yp_i, &s_i), &a1_i) in work
        .y_plus
        .iter_mut()
        .zip(state.iter())
        .zip(work.a1.iter())
        .take(d)
    {
        *yp_i = s_i + a1_i * dt;
    }
    system.diffusion(t + dt, work.y_plus, work.g_phi);

    for (j, (&dw_j, &dz_j)) in dw.iter().zip(dz.iter()).take(m).enumerate() {
        let i_0j = dw_j * dt - dz_j;
        for (i, dx_i) in work.delta_x.iter_mut().enumerate().take(d) {
            let idx = flatten_2d_index(j, i, m);
            let b0 = work.g1[idx];
            let dg_dt_drift = (work.g_phi[idx] - b0) * inv_dt;
            *dx_i += b0 * dw_j + dg_dt_drift * i_0j;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn accumulate_channel_stage<T: Scalar, S: SdeSystem<T> + ?Sized>(
    system: &S,
    t: T,
    dt: T,
    dw: &[T],
    dz: &[T],
    state: &[T],
    k: usize,
    has_wiener_dir: bool,
    work: &mut Sriw1WorkSlices<'_, T>,
) {
    let d = system.state_dim();
    let m = system.wiener_dim();
    let sqrt_dt = dt.sqrt();
    let mut col_norm_sq = T::ZERO;
    for (i, &s_i) in state.iter().enumerate().take(d) {
        let b_ik = work.g1[flatten_2d_index(k, i, m)];
        col_norm_sq += b_ik * b_ik;
        work.y_plus[i] = s_i + b_ik * sqrt_dt;
        work.y_minus[i] = s_i - b_ik * sqrt_dt;
    }
    if !col_norm_sq.is_finite() || col_norm_sq <= T::ZERO {
        return;
    }

    system.diffusion(t, work.y_plus, work.g_yp);
    system.diffusion(t, work.y_minus, work.g_ym);
    apply_milstein_and_laplacian(d, m, k, dt, sqrt_dt, dw, dz, work);

    if !has_wiener_dir {
        return;
    }
    for (i, &s_i) in state.iter().enumerate().take(d) {
        let idx_k = flatten_2d_index(k, i, m);
        work.psi_plus[i] = s_i + work.g_yp[idx_k] * sqrt_dt;
        work.a2[i] = s_i - work.g_ym[idx_k] * sqrt_dt;
        let mut phi_w = T::ZERO;
        for (j, &dw_j) in dw.iter().enumerate().take(m) {
            let idx = flatten_2d_index(j, i, m);
            phi_w += (work.g_yp[idx] + work.g_ym[idx] - T::from_f64(4.0) * work.g1[idx]) * dw_j;
        }
        work.h0[i] = phi_w;
    }
    system.diffusion(t, work.psi_plus, work.g_yp);
    system.diffusion(t, work.a2, work.g_ym);
    let neg_quarter = -T::from_f64(0.25);
    for (i, dx_i) in work.delta_x.iter_mut().enumerate().take(d) {
        let mut psi_w = T::ZERO;
        for (j, &dw_j) in dw.iter().enumerate().take(m) {
            let idx = flatten_2d_index(j, i, m);
            psi_w += (work.g_yp[idx] + work.g_ym[idx]) * dw_j;
        }
        *dx_i += neg_quarter * (psi_w + work.h0[i]);
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn apply_milstein_and_laplacian<T: Scalar>(
    d: usize,
    m: usize,
    k: usize,
    dt: T,
    sqrt_dt: T,
    dw: &[T],
    dz: &[T],
    work: &mut Sriw1WorkSlices<'_, T>,
) {
    let inv_two_sqrt_dt = T::HALF / sqrt_dt;
    let inv_two_dt = T::HALF / dt;
    let dw_k = dw[k];
    let i_kk = T::HALF * (dw_k * dw_k - dt);

    for (j, (&dw_j, &dz_j)) in dw.iter().zip(dz.iter()).take(m).enumerate() {
        let i_0j = dw_j * dt - dz_j;
        let milstein_weight = if j == k { i_kk } else { T::HALF * dw_k * dw_j };
        for (i, dx_i) in work.delta_x.iter_mut().enumerate().take(d) {
            let idx = flatten_2d_index(j, i, m);
            let b0 = work.g1[idx];
            let bp = work.g_yp[idx];
            let bm = work.g_ym[idx];
            let dg_gk = (bp - bm) * inv_two_sqrt_dt;
            let half_d2g_gkgk = (bp + bm - T::TWO * b0) * inv_two_dt;
            *dx_i += dg_gk * milstein_weight + half_d2g_gkgk * i_0j;
        }
    }
}

#[verified_engine::verified]
fn accumulate_directional_triple_stage<T: Scalar, S: SdeSystem<T> + ?Sized>(
    system: &S,
    t: T,
    dt: T,
    dw: &[T],
    dw_norm_sq: T,
    state: &[T],
    work: &mut Sriw1WorkSlices<'_, T>,
) {
    let d = system.state_dim();
    let m = system.wiener_dim();
    let dw_norm = dw_norm_sq.sqrt();
    if !dw_norm.is_finite() || dw_norm <= T::ZERO {
        return;
    }
    let inv_dw_norm = T::ONE / dw_norm;
    if !inv_dw_norm.is_finite() {
        return;
    }
    let sqrt_dt = dt.sqrt();
    let mut dir_norm_sq = T::ZERO;
    for (i, &s_i) in state.iter().enumerate().take(d) {
        let mut gw_i = T::ZERO;
        for (j, &dw_j) in dw.iter().enumerate().take(m) {
            gw_i += work.g1[flatten_2d_index(j, i, m)] * dw_j;
        }
        let g_hat_i = gw_i * inv_dw_norm;
        dir_norm_sq += g_hat_i * g_hat_i;
        work.y_plus[i] = s_i + g_hat_i * sqrt_dt;
        work.y_minus[i] = s_i - g_hat_i * sqrt_dt;
    }
    if !dir_norm_sq.is_finite() || dir_norm_sq <= T::ZERO {
        return;
    }

    system.diffusion(t, work.y_plus, work.g_yp);
    system.diffusion(t, work.y_minus, work.g_ym);
    for (i, &s_i) in state.iter().enumerate().take(d) {
        let mut gp_w = T::ZERO;
        let mut gm_w = T::ZERO;
        let mut phi_w = T::ZERO;
        for (j, &dw_j) in dw.iter().enumerate().take(m) {
            let idx = flatten_2d_index(j, i, m);
            let bp = work.g_yp[idx];
            let bm = work.g_ym[idx];
            gp_w += bp * dw_j;
            gm_w += bm * dw_j;
            phi_w += (bp + bm - T::from_f64(4.0) * work.g1[idx]) * dw_j;
        }
        work.psi_plus[i] = s_i + (gp_w * inv_dw_norm) * sqrt_dt;
        work.a2[i] = s_i - (gm_w * inv_dw_norm) * sqrt_dt;
        work.h0[i] = phi_w;
    }

    system.diffusion(t, work.psi_plus, work.g_yp);
    system.diffusion(t, work.a2, work.g_ym);
    let scale_w = dw_norm_sq / (T::from_f64(12.0) * dt);
    for (i, dx_i) in work.delta_x.iter_mut().enumerate().take(d) {
        let mut psi_w = T::ZERO;
        for (j, &dw_j) in dw.iter().enumerate().take(m) {
            let idx = flatten_2d_index(j, i, m);
            psi_w += (work.g_yp[idx] + work.g_ym[idx]) * dw_j;
        }
        *dx_i += scale_w * (psi_w + work.h0[i]);
    }
}
