// [cite:engine_opt]
//! Conservative donor-cell Fokker-Planck sweep and Mann fixed-point blending for 1D MFG.

use super::{CFL_SAFETY, MAX_SUBSTEPS, MIN_MASS_SUM, MfgConfig1D, MfgHamiltonian, non_finite_flag};
use crate::error::OptError;
use engine_pde::StencilOperators;
use math_scalars::RealField;

const FP_TILE: usize = 64;

#[verified_engine::verified]
pub(super) fn compute_substeps(dt: f64, rate: f64) -> Result<usize, OptError> {
    if !rate.is_finite() {
        return Err(OptError::NumericalInstability);
    }
    let raw = <f64 as RealField>::ceil(dt * rate / CFL_SAFETY);
    if !raw.is_finite() || raw > (MAX_SUBSTEPS as f64) {
        return Err(OptError::NumericalInstability);
    }
    Ok((raw as usize).max(1))
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(super) fn forward_fp_sweep<H: MfgHamiltonian>(
    cfg: &MfgConfig1D,
    stencil: &StencilOperators,
    hamiltonian: &H,
    u_grid: &[f64],
    m_grid: &mut [f64],
    work_a: &mut [f64],
    work_b: &mut [f64],
    v_faces: &mut [f64],
) -> Result<(usize, f64), OptError> {
    let nx = cfg.nx;
    let mut cand_curr: &mut [f64] = work_a;
    let mut cand_next: &mut [f64] = work_b;
    cand_curr.copy_from_slice(&m_grid[..nx]);

    let mut max_sub = 1usize;
    let mut max_l1 = 0.0_f64;

    for n in 0..cfg.nt {
        let u_col = &u_grid[n * nx..(n + 1) * nx];
        let v_max = fill_interface_velocities(u_col, stencil.inv_dx, hamiltonian, v_faces)?;
        let rate = 2.0 * cfg.viscosity * stencil.inv_dx_sq + 2.0 * v_max * stencil.inv_dx;
        let n_sub = compute_substeps(cfg.dt, rate)?;
        max_sub = max_sub.max(n_sub);
        let dt_sub = cfg.dt / (n_sub as f64);

        let mut cand_sum = 0.0_f64;
        for _ in 0..n_sub {
            cand_sum = step_fp_once(cfg, stencil, dt_sub, v_faces, cand_curr, cand_next)?;
            core::mem::swap(&mut cand_curr, &mut cand_next);
        }

        let m_col = &mut m_grid[(n + 1) * nx..(n + 2) * nx];
        let l1 = blend_and_normalize_column(cfg, cand_sum, cand_curr, m_col)?;
        max_l1 = max_l1.max(l1);
    }
    Ok((max_sub, max_l1))
}

#[verified_engine::verified]
fn step_fp_once(
    cfg: &MfgConfig1D,
    stencil: &StencilOperators,
    dt_sub: f64,
    v_faces: &[f64],
    m_in: &[f64],
    m_out: &mut [f64],
) -> Result<f64, OptError> {
    let nx = cfg.nx;
    let inv_dx = stencil.inv_dx;
    let visc_inv_dx_sq = cfg.viscosity * stencil.inv_dx_sq;

    let mut prev_flux = StencilOperators::donor_cell_face_flux(v_faces[1], m_in[0], m_in[1]);
    let u0 = m_in[0] + dt_sub * ((m_in[1] - m_in[0]) * visc_inv_dx_sq - prev_flux * inv_dx);
    let mut non_finite = non_finite_flag(u0);
    let c0 = if u0 > 0.0 { u0 } else { 0.0 };
    m_out[0] = c0;
    let mut sum = c0;

    let mut fluxes = [0.0_f64; FP_TILE + 1];
    let mut start = 1usize;
    let limit = nx - 1;
    while start < limit {
        let len = (limit - start).min(FP_TILE);
        let end = start + len;
        fluxes[0] = prev_flux;

        let v_tile = &v_faces[start + 1..end + 1];
        let m_l = &m_in[start..end];
        let m_r = &m_in[start + 1..end + 1];
        let f_dst = &mut fluxes[1..=len];
        for k in 0..len {
            f_dst[k] = StencilOperators::donor_cell_face_flux(v_tile[k], m_l[k], m_r[k]);
        }

        let f_left = &fluxes[..len];
        let f_right = &fluxes[1..=len];
        let m_prev = &m_in[start - 1..end - 1];
        let m_curr = &m_in[start..end];
        let m_next = &m_in[start + 1..end + 1];
        let out_tile = &mut m_out[start..end];
        for k in 0..len {
            let adv = (f_right[k] - f_left[k]) * inv_dx;
            let diff = (m_next[k] - 2.0 * m_curr[k] + m_prev[k]) * visc_inv_dx_sq;
            let updated = m_curr[k] + dt_sub * (diff - adv);
            non_finite |= non_finite_flag(updated);
            out_tile[k] = if updated > 0.0 { updated } else { 0.0 };
        }
        sum += sum_slice_4wide(out_tile);
        prev_flux = fluxes[len];
        start = end;
    }

    let last = nx - 1;
    let u_last =
        m_in[last] + dt_sub * ((m_in[last - 1] - m_in[last]) * visc_inv_dx_sq + prev_flux * inv_dx);
    non_finite |= non_finite_flag(u_last);
    let c_last = if u_last > 0.0 { u_last } else { 0.0 };
    m_out[last] = c_last;
    sum += c_last;

    if non_finite != 0 {
        return Err(OptError::NumericalInstability);
    }
    Ok(sum)
}

#[inline(always)]
#[verified_engine::verified]
fn sum_slice_4wide(xs: &[f64]) -> f64 {
    let (chunks, rem) = xs.as_chunks::<4>();
    let mut acc = [0.0_f64; 4];
    for c in chunks {
        acc[0] += c[0];
        acc[1] += c[1];
        acc[2] += c[2];
        acc[3] += c[3];
    }
    let mut total = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for &x in rem {
        total += x;
    }
    total
}

#[verified_engine::verified]
fn blend_and_normalize_column(
    cfg: &MfgConfig1D,
    cand_sum: f64,
    cand_col: &mut [f64],
    m_col: &mut [f64],
) -> Result<f64, OptError> {
    let cand_integral = cand_sum * cfg.dx;
    if !cand_integral.is_finite() || cand_integral <= MIN_MASS_SUM {
        return Err(OptError::InvalidParameter);
    }
    let cand_scale = 1.0 / cand_integral;
    let alpha = cfg.mann_alpha;
    let keep = 1.0 - alpha;

    let (c_chunks, c_rem) = cand_col.as_chunks_mut::<4>();
    let (m_chunks, m_rem) = m_col.as_chunks_mut::<4>();
    let mut l1_4 = [0.0_f64; 4];
    let mut sum_4 = [0.0_f64; 4];
    let mut non_finite = 0u64;
    for (cc, mc) in c_chunks.iter_mut().zip(m_chunks.iter_mut()) {
        for lane in 0..4 {
            let c = cc[lane] * cand_scale;
            cc[lane] = c;
            let old_m = mc[lane];
            l1_4[lane] += (c - old_m).abs();
            let blended = keep * old_m + alpha * c;
            non_finite |= non_finite_flag(blended);
            let clamped = if blended > 0.0 { blended } else { 0.0 };
            mc[lane] = clamped;
            sum_4[lane] += clamped;
        }
    }
    let mut l1 = (l1_4[0] + l1_4[1]) + (l1_4[2] + l1_4[3]);
    let mut blended_sum = (sum_4[0] + sum_4[1]) + (sum_4[2] + sum_4[3]);
    for (c_slot, m_slot) in c_rem.iter_mut().zip(m_rem.iter_mut()) {
        let c = *c_slot * cand_scale;
        *c_slot = c;
        let old_m = *m_slot;
        l1 += (c - old_m).abs();
        let blended = keep * old_m + alpha * c;
        non_finite |= non_finite_flag(blended);
        let clamped = if blended > 0.0 { blended } else { 0.0 };
        *m_slot = clamped;
        blended_sum += clamped;
    }
    if non_finite != 0 {
        return Err(OptError::NumericalInstability);
    }
    let m_integral = blended_sum * cfg.dx;
    if !m_integral.is_finite() || m_integral <= MIN_MASS_SUM {
        return Err(OptError::InvalidParameter);
    }
    let m_scale = 1.0 / m_integral;
    for m_slot in m_col.iter_mut() {
        *m_slot *= m_scale;
    }
    Ok(l1 * cfg.dx)
}

#[verified_engine::verified]
fn fill_interface_velocities<H: MfgHamiltonian>(
    u_col: &[f64],
    inv_dx: f64,
    hamiltonian: &H,
    v_faces: &mut [f64],
) -> Result<f64, OptError> {
    let nx = u_col.len();
    v_faces[0] = 0.0;
    v_faces[nx] = 0.0;
    let n = nx - 1;
    let u_lo = &u_col[..n];
    let u_hi = &u_col[1..nx];
    let v_mid = &mut v_faces[1..nx];
    let mut v_max = 0.0_f64;
    let mut non_finite = 0u64;
    for i in 0..n {
        let v = -hamiltonian.deriv((u_hi[i] - u_lo[i]) * inv_dx);
        non_finite |= non_finite_flag(v);
        v_mid[i] = v;
        let av = v.abs();
        if av > v_max {
            v_max = av;
        }
    }
    if non_finite != 0 {
        return Err(OptError::NumericalInstability);
    }
    Ok(v_max)
}
