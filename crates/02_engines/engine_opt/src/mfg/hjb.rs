// [cite:engine_opt]
//! Monotone Godunov backward Hamilton-Jacobi-Bellman sweep for 1D Mean-Field Games.

use super::fp::compute_substeps;
use super::{MfgConfig1D, MfgHamiltonian, fill_terminal_u, non_finite_flag};
use crate::error::OptError;
use engine_pde::StencilOperators;

const MAX_MINIMIZER_ITERS: usize = 96;
const SECANT_INTERIOR_MARGIN: f64 = 0.0625;

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(super) fn backward_hjb_sweep<
    H: MfgHamiltonian,
    C: Fn(f64, f64) -> f64,
    G: Fn(f64, f64) -> f64,
>(
    cfg: &MfgConfig1D,
    stencil: &StencilOperators,
    hamiltonian: &H,
    running_cost: &C,
    terminal_cost: &G,
    xs: &[f64],
    m_grid: &[f64],
    u_grid: &mut [f64],
    work_a: &mut [f64],
    work_b: &mut [f64],
) -> Result<usize, OptError> {
    fill_terminal_u(cfg, terminal_cost, xs, m_grid, u_grid)?;
    let quad_coeff = hamiltonian
        .quadratic_coeff()
        .filter(|&c| c.is_finite() && c >= 0.0);
    let mut min_cache: Option<(f64, f64)> = None;
    let mut max_sub = 1usize;
    let nx = cfg.nx;

    for n in (0..cfg.nt).rev() {
        let next_off = (n + 1) * nx;
        let (u_before, u_from_next) = u_grid.split_at_mut(next_off);
        let u_prev_col = &mut u_before[n * nx..next_off];
        let u_next_col = &u_from_next[..nx];
        let m_col = &m_grid[next_off..next_off + nx];

        let c_max = max_hjb_wave_speed(u_next_col, stencil.inv_dx, hamiltonian)?;
        let rate = 2.0 * cfg.viscosity * stencil.inv_dx_sq + c_max * stencil.inv_dx;
        let n_sub = compute_substeps(cfg.dt, rate)?;
        max_sub = max_sub.max(n_sub);
        let dt_sub = cfg.dt / (n_sub as f64);

        if n_sub == 1 {
            step_hjb_once(
                cfg,
                stencil,
                hamiltonian,
                quad_coeff,
                &mut min_cache,
                running_cost,
                xs,
                m_col,
                dt_sub,
                u_next_col,
                u_prev_col,
            )?;
        } else {
            let mut src: &mut [f64] = work_a;
            let mut dst: &mut [f64] = work_b;
            step_hjb_once(
                cfg,
                stencil,
                hamiltonian,
                quad_coeff,
                &mut min_cache,
                running_cost,
                xs,
                m_col,
                dt_sub,
                u_next_col,
                src,
            )?;
            for _ in 1..(n_sub - 1) {
                step_hjb_once(
                    cfg,
                    stencil,
                    hamiltonian,
                    quad_coeff,
                    &mut min_cache,
                    running_cost,
                    xs,
                    m_col,
                    dt_sub,
                    src,
                    dst,
                )?;
                core::mem::swap(&mut src, &mut dst);
            }
            step_hjb_once(
                cfg,
                stencil,
                hamiltonian,
                quad_coeff,
                &mut min_cache,
                running_cost,
                xs,
                m_col,
                dt_sub,
                src,
                u_prev_col,
            )?;
        }
    }
    Ok(max_sub)
}

#[inline(always)]
#[verified_engine::verified]
fn quadratic_godunov(half_c: f64, d_minus: f64, d_plus: f64) -> f64 {
    let dm = if d_minus > 0.0 { d_minus } else { 0.0 };
    let dp = if d_plus < 0.0 { d_plus } else { 0.0 };
    let dm2 = dm * dm;
    let dp2 = dp * dp;
    half_c * if dm2 > dp2 { dm2 } else { dp2 }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn step_hjb_once<H: MfgHamiltonian, C: Fn(f64, f64) -> f64>(
    cfg: &MfgConfig1D,
    stencil: &StencilOperators,
    hamiltonian: &H,
    quad_coeff: Option<f64>,
    min_cache: &mut Option<(f64, f64)>,
    running_cost: &C,
    xs: &[f64],
    m_col: &[f64],
    dt_sub: f64,
    u_in: &[f64],
    u_out: &mut [f64],
) -> Result<(), OptError> {
    if let Some(c) = quad_coeff {
        step_hjb_quad(
            cfg,
            stencil,
            c,
            running_cost,
            xs,
            m_col,
            dt_sub,
            u_in,
            u_out,
        )
    } else {
        step_hjb_general(
            cfg,
            stencil,
            hamiltonian,
            min_cache,
            running_cost,
            xs,
            m_col,
            dt_sub,
            u_in,
            u_out,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn step_hjb_quad<C: Fn(f64, f64) -> f64>(
    cfg: &MfgConfig1D,
    stencil: &StencilOperators,
    coeff: f64,
    running_cost: &C,
    xs: &[f64],
    m_col: &[f64],
    dt_sub: f64,
    u_in: &[f64],
    u_out: &mut [f64],
) -> Result<(), OptError> {
    let nx = cfg.nx;
    let half_c = 0.5 * coeff;
    let inv_dx = stencil.inv_dx;
    let visc_inv_dx_sq = cfg.viscosity * stencil.inv_dx_sq;

    let d_plus0 = (u_in[1] - u_in[0]) * inv_dx;
    let lap0 = (u_in[1] - u_in[0]) * visc_inv_dx_sq;
    let val0 = u_in[0]
        + dt_sub * (lap0 - quadratic_godunov(half_c, 0.0, d_plus0) + running_cost(xs[0], m_col[0]));
    u_out[0] = val0;
    let mut non_finite = non_finite_flag(val0);

    let interior = nx - 2;
    let u_prev_s = &u_in[..interior];
    let u_curr_s = &u_in[1..nx - 1];
    let u_next_s = &u_in[2..nx];
    let xs_mid = &xs[1..nx - 1];
    let m_mid = &m_col[1..nx - 1];
    let out_mid = &mut u_out[1..nx - 1];

    for i in 0..interior {
        let u_prev = u_prev_s[i];
        let u_curr = u_curr_s[i];
        let u_next = u_next_s[i];
        let d_minus = (u_curr - u_prev) * inv_dx;
        let d_plus = (u_next - u_curr) * inv_dx;
        let h_godunov = quadratic_godunov(half_c, d_minus, d_plus);
        let lap = (u_next - 2.0 * u_curr + u_prev) * visc_inv_dx_sq;
        let val = u_curr + dt_sub * (lap - h_godunov + running_cost(xs_mid[i], m_mid[i]));
        non_finite |= non_finite_flag(val);
        out_mid[i] = val;
    }

    let last = nx - 1;
    let d_minus_last = (u_in[last] - u_in[last - 1]) * inv_dx;
    let lap_last = (u_in[last - 1] - u_in[last]) * visc_inv_dx_sq;
    let val_last = u_in[last]
        + dt_sub
            * (lap_last - quadratic_godunov(half_c, d_minus_last, 0.0)
                + running_cost(xs[last], m_col[last]));
    u_out[last] = val_last;
    non_finite |= non_finite_flag(val_last);

    if non_finite != 0 {
        return Err(OptError::NumericalInstability);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn step_hjb_general<H: MfgHamiltonian, C: Fn(f64, f64) -> f64>(
    cfg: &MfgConfig1D,
    stencil: &StencilOperators,
    hamiltonian: &H,
    min_cache: &mut Option<(f64, f64)>,
    running_cost: &C,
    xs: &[f64],
    m_col: &[f64],
    dt_sub: f64,
    u_in: &[f64],
    u_out: &mut [f64],
) -> Result<(), OptError> {
    let nx = cfg.nx;
    let inv_dx = stencil.inv_dx;
    let visc_inv_dx_sq = cfg.viscosity * stencil.inv_dx_sq;

    let h0 = godunov_hamiltonian(hamiltonian, 0.0, (u_in[1] - u_in[0]) * inv_dx, min_cache)?;
    let val0 = u_in[0]
        + dt_sub * ((u_in[1] - u_in[0]) * visc_inv_dx_sq - h0 + running_cost(xs[0], m_col[0]));
    u_out[0] = val0;
    let mut fin = val0 * 0.0;

    for i in 1..(nx - 1) {
        let u_prev = u_in[i - 1];
        let u_curr = u_in[i];
        let u_next = u_in[i + 1];
        let d_minus = (u_curr - u_prev) * inv_dx;
        let d_plus = (u_next - u_curr) * inv_dx;
        let h_godunov = godunov_hamiltonian(hamiltonian, d_minus, d_plus, min_cache)?;
        let lap = (u_next - 2.0 * u_curr + u_prev) * visc_inv_dx_sq;
        let val = u_curr + dt_sub * (lap - h_godunov + running_cost(xs[i], m_col[i]));
        fin += val * 0.0;
        u_out[i] = val;
    }

    let last = nx - 1;
    let h_last = godunov_hamiltonian(
        hamiltonian,
        (u_in[last] - u_in[last - 1]) * inv_dx,
        0.0,
        min_cache,
    )?;
    let val_last = u_in[last]
        + dt_sub
            * ((u_in[last - 1] - u_in[last]) * visc_inv_dx_sq - h_last
                + running_cost(xs[last], m_col[last]));
    u_out[last] = val_last;
    fin += val_last * 0.0;

    if !fin.is_finite() {
        return Err(OptError::NumericalInstability);
    }
    Ok(())
}

#[verified_engine::verified]
fn eval_checked<H: MfgHamiltonian>(hamiltonian: &H, p: f64) -> Result<f64, OptError> {
    let val = hamiltonian.eval(p);
    if !val.is_finite() {
        return Err(OptError::NumericalInstability);
    }
    Ok(val)
}

#[verified_engine::verified]
fn deriv_checked<H: MfgHamiltonian>(hamiltonian: &H, p: f64) -> Result<f64, OptError> {
    let val = hamiltonian.deriv(p);
    if !val.is_finite() {
        return Err(OptError::NumericalInstability);
    }
    Ok(val)
}

#[verified_engine::verified]
fn godunov_hamiltonian<H: MfgHamiltonian>(
    hamiltonian: &H,
    d_minus: f64,
    d_plus: f64,
    min_cache: &mut Option<(f64, f64)>,
) -> Result<f64, OptError> {
    if d_minus > d_plus {
        let h_minus = eval_checked(hamiltonian, d_minus)?;
        let h_plus = eval_checked(hamiltonian, d_plus)?;
        return Ok(h_minus.max(h_plus));
    }
    if d_minus == d_plus {
        return eval_checked(hamiltonian, d_minus);
    }
    let g_minus = deriv_checked(hamiltonian, d_minus)?;
    if g_minus >= 0.0 {
        return eval_checked(hamiltonian, d_minus);
    }
    let g_plus = deriv_checked(hamiltonian, d_plus)?;
    if g_plus <= 0.0 {
        return eval_checked(hamiltonian, d_plus);
    }
    if let Some((p_star, h_star)) = *min_cache
        && d_minus <= p_star
        && p_star <= d_plus
    {
        return Ok(h_star);
    }

    let (mut lo, mut g_lo, mut hi, mut g_hi) = (d_minus, g_minus, d_plus, g_plus);
    if lo <= 0.0 && 0.0 <= hi {
        let g0 = deriv_checked(hamiltonian, 0.0)?;
        if g0 == 0.0 {
            let h0 = eval_checked(hamiltonian, 0.0)?;
            *min_cache = Some((0.0, h0));
            return Ok(h0);
        } else if g0 < 0.0 {
            lo = 0.0;
            g_lo = g0;
        } else {
            hi = 0.0;
            g_hi = g0;
        }
    }

    let (p_star, h_star) = minimize_hamiltonian_bracket(hamiltonian, lo, g_lo, hi, g_hi)?;
    *min_cache = Some((p_star, h_star));
    Ok(h_star)
}

#[verified_engine::verified]
fn minimize_hamiltonian_bracket<H: MfgHamiltonian>(
    hamiltonian: &H,
    mut lo: f64,
    mut g_lo: f64,
    mut hi: f64,
    mut g_hi: f64,
) -> Result<(f64, f64), OptError> {
    let mut prev_width = hi - lo;
    let mut force_bisect = false;
    for _ in 0..MAX_MINIMIZER_ITERS {
        let width = hi - lo;
        let tol = 4.0 * f64::EPSILON * lo.abs().max(hi.abs());
        if width <= tol {
            break;
        }
        let cand = pick_secant_or_midpoint(lo, g_lo, hi, g_hi, force_bisect);
        if cand <= lo || cand >= hi {
            break;
        }
        let g_cand = deriv_checked(hamiltonian, cand)?;
        if g_cand == 0.0 {
            lo = cand;
            hi = cand;
            break;
        } else if g_cand < 0.0 {
            lo = cand;
            g_lo = g_cand;
        } else {
            hi = cand;
            g_hi = g_cand;
        }
        let new_width = hi - lo;
        force_bisect = !force_bisect && new_width > 0.5 * prev_width;
        prev_width = new_width;
    }
    best_bracket_point(hamiltonian, lo, hi)
}

#[verified_engine::verified]
fn pick_secant_or_midpoint(lo: f64, g_lo: f64, hi: f64, g_hi: f64, force_bisect: bool) -> f64 {
    let mid = 0.5 * lo + 0.5 * hi;
    if force_bisect {
        return mid;
    }
    let denom = g_hi - g_lo;
    if !denom.is_finite() || denom <= 0.0 {
        return mid;
    }
    let weight = (-g_lo / denom).clamp(0.0, 1.0);
    let sec = (1.0 - weight) * lo + weight * hi;
    let margin = SECANT_INTERIOR_MARGIN * (0.5 * hi - 0.5 * lo) * 2.0;
    if sec > lo + margin && sec < hi - margin {
        sec
    } else {
        mid
    }
}

#[verified_engine::verified]
fn best_bracket_point<H: MfgHamiltonian>(
    hamiltonian: &H,
    lo: f64,
    hi: f64,
) -> Result<(f64, f64), OptError> {
    let mid = 0.5 * lo + 0.5 * hi;
    let mut best_p = mid;
    let mut best_h = eval_checked(hamiltonian, mid)?;
    let h_lo = eval_checked(hamiltonian, lo)?;
    if h_lo < best_h {
        best_p = lo;
        best_h = h_lo;
    }
    let h_hi = eval_checked(hamiltonian, hi)?;
    if h_hi < best_h {
        best_p = hi;
        best_h = h_hi;
    }
    Ok((best_p, best_h))
}

#[verified_engine::verified]
pub(super) fn max_hjb_wave_speed<H: MfgHamiltonian>(
    u_col: &[f64],
    inv_dx: f64,
    hamiltonian: &H,
) -> Result<f64, OptError> {
    let d0 = hamiltonian.deriv(0.0);
    let mut c_max = d0.abs();
    let mut non_finite = non_finite_flag(d0);
    let n = u_col.len() - 1;
    let u_lo = &u_col[..n];
    let u_hi = &u_col[1..];
    for i in 0..n {
        let grad = (u_hi[i] - u_lo[i]) * inv_dx;
        let d = hamiltonian.deriv(grad);
        non_finite |= non_finite_flag(d);
        let speed = d.abs();
        if speed > c_max {
            c_max = speed;
        }
    }
    if non_finite != 0 {
        return Err(OptError::NumericalInstability);
    }
    Ok(c_max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mfg::QuadraticMfgHamiltonian;

    #[test]
    fn quadratic_godunov_matches_general_godunov_across_all_signs() {
        let samples = [-3.5, -1.25, -1.0e-9, 0.0, 1.0e-9, 0.75, 2.5, 4.0];
        for coeff in [0.0, 0.5, 1.0, 2.75] {
            let ham = QuadraticMfgHamiltonian { coeff };
            let mut min_cache = None;
            for &dm in &samples {
                for &dp in &samples {
                    let exact = godunov_hamiltonian(&ham, dm, dp, &mut min_cache).unwrap();
                    let fast = quadratic_godunov(0.5 * coeff, dm, dp);
                    assert!(
                        (fast - exact).abs() <= 4.0 * f64::EPSILON * exact.abs().max(1.0),
                        "coeff={coeff}, dm={dm}, dp={dp}: fast={fast} vs exact={exact}"
                    );
                }
            }
        }
    }
}
