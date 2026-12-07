// [cite:engine_opt]
//! Monotone Godunov backward Hamilton-Jacobi-Bellman sweep for 1D Mean-Field Games.

use super::fp::compute_substeps;
use super::{MfgConfig1D, MfgHamiltonian, fill_terminal_u};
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
    let mut min_cache: Option<(f64, f64)> = None;
    let mut max_sub = 1usize;

    for n in (0..cfg.nt).rev() {
        let next_off = (n + 1) * cfg.nx;
        work_a.copy_from_slice(&u_grid[next_off..next_off + cfg.nx]);
        let c_max = max_hjb_wave_speed(work_a, stencil.inv_dx, hamiltonian)?;
        let rate = 2.0 * cfg.viscosity * stencil.inv_dx_sq + c_max * stencil.inv_dx;
        let n_sub = compute_substeps(cfg.dt, rate)?;
        max_sub = max_sub.max(n_sub);
        let dt_sub = cfg.dt / (n_sub as f64);

        for _ in 0..n_sub {
            step_hjb_once(
                cfg,
                stencil,
                hamiltonian,
                &mut min_cache,
                running_cost,
                xs,
                &m_grid[next_off..next_off + cfg.nx],
                dt_sub,
                work_a,
                work_b,
            )?;
            work_a.copy_from_slice(work_b);
        }
        u_grid[n * cfg.nx..(n + 1) * cfg.nx].copy_from_slice(work_a);
    }
    Ok(max_sub)
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn step_hjb_once<H: MfgHamiltonian, C: Fn(f64, f64) -> f64>(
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
    for i in 0..nx {
        let u_prev = if i == 0 { u_in[0] } else { u_in[i - 1] };
        let u_curr = u_in[i];
        let u_next = if i + 1 == nx {
            u_in[nx - 1]
        } else {
            u_in[i + 1]
        };
        let d_minus = (u_curr - u_prev) * stencil.inv_dx;
        let d_plus = (u_next - u_curr) * stencil.inv_dx;
        let h_godunov = godunov_hamiltonian(hamiltonian, d_minus, d_plus, min_cache)?;
        let lap = stencil.central_diff_2nd(u_prev, u_curr, u_next);
        let f_cost = running_cost(xs[i], m_col[i]);
        let val = u_curr + dt_sub * (cfg.viscosity * lap - h_godunov + f_cost);
        if !val.is_finite() {
            return Err(OptError::NumericalInstability);
        }
        u_out[i] = val;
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
    let mut c_max = deriv_checked(hamiltonian, 0.0)?.abs();
    for i in 0..(u_col.len() - 1) {
        let grad = (u_col[i + 1] - u_col[i]) * inv_dx;
        let speed = deriv_checked(hamiltonian, grad)?.abs();
        c_max = c_max.max(speed);
    }
    Ok(c_max)
}
