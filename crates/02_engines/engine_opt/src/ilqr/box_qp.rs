// [cite:engine_opt]
//! Primal active-set / projected-Newton box-QP stage gain synthesis for `engine_opt::ilqr`.

use super::riccati::RiccatiScratch;
use engine_linalg::{cholesky_factor, cholesky_solve_factored, mat_idx};

const MASK_FREE: f64 = 0.0;
const MASK_LOWER: f64 = -1.0;
const MASK_UPPER: f64 = 1.0;
const MASK_FIXED: f64 = 2.0;

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(super) fn solve_stage_gains(
    nx: usize,
    nu: usize,
    u_k: &[f64],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    ff_k: &mut [f64],
    fb_k: &mut [f64],
    sc: &mut RiccatiScratch<'_>,
) -> Option<()> {
    if !has_finite_bounds(u_min, u_max, nu) {
        return solve_unconstrained_gains(nx, nu, ff_k, fb_k, sc);
    }
    let scale = init_box_qp_state(nu, u_k, u_min, u_max, ff_k, sc);
    let kkt_tol = 1.0e-11 * scale;
    let max_iters = nu.saturating_mul(6).saturating_add(4);
    let mut nf = count_free(nu, sc.free_mask);
    let mut factor_valid = false;

    for _ in 0..max_iters {
        if nf == 0 && !release_worst_active_bound(nu, kkt_tol, sc) {
            break;
        }
        nf = factor_and_solve_free_step(nu, sc)?;
        factor_valid = true;
        let blocked = apply_free_step_or_clamp(nu, u_k, u_min, u_max, ff_k, sc);
        refresh_qp_gradient(nu, ff_k, sc);
        if blocked || release_worst_active_bound(nu, kkt_tol, sc) {
            nf = count_free(nu, sc.free_mask);
            factor_valid = false;
        } else {
            break;
        }
    }

    finalize_clamped_feedforward(nu, u_k, u_min, u_max, ff_k);
    solve_free_feedback_gains(nx, nu, nf, factor_valid, fb_k, sc)
}

#[inline]
#[verified_engine::verified]
fn has_finite_bounds(u_min: Option<&[f64]>, u_max: Option<&[f64]>, nu: usize) -> bool {
    let lo_any = u_min.is_some_and(|b| b.iter().take(nu).any(|v| v.is_finite()));
    let hi_any = u_max.is_some_and(|b| b.iter().take(nu).any(|v| v.is_finite()));
    lo_any || hi_any
}

#[inline]
#[verified_engine::verified]
fn step_bounds(u_k: &[f64], u_min: Option<&[f64]>, u_max: Option<&[f64]>, j: usize) -> (f64, f64) {
    let lo = match u_min {
        Some(b) if b[j].is_finite() => b[j] - u_k[j],
        _ => f64::NEG_INFINITY,
    };
    let hi = match u_max {
        Some(b) if b[j].is_finite() => b[j] - u_k[j],
        _ => f64::INFINITY,
    };
    (lo, hi)
}

#[verified_engine::verified]
fn solve_unconstrained_gains(
    nx: usize,
    nu: usize,
    ff_k: &mut [f64],
    fb_k: &mut [f64],
    sc: &mut RiccatiScratch<'_>,
) -> Option<()> {
    let l_full = &mut sc.l_sub[..nu * nu];
    cholesky_factor(sc.quu, l_full, nu).ok()?;
    for j in 0..nu {
        sc.rhs_u[j] = -sc.qu[j];
    }
    cholesky_solve_factored(l_full, &sc.rhs_u[..nu], ff_k, nu).ok()?;
    for c in 0..nx {
        for j in 0..nu {
            sc.rhs_u[j] = -sc.qux[mat_idx(j, c, nx)];
        }
        cholesky_solve_factored(l_full, &sc.rhs_u[..nu], &mut sc.sol_u[..nu], nu).ok()?;
        for j in 0..nu {
            fb_k[mat_idx(j, c, nx)] = sc.sol_u[j];
        }
    }
    Some(())
}

#[verified_engine::verified]
fn init_box_qp_state(
    nu: usize,
    u_k: &[f64],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    ff_k: &mut [f64],
    sc: &mut RiccatiScratch<'_>,
) -> f64 {
    for (j, slot) in ff_k.iter_mut().enumerate().take(nu) {
        let (lo, hi) = step_bounds(u_k, u_min, u_max, j);
        *slot = 0.0_f64.max(lo).min(hi);
    }
    refresh_qp_gradient(nu, ff_k, sc);
    let mut scale = 1.0_f64;
    for (j, slot) in ff_k.iter_mut().enumerate().take(nu) {
        scale = scale
            .max(1.0 + sc.qu[j].abs())
            .max(1.0 + sc.grad_u[j].abs());
        let (lo, hi) = step_bounds(u_k, u_min, u_max, j);
        sc.free_mask[j] = if lo >= hi {
            *slot = lo;
            MASK_FIXED
        } else if *slot <= lo && sc.grad_u[j] >= 0.0 {
            *slot = lo;
            MASK_LOWER
        } else if *slot >= hi && sc.grad_u[j] <= 0.0 {
            *slot = hi;
            MASK_UPPER
        } else {
            MASK_FREE
        };
    }
    scale
}

#[verified_engine::verified]
fn refresh_qp_gradient(nu: usize, ff_k: &[f64], sc: &mut RiccatiScratch<'_>) {
    for i in 0..nu {
        let mut g = sc.qu[i];
        for (j, &ff_j) in ff_k.iter().enumerate().take(nu) {
            g += sc.quu[mat_idx(i, j, nu)] * ff_j;
        }
        sc.grad_u[i] = g;
    }
}

#[inline]
#[verified_engine::verified]
fn count_free(nu: usize, free_mask: &[f64]) -> usize {
    free_mask
        .iter()
        .take(nu)
        .filter(|&&m| m == MASK_FREE)
        .count()
}

#[verified_engine::verified]
fn gather_free_quu(nu: usize, nf: usize, sc: &mut RiccatiScratch<'_>) {
    let mut r_sub = 0usize;
    for r in 0..nu {
        if sc.free_mask[r] != MASK_FREE {
            continue;
        }
        let mut c_sub = 0usize;
        for c in 0..nu {
            if sc.free_mask[c] == MASK_FREE {
                sc.quu_sub[mat_idx(r_sub, c_sub, nf)] = sc.quu[mat_idx(r, c, nu)];
                c_sub += 1;
            }
        }
        r_sub += 1;
    }
}

#[verified_engine::verified]
fn factor_and_solve_free_step(nu: usize, sc: &mut RiccatiScratch<'_>) -> Option<usize> {
    let nf = count_free(nu, sc.free_mask);
    if nf == 0 {
        return Some(0);
    }
    gather_free_quu(nu, nf, sc);
    let mut idx = 0usize;
    for j in 0..nu {
        if sc.free_mask[j] == MASK_FREE {
            sc.rhs_u[idx] = -sc.grad_u[j];
            idx += 1;
        }
    }
    let sub_len = nf * nf;
    cholesky_factor(&sc.quu_sub[..sub_len], &mut sc.l_sub[..sub_len], nf).ok()?;
    cholesky_solve_factored(
        &sc.l_sub[..sub_len],
        &sc.rhs_u[..nf],
        &mut sc.trial_u[..nf],
        nf,
    )
    .ok()?;
    Some(nf)
}

#[verified_engine::verified]
fn apply_free_step_or_clamp(
    nu: usize,
    u_k: &[f64],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    ff_k: &mut [f64],
    sc: &mut RiccatiScratch<'_>,
) -> bool {
    let mut alpha = 1.0_f64;
    let mut blocker: Option<(usize, f64)> = None;
    let mut idx = 0usize;
    for (j, &ff_j) in ff_k.iter().enumerate().take(nu) {
        if sc.free_mask[j] != MASK_FREE {
            continue;
        }
        let p = sc.trial_u[idx];
        idx += 1;
        let (lo, hi) = step_bounds(u_k, u_min, u_max, j);
        if p < 0.0 && ff_j + p <= lo {
            let cand = ((lo - ff_j) / p).clamp(0.0, 1.0);
            if blocker.is_none() || cand < alpha {
                alpha = cand;
                blocker = Some((j, MASK_LOWER));
            }
        } else if p > 0.0 && ff_j + p >= hi {
            let cand = ((hi - ff_j) / p).clamp(0.0, 1.0);
            if blocker.is_none() || cand < alpha {
                alpha = cand;
                blocker = Some((j, MASK_UPPER));
            }
        }
    }
    step_and_mark_blockers(nu, alpha, blocker, u_k, u_min, u_max, ff_k, sc)
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn step_and_mark_blockers(
    nu: usize,
    alpha: f64,
    blocker: Option<(usize, f64)>,
    u_k: &[f64],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    ff_k: &mut [f64],
    sc: &mut RiccatiScratch<'_>,
) -> bool {
    let mut idx = 0usize;
    for (j, slot) in ff_k.iter_mut().enumerate().take(nu) {
        if sc.free_mask[j] != MASK_FREE {
            continue;
        }
        let p = sc.trial_u[idx];
        idx += 1;
        let (lo, hi) = step_bounds(u_k, u_min, u_max, j);
        *slot = (*slot + alpha * p).max(lo).min(hi);
        if blocker.is_some() {
            if p < 0.0 && *slot <= lo {
                *slot = lo;
                sc.free_mask[j] = MASK_LOWER;
            } else if p > 0.0 && *slot >= hi {
                *slot = hi;
                sc.free_mask[j] = MASK_UPPER;
            }
        }
    }
    if let Some((bj, bmask)) = blocker {
        let (lo, hi) = step_bounds(u_k, u_min, u_max, bj);
        ff_k[bj] = if bmask == MASK_LOWER { lo } else { hi };
        sc.free_mask[bj] = bmask;
        true
    } else {
        false
    }
}

#[verified_engine::verified]
fn release_worst_active_bound(nu: usize, kkt_tol: f64, sc: &mut RiccatiScratch<'_>) -> bool {
    let mut best_j: Option<usize> = None;
    let mut max_viol = kkt_tol;
    for j in 0..nu {
        let viol = if sc.free_mask[j] == MASK_LOWER {
            -sc.grad_u[j]
        } else if sc.free_mask[j] == MASK_UPPER {
            sc.grad_u[j]
        } else {
            0.0
        };
        if viol > max_viol {
            max_viol = viol;
            best_j = Some(j);
        }
    }
    if let Some(j_rel) = best_j {
        sc.free_mask[j_rel] = MASK_FREE;
        true
    } else {
        false
    }
}

#[verified_engine::verified]
fn finalize_clamped_feedforward(
    nu: usize,
    u_k: &[f64],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    ff_k: &mut [f64],
) {
    for j in 0..nu {
        let mut stepped = u_k[j] + ff_k[j];
        if let Some(lo) = u_min
            && lo[j].is_finite()
        {
            stepped = stepped.max(lo[j]);
        }
        if let Some(hi) = u_max
            && hi[j].is_finite()
        {
            stepped = stepped.min(hi[j]);
        }
        ff_k[j] = stepped - u_k[j];
    }
}

#[verified_engine::verified]
fn solve_free_feedback_gains(
    nx: usize,
    nu: usize,
    nf: usize,
    factor_valid: bool,
    fb_k: &mut [f64],
    sc: &mut RiccatiScratch<'_>,
) -> Option<()> {
    fb_k.fill(0.0);
    if nf == 0 {
        return Some(());
    }
    let sub_len = nf * nf;
    if !factor_valid {
        gather_free_quu(nu, nf, sc);
        cholesky_factor(&sc.quu_sub[..sub_len], &mut sc.l_sub[..sub_len], nf).ok()?;
    }
    for c in 0..nx {
        let mut idx = 0usize;
        for j in 0..nu {
            if sc.free_mask[j] == MASK_FREE {
                sc.rhs_u[idx] = -sc.qux[mat_idx(j, c, nx)];
                idx += 1;
            }
        }
        cholesky_solve_factored(
            &sc.l_sub[..sub_len],
            &sc.rhs_u[..nf],
            &mut sc.sol_u[..nf],
            nf,
        )
        .ok()?;
        let mut out_idx = 0usize;
        for j in 0..nu {
            if sc.free_mask[j] == MASK_FREE {
                fb_k[mat_idx(j, c, nx)] = sc.sol_u[out_idx];
                out_idx += 1;
            }
        }
    }
    Some(())
}
