// [cite:engine_opt]
//! Single-shooting forward rollouts and Armijo backtracking line search over `ScalarWorkspace`.

use super::{ControlModel, IlqrConfig, StageCost};
use crate::error::OptError;
use engine_linalg::mat_idx;

const BACKTRACK_STEPS: usize = 12;

/// Immutable nominal trajectory, linear feedback policy, and box bounds for Armijo trial rollouts.
pub(super) struct NominalPolicy<'a> {
    pub x0: &'a [f64],
    pub x_nom: &'a [f64],
    pub u_nom: &'a [f64],
    pub k_ff: &'a [f64],
    pub k_fb: &'a [f64],
    pub u_min: Option<&'a [f64]>,
    pub u_max: Option<&'a [f64]>,
}

/// Mutable candidate trajectory and single-stage Jacobian scratch carved from `ScalarWorkspace`.
pub(super) struct RolloutScratch<'a> {
    pub x_cand: &'a mut [f64],
    pub u_cand: &'a mut [f64],
    pub fx_tmp: &'a mut [f64],
    pub fu_tmp: &'a mut [f64],
}

#[verified_engine::verified]
pub(super) fn clamp_control_traj(
    u_traj: &mut [f64],
    horizon: usize,
    nu: usize,
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
) {
    for k in 0..horizon {
        let u_k = &mut u_traj[k * nu..(k + 1) * nu];
        for (j, slot) in u_k.iter_mut().enumerate() {
            let mut val = *slot;
            if let Some(lo) = u_min
                && lo[j].is_finite()
            {
                val = val.max(lo[j]);
            }
            if let Some(hi) = u_max
                && hi[j].is_finite()
            {
                val = val.min(hi[j]);
            }
            *slot = val;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(super) fn rollout_and_linearize<M: ControlModel, C: StageCost>(
    model: &M,
    cost: &C,
    horizon: usize,
    x0: &[f64],
    u_traj: &[f64],
    x_traj: &mut [f64],
    fx_all: &mut [f64],
    fu_all: &mut [f64],
) -> Result<f64, OptError> {
    let nx = model.state_dim();
    let nu = model.control_dim();
    x_traj[..nx].copy_from_slice(x0);
    let mut total = 0.0;
    for k in 0..horizon {
        let (head, tail) = x_traj.split_at_mut((k + 1) * nx);
        let x_k = &head[k * nx..(k + 1) * nx];
        let x_next = &mut tail[..nx];
        let u_k = &u_traj[k * nu..(k + 1) * nu];
        if u_k.iter().any(|v| !v.is_finite()) {
            return Err(OptError::NonFiniteInput);
        }
        total += cost.stage_cost(k, x_k, u_k);
        model.step_and_linearize(
            k,
            x_k,
            u_k,
            x_next,
            &mut fx_all[k * nx * nx..(k + 1) * nx * nx],
            &mut fu_all[k * nx * nu..(k + 1) * nx * nu],
        )?;
        if x_next.iter().any(|v| !v.is_finite()) {
            return Err(OptError::NumericalInstability);
        }
    }
    total += cost.terminal_cost(&x_traj[horizon * nx..(horizon + 1) * nx]);
    if !total.is_finite() {
        return Err(OptError::NumericalInstability);
    }
    Ok(total)
}

#[verified_engine::verified]
pub(super) fn armijo_line_search<M: ControlModel, C: StageCost>(
    model: &M,
    cost: &C,
    cfg: &IlqrConfig,
    curr_cost: f64,
    d_lin: f64,
    policy: &NominalPolicy<'_>,
    scratch: &mut RolloutScratch<'_>,
) -> Option<f64> {
    let mut alpha = 1.0_f64;
    let slope = d_lin.max(0.0);
    for _ in 0..BACKTRACK_STEPS {
        if let Some(cand_cost) = try_single_shoot(model, cost, cfg.horizon, alpha, policy, scratch)
        {
            let thresh = curr_cost - cfg.armijo_c1 * alpha * slope;
            if cand_cost <= thresh && cand_cost < curr_cost {
                return Some(cand_cost);
            }
        }
        alpha *= 0.5;
    }
    None
}

#[verified_engine::verified]
fn try_single_shoot<M: ControlModel, C: StageCost>(
    model: &M,
    cost: &C,
    horizon: usize,
    alpha: f64,
    policy: &NominalPolicy<'_>,
    scratch: &mut RolloutScratch<'_>,
) -> Option<f64> {
    let nx = model.state_dim();
    let nu = model.control_dim();
    let nx2 = nx.checked_mul(nx)?;
    let nxnu = nx.checked_mul(nu)?;
    if scratch.fx_tmp.len() < nx2 || scratch.fu_tmp.len() < nxnu {
        return None;
    }
    scratch.x_cand[..nx].copy_from_slice(policy.x0);
    let mut total = 0.0;
    for k in 0..horizon {
        let (head, tail) = scratch.x_cand.split_at_mut((k + 1) * nx);
        let x_k = &head[k * nx..(k + 1) * nx];
        let x_next = &mut tail[..nx];
        let u_out = &mut scratch.u_cand[k * nu..(k + 1) * nu];
        eval_feedback_control(k, nx, nu, alpha, x_k, policy, u_out);
        total += cost.stage_cost(k, x_k, u_out);
        model
            .step_and_linearize(
                k,
                x_k,
                u_out,
                x_next,
                &mut scratch.fx_tmp[..nx2],
                &mut scratch.fu_tmp[..nxnu],
            )
            .ok()?;
        if x_next.iter().any(|v| !v.is_finite()) || !total.is_finite() {
            return None;
        }
    }
    total += cost.terminal_cost(&scratch.x_cand[horizon * nx..(horizon + 1) * nx]);
    total.is_finite().then_some(total)
}

#[verified_engine::verified]
fn eval_feedback_control(
    step: usize,
    nx: usize,
    nu: usize,
    alpha: f64,
    x_k: &[f64],
    policy: &NominalPolicy<'_>,
    u_out: &mut [f64],
) {
    let x_bar = &policy.x_nom[step * nx..(step + 1) * nx];
    let u_bar = &policy.u_nom[step * nu..(step + 1) * nu];
    let ff_k = &policy.k_ff[step * nu..(step + 1) * nu];
    let fb_k = &policy.k_fb[step * nu * nx..(step + 1) * nu * nx];
    for j in 0..nu {
        let mut val = u_bar[j] + alpha * ff_k[j];
        for i in 0..nx {
            val += fb_k[mat_idx(j, i, nx)] * (x_k[i] - x_bar[i]);
        }
        if let Some(lo) = policy.u_min
            && lo[j].is_finite()
        {
            val = val.max(lo[j]);
        }
        if let Some(hi) = policy.u_max
            && hi[j].is_finite()
        {
            val = val.min(hi[j]);
        }
        u_out[j] = val;
    }
}
