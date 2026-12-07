// [cite:engine_opt]
//! Private MDP row validation and Howard policy-evaluation / greedy-improvement kernels.

use super::{DiscreteMdp, HowardDpConfig};
use crate::error::OptError;
use engine_linalg::{lu_solve, mat_idx};
use math_scalars::workspace::{ScalarWorkspace, SolverWorkspace};

const PROB_SUM_TOL: f64 = 64.0 * f64::EPSILON;

#[verified_engine::verified]
pub(super) fn validate_howard_inputs(
    cfg: &HowardDpConfig,
    n: usize,
    na: usize,
    v_len: usize,
    q_len: usize,
    pi_len: usize,
    piv_len: usize,
) -> Result<(), OptError> {
    let expected_q = n.checked_mul(na).ok_or(OptError::InvalidDimension)?;
    if n == 0
        || na == 0
        || v_len != n
        || q_len != expected_q
        || pi_len != n
        || piv_len != n
        || cfg.max_sweeps == 0
    {
        return Err(OptError::InvalidDimension);
    }
    if !cfg.gamma.is_finite() || !cfg.tolerance.is_finite() {
        return Err(OptError::NonFiniteInput);
    }
    if cfg.gamma < 0.0 || cfg.gamma >= 1.0 || cfg.tolerance < 0.0 {
        return Err(OptError::InvalidParameter);
    }
    Ok(())
}

#[verified_engine::verified]
pub(super) fn validate_mdp_rows<M: DiscreteMdp>(mdp: &M) -> Result<(), OptError> {
    let n = mdp.num_states();
    let na = mdp.num_actions();
    for s in 0..n {
        for a in 0..na {
            let mut row_sum = 0.0;
            let mut row_err: Option<OptError> = None;
            mdp.visit_transitions(s, a, |prob, next_s, reward, _done| {
                if row_err.is_some() {
                    return;
                }
                if next_s >= n {
                    row_err = Some(OptError::InvalidDimension);
                } else if !prob.is_finite() || !reward.is_finite() {
                    row_err = Some(OptError::NonFiniteInput);
                } else if prob < 0.0 {
                    row_err = Some(OptError::InvalidParameter);
                } else {
                    row_sum += prob;
                }
            });
            if let Some(err) = row_err {
                return Err(err);
            }
            if !row_sum.is_finite() {
                return Err(OptError::NonFiniteInput);
            }
            if row_sum < 0.0 || row_sum > 1.0 + PROB_SUM_TOL {
                return Err(OptError::InvalidParameter);
            }
        }
    }
    Ok(())
}

#[verified_engine::verified]
pub(super) fn init_immediate_greedy_policy<M: DiscreteMdp>(mdp: &M, policy_out: &mut [usize]) {
    let na = mdp.num_actions();
    for (s, slot) in policy_out.iter_mut().enumerate() {
        if mdp.is_terminal(s) {
            *slot = 0;
            continue;
        }
        let mut best_a = 0usize;
        let mut best_r = f64::NEG_INFINITY;
        for a in 0..na {
            let mut exp_r = 0.0;
            mdp.visit_transitions(s, a, |p, _, r, _| {
                exp_r += p * r;
            });
            if exp_r > best_r {
                best_r = exp_r;
                best_a = a;
            }
        }
        *slot = best_a;
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub(super) fn evaluate_policy_linear_system<M: DiscreteMdp>(
    mdp: &M,
    gamma: f64,
    policy: &[usize],
    sys_mat: &mut [f64],
    rhs: &mut [f64],
    values_out: &mut [f64],
    pivots: &mut [usize],
    lu_ws: &mut ScalarWorkspace<'_, f64>,
) -> Result<(), OptError> {
    let n = mdp.num_states();
    sys_mat.fill(0.0);
    rhs.fill(0.0);
    for s in 0..n {
        sys_mat[mat_idx(s, s, n)] = 1.0;
        if mdp.is_terminal(s) {
            continue;
        }
        let a = policy[s].min(mdp.num_actions() - 1);
        mdp.visit_transitions(s, a, |prob, next_s, reward, done| {
            rhs[s] += prob * reward;
            if !done && !mdp.is_terminal(next_s) {
                sys_mat[mat_idx(s, next_s, n)] -= gamma * prob;
            }
        });
    }
    let mut sub_ws = lu_ws.reborrow();
    lu_solve(sys_mat, rhs, values_out, n, pivots, &mut sub_ws)?;
    Ok(())
}

#[verified_engine::verified]
pub(super) fn improve_policy_greedy<M: DiscreteMdp>(
    mdp: &M,
    gamma: f64,
    values: &[f64],
    q_table: &mut [f64],
    policy: &mut [usize],
) -> (f64, bool) {
    let n = mdp.num_states();
    let na = mdp.num_actions();
    let mut max_res = 0.0_f64;
    let mut changed = false;

    for s in 0..n {
        if mdp.is_terminal(s) {
            q_table[s * na..(s + 1) * na].fill(0.0);
            policy[s] = 0;
            continue;
        }
        let curr_a = policy[s].min(na - 1);
        let mut best_a = curr_a;
        let mut best_q = action_q_value(mdp, gamma, values, s, curr_a);
        for a in 0..na {
            let q = action_q_value(mdp, gamma, values, s, a);
            q_table[mat_idx(s, a, na)] = q;
            let tie_tol = 8.0 * f64::EPSILON * best_q.abs().max(q.abs());
            if q > best_q + tie_tol {
                best_q = q;
                best_a = a;
            }
        }
        let max_q = q_table[s * na..(s + 1) * na]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        max_res = max_res.max((max_q - values[s]).abs());
        if best_a != curr_a {
            policy[s] = best_a;
            changed = true;
        }
    }
    (max_res, changed)
}

#[verified_engine::verified]
pub(super) fn action_q_value<M: DiscreteMdp>(
    mdp: &M,
    gamma: f64,
    values: &[f64],
    state: usize,
    action: usize,
) -> f64 {
    let mut q = 0.0;
    mdp.visit_transitions(state, action, |prob, next_s, reward, done| {
        let cont = if done || mdp.is_terminal(next_s) {
            0.0
        } else {
            gamma * values[next_s]
        };
        q += prob * (reward + cont);
    });
    q
}
