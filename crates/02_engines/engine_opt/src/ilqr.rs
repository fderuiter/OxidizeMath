// [cite:engine_opt]
//! Single-shooting box-projected iterative LQR (`iLQR`) over `SolverWorkspace`.

mod box_qp;
mod cost;
mod riccati;
mod rollout;

pub use cost::{ControlModel, QuadraticBoxCost, StageCost};

use crate::error::OptError;
use math_scalars::workspace::ScalarWorkspace;
use riccati::{RiccatiScratch, backward_riccati_pass};
use rollout::{
    NominalPolicy, RolloutScratch, armijo_line_search, clamp_control_traj, rollout_and_linearize,
};

/// Solver parameters for single-shooting box-projected `iLQR`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IlqrConfig {
    /// Prediction horizon $N \ge 1$.
    pub horizon: usize,
    /// Maximum backward-forward iLQR iterations.
    pub max_iterations: usize,
    /// Convergence tolerance on cost reduction and feedforward norm.
    pub tolerance: f64,
    /// Initial Levenberg-Marquardt Hessian regularization $\lambda_0 > 0$.
    pub reg_init: f64,
    /// Maximum Hessian regularization $\lambda_{\max}$.
    pub reg_max: f64,
    /// Armijo sufficient-decrease parameter $c_1 \in (0, 0.5)$.
    pub armijo_c1: f64,
}

impl Default for IlqrConfig {
    fn default() -> Self {
        Self {
            horizon: 12,
            max_iterations: 40,
            tolerance: 1.0e-7,
            reg_init: 1.0e-6,
            reg_max: 1.0e8,
            armijo_c1: 1.0e-4,
        }
    }
}

/// Convergence telemetry returned by [`solve_ilqr`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IlqrStats {
    /// Number of iLQR iterations executed.
    pub iterations: usize,
    /// Optimal total trajectory cost $J(X^\star, U^\star)$.
    pub total_cost: f64,
    /// Infinity norm of the final feedforward step $\|k_{\text{ff}}\|_\infty$.
    pub max_feedforward: f64,
    /// Whether convergence criteria were satisfied.
    pub converged: bool,
}

/// Returns the exact `SolverWorkspace<f64>` capacity required by [`solve_ilqr`].
#[inline]
#[must_use]
pub const fn ilqr_workspace_len(horizon: usize, nx: usize, nu: usize) -> usize {
    let fx_all = horizon.saturating_mul(nx).saturating_mul(nx);
    let fu_all = horizon.saturating_mul(nx).saturating_mul(nu);
    let k_ff = horizon.saturating_mul(nu);
    let k_fb = horizon.saturating_mul(nu).saturating_mul(nx);
    let x_cand = horizon.saturating_add(1).saturating_mul(nx);
    let u_cand = horizon.saturating_mul(nu);
    let rollout_tmp = nx.saturating_mul(nx).saturating_add(nx.saturating_mul(nu));
    let riccati = riccati::riccati_scratch_len(nx, nu);
    let tail_scratch = if riccati >= rollout_tmp {
        riccati
    } else {
        rollout_tmp
    };
    fx_all
        .saturating_add(fu_all)
        .saturating_add(k_ff)
        .saturating_add(k_fb)
        .saturating_add(x_cand)
        .saturating_add(u_cand)
        .saturating_add(tail_scratch)
}

/// Solves a finite-horizon optimal-control problem via single-shooting `iLQR` with active-set box-QP gains and Armijo backtracking.
///
/// $$
/// \min_{u_{0:N-1} \in [u_{\min}, u_{\max}]} \sum_{k=0}^{N-1} \ell_k(x_k, u_k) + \ell_N(x_N)
/// \quad \text{s.t.} \quad x_{k+1} = f_k(x_k, u_k)
/// $$
///
/// Reference: Tassa, Mansard & Todorov (2014), DOI: 10.1109/ICRA.2014.6907001;
/// Lucia et al. (`do-mpc`, 2017), DOI: 10.1016/j.conengprac.2017.02.002.
///
/// # Stability
/// Symmetrized Joseph-form Riccati value updates, active-set box-QP Cholesky factorizations on $Q_{uu}$ via
/// `cholesky_factor` and `cholesky_solve_factored`, and Armijo backtracking rollouts ensure monotonic cost descent inside $[u_{\min}, u_{\max}]$.
///
/// # Domain of Validity
/// Requires `nx >= 1`, `nu >= 1`, `cfg.horizon >= 1`, `x0.len() == nx`, `x_traj.len() == (horizon + 1) * nx`,
/// `u_traj.len() == horizon * nu`, valid box bounds `u_min <= u_max`, and `ws.len() >= ilqr_workspace_len(...)`.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn solve_ilqr<M: ControlModel, C: StageCost>(
    model: &M,
    cost: &C,
    cfg: &IlqrConfig,
    x0: &[f64],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    x_traj: &mut [f64],
    u_traj: &mut [f64],
    ws: &mut ScalarWorkspace<'_, f64>,
) -> Result<IlqrStats, OptError> {
    let nx = model.state_dim();
    let nu = model.control_dim();
    validate_ilqr_inputs(cfg, nx, nu, x0, u_min, u_max, x_traj.len(), u_traj.len())?;
    let req = ilqr_workspace_len(cfg.horizon, nx, nu);
    if ws.len() < req {
        return Err(OptError::WorkspaceTooSmall {
            required: req,
            available: ws.len(),
        });
    }
    clamp_control_traj(u_traj, cfg.horizon, nu, u_min, u_max);
    run_ilqr_iterations(model, cost, cfg, x0, u_min, u_max, x_traj, u_traj, ws)
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn run_ilqr_iterations<M: ControlModel, C: StageCost>(
    model: &M,
    cost: &C,
    cfg: &IlqrConfig,
    x0: &[f64],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    x_traj: &mut [f64],
    u_traj: &mut [f64],
    ws: &mut ScalarWorkspace<'_, f64>,
) -> Result<IlqrStats, OptError> {
    let (h, nx, nu) = (cfg.horizon, model.state_dim(), model.control_dim());
    let (fx_all, mut r1) = ws.try_split(h * nx * nx)?;
    let (fu_all, mut r2) = r1.try_split(h * nx * nu)?;
    let (k_ff, mut r3) = r2.try_split(h * nu)?;
    let (k_fb, mut r4) = r3.try_split(h * nu * nx)?;
    let (x_cand, mut r5) = r4.try_split((h + 1) * nx)?;
    let (u_cand, mut ric_ws) = r5.try_split(h * nu)?;

    let mut curr_cost = rollout_and_linearize(model, cost, h, x0, u_traj, x_traj, fx_all, fu_all)?;
    let mut reg = cfg.reg_init.max(1.0e-12);
    let reg_floor = cfg.reg_init.max(1.0e-12);
    let mut last_search_rejected = false;
    let mut stats = IlqrStats {
        iterations: 0,
        total_cost: curr_cost,
        max_feedforward: 0.0,
        converged: cfg.max_iterations == 0,
    };

    for iter in 0..cfg.max_iterations {
        let (d_lin, max_ff, used_reg) = {
            let mut sc = RiccatiScratch::split_from_slice(ric_ws.as_mut_slice(), nx, nu)?;
            backward_riccati_pass(
                cost,
                h,
                nx,
                nu,
                reg,
                cfg.reg_max,
                x_traj,
                u_traj,
                fx_all,
                fu_all,
                u_min,
                u_max,
                k_ff,
                k_fb,
                &mut sc,
            )?
        };
        reg = used_reg;
        stats.max_feedforward = max_ff;
        stats.iterations = iter + 1;
        let undamped_ff = max_ff * (reg / reg_floor).max(1.0);
        if !last_search_rejected && undamped_ff <= cfg.tolerance {
            stats.converged = true;
            break;
        }
        let next_cost = try_armijo_rollout(
            model,
            cost,
            cfg,
            curr_cost,
            d_lin,
            x0,
            x_traj,
            u_traj,
            k_ff,
            k_fb,
            u_min,
            u_max,
            x_cand,
            u_cand,
            ric_ws.as_mut_slice(),
        );
        if let Some(accepted_cost) = next_cost {
            let prev_cost = curr_cost;
            let improvement = prev_cost - accepted_cost;
            let damped_step = last_search_rejected || reg > reg_floor;
            last_search_rejected = false;
            x_traj.copy_from_slice(x_cand);
            u_traj.copy_from_slice(u_cand);
            curr_cost = rollout_and_linearize(model, cost, h, x0, u_traj, x_traj, fx_all, fu_all)?;
            stats.total_cost = curr_cost;
            reg = (reg * 0.5).max(1.0e-12);
            let cost_scale = prev_cost.abs().max(curr_cost.abs());
            if !damped_step
                && undamped_ff <= cfg.tolerance
                && improvement <= cfg.tolerance * cost_scale
            {
                stats.converged = true;
                break;
            }
        } else {
            last_search_rejected = true;
            reg *= 8.0;
            if reg > cfg.reg_max {
                stats.converged = false;
                break;
            }
        }
    }
    Ok(stats)
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn try_armijo_rollout<M: ControlModel, C: StageCost>(
    model: &M,
    cost: &C,
    cfg: &IlqrConfig,
    curr_cost: f64,
    d_lin: f64,
    x0: &[f64],
    x_nom: &[f64],
    u_nom: &[f64],
    k_ff: &[f64],
    k_fb: &[f64],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    x_cand: &mut [f64],
    u_cand: &mut [f64],
    ric_buf: &mut [f64],
) -> Option<f64> {
    let nx = model.state_dim();
    let nu = model.control_dim();
    let (fx_tmp, tail) = ric_buf.split_at_mut(nx * nx);
    let fu_tmp = &mut tail[..nx * nu];
    let policy = NominalPolicy {
        x0,
        x_nom,
        u_nom,
        k_ff,
        k_fb,
        u_min,
        u_max,
    };
    let mut roll_sc = RolloutScratch {
        x_cand,
        u_cand,
        fx_tmp,
        fu_tmp,
    };
    armijo_line_search(model, cost, cfg, curr_cost, d_lin, &policy, &mut roll_sc)
}

#[verified_engine::verified]
pub(crate) fn validate_box_bounds(
    dim: usize,
    lo: Option<&[f64]>,
    hi: Option<&[f64]>,
) -> Result<(), OptError> {
    if lo.is_some_and(|b| b.len() != dim) || hi.is_some_and(|b| b.len() != dim) {
        return Err(OptError::InvalidDimension);
    }
    if lo.is_some_and(|b| b.iter().any(|v| v.is_nan()))
        || hi.is_some_and(|b| b.iter().any(|v| v.is_nan()))
    {
        return Err(OptError::NonFiniteInput);
    }
    if let Some(min_b) = lo
        && min_b.contains(&f64::INFINITY)
    {
        return Err(OptError::InvalidParameter);
    }
    if let Some(max_b) = hi
        && max_b.contains(&f64::NEG_INFINITY)
    {
        return Err(OptError::InvalidParameter);
    }
    if let (Some(min_b), Some(max_b)) = (lo, hi) {
        for j in 0..dim {
            if min_b[j] > max_b[j] {
                return Err(OptError::InvalidParameter);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn validate_ilqr_inputs(
    cfg: &IlqrConfig,
    nx: usize,
    nu: usize,
    x0: &[f64],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    x_len: usize,
    u_len: usize,
) -> Result<(), OptError> {
    let expected_x_len = cfg.horizon.checked_add(1).and_then(|h1| h1.checked_mul(nx));
    let expected_u_len = cfg.horizon.checked_mul(nu);
    if nx == 0
        || nu == 0
        || cfg.horizon == 0
        || x0.len() != nx
        || expected_x_len != Some(x_len)
        || expected_u_len != Some(u_len)
    {
        return Err(OptError::InvalidDimension);
    }
    if x0.iter().any(|v| !v.is_finite())
        || !cfg.tolerance.is_finite()
        || !cfg.reg_init.is_finite()
        || !cfg.reg_max.is_finite()
        || !cfg.armijo_c1.is_finite()
    {
        return Err(OptError::NonFiniteInput);
    }
    if cfg.tolerance < 0.0
        || cfg.reg_init <= 0.0
        || cfg.reg_max < cfg.reg_init
        || cfg.armijo_c1 < 0.0
    {
        return Err(OptError::InvalidParameter);
    }
    validate_box_bounds(nu, u_min, u_max)
}
