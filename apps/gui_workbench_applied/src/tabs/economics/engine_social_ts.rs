#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::state::{EconomicsState, SHAPLEY_MAX_PLAYERS};
use oxidizemath::economics::social_choice::{
    borda_count, condorcet_winner, gale_shapley, instant_runoff, schulze_method, shapley_values,
};
use oxidizemath::economics::time_series::{
    fevd, fit_arch, fit_garch11, fit_var, svar_cholesky_irf,
};
use oxidizemath::engine_linalg::DenseMatrix as DMatrix;

#[derive(Default)]
/// `SocialChoiceCache` (a struct).
pub struct SocialChoiceCache {
    /// `error` (a struct field).
    pub error: Option<String>,
    /// `condorcet_winner` (a struct field).
    pub condorcet_winner: Option<usize>,
    /// `schulze_winner` (a struct field).
    pub schulze_winner: usize,
    /// `borda_winner` (a struct field).
    pub borda_winner: usize,
    /// `irv_winner` (a struct field).
    pub irv_winner: usize,
    /// `matching_pairs` (a struct field).
    pub matching_pairs: Vec<(usize, usize)>,
    /// `shapley_vals` (a struct field).
    pub shapley_vals: Vec<f64>,
    /// `borda_bars` (a struct field).
    pub borda_bars: Vec<[f64; 2]>,
    /// `shapley_bars` (a struct field).
    pub shapley_bars: Vec<[f64; 2]>,
}

#[derive(Default)]
/// `TimeSeriesCache` (a struct).
pub struct TimeSeriesCache {
    /// `error` (a struct field).
    pub error: Option<String>,
    /// `var_effective_obs` (a struct field).
    pub var_effective_obs: usize,
    /// `var_lag` (a struct field).
    pub var_lag: usize,
    /// `irf_own` (a struct field).
    pub irf_own: Vec<[f64; 2]>,
    /// `irf_cross` (a struct field).
    pub irf_cross: Vec<[f64; 2]>,
    /// `fevd_share_h` (a struct field).
    pub fevd_share_h: f64,
    /// `arch_omega` (a struct field).
    pub arch_omega: f64,
    /// `garch_omega` (a struct field).
    pub garch_omega: f64,
    /// `garch_alpha` (a struct field).
    pub garch_alpha: f64,
    /// `garch_beta` (a struct field).
    pub garch_beta: f64,
    /// `garch_ll` (a struct field).
    pub garch_ll: f64,
    /// `garch_vol_curve` (a struct field).
    pub garch_vol_curve: Vec<[f64; 2]>,
}

fn build_ballots(voter_count: usize, polarization: f64) -> Vec<Vec<usize>> {
    let mut ballots = Vec::with_capacity(voter_count);
    let n_a = ((voter_count as f64) * (0.34 + 0.18 * polarization)).round() as usize;
    let n_b = ((voter_count as f64) * (0.33 - 0.08 * polarization)).round() as usize;
    for i in 0..voter_count {
        if i < n_a {
            ballots.push(vec![0, 1, 2, 3]);
        } else if i < n_a + n_b {
            ballots.push(vec![1, 2, 0, 3]);
        } else {
            ballots.push(vec![2, 0, 1, 3]);
        }
    }
    ballots
}

type MatchingAndShapley = (Vec<(usize, usize)>, Vec<f64>);

fn solve_matching_and_shapley(
    matching_pairs: usize,
    shapley_players: usize,
) -> Result<MatchingAndShapley, String> {
    let m = matching_pairs.clamp(2, 8);
    let proposer_prefs: Vec<Vec<usize>> = (0..m)
        .map(|p| (0..m).map(|k| (p + k) % m).collect())
        .collect();
    let receiver_prefs: Vec<Vec<usize>> = (0..m)
        .map(|r| (0..m).map(|k| (m + r - k) % m).collect())
        .collect();
    let pairs = gale_shapley(&proposer_prefs, &receiver_prefs)
        .map(|sm| sm.proposer_partner.into_iter().enumerate().collect())
        .unwrap_or_default();

    let n_p = shapley_players.clamp(2, 12);
    let coalition_values: Vec<f64> = (0..(1_usize << n_p))
        .map(|mask| {
            let sz = mask.count_ones() as f64;
            if sz == 0.0 {
                0.0
            } else {
                let bonus = if (mask & 1) != 0 { 1.5 } else { 0.0 };
                sz.powf(1.35) * 10.0 + bonus * sz
            }
        })
        .collect();
    let shapley = shapley_values(n_p, &coalition_values).map_err(|e| e.to_string())?;
    Ok((pairs, shapley))
}

fn compute_social_choice_inner(state: &EconomicsState) -> Result<SocialChoiceCache, String> {
    if state.shapley_players > SHAPLEY_MAX_PLAYERS {
        return Err(format!(
            "Shapley player count {} exceeds max limit {SHAPLEY_MAX_PLAYERS}",
            state.shapley_players
        ));
    }
    let ballots = build_ballots(state.voter_count.clamp(5, 100), state.polarization);
    let cond = condorcet_winner(&ballots, 4).unwrap_or(None);
    let schulze = schulze_method(&ballots, 4).map_err(|e| e.to_string())?;
    let borda = borda_count(&ballots, 4).map_err(|e| e.to_string())?;
    let irv = instant_runoff(&ballots, 4).map_err(|e| e.to_string())?;
    let (matching_pairs, shapley_vals) =
        solve_matching_and_shapley(state.matching_pairs, state.shapley_players)?;
    let borda_bars = borda
        .scores
        .iter()
        .enumerate()
        .map(|(i, &s)| [(i + 1) as f64, s as f64])
        .collect();
    let shapley_bars = shapley_vals
        .iter()
        .enumerate()
        .map(|(i, &v)| [(i + 1) as f64, v])
        .collect();

    Ok(SocialChoiceCache {
        error: None,
        condorcet_winner: cond,
        schulze_winner: schulze.winner,
        borda_winner: borda.winner,
        irv_winner: irv.winner,
        matching_pairs,
        shapley_vals,
        borda_bars,
        shapley_bars,
    })
}

/// `compute_social_choice` (a function).
pub fn compute_social_choice(state: &EconomicsState) -> SocialChoiceCache {
    compute_social_choice_inner(state).unwrap_or_else(|e| SocialChoiceCache {
        error: Some(e),
        ..Default::default()
    })
}

fn simulate_var_and_returns(state: &EconomicsState) -> (DMatrix<f64>, Vec<f64>) {
    let t_len = state.ts_length.clamp(40, 240);
    let phi = state.var_persistence;
    let mut data = DMatrix::zeros(t_len, 2);
    let mut returns = Vec::with_capacity(t_len);
    let mut h = 0.02_f64;
    let mut seed: u64 = 9001;
    let mut next_norm = || {
        let mut s = 0.0;
        for _ in 0..6 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s += ((seed >> 11) as f64) / ((1_u64 << 53) as f64);
        }
        (s - 3.0) * 2.0_f64.sqrt()
    };

    for t in 0..t_len {
        let e1 = next_norm() * 0.45;
        let e2 = next_norm() * 0.45;
        let (prev0, prev1) = if t == 0 {
            (0.0, 0.0)
        } else {
            (data[(t - 1, 0)], data[(t - 1, 1)])
        };
        data[(t, 0)] = phi * prev0 + 0.15 * prev1 + e1;
        data[(t, 1)] = -0.18 * prev0 + (phi * 0.85) * prev1 + e2;

        let z = next_norm();
        let ret = h.sqrt() * z;
        returns.push(ret);
        h = (0.002 + state.garch_alpha * ret * ret + state.garch_beta * h).clamp(1e-5, 2.0);
    }
    (data, returns)
}

fn compute_time_series_inner(state: &EconomicsState) -> Result<TimeSeriesCache, String> {
    let (data, returns) = simulate_var_and_returns(state);
    let var = fit_var(&data, state.var_lag).map_err(|e| e.to_string())?;
    let irfs = svar_cholesky_irf(&var, state.irf_horizon).map_err(|e| e.to_string())?;
    let fevd_share_h = fevd(&var, state.irf_horizon)
        .ok()
        .and_then(|v| v.last().map(|m| m[(1, 0)]))
        .unwrap_or(f64::NAN);
    let irf_own = irfs
        .iter()
        .enumerate()
        .map(|(h, m)| [h as f64, m[(0, 0)]])
        .collect();
    let irf_cross = irfs
        .iter()
        .enumerate()
        .map(|(h, m)| [h as f64, m[(1, 0)]])
        .collect();
    let arch_omega = fit_arch(&returns, 2).map_or(f64::NAN, |a| a.omega);
    let garch = fit_garch11(&returns).map_err(|e| e.to_string())?;
    let garch_vol_curve = garch
        .conditional_variances
        .iter()
        .enumerate()
        .map(|(t, &v)| [t as f64, v.max(0.0).sqrt()])
        .collect();

    Ok(TimeSeriesCache {
        error: None,
        var_effective_obs: var.effective_obs,
        var_lag: var.lag_order,
        irf_own,
        irf_cross,
        fevd_share_h,
        arch_omega,
        garch_omega: garch.omega,
        garch_alpha: garch.alpha,
        garch_beta: garch.beta,
        garch_ll: garch.log_likelihood,
        garch_vol_curve,
    })
}

/// `compute_time_series` (a function).
pub fn compute_time_series(state: &EconomicsState) -> TimeSeriesCache {
    compute_time_series_inner(state).unwrap_or_else(|e| TimeSeriesCache {
        error: Some(e),
        ..Default::default()
    })
}

// [cite:economics]
