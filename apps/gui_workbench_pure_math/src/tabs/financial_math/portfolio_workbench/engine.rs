#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::state::PortfolioWorkbenchState;
use egui_plot::PlotPoint;
use oxidizemath::pure_math::statistics::copula::{
    Correlation, CorrelationMatrix, GaussianCopula, Probability,
};
use oxidizemath::pure_math::statistics::kelly::{
    empirical_tail_risk, evaluate_portfolio_kelly_metrics, independent_kelly_weights,
    long_only_kelly_projected_gradient, parametric_lognormal_tail_risk,
    simulated_portfolio_tail_risk_with_rng, unconstrained_covariance_kelly, PortfolioHorizonSpec,
    PortfolioKellySolution, TailRiskMetrics,
};
use oxidizemath::rng::OxidizeRng;

pub use super::ou_bsm::{
    calibrate_ou_from_returns, recompute_bsm, recompute_ou, BsmEngineCache, OuEngineCache,
};

const FRONTIER_STEPS: usize = 100;
const COPULA_SWEEP_STEPS: usize = 48;
const TAIL_MC_PATHS: usize = 8_192;
const ANNUALIZATION_PERIODS: f64 = 252.0;

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedDatasetSummary {
    pub source_name: String,
    pub row_count: usize,
    pub column_names: Vec<String>,
    pub equal_weight_losses: Vec<f64>,
    #[serde(default)]
    pub return_rows: Vec<Vec<f64>>,
    pub ou_calibrated: Option<(f64, f64, f64)>,
}

#[derive(Debug, Clone, Default)]
pub struct KellyEngineCache {
    pub cov_kelly: Option<PortfolioKellySolution>,
    pub long_only_uncapped: Option<PortfolioKellySolution>,
    pub long_only_capped: Option<PortfolioKellySolution>,
    pub indep_kelly: Option<PortfolioKellySolution>,
    pub cov_sim_tail: Option<TailRiskMetrics>,
    pub cov_param_tail: Option<TailRiskMetrics>,
    pub indep_sim_tail: Option<TailRiskMetrics>,
    pub long_sim_tail: Option<TailRiskMetrics>,
    pub empirical_tail: Option<TailRiskMetrics>,
    pub cov_frontier: Vec<PlotPoint>,
    pub long_frontier: Vec<PlotPoint>,
    pub indep_frontier: Vec<PlotPoint>,
    pub zero_line: Vec<PlotPoint>,
    pub cov_marker: Vec<PlotPoint>,
    pub long_marker: Vec<PlotPoint>,
    pub indep_marker: Vec<PlotPoint>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct CopulaEngineCache {
    pub active_sgp_prob: f64,
    pub naive_sgp_prob: f64,
    pub active_crash_prob: f64,
    pub naive_crash_prob: f64,
    pub crash_multiplier: f64,
    pub sgp_curve: Vec<PlotPoint>,
    pub naive_sgp_line: Vec<PlotPoint>,
    pub crash_curve: Vec<PlotPoint>,
    pub naive_crash_line: Vec<PlotPoint>,
    pub active_crash_marker: Vec<PlotPoint>,
    pub active_sgp_marker: Vec<PlotPoint>,
    pub error: Option<String>,
}

pub fn recompute_kelly(
    state: &PortfolioWorkbenchState,
    imported: Option<&ImportedDatasetSummary>,
) -> KellyEngineCache {
    let mut out = KellyEngineCache {
        zero_line: vec![PlotPoint::new(0.0, 0.0), PlotPoint::new(2.5, 0.0)],
        ..Default::default()
    };
    let (_, cov) = match state.build_portfolio_matrices() {
        Ok(pair) => pair,
        Err(e) => {
            out.error = Some(e);
            return out;
        }
    };
    let mu: Vec<f64> = state.assets.iter().map(|a| a.mu).collect();
    let r = state.risk_free_rate;

    let cov_sol = match unconstrained_covariance_kelly(&mu, &cov, r) {
        Ok(sol) => sol,
        Err(e) => {
            out.error = Some(format!("Covariance Kelly failed: {e}"));
            return out;
        }
    };
    out.cov_kelly = Some(cov_sol);
    out.long_only_uncapped = long_only_kelly_projected_gradient(&mu, &cov, r, None).ok();
    out.long_only_capped =
        long_only_kelly_projected_gradient(&mu, &cov, r, Some(state.leverage_cap)).ok();
    out.indep_kelly = independent_kelly_weights(&mu, &cov, r).ok();

    populate_kelly_frontiers(&mut out, &mu, &cov, r);
    populate_tail_metrics(&mut out, state, &mu, &cov, imported);
    out
}

fn eval_scaled_frontier(
    weights: &[f64],
    mu: &[f64],
    cov: &oxidizemath::engine_linalg::nalgebra::DMatrix<f64>,
    r: f64,
) -> Vec<PlotPoint> {
    let mut scaled = vec![0.0; mu.len()];
    let mut pts = Vec::with_capacity(FRONTIER_STEPS + 1);
    for step in 0..=FRONTIER_STEPS {
        let scale = 2.5 * (step as f64 / FRONTIER_STEPS as f64);
        for (dst, &w) in scaled.iter_mut().zip(weights.iter()) {
            *dst = scale * w;
        }
        if let Ok(m) = evaluate_portfolio_kelly_metrics(&scaled, mu, cov, r) {
            pts.push(PlotPoint::new(scale, m.excess_log_growth));
        }
    }
    pts
}

fn populate_kelly_frontiers(
    out: &mut KellyEngineCache,
    mu: &[f64],
    cov: &oxidizemath::engine_linalg::nalgebra::DMatrix<f64>,
    r: f64,
) {
    if let Some(ref cov_sol) = out.cov_kelly {
        out.cov_frontier = eval_scaled_frontier(&cov_sol.weights, mu, cov, r);
        out.cov_marker
            .push(PlotPoint::new(1.0, cov_sol.metrics.excess_log_growth));
    }
    if let Some(ref lo) = out.long_only_capped {
        out.long_frontier = eval_scaled_frontier(&lo.weights, mu, cov, r);
        out.long_marker
            .push(PlotPoint::new(1.0, lo.metrics.excess_log_growth));
    }
    if let Some(ref ind) = out.indep_kelly {
        out.indep_frontier = eval_scaled_frontier(&ind.weights, mu, cov, r);
        out.indep_marker
            .push(PlotPoint::new(1.0, ind.metrics.excess_log_growth));
    }
}

fn populate_tail_metrics(
    out: &mut KellyEngineCache,
    state: &PortfolioWorkbenchState,
    mu: &[f64],
    cov: &oxidizemath::engine_linalg::nalgebra::DMatrix<f64>,
    imported: Option<&ImportedDatasetSummary>,
) {
    let Ok(spec) = PortfolioHorizonSpec::new(state.risk_free_rate, state.bankroll, state.horizon)
    else {
        return;
    };
    let base_rng = OxidizeRng::new(state.seed);
    if let Some(ref cov_sol) = out.cov_kelly {
        let mut rng_cov = base_rng.split_stream(0);
        out.cov_param_tail = parametric_lognormal_tail_risk(&cov_sol.weights, mu, cov, spec).ok();
        out.cov_sim_tail = simulated_portfolio_tail_risk_with_rng(
            &cov_sol.weights,
            mu,
            cov,
            spec,
            TAIL_MC_PATHS,
            &mut rng_cov,
        )
        .ok();
    }
    if let Some(ref lo) = out.long_only_capped {
        let mut rng_lo = base_rng.split_stream(1);
        out.long_sim_tail = simulated_portfolio_tail_risk_with_rng(
            &lo.weights,
            mu,
            cov,
            spec,
            TAIL_MC_PATHS,
            &mut rng_lo,
        )
        .ok();
    }
    if let Some(ref ind) = out.indep_kelly {
        let mut rng_ind = base_rng.split_stream(2);
        out.indep_sim_tail = simulated_portfolio_tail_risk_with_rng(
            &ind.weights,
            mu,
            cov,
            spec,
            TAIL_MC_PATHS,
            &mut rng_ind,
        )
        .ok();
    }
    populate_empirical_tail(out, state, imported);
}

fn daily_portfolio_returns(imp: &ImportedDatasetSummary) -> Vec<f64> {
    if !imp.return_rows.is_empty() {
        let cols = imp.return_rows[0].len();
        if cols > 0 {
            return imp
                .return_rows
                .iter()
                .map(|row| row.iter().sum::<f64>() / (cols as f64))
                .collect();
        }
    }
    imp.equal_weight_losses.iter().map(|&l| -l).collect()
}

fn populate_empirical_tail(
    out: &mut KellyEngineCache,
    state: &PortfolioWorkbenchState,
    imported: Option<&ImportedDatasetSummary>,
) {
    let Some(imp) = imported else {
        return;
    };
    let daily_returns = daily_portfolio_returns(imp);
    if daily_returns.is_empty() {
        return;
    }
    let n = daily_returns.len() as f64;
    let mean_p = daily_returns.iter().sum::<f64>() / n;
    let var_p = if daily_returns.len() > 1 {
        daily_returns
            .iter()
            .map(|&r| (r - mean_p).powi(2))
            .sum::<f64>()
            / (n - 1.0)
    } else {
        0.0
    };
    let horizon_periods = (state.horizon * ANNUALIZATION_PERIODS).max(1e-6);
    let sqrt_h = horizon_periods.sqrt();
    let drift_h = (mean_p - 0.5 * var_p) * horizon_periods;
    let horizon_losses: Vec<f64> = daily_returns
        .iter()
        .map(|&r| {
            let g = (drift_h + (r - mean_p) * sqrt_h).clamp(-50.0, 50.0);
            state.bankroll * (1.0 - g.exp())
        })
        .collect();
    out.empirical_tail = empirical_tail_risk(&horizon_losses).ok();
}

pub fn recompute_copula(state: &PortfolioWorkbenchState) -> CopulaEngineCache {
    let mut out = CopulaEngineCache::default();
    let legs = state.copula_legs.clamp(2, 12);
    let sgp_u: Vec<Probability> = (0..legs)
        .map(|i| {
            let u = state
                .assets
                .get(i % state.assets.len())
                .map_or(0.55, |a| a.marginal_u);
            Probability::new(u.clamp(0.001, 0.999)).unwrap()
        })
        .collect();
    let crash_p = match Probability::new(state.crash_quantile.clamp(0.001, 0.50)) {
        Ok(p) => p,
        Err(e) => {
            out.error = Some(format!("Invalid crash quantile: {e}"));
            return out;
        }
    };
    let crash_u = vec![crash_p; legs];
    out.naive_sgp_prob = sgp_u.iter().map(|p| p.value()).product();
    out.naive_crash_prob = crash_p.value().powi(legs as i32);

    let rho_min = PortfolioWorkbenchState::min_equicorrelation_for(legs);
    let rho_max = 0.95_f64;
    let active_rho = state.rho.clamp(rho_min, rho_max);
    eval_active_copula_point(&mut out, state, legs, active_rho, &sgp_u, &crash_u);
    populate_copula_sweep(&mut out, state, legs, &sgp_u, &crash_u, rho_min, rho_max);
    out
}

fn eval_family_crash(
    family: super::state::CopulaFamilyOption,
    legs: usize,
    rho: f64,
    q: f64,
) -> Option<f64> {
    use oxidizemath::finance::copula::{
        equicorr_crash_probability, kendall_tau_from_gaussian_rho, ClaytonCopula, CopulaFamily,
        GumbelCopula,
    };
    let rho_pos = rho.clamp(0.0, 0.98);
    let tau = kendall_tau_from_gaussian_rho(rho_pos).clamp(1e-4, 0.95);
    let copula_family = match family {
        super::state::CopulaFamilyOption::Gaussian => CopulaFamily::Gaussian,
        super::state::CopulaFamilyOption::StudentT4 => CopulaFamily::StudentT { nu: 4.0 },
        super::state::CopulaFamilyOption::Clayton => {
            let theta = ClaytonCopula::from_kendall_tau(tau).ok()?.theta;
            CopulaFamily::Clayton { theta }
        }
        super::state::CopulaFamilyOption::Gumbel => {
            let theta = GumbelCopula::from_kendall_tau(tau).ok()?.theta;
            CopulaFamily::Gumbel { theta }
        }
    };
    equicorr_crash_probability(copula_family, legs, rho_pos, q).ok()
}

fn eval_active_copula_point(
    out: &mut CopulaEngineCache,
    state: &PortfolioWorkbenchState,
    legs: usize,
    active_rho: f64,
    sgp_u: &[Probability],
    crash_u: &[Probability],
) {
    let active_mat = if !state.corr_upper.is_empty() && state.assets.len() == legs {
        state.build_portfolio_matrices().ok().map(|(corr, _)| corr)
    } else {
        Correlation::new(active_rho)
            .ok()
            .and_then(|c| CorrelationMatrix::equicorrelated(legs, c).ok())
    };
    if let Some(mat) = active_mat {
        let copula = GaussianCopula::new(mat);
        if let Ok(p) = copula.cdf_with_seed(sgp_u, state.seed, 512) {
            out.active_sgp_prob = p.value();
            out.active_sgp_marker
                .push(PlotPoint::new(active_rho, p.value()));
        }
        if state.copula_family == super::state::CopulaFamilyOption::Gaussian {
            if let Ok(p) = copula.cdf_with_seed(crash_u, state.seed, 512) {
                out.active_crash_prob = p.value();
                out.active_crash_marker
                    .push(PlotPoint::new(active_rho, p.value()));
            }
        }
    }
    if state.copula_family != super::state::CopulaFamilyOption::Gaussian {
        if let Some(p) =
            eval_family_crash(state.copula_family, legs, active_rho, crash_u[0].value())
        {
            out.active_crash_prob = p;
            out.active_crash_marker.push(PlotPoint::new(active_rho, p));
        }
    }
    out.crash_multiplier = if out.naive_crash_prob > 0.0 {
        out.active_crash_prob / out.naive_crash_prob
    } else {
        1.0
    };
}

fn populate_copula_sweep(
    out: &mut CopulaEngineCache,
    state: &PortfolioWorkbenchState,
    legs: usize,
    sgp_u: &[Probability],
    crash_u: &[Probability],
    rho_min: f64,
    rho_max: f64,
) {
    for step in 0..=COPULA_SWEEP_STEPS {
        let rho_val = rho_min + (rho_max - rho_min) * (step as f64 / COPULA_SWEEP_STEPS as f64);
        if let Ok(c) = Correlation::new(rho_val) {
            if let Ok(mat) = CorrelationMatrix::equicorrelated(legs, c) {
                let copula = GaussianCopula::new(mat);
                if let Ok(ps) = copula.cdf_with_seed(sgp_u, state.seed, 256) {
                    out.sgp_curve.push(PlotPoint::new(rho_val, ps.value()));
                }
                let pc = if state.copula_family == super::state::CopulaFamilyOption::Gaussian {
                    copula
                        .cdf_with_seed(crash_u, state.seed, 256)
                        .ok()
                        .map(|p| p.value())
                } else {
                    eval_family_crash(state.copula_family, legs, rho_val, crash_u[0].value())
                };
                if let Some(val) = pc {
                    out.crash_curve.push(PlotPoint::new(rho_val, val));
                }
            }
        }
    }
    out.naive_sgp_line = vec![
        PlotPoint::new(rho_min, out.naive_sgp_prob),
        PlotPoint::new(rho_max, out.naive_sgp_prob),
    ];
    out.naive_crash_line = vec![
        PlotPoint::new(rho_min, out.naive_crash_prob),
        PlotPoint::new(rho_max, out.naive_crash_prob),
    ];
}

// [cite:clinical_trials_statistics]
