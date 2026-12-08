#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::state::{BsmPlotMetric, PortfolioWorkbenchState};
use egui_plot::PlotPoint;
use math_explorer::pure_math::statistics::black_scholes::{
    black_scholes_merton, BlackScholesPair, BlackScholesParams, OptionGreeks,
};
use math_explorer::pure_math::statistics::ou_process::{
    estimate_ou_params, EulerMaruyama, MomentumType, OuAnalyzer, OuParams, PerformanceStats,
    TimeStep,
};
use math_explorer::rng::OxidizeRng;

const BSM_SWEEP_STEPS: usize = 100;

#[derive(Debug, Clone, Default)]
pub struct OuEngineCache {
    pub forecast_stats: Option<PerformanceStats>,
    pub momentum: Option<MomentumType>,
    pub half_life: f64,
    pub p05_band: Vec<PlotPoint>,
    pub p50_band: Vec<PlotPoint>,
    pub p95_band: Vec<PlotPoint>,
    pub mean_curve: Vec<PlotPoint>,
    pub eq_line: Vec<PlotPoint>,
    pub sample_paths: Vec<(String, Vec<PlotPoint>)>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct BsmEngineCache {
    pub pair: Option<BlackScholesPair>,
    pub call_curve: Vec<PlotPoint>,
    pub put_curve: Vec<PlotPoint>,
    pub call_marker: Vec<PlotPoint>,
    pub put_marker: Vec<PlotPoint>,
    pub error: Option<String>,
}

pub fn recompute_ou(state: &PortfolioWorkbenchState) -> OuEngineCache {
    let mut out = OuEngineCache::default();
    let (mu, theta, sigma) = (state.ou_mu, state.ou_theta, state.ou_sigma);

    let params = match OuParams::from_values(mu, theta, sigma) {
        Ok(p) => p,
        Err(e) => {
            out.error = Some(format!("Invalid OU parameters: {e}"));
            return out;
        }
    };
    let dt = match TimeStep::new(state.ou_dt) {
        Ok(d) => d,
        Err(e) => {
            out.error = Some(format!("Invalid OU dt: {e}"));
            return out;
        }
    };
    let analyzer = OuAnalyzer::new(params, dt);
    out.momentum = Some(analyzer.momentum_type());
    out.half_life = std::f64::consts::LN_2 / theta.max(1e-6);

    let mut forecast_rng = OxidizeRng::new(state.seed);
    out.forecast_stats = Some(analyzer.monte_carlo_forecast(
        state.ou_x0,
        state.ou_horizon,
        state.ou_paths,
        Some(mu),
        &mut forecast_rng,
    ));

    populate_ou_cones(
        &mut out,
        params,
        dt,
        state.ou_x0,
        state.ou_horizon,
        state.ou_paths,
        state.seed,
    );
    out
}

fn populate_ou_cones(
    out: &mut OuEngineCache,
    params: OuParams,
    dt: TimeStep,
    x0: f64,
    horizon: f64,
    n_paths: usize,
    seed: u64,
) {
    let n_steps = ((horizon / dt.value()).ceil() as usize).clamp(4, 1_000);
    let solver = EulerMaruyama::new(params, dt);
    let mut rng = OxidizeRng::new(seed).with_stream(3);
    let paths = solver.simulate_paths(x0, n_steps, n_paths, &mut rng);
    let mut slice_vals = vec![0.0; n_paths];
    let mu = params.mu.value();
    let theta = params.theta.value();

    for step in 0..=n_steps {
        let t = step as f64 * dt.value();
        for (p_idx, path) in paths.iter().enumerate() {
            slice_vals[p_idx] = path[step];
        }
        slice_vals.sort_unstable_by(f64::total_cmp);
        let p05 = slice_vals[((n_paths as f64 * 0.05) as usize).min(n_paths - 1)];
        let p50 = slice_vals[n_paths / 2];
        let p95 = slice_vals[((n_paths as f64 * 0.95) as usize).min(n_paths - 1)];
        let exact_mean = mu + (x0 - mu) * (-theta * t).exp();

        out.p05_band.push(PlotPoint::new(t, p05));
        out.p50_band.push(PlotPoint::new(t, p50));
        out.p95_band.push(PlotPoint::new(t, p95));
        out.mean_curve.push(PlotPoint::new(t, exact_mean));
    }
    let t_end = n_steps as f64 * dt.value();
    out.eq_line = vec![PlotPoint::new(0.0, mu), PlotPoint::new(t_end, mu)];
    for (idx, path) in paths.iter().take(3).enumerate() {
        let pts = path
            .iter()
            .enumerate()
            .map(|(s, &v)| PlotPoint::new(s as f64 * dt.value(), v))
            .collect();
        out.sample_paths
            .push((format!("Sample Path {}", idx + 1), pts));
    }
}

pub fn recompute_bsm(state: &PortfolioWorkbenchState) -> BsmEngineCache {
    let mut out = BsmEngineCache::default();
    let params = match BlackScholesParams::with_dividend_yield(
        state.bsm_spot,
        state.bsm_strike,
        state.risk_free_rate,
        state.bsm_dividend,
        state.bsm_vol,
        state.bsm_expiry,
    ) {
        Ok(p) => p,
        Err(e) => {
            out.error = Some(format!("Invalid Black-Scholes parameters: {e}"));
            return out;
        }
    };
    let pair = black_scholes_merton(&params);
    let extract = |g: &OptionGreeks| match state.bsm_metric {
        BsmPlotMetric::Prices => g.price,
        BsmPlotMetric::Delta => g.delta,
        BsmPlotMetric::Gamma => g.gamma,
        BsmPlotMetric::Vega => g.vega,
        BsmPlotMetric::Theta => g.theta,
        BsmPlotMetric::Rho => g.rho,
    };
    out.call_marker
        .push(PlotPoint::new(state.bsm_spot, extract(&pair.call)));
    out.put_marker
        .push(PlotPoint::new(state.bsm_spot, extract(&pair.put)));

    let s_min = (0.45 * state.bsm_strike).max(0.5);
    let s_max = 1.55 * state.bsm_strike;
    for i in 0..=BSM_SWEEP_STEPS {
        let s = s_min + (s_max - s_min) * (i as f64 / BSM_SWEEP_STEPS as f64);
        if let Ok(sp) = BlackScholesParams::with_dividend_yield(
            s,
            state.bsm_strike,
            state.risk_free_rate,
            state.bsm_dividend,
            state.bsm_vol,
            state.bsm_expiry,
        ) {
            let p = black_scholes_merton(&sp);
            out.call_curve.push(PlotPoint::new(s, extract(&p.call)));
            out.put_curve.push(PlotPoint::new(s, extract(&p.put)));
        }
    }
    out.pair = Some(pair);
    out
}

pub fn calibrate_ou_from_returns(returns: &[f64], dt: f64) -> Option<(f64, f64, f64)> {
    if returns.len() < 4 {
        return None;
    }
    let est = estimate_ou_params(returns, dt).ok()?;
    Some((est.mu.value(), est.theta.value(), est.sigma.value()))
}

// [cite:clinical_trials_statistics]
