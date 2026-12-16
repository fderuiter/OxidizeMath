//! Tier 2 probability engine solver backed by `oxidizemath::engine_prob`.

use crate::io::{SolverOutput, check_finite, check_grid_size};
use oxidizemath::engine_prob::{BetaBinomial, ContinuousDistribution};
use serde::Deserialize;
use serde_json::{Map, Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbBetaBinomialInput {
    #[serde(default = "d_alpha")]
    alpha: f64,
    #[serde(default = "d_beta")]
    beta: f64,
    #[serde(default = "d_successes")]
    successes: u64,
    #[serde(default = "d_trials")]
    trials: u64,
    #[serde(default = "d_credible_level")]
    credible_level: f64,
    #[serde(default = "d_grid_points")]
    grid_points: usize,
}

fn d_alpha() -> f64 {
    1.0
}
fn d_beta() -> f64 {
    1.0
}
fn d_successes() -> u64 {
    7
}
fn d_trials() -> u64 {
    10
}
fn d_credible_level() -> f64 {
    0.95
}
fn d_grid_points() -> usize {
    21
}

pub(crate) fn run_prob_beta_binomial(payload: &Value) -> Result<SolverOutput, String> {
    let cfg: ProbBetaBinomialInput = serde_json::from_value(payload.clone())
        .map_err(|e| format!("Invalid prob_beta_binomial input: {e}"))?;
    let alpha = check_finite("alpha", cfg.alpha)?;
    let beta = check_finite("beta", cfg.beta)?;
    let level = check_finite("credible_level", cfg.credible_level)?;
    let grid_points = check_grid_size("grid_points", cfg.grid_points, 2)?;

    let prior =
        BetaBinomial::new(alpha, beta).map_err(|e| format!("Invalid Beta-Binomial prior: {e}"))?;
    let post = prior
        .update(cfg.successes, cfg.trials)
        .map_err(|e| format!("Beta-Binomial update failed: {e}"))?;
    let ci = post
        .credible_interval(level)
        .map_err(|e| format!("Credible interval failed: {e}"))?;
    let log_ml = prior
        .log_marginal_likelihood(cfg.successes, cfg.trials)
        .map_err(|e| format!("Log marginal likelihood failed: {e}"))?;
    let dist = post
        .posterior()
        .map_err(|e| format!("Posterior Beta distribution failed: {e}"))?;

    let mut series = Vec::with_capacity(grid_points);
    for i in 0..grid_points {
        let theta = (i as f64) / ((grid_points - 1) as f64);
        let density = dist.pdf(theta);
        series.push([theta, if density.is_finite() { density } else { 0.0 }]);
    }

    let mut metrics = Map::new();
    metrics.insert("posterior_alpha".to_string(), json!(post.alpha()));
    metrics.insert("posterior_beta".to_string(), json!(post.beta()));
    metrics.insert("posterior_mean".to_string(), json!(post.posterior_mean()));
    metrics.insert("credible_lower".to_string(), json!(ci.lower));
    metrics.insert("credible_upper".to_string(), json!(ci.upper));
    metrics.insert("log_marginal_likelihood".to_string(), json!(log_ml));
    Ok(SolverOutput {
        solver: "prob_beta_binomial",
        metrics,
        series,
        obj_mesh: None,
    })
}
