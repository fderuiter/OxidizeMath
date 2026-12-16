//! Tier 3 analytics domain solvers (`analytics_glicko2` and `analytics_roughness`).

use crate::io::SolverOutput;
use crate::solvers::SolverDescriptor;
use serde_json::Value;

pub(crate) fn analytics_descriptors() -> Vec<SolverDescriptor> {
    vec![
        SolverDescriptor {
            id: "analytics_glicko2",
            tier: "03_domains",
            crate_name: "domain_analytics",
            required_feature: Some("analytics"),
            available: cfg!(feature = "analytics"),
            outputs: "json,csv",
            description: "Glicko-2 competitive rating, deviation, and volatility update",
        },
        SolverDescriptor {
            id: "analytics_roughness",
            tier: "03_domains",
            crate_name: "domain_analytics",
            required_feature: Some("analytics"),
            available: cfg!(feature = "analytics"),
            outputs: "json,csv",
            description: "Plomp-Levelt psychoacoustic pair roughness calculator",
        },
    ]
}

#[cfg(not(feature = "analytics"))]
pub(crate) fn run_analytics_glicko2(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `analytics_glicko2` requires `--features analytics`".to_string())
}

#[cfg(feature = "analytics")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GlickoMatchInput {
    opponent_rating: f64,
    #[serde(default = "d_opp_rd")]
    opponent_rd: f64,
    score: f64,
}

#[cfg(feature = "analytics")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Glicko2Input {
    #[serde(default = "d_rating")]
    rating: f64,
    #[serde(default = "d_rd")]
    rating_deviation: f64,
    #[serde(default = "d_vol")]
    volatility: f64,
    #[serde(default = "d_tau")]
    tau: f64,
    #[serde(default = "d_matches")]
    matches: Vec<GlickoMatchInput>,
}

#[cfg(feature = "analytics")]
fn d_rating() -> f64 {
    1500.0
}
#[cfg(feature = "analytics")]
fn d_rd() -> f64 {
    350.0
}
#[cfg(feature = "analytics")]
fn d_opp_rd() -> f64 {
    300.0
}
#[cfg(feature = "analytics")]
fn d_vol() -> f64 {
    0.06
}
#[cfg(feature = "analytics")]
fn d_tau() -> f64 {
    0.5
}
#[cfg(feature = "analytics")]
fn d_matches() -> Vec<GlickoMatchInput> {
    vec![GlickoMatchInput {
        opponent_rating: 1700.0,
        opponent_rd: 300.0,
        score: 1.0,
    }]
}

#[cfg(feature = "analytics")]
pub(crate) fn run_analytics_glicko2(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::{check_finite, check_grid_size};
    use oxidizemath::analytics::glicko2::{
        GlickoPlayer, MatchResult, Rating, RatingDeviation, SystemConstant, Volatility,
        update_rating,
    };
    use serde_json::{Map, json};

    let cfg: Glicko2Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    if !cfg.matches.is_empty() {
        check_grid_size("matches.len", cfg.matches.len(), 1)?;
    }
    let player = GlickoPlayer::new(
        Rating::new(check_finite("rating", cfg.rating)?)
            .map_err(|e| format!("Invalid rating: {e}"))?,
        RatingDeviation::new(check_finite("rating_deviation", cfg.rating_deviation)?)
            .map_err(|e| format!("Invalid rating_deviation: {e}"))?,
        Volatility::new(check_finite("volatility", cfg.volatility)?)
            .map_err(|e| format!("Invalid volatility: {e}"))?,
    );
    let tau = SystemConstant::new(check_finite("tau", cfg.tau)?)
        .map_err(|e| format!("Invalid tau: {e}"))?;
    let mut results = Vec::with_capacity(cfg.matches.len());
    for m in &cfg.matches {
        let opp = GlickoPlayer::new(
            Rating::new(check_finite("opponent_rating", m.opponent_rating)?)
                .map_err(|e| format!("Invalid opponent_rating: {e}"))?,
            RatingDeviation::new(check_finite("opponent_rd", m.opponent_rd)?)
                .map_err(|e| format!("Invalid opponent_rd: {e}"))?,
            Volatility::default(),
        );
        let res = MatchResult::new(opp, check_finite("score", m.score)?)
            .map_err(|e| format!("Invalid match result: {e}"))?;
        results.push(res);
    }
    let updated = update_rating(&player, &results, &tau)
        .map_err(|e| format!("Glicko-2 update failed: {e}"))?;
    let mut metrics = Map::new();
    metrics.insert("rating".to_string(), json!(updated.rating.value()));
    metrics.insert(
        "rating_deviation".to_string(),
        json!(updated.rating_deviation.value()),
    );
    metrics.insert("volatility".to_string(), json!(updated.volatility.value()));
    metrics.insert(
        "rating_delta".to_string(),
        json!(updated.rating.value() - cfg.rating),
    );
    metrics.insert("matches_played".to_string(), json!(results.len()));
    Ok(SolverOutput {
        solver: "analytics_glicko2",
        metrics,
        series: vec![[0.0, cfg.rating], [1.0, updated.rating.value()]],
        obj_mesh: None,
    })
}

#[cfg(not(feature = "analytics"))]
pub(crate) fn run_analytics_roughness(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `analytics_roughness` requires `--features analytics`".to_string())
}

#[cfg(feature = "analytics")]
pub(crate) fn run_analytics_roughness(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::check_finite;
    use oxidizemath::analytics::music_theory::roughness::{Partial, plomp_levelt_pair_roughness};
    use serde::Deserialize;
    use serde_json::{Map, json};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Input {
        #[serde(default = "d_f1")]
        f1_hz: f64,
        #[serde(default = "d_f2")]
        f2_hz: f64,
    }
    fn d_f1() -> f64 {
        440.0
    }
    fn d_f2() -> f64 {
        466.16
    }

    let cfg: Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    let p1 = Partial::new(check_finite("f1_hz", cfg.f1_hz)?, 1.0)
        .map_err(|e| format!("Invalid partial 1: {e}"))?;
    let p2 = Partial::new(check_finite("f2_hz", cfg.f2_hz)?, 1.0)
        .map_err(|e| format!("Invalid partial 2: {e}"))?;
    let roughness = plomp_levelt_pair_roughness(p1, p2)
        .map_err(|e| format!("Roughness calculation failed: {e}"))?;
    let mut metrics = Map::new();
    metrics.insert("roughness".to_string(), json!(roughness));
    Ok(SolverOutput {
        solver: "analytics_roughness",
        metrics,
        series: vec![[cfg.f2_hz - cfg.f1_hz, roughness]],
        obj_mesh: None,
    })
}
