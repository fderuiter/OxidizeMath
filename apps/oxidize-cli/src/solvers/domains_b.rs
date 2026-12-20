//! Tier 3 domain solvers (part B: climate, analytics, economics, finance, medicine, actuarial, or).

use crate::io::SolverOutput;
use crate::solvers::SolverDescriptor;
use serde_json::Value;

pub(crate) fn domain_descriptors_b() -> Vec<SolverDescriptor> {
    let mk = |id, crate_name, feat, avail, description| SolverDescriptor {
        id,
        tier: "03_domains",
        crate_name,
        required_feature: Some(feat),
        available: avail,
        outputs: "json,csv",
        description,
    };
    let mut list = super::analytics::analytics_descriptors();
    list.extend([
        mk(
            "economics_replicator",
            "domain_economics",
            "economics",
            cfg!(feature = "economics"),
            "Evolutionary game theory replicator dynamics derivative",
        ),
        mk(
            "finance_black_scholes",
            "domain_finance",
            "finance",
            cfg!(feature = "finance"),
            "Black-Scholes-Merton European option pricing",
        ),
        mk(
            "medicine_pk",
            "domain_medicine",
            "medicine",
            cfg!(feature = "medicine"),
            "One-compartment oral Bateman pharmacokinetics concentration",
        ),
        mk(
            "actuarial_life",
            "domain_actuarial",
            "actuarial",
            cfg!(feature = "actuarial"),
            "Gompertz-Makeham life table whole-life net single premium",
        ),
        mk(
            "or_eoq",
            "domain_or",
            "or",
            cfg!(feature = "or"),
            "Classic Economic Order Quantity (EOQ) lot-sizing solver",
        ),
        mk(
            "climate_cera",
            "domain_climate",
            "climate",
            cfg!(feature = "climate"),
            "CERA climate-invariant encoder forward inference",
        ),
    ]);
    list
}

pub(crate) fn try_run_domain_b(id: &str, payload: &Value) -> Option<Result<SolverOutput, String>> {
    match id {
        "analytics_glicko2" => Some(super::analytics::run_analytics_glicko2(payload)),
        "analytics_roughness" => Some(super::analytics::run_analytics_roughness(payload)),
        "economics_replicator" => Some(run_economics(payload)),
        "finance_black_scholes" => Some(run_finance(payload)),
        "medicine_pk" => Some(run_medicine(payload)),
        "actuarial_life" => Some(run_actuarial(payload)),
        "or_eoq" => Some(run_or_eoq(payload)),
        "climate_cera" => Some(run_climate_cera(payload)),
        _ => None,
    }
}

#[cfg(not(feature = "economics"))]
fn run_economics(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `economics_replicator` requires `--features economics`".to_string())
}

#[cfg(feature = "economics")]
fn run_economics(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::check_finite;
    use oxidizemath::economics::game_theory::evolutionary::ReplicatorDynamics;
    use oxidizemath::{DenseMatrix, DenseVector};
    use serde::Deserialize;
    use serde_json::{Map, json};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Input {
        #[serde(default = "d_x")]
        x: f64,
    }
    fn d_x() -> f64 {
        0.4
    }

    let cfg: Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    let x = check_finite("x", cfg.x)?.clamp(0.0, 1.0);
    let payoff = DenseMatrix::from_row_slice(2, 2, &[3.0, 0.0, 5.0, 1.0]);
    let sys = ReplicatorDynamics::new(payoff).map_err(|e| format!("Replicator init: {e}"))?;
    let state = DenseVector::from_vec(vec![x, 1.0 - x]);
    let mut deriv = DenseVector::zeros(2);
    sys.derivative_in_place(&state, &mut deriv);
    let mut metrics = Map::new();
    metrics.insert("dx_dt".to_string(), json!(deriv[0]));
    metrics.insert("dy_dt".to_string(), json!(deriv[1]));
    Ok(SolverOutput {
        solver: "economics_replicator",
        metrics,
        series: vec![[x, deriv[0]]],
        obj_mesh: None,
    })
}

#[cfg(not(feature = "finance"))]
fn run_finance(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `finance_black_scholes` requires `--features finance`".to_string())
}

#[cfg(feature = "finance")]
fn run_finance(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::check_finite;
    use oxidizemath::finance::black_scholes::{BlackScholesParams, black_scholes_merton};
    use serde::Deserialize;
    use serde_json::{Map, json};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Input {
        #[serde(default = "d_s")]
        spot: f64,
        #[serde(default = "d_k")]
        strike: f64,
        #[serde(default = "d_r")]
        rate: f64,
        #[serde(default = "d_vol")]
        volatility: f64,
        #[serde(default = "d_t")]
        time_to_expiry: f64,
    }
    fn d_s() -> f64 {
        100.0
    }
    fn d_k() -> f64 {
        100.0
    }
    fn d_r() -> f64 {
        0.05
    }
    fn d_vol() -> f64 {
        0.2
    }
    fn d_t() -> f64 {
        1.0
    }

    let cfg: Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    let params = BlackScholesParams::new(
        check_finite("spot", cfg.spot)?,
        check_finite("strike", cfg.strike)?,
        check_finite("rate", cfg.rate)?,
        check_finite("volatility", cfg.volatility)?,
        check_finite("time_to_expiry", cfg.time_to_expiry)?,
    )
    .map_err(|e| format!("Invalid Black-Scholes params: {e}"))?;
    let pair = black_scholes_merton(&params);
    let mut metrics = Map::new();
    metrics.insert("call_price".to_string(), json!(pair.call.price));
    metrics.insert("put_price".to_string(), json!(pair.put.price));
    Ok(SolverOutput {
        solver: "finance_black_scholes",
        metrics,
        series: vec![[cfg.spot, pair.call.price]],
        obj_mesh: None,
    })
}

#[cfg(not(feature = "medicine"))]
fn run_medicine(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `medicine_pk` requires `--features medicine`".to_string())
}

#[cfg(feature = "medicine")]
fn run_medicine(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::check_finite;
    use oxidizemath::medicine::pharmacokinetics::{PKParameters, concentration_bateman};
    use serde::Deserialize;
    use serde_json::{Map, json};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Input {
        #[serde(default = "d_dose")]
        dose: f64,
        #[serde(default = "d_ka")]
        ka: f64,
        #[serde(default = "d_ke")]
        ke: f64,
        #[serde(default = "d_v")]
        volume: f64,
        #[serde(default = "d_t")]
        t: f64,
    }
    fn d_dose() -> f64 {
        500.0
    }
    fn d_ka() -> f64 {
        1.2
    }
    fn d_ke() -> f64 {
        0.2
    }
    fn d_v() -> f64 {
        50.0
    }
    fn d_t() -> f64 {
        2.0
    }

    let cfg: Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    let params = PKParameters::new(
        1.0,
        check_finite("dose", cfg.dose)?,
        check_finite("ka", cfg.ka)?,
        check_finite("ke", cfg.ke)?,
        check_finite("volume", cfg.volume)?,
    )
    .map_err(|e| format!("Invalid PK parameters: {e}"))?;
    let t = check_finite("t", cfg.t)?;
    let conc = concentration_bateman(&params, t);
    let mut metrics = Map::new();
    metrics.insert("t".to_string(), json!(t));
    metrics.insert("concentration".to_string(), json!(conc));
    Ok(SolverOutput {
        solver: "medicine_pk",
        metrics,
        series: vec![[t, conc]],
        obj_mesh: None,
    })
}

#[cfg(not(feature = "actuarial"))]
fn run_actuarial(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `actuarial_life` requires `--features actuarial`".to_string())
}

#[cfg(feature = "actuarial")]
fn run_actuarial(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::check_finite;
    use oxidizemath::actuarial::mortality::{GompertzMakeham, LifeTable};
    use serde::Deserialize;
    use serde_json::{Map, json};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Input {
        #[serde(default = "d_age")]
        age: usize,
        #[serde(default = "d_interest")]
        interest_rate: f64,
    }
    fn d_age() -> usize {
        40
    }
    fn d_interest() -> f64 {
        0.04
    }

    let cfg: Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    if cfg.age > 95 {
        return Err(format!("`age`={} out of bounds [0, 95]", cfg.age));
    }
    let law = GompertzMakeham::new(0.00022, 2.7e-6, 1.124)
        .map_err(|e| format!("Invalid mortality law: {e}"))?;
    let table = LifeTable::from_gompertz_makeham(&law, 0, 100, 100_000.0)
        .map_err(|e| format!("Life table build failed: {e}"))?;
    let rate = check_finite("interest_rate", cfg.interest_rate)?;
    let nsp = table
        .whole_life_nsp(cfg.age, rate)
        .map_err(|e| format!("NSP computation failed: {e}"))?;
    let annuity = table
        .annuity_due(cfg.age, rate)
        .map_err(|e| format!("Annuity computation failed: {e}"))?;
    let mut metrics = Map::new();
    metrics.insert("age".to_string(), json!(cfg.age));
    metrics.insert("whole_life_nsp".to_string(), json!(nsp));
    metrics.insert("annuity_due".to_string(), json!(annuity));
    Ok(SolverOutput {
        solver: "actuarial_life",
        metrics,
        series: vec![[cfg.age as f64, nsp]],
        obj_mesh: None,
    })
}

#[cfg(not(feature = "or"))]
fn run_or_eoq(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `or_eoq` requires `--features or`".to_string())
}

#[cfg(feature = "or")]
fn run_or_eoq(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::check_finite;
    use oxidizemath::or::inventory::solve_eoq;
    use serde::Deserialize;
    use serde_json::{Map, json};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Input {
        #[serde(default = "d_demand")]
        annual_demand: f64,
        #[serde(default = "d_order")]
        ordering_cost: f64,
        #[serde(default = "d_hold")]
        holding_cost: f64,
    }
    fn d_demand() -> f64 {
        1000.0
    }
    fn d_order() -> f64 {
        50.0
    }
    fn d_hold() -> f64 {
        2.0
    }

    let cfg: Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    let res = solve_eoq(
        check_finite("annual_demand", cfg.annual_demand)?,
        check_finite("ordering_cost", cfg.ordering_cost)?,
        check_finite("holding_cost", cfg.holding_cost)?,
    )
    .map_err(|e| format!("EOQ solve failed: {e}"))?;
    let mut metrics = Map::new();
    metrics.insert("order_quantity".to_string(), json!(res.order_quantity));
    metrics.insert("total_cost".to_string(), json!(res.total_cost));
    Ok(SolverOutput {
        solver: "or_eoq",
        metrics,
        series: vec![[res.order_quantity, res.total_cost]],
        obj_mesh: None,
    })
}

#[cfg(not(feature = "climate"))]
fn run_climate_cera(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `climate_cera` requires `--features climate`".to_string())
}

#[cfg(feature = "climate")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ClimateCeraInput {
    #[serde(default = "cera_levels")]
    num_levels: usize,
}
#[cfg(feature = "climate")]
fn cera_levels() -> usize {
    6
}

#[cfg(feature = "climate")]
fn build_cera_profile(
    batch_size: usize,
    num_levels: usize,
    in_channels: usize,
) -> oxidizemath::engine_linalg::DenseMatrix<f32> {
    use oxidizemath::engine_linalg::DenseMatrix as DMatrix;
    let rows = batch_size * num_levels;
    let denom = (num_levels.saturating_sub(1).max(1)) as f32;
    DMatrix::<f32>::from_fn(rows, in_channels, |row, col| {
        let batch = (row / num_levels) as f32;
        let level_frac = (row % num_levels) as f32 / denom;
        if col == 0 {
            1.0 - 0.35 * level_frac + 0.05 * batch
        } else {
            0.2 + 0.6 * (1.0 - level_frac) * (1.0 + 0.1 * batch)
        }
    })
}

#[cfg(feature = "climate")]
fn cera_default_config(num_levels: usize) -> oxidizemath::climate::config::CeraConfig {
    oxidizemath::climate::config::CeraConfig {
        in_channels: 2,
        latent_channels: 4,
        aligned_channels: 2,
        num_levels,
        output_size: 3,
        epochs: 1,
        batch_size: 2,
        learning_rate: 0.01,
        lambda_pred: 1.0,
        lambda_emd: 0.1,
    }
}

#[cfg(feature = "climate")]
fn run_climate_cera(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::check_finite;
    use oxidizemath::climate::cera::Cera;
    use serde_json::{Map, json};

    let cfg: ClimateCeraInput =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    if !(2..=32).contains(&cfg.num_levels) {
        return Err(format!(
            "`num_levels`={} out of bounds [2, 32]",
            cfg.num_levels
        ));
    }
    let model = Cera::new(cera_default_config(cfg.num_levels))
        .map_err(|e| format!("CERA init failed: {e}"))?;
    let profile = build_cera_profile(
        model.config.batch_size,
        model.config.num_levels,
        model.config.in_channels,
    );
    let preds = model
        .try_predict(&profile)
        .map_err(|e| format!("CERA prediction failed: {e}"))?;
    let n = preds.len().max(1) as f64;
    let sum: f64 = preds.iter().map(|&v| f64::from(v)).sum();
    let sum_sq: f64 = preds.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let pred_mean = check_finite("pred_mean", sum / n)?;
    let pred_l2_norm = check_finite("pred_l2_norm", sum_sq.sqrt())?;
    let series: Vec<[f64; 2]> = preds
        .iter()
        .enumerate()
        .map(|(idx, &v)| [idx as f64, f64::from(v)])
        .collect();
    let mut metrics = Map::new();
    metrics.insert("num_levels".to_string(), json!(model.config.num_levels));
    metrics.insert(
        "latent_channels".to_string(),
        json!(model.config.latent_channels),
    );
    metrics.insert(
        "aligned_channels".to_string(),
        json!(model.config.aligned_channels),
    );
    metrics.insert("pred_rows".to_string(), json!(preds.nrows()));
    metrics.insert("pred_cols".to_string(), json!(preds.ncols()));
    metrics.insert("pred_mean".to_string(), json!(pred_mean));
    metrics.insert("pred_l2_norm".to_string(), json!(pred_l2_norm));
    Ok(SolverOutput {
        solver: "climate_cera",
        metrics,
        series,
        obj_mesh: None,
    })
}
