#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::state::{CovEstimatorChoice, EconomicsState};
use oxidizemath::economics::econometrics::{
    fit_2sls, fit_gmm, fit_ols_with_workspace, fit_twfe_did, fit_zip_count_em, CovarianceType,
};
use oxidizemath::economics::macroeconomics::{
    filter_dsge_states, solve_aiyagari_equilibrium, solve_dsge_bk, AiyagariConfig,
    BlanchardKahnStatus, DsgeKalmanModel,
};
use oxidizemath::engine_linalg::OwnedByteArena;
use oxidizemath::engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use oxidizemath::pure_math::statistics::zip_regression::Count;

#[derive(Default)]
/// `EconometricsCache` (a struct).
pub struct EconometricsCache {
    /// `error` (a struct field).
    pub error: Option<String>,
    /// `ols_slope` (a struct field).
    pub ols_slope: f64,
    /// `ols_se` (a struct field).
    pub ols_se: f64,
    /// `ols_r2` (a struct field).
    pub ols_r2: f64,
    /// `tsls_slope` (a struct field).
    pub tsls_slope: f64,
    /// `gmm_hansen_j` (a struct field).
    pub gmm_hansen_j: f64,
    /// `gmm_j_p` (a struct field).
    pub gmm_j_p: f64,
    /// `did_att` (a struct field).
    pub did_att: f64,
    /// `did_p` (a struct field).
    pub did_p: f64,
    /// `zip_aic` (a struct field).
    pub zip_aic: f64,
    /// `scatter_pts` (a struct field).
    pub scatter_pts: Vec<[f64; 2]>,
    /// `ols_fit_line` (a struct field).
    pub ols_fit_line: Vec<[f64; 2]>,
    /// `tsls_fit_line` (a struct field).
    pub tsls_fit_line: Vec<[f64; 2]>,
}

#[derive(Default)]
/// `MacroeconomicsCache` (a struct).
pub struct MacroeconomicsCache {
    /// `error` (a struct field).
    pub error: Option<String>,
    /// `dsge_status` (a struct field).
    pub dsge_status: String,
    /// `dsge_stable` (a struct field).
    pub dsge_stable: usize,
    /// `dsge_unstable` (a struct field).
    pub dsge_unstable: usize,
    /// `aiyagari_r` (a struct field).
    pub aiyagari_r: f64,
    /// `aiyagari_w` (a struct field).
    pub aiyagari_w: f64,
    /// `aiyagari_k` (a struct field).
    pub aiyagari_k: f64,
    /// `wealth_dist` (a struct field).
    pub wealth_dist: Vec<[f64; 2]>,
    /// `kalman_states` (a struct field).
    pub kalman_states: Vec<[f64; 2]>,
}

fn to_cov_type(choice: CovEstimatorChoice) -> CovarianceType {
    match choice {
        CovEstimatorChoice::Classical => CovarianceType::Classical,
        CovEstimatorChoice::Hc0 => CovarianceType::Hc0,
        CovEstimatorChoice::Hc1 => CovarianceType::Hc1,
        CovEstimatorChoice::Hc2 => CovarianceType::Hc2,
        CovEstimatorChoice::Hc3 => CovarianceType::Hc3,
        CovEstimatorChoice::NeweyWest => CovarianceType::NeweyWest { max_lag: 3 },
    }
}

fn pseudo_norm(seed: &mut u64) -> f64 {
    let mut s = 0.0;
    for _ in 0..6 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s += ((*seed >> 11) as f64) / ((1_u64 << 53) as f64);
    }
    (s - 3.0) * 2.0_f64.sqrt()
}

fn fit_did_and_zip(state: &EconomicsState, cov: CovarianceType) -> (f64, f64, f64) {
    let n_units = 6;
    let n_periods = 4;
    let mut did_y = Vec::with_capacity(n_units * n_periods);
    let mut treat = Vec::with_capacity(n_units * n_periods);
    let mut seed: u64 = 777;
    for u in 0..n_units {
        for t in 0..n_periods {
            let d = if u >= 3 && t >= 2 { 1.0 } else { 0.0 };
            let noise = pseudo_norm(&mut seed) * 0.25;
            did_y.push(1.0 + 0.4 * (u as f64) + 0.3 * (t as f64) + state.did_effect * d + noise);
            treat.push(d);
        }
    }
    let did = fit_twfe_did(n_units, n_periods, &did_y, &treat, None, cov).ok();

    let n_zip = 24;
    let mut counts = Vec::with_capacity(n_zip);
    let mut xz = DMatrix::zeros(n_zip, 2);
    for i in 0..n_zip {
        let xi = (i as f64) / (n_zip as f64) - 0.5;
        xz[(i, 0)] = 1.0;
        xz[(i, 1)] = xi;
        let c: u32 = if i % 4 == 0 { 0 } else { (1 + (i % 5)) as u32 };
        counts.push(Count::new(c));
    }
    let zip = fit_zip_count_em(counts, xz.clone(), xz, 40, 1e-6).ok();

    (
        did.as_ref().map_or(f64::NAN, |d| d.treatment_effect),
        did.as_ref().map_or(f64::NAN, |d| d.p_value),
        zip.as_ref().map_or(f64::NAN, |z| z.aic),
    )
}

struct IvSample {
    x: DMatrix<f64>,
    z: DMatrix<f64>,
    y: DVector<f64>,
    scatter_pts: Vec<[f64; 2]>,
    x_min: f64,
    x_max: f64,
}

fn simulate_iv_sample(state: &EconomicsState) -> IvSample {
    let n = state.sample_size.clamp(20, 200);
    let mut x = DMatrix::zeros(n, 2);
    let mut z = DMatrix::zeros(n, 3);
    let mut y = DVector::zeros(n);
    let mut scatter_pts = Vec::with_capacity(n);
    let mut seed: u64 = 2026;
    let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        let z1 = pseudo_norm(&mut seed);
        let z2 = pseudo_norm(&mut seed);
        let u = pseudo_norm(&mut seed) * state.noise_std;
        let xi = 0.8 * z1 + 0.45 * z2 + state.endogeneity * u + 0.25 * pseudo_norm(&mut seed);
        let yi = 1.2 + state.true_slope * xi + u;
        x[(i, 0)] = 1.0;
        x[(i, 1)] = xi;
        z[(i, 0)] = 1.0;
        z[(i, 1)] = z1;
        z[(i, 2)] = z2;
        y[i] = yi;
        x_min = x_min.min(xi);
        x_max = x_max.max(xi);
        scatter_pts.push([xi, yi]);
    }
    IvSample {
        x,
        z,
        y,
        scatter_pts,
        x_min,
        x_max,
    }
}

/// `compute_econometrics` (a function).
pub fn compute_econometrics(state: &EconomicsState) -> EconometricsCache {
    let cov = to_cov_type(state.cov_choice);
    let sample = simulate_iv_sample(state);
    let mut arena = OwnedByteArena::with_capacity(64 * 1024);
    let ols = match fit_ols_with_workspace(&sample.x, &sample.y, cov, &mut arena) {
        Ok(r) => r,
        Err(e) => {
            return EconometricsCache {
                error: Some(e.to_string()),
                ..Default::default()
            }
        }
    };
    let tsls = match fit_2sls(&sample.x, &sample.z, &sample.y, cov) {
        Ok(r) => r,
        Err(e) => {
            return EconometricsCache {
                error: Some(e.to_string()),
                ..Default::default()
            }
        }
    };
    let gmm = fit_gmm(&sample.x, &sample.z, &sample.y).ok();
    let (did_att, did_p, zip_aic) = fit_did_and_zip(state, cov);
    let line = |b0: f64, b1: f64| {
        vec![
            [sample.x_min, b0 + b1 * sample.x_min],
            [sample.x_max, b0 + b1 * sample.x_max],
        ]
    };

    EconometricsCache {
        error: None,
        ols_slope: ols.coefficients[1],
        ols_se: ols.std_errors[1],
        ols_r2: ols.r_squared,
        tsls_slope: tsls.coefficients[1],
        gmm_hansen_j: gmm.as_ref().map_or(f64::NAN, |g| g.hansen_j),
        gmm_j_p: gmm.as_ref().map_or(f64::NAN, |g| g.j_p_value),
        did_att,
        did_p,
        zip_aic,
        scatter_pts: sample.scatter_pts,
        ols_fit_line: line(ols.coefficients[0], ols.coefficients[1]),
        tsls_fit_line: line(tsls.coefficients[0], tsls.coefficients[1]),
    }
}

fn run_kalman_filter(persistence: f64) -> Vec<[f64; 2]> {
    let model = DsgeKalmanModel {
        transition: DMatrix::from_row_slice(2, 2, &[persistence, 0.0, 0.2, 0.5]),
        measurement: DMatrix::from_row_slice(1, 2, &[1.0, 0.5]),
        process_cov: DMatrix::from_row_slice(2, 2, &[0.05, 0.0, 0.0, 0.05]),
        measurement_cov: DMatrix::from_row_slice(1, 1, &[0.08]),
    };
    let obs: Vec<DVector<f64>> = (0..24)
        .map(|t| {
            DVector::from_vec(vec![
                (t as f64 * 0.45).sin() + 0.25 * (t as f64 * 0.9).cos(),
            ])
        })
        .collect();
    let filtered = filter_dsge_states(model, DVector::zeros(2), DMatrix::identity(2, 2), &obs)
        .unwrap_or_default();
    filtered
        .iter()
        .enumerate()
        .map(|(t, v)| [t as f64, v[0]])
        .collect()
}

struct AiyagariSummary {
    interest_rate: f64,
    wage: f64,
    aggregate_capital: f64,
    wealth_dist: Vec<[f64; 2]>,
}

fn solve_aiyagari_view(state: &EconomicsState) -> Result<AiyagariSummary, String> {
    let n_a = 16;
    let asset_grid: Vec<f64> = (0..n_a).map(|i| (i as f64) * 1.2).collect();
    let cfg = AiyagariConfig {
        beta: state.aiyagari_beta,
        sigma: state.aiyagari_sigma,
        capital_share: state.aiyagari_alpha,
        depreciation: state.aiyagari_delta,
        asset_grid: asset_grid.clone(),
        income_states: vec![0.7, 1.3],
        income_transition: vec![vec![0.85, 0.15], vec![0.15, 0.85]],
        max_rate_iters: 30,
        rate_tol: 1e-4,
    };
    let hank = solve_aiyagari_equilibrium(&cfg).map_err(|e| e.to_string())?;
    let wealth_dist = asset_grid
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let mass = hank.stationary_distribution.get(i).copied().unwrap_or(0.0)
                + hank
                    .stationary_distribution
                    .get(n_a + i)
                    .copied()
                    .unwrap_or(0.0);
            [a, mass]
        })
        .collect();
    Ok(AiyagariSummary {
        interest_rate: hank.interest_rate,
        wage: hank.wage,
        aggregate_capital: hank.aggregate_capital,
        wealth_dist,
    })
}

/// `compute_macroeconomics` (a function).
pub fn compute_macroeconomics(state: &EconomicsState) -> MacroeconomicsCache {
    let a_lead = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
    let b_curr = DMatrix::from_row_slice(
        2,
        2,
        &[state.dsge_persistence, 0.0, -0.5, state.dsge_taylor_phi],
    );
    let c_shock = DMatrix::from_row_slice(2, 1, &[1.0, 0.0]);
    let dsge = match solve_dsge_bk(&a_lead, &b_curr, &c_shock, 1, 1e-6) {
        Ok(r) => r,
        Err(e) => {
            return MacroeconomicsCache {
                error: Some(e.to_string()),
                ..Default::default()
            }
        }
    };
    let dsge_status = match dsge.status {
        BlanchardKahnStatus::UniqueSaddlePath => "Unique Saddle Path".into(),
        BlanchardKahnStatus::Indeterminate => "Indeterminate (Sunspots)".into(),
        BlanchardKahnStatus::Explosive => "Explosive (No Solution)".into(),
    };
    let aiyagari = match solve_aiyagari_view(state) {
        Ok(v) => v,
        Err(e) => {
            return MacroeconomicsCache {
                error: Some(e),
                ..Default::default()
            }
        }
    };

    MacroeconomicsCache {
        error: None,
        dsge_status,
        dsge_stable: dsge.n_stable,
        dsge_unstable: dsge.n_unstable,
        aiyagari_r: aiyagari.interest_rate,
        aiyagari_w: aiyagari.wage,
        aiyagari_k: aiyagari.aggregate_capital,
        wealth_dist: aiyagari.wealth_dist,
        kalman_states: run_kalman_filter(state.dsge_persistence),
    }
}

// [cite:economics]
