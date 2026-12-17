//! Discrete-time Aiyagari / `HANK` stationary equilibrium solver backed by `engine_opt::dp`
//! Howard policy iteration and state-space Kalman filtering via `engine_diffeq::kalman`.
// [cite:economics]

use crate::error::MacroeconomicsError;
use engine_diffeq::kalman::{KalmanFilter, KalmanModel};
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use engine_opt::ScalarWorkspace;
use engine_opt::dp::{
    DiscreteMdp, HowardDpConfig, dp_infinite_workspace_len, solve_infinite_horizon_dp,
};

/// Configuration for a discrete-time Aiyagari / `HANK` heterogeneous-agent economy.
#[derive(Debug, Clone)]
pub struct AiyagariConfig {
    /// Household discount factor $\beta \in (0, 1)$.
    pub beta: f64,
    /// CRRA risk-aversion coefficient $\sigma > 0$.
    pub sigma: f64,
    /// Cobb-Douglas capital share $\alpha \in (0, 1)$.
    pub capital_share: f64,
    /// Capital depreciation rate $\delta \in (0, 1)$.
    pub depreciation: f64,
    /// Discrete asset grid $a_0 < a_1 < \dots < a_{n_a - 1}$.
    pub asset_grid: Vec<f64>,
    /// Idiosyncratic labor productivity states $e_0, \dots, e_{n_e - 1} > 0$.
    pub income_states: Vec<f64>,
    /// Row-stochastic Markov transition matrix $\Pi$ (`n_e x n_e`).
    pub income_transition: Vec<Vec<f64>>,
    /// Maximum bisection iterations for clearing the capital market.
    pub max_rate_iters: usize,
    /// Interest-rate market-clearing tolerance.
    pub rate_tol: f64,
}

/// Stationary general equilibrium of an Aiyagari / `HANK` heterogeneous-agent economy.
#[derive(Debug, Clone)]
pub struct HankEquilibrium {
    /// Market-clearing real interest rate $r^*$.
    pub interest_rate: f64,
    /// Equilibrium wage rate $w^*$.
    pub wage: f64,
    /// Aggregate stationary wealth / capital stock $K^* = \sum_{a, e} \mu(a, e) a$.
    pub aggregate_capital: f64,
    /// Optimal next-period asset index policy $\pi^*(a, e)$ (length `n_a * n_e`).
    pub asset_policy: Vec<usize>,
    /// Value function $V(a, e)$ (length `n_a * n_e`).
    pub value_function: Vec<f64>,
    /// Stationary joint distribution $\mu(a, e)$ summing to `1.0` (length `n_a * n_e`).
    pub stationary_distribution: Vec<f64>,
}

struct HouseholdMdp<'a> {
    cfg: &'a AiyagariConfig,
    r: f64,
    w: f64,
}

impl HouseholdMdp<'_> {
    fn utility(&self, c: f64) -> f64 {
        if c <= 1e-10 {
            -1e6
        } else if (self.cfg.sigma - 1.0).abs() < 1e-8 {
            c.ln()
        } else {
            (c.powf(1.0 - self.cfg.sigma) - 1.0) / (1.0 - self.cfg.sigma)
        }
    }
}

impl DiscreteMdp for HouseholdMdp<'_> {
    fn num_states(&self) -> usize {
        self.cfg.asset_grid.len() * self.cfg.income_states.len()
    }

    fn num_actions(&self) -> usize {
        self.cfg.asset_grid.len()
    }

    fn visit_transitions<F>(&self, state: usize, action: usize, mut visitor: F)
    where
        F: FnMut(f64, usize, f64, bool),
    {
        let n_a = self.cfg.asset_grid.len();
        let e_idx = state / n_a;
        let a_idx = state % n_a;
        let cash =
            (1.0 + self.r) * self.cfg.asset_grid[a_idx] + self.w * self.cfg.income_states[e_idx];
        let c = cash - self.cfg.asset_grid[action];
        let u = self.utility(c);
        for (e_next, &prob) in self.cfg.income_transition[e_idx].iter().enumerate() {
            if prob > 0.0 {
                visitor(prob, e_next * n_a + action, u, false);
            }
        }
    }
}

fn compute_stationary_distribution(cfg: &AiyagariConfig, policy: &[usize]) -> Vec<f64> {
    let n_a = cfg.asset_grid.len();
    let n_e = cfg.income_states.len();
    let n_s = n_a * n_e;
    let mut dist = vec![1.0 / (n_s as f64); n_s];
    let mut next = vec![0.0_f64; n_s];

    for _ in 0..2000 {
        next.fill(0.0);
        for e in 0..n_e {
            for a in 0..n_a {
                let s = engine_linalg::mat_idx(e, a, n_a);
                let a_next = policy[s];
                let mass = dist[s];
                for (e_next, &p) in cfg.income_transition[e].iter().enumerate() {
                    next[engine_linalg::mat_idx(e_next, a_next, n_a)] += mass * p;
                }
            }
        }
        let mut diff = 0.0_f64;
        for i in 0..n_s {
            diff = diff.max((next[i] - dist[i]).abs());
            dist[i] = next[i];
        }
        if diff < 1e-11 {
            break;
        }
    }
    let total: f64 = dist.iter().sum();
    if total > 0.0 {
        for p in &mut dist {
            *p /= total;
        }
    }
    dist
}

fn aggregate_labor_supply(cfg: &AiyagariConfig) -> f64 {
    let n_e = cfg.income_states.len();
    let mut pi = vec![1.0 / (n_e as f64); n_e];
    let mut next = vec![0.0_f64; n_e];
    for _ in 0..500 {
        next.fill(0.0);
        for (i, &pi_i) in pi.iter().enumerate() {
            for (j, &p) in cfg.income_transition[i].iter().enumerate() {
                next[j] += pi_i * p;
            }
        }
        pi.copy_from_slice(&next);
    }
    pi.iter().zip(&cfg.income_states).map(|(p, e)| p * e).sum()
}

type HouseholdRateResult = (f64, f64, Vec<usize>, Vec<f64>, Vec<f64>);

fn solve_household_for_rate(
    cfg: &AiyagariConfig,
    r: f64,
    agg_l: f64,
) -> Result<HouseholdRateResult, MacroeconomicsError> {
    let alpha = cfg.capital_share;
    let delta = cfg.depreciation;
    let k_over_l = (alpha / (r + delta)).powf(1.0 / (1.0 - alpha));
    let w = (1.0 - alpha) * k_over_l.powf(alpha);
    let k_demand = k_over_l * agg_l;

    let mdp = HouseholdMdp { cfg, r, w };
    let n_s = mdp.num_states();
    let n_a = mdp.num_actions();
    let dp_cfg = HowardDpConfig {
        gamma: cfg.beta,
        max_sweeps: 64,
        tolerance: 1e-9,
    };
    let mut values = vec![0.0_f64; n_s];
    let mut q_table = vec![0.0_f64; n_s * n_a];
    let mut policy = vec![0_usize; n_s];
    let mut ws_buf = vec![0.0_f64; dp_infinite_workspace_len(n_s, n_a)];
    let mut ws = ScalarWorkspace::new(&mut ws_buf);
    solve_infinite_horizon_dp(
        &mdp,
        &dp_cfg,
        &mut values,
        &mut q_table,
        &mut policy,
        &mut ws,
    )?;

    let dist = compute_stationary_distribution(cfg, &policy);
    let k_supply: f64 = (0..n_s).map(|s| dist[s] * cfg.asset_grid[s % n_a]).sum();
    Ok((k_supply - k_demand, w, policy, values, dist))
}

/// Computes the stationary general equilibrium of an Aiyagari / `HANK` model via
/// Howard policy iteration (`engine_opt::dp`) and interest-rate bisection.
///
/// Solves the household Bellman equation
/// $$V(a, e) = \max_{a' \in \mathcal{A}} \left\{ u\big((1 + r)a + w e - a'\big) + \beta \sum_{e'} \Pi(e, e') V(a', e') \right\}$$
/// and clears aggregate capital $K^s(r) = \sum_{a,e} \mu(a,e)\,a = K^d(r)$ as specified in
/// `docs/math_specs/domain_economics.md` (Aiyagari, 1994, DOI `10.2307/2118417`).
///
/// # Stability
/// Contraction modulus of Howard policy iteration is bounded by $\beta \in (0, 1)$;
/// the outer interest-rate bisection brackets $r \in (-\delta, \beta^{-1} - 1)$ monotonically.
///
/// # Domain of Validity
/// Requires $0 < \beta < 1$, $\sigma > 0$, $\alpha \in (0, 1)$, $\delta \in (0, 1)$,
/// at least two strictly increasing asset grid points, and a row-stochastic income transition matrix.
pub fn solve_aiyagari_equilibrium(
    cfg: &AiyagariConfig,
) -> Result<HankEquilibrium, MacroeconomicsError> {
    if cfg.beta <= 0.0 || cfg.beta >= 1.0 || cfg.sigma <= 0.0 || cfg.asset_grid.len() < 2 {
        return Err(MacroeconomicsError::InvalidParameter {
            name: "beta_or_grid",
            value: cfg.beta,
        });
    }
    let agg_l = aggregate_labor_supply(cfg);
    let mut r_lo = -cfg.depreciation + 0.005;
    let mut r_hi = (1.0 / cfg.beta - 1.0) - 0.0005;
    let mut r_mid = 0.5 * (r_lo + r_hi);
    let mut last_res = None;

    for _ in 0..cfg.max_rate_iters.max(1) {
        r_mid = 0.5 * (r_lo + r_hi);
        let (excess_k, w, policy, values, dist) = solve_household_for_rate(cfg, r_mid, agg_l)?;
        last_res = Some((w, policy, values, dist));
        if excess_k.abs() < cfg.rate_tol || (r_hi - r_lo) < cfg.rate_tol {
            break;
        }
        if excess_k > 0.0 {
            r_hi = r_mid;
        } else {
            r_lo = r_mid;
        }
    }

    let (wage, asset_policy, value_function, stationary_distribution) =
        last_res.ok_or(MacroeconomicsError::NonConvergence {
            reason: "failed to evaluate household equilibrium",
        })?;
    let n_a = cfg.asset_grid.len();
    let aggregate_capital = stationary_distribution
        .iter()
        .enumerate()
        .map(|(s, &p)| p * cfg.asset_grid[s % n_a])
        .sum();

    Ok(HankEquilibrium {
        interest_rate: r_mid,
        wage,
        aggregate_capital,
        asset_policy,
        value_function,
        stationary_distribution,
    })
}

/// Linear Gaussian state-space wrapper bridging `DSGE` solutions to `engine_diffeq::kalman`.
///
/// Implements the discrete-time state-space dynamics
/// $$x_{t+1} = F x_t + w_t, \quad y_t = H x_t + v_t, \quad w_t \sim \mathcal{N}(0, Q),\; v_t \sim \mathcal{N}(0, R)$$
/// documented in `docs/math_specs/domain_economics.md` (Kalman, 1960, DOI `10.1115/1.3662552`).
///
/// # Stability
/// Covariance updates remain symmetric positive semi-definite when $Q \succeq 0$ and $R \succ 0$.
///
/// # Domain of Validity
/// Requires square $F, Q \in \mathbb{R}^{n \times n}$, $H \in \mathbb{R}^{m \times n}$,
/// and symmetric positive-definite measurement noise covariance $R \in \mathbb{R}^{m \times m}$.
#[derive(Debug, Clone)]
pub struct DsgeKalmanModel {
    /// State transition matrix $F$ (`n x n`).
    pub transition: DMatrix<f64>,
    /// Measurement matrix $H$ (`m x n`).
    pub measurement: DMatrix<f64>,
    /// Process shock covariance $Q$ (`n x n`).
    pub process_cov: DMatrix<f64>,
    /// Measurement noise covariance $R$ (`m x m`).
    pub measurement_cov: DMatrix<f64>,
}

impl KalmanModel<f64> for DsgeKalmanModel {
    fn transition_matrix(&self, _dt: f64) -> DMatrix<f64> {
        self.transition.clone()
    }
    fn measurement_matrix(&self) -> DMatrix<f64> {
        self.measurement.clone()
    }
    fn process_noise(&self, _dt: f64) -> DMatrix<f64> {
        self.process_cov.clone()
    }
    fn measurement_noise(&self) -> DMatrix<f64> {
        self.measurement_cov.clone()
    }
}

/// Runs discrete-time Kalman state filtering over macroeconomic observations using `engine_diffeq::kalman`.
pub fn filter_dsge_states(
    model: DsgeKalmanModel,
    initial_state: DVector<f64>,
    initial_cov: DMatrix<f64>,
    observations: &[DVector<f64>],
) -> Result<Vec<DVector<f64>>, MacroeconomicsError> {
    let mut kf = KalmanFilter::builder(model, 1.0)
        .initial_state(initial_state)
        .initial_covariance(initial_cov)
        .build()?;
    let mut filtered = Vec::with_capacity(observations.len());
    for obs in observations {
        kf.predict();
        kf.update(obs)?;
        filtered.push(kf.state.clone());
    }
    Ok(filtered)
}
