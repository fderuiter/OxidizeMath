//! # Statistical Modeling & Stochastic Analysis
//!
//! A comprehensive suite of statistical tools designed for stochastic modeling,
//! risk analysis, and advanced data science.
//!
//! ## Core Domains
//!
//! ### Competitive & Match Score Modeling
//! *   **[Match Score Models](match_models)**: Bounded 2D score grids for independent Poisson,
//!     Karlis-Ntzoufras bivariate Poisson, and calibrated Dixon-Coles models with exact 1X2, DNB,
//!     Asian handicap, Over/Under, and BTTS pricing.
//! *   **[Wagering Primitives](wager_types)**: Shared validated `Odds`, `BankrollFraction`, and
//!     `UnitInterval` primitives used by `match_models`, `ruin`, `validation`, and `domain_finance`.
//!
//! ### Stochastic Processes
//! *   **[Markov Chains](markov)**: Discrete-Time (DTMC), Continuous-Time (CTMC), and Hidden Markov Models (HMM).
//! *   **[Ornstein-Uhlenbeck](ou_process)**: Mean-reverting processes for continuous-time stochastic modeling.
//! *   **[Poisson Arrival Processes](poisson)**: Homogeneous and thinning-based inhomogeneous Poisson arrival processes.
//! *   **[Queueing Systems](queueing)**: Markovian $M/M/1$ and $M/M/c$ Erlang-C birth-death steady-state models.
//!
//! ### Risk, Solvency & Calibration
//! *   **[Calibration & Proper Scoring Rules](calibration)**: Brier score with Murphy decomposition,
//!     dataset log-loss, Gaussian and ensemble `CRPS`, `ECE`/`MCE` reliability curves, `ROC`/`PR-AUC`,
//!     and post-hoc Platt, temperature, and `PAVA` isotonic recalibrators.
//! *   **[Statistical Risk & Drawdown](risk)**: Zero-allocation Historical (Acerbi-Tasche), Parametric Gaussian,
//!     and 4th-order Cornish-Fisher `VaR`/`CVaR`, `Sharpe`/`Sortino`/`Calmar` ratios, and underwater drawdown metrics.
//! *   **[Risk of Ruin & Solvency](ruin)**: Exact Gambler's Ruin, Cramér-Lundberg adjustment coefficients,
//!     proportional-Kelly drawdown barrier bounds, and zero-allocation Monte Carlo bankroll ensembles.
//! *   **[Edge Validation & Calibration](validation)**: Closing Line Value (CLV), market vigorish removal,
//!     Brier/log-loss proper scoring rules, and realized yield statistical significance.
//!
//! ### Advanced Data Analysis
//! *   **[Monte Carlo & Variance Reduction](monte_carlo)**: Preallocated workspaces for IID, antithetic, control-variate, Kong-`ESS` importance sampling, Latin Hypercube, and randomized QMC.
//! *   **[Quasi-Monte Carlo (QMC)](qmc)**: Prime-base Halton and Joe-Kuo Sobol low-discrepancy sequences with Cranley-Patterson shifts.
//! *   **[Nonparametric Bootstrap](bootstrap)**: Preallocated `Percentile` and jackknife-accelerated `BCa` confidence intervals.
//! *   **[Topological Data Analysis (TDA)](tda)**: Uses persistent homology to find structural features (holes, voids)
//!     in high-dimensional point clouds.
//! *   **[ZIP Regression](zip_regression)**: Zero-Inflated Poisson models for count data with excess zeros.
//! *   **[Regression](regression)**: Standard multivariate linear regression.

pub mod bootstrap;
pub mod calibration;
pub mod markov;
pub mod match_models;
pub mod monte_carlo;
pub mod ou_process;
/// Homogeneous and inhomogeneous Poisson arrival processes.
pub mod poisson;
pub mod qmc;
/// Markovian birth-death queueing models ($M/M/1$ and $M/M/c$ Erlang-C).
pub mod queueing;
pub mod regression;
pub mod risk;
pub mod ruin;
pub mod tda;
pub mod validation;
pub mod wager_types;
pub mod zip_regression;

// [cite:clinical_trials_statistics]
