# `domain_economics`

`domain_economics` is the Tier 3 (`03_domains`) economic modeling, econometrics, time series, macroeconomics, game theory, and social choice crate of OxidizeMath.

## 1. Overview & Architecture

`domain_economics` sits strictly in Tier 3 (`03_domains`) with zero sideways dependencies on peer `domain_*` crates and zero direct dependencies on `nalgebra`, `statrs`, or `rustfft`:

- **Game Theory & Mechanism Design (`economics::game_theory`)**: Nash / Lemke-Howson / Braess equilibria, evolutionary and graph-structured replicator dynamics, mean-field games, Myerson (1981) optimal reserve pricing (including lower-tail boundary handling and quantile-space convex-hull ironing), and multi-item combinatorial / unit-demand VCG auctions.
- **Econometrics (`economics::econometrics`)**: Workspace-backed OLS with Classical, White `HC0`–`HC3`, and Newey-West `HAC` covariance estimators, `2SLS`, two-step efficient linear `GMM` with Hansen $J$-test, two-way fixed-effects `DiD`, and covariate Zero-Inflated Poisson (`ZIP`) count inference.
- **Time Series (`economics::time_series`)**: `VAR(p)`, Cholesky `SVAR` impulse responses, Forecast-Error Variance Decomposition (`FEVD`), `ARCH(q)`, and `GARCH(1, 1)`.
- **Macroeconomics (`economics::macroeconomics`)**: Blanchard-Kahn linear rational-expectations `DSGE` solver backed by Tier 2 `#![no_std]` `engine_linalg::qz`, discrete-time Aiyagari / `HANK` stationary equilibrium solver backed by `engine_opt::dp`, and state-space Kalman filtering via `engine_diffeq::kalman`.
- **Social Choice (`economics::social_choice`)**: Condorcet pairwise matrices, Schulze beatpaths, Borda count, Instant-Runoff Voting (`IRV`), Gale-Shapley stable matching, and cooperative Shapley values.

See `docs/math_specs/domain_economics.md` and `docs/math_specs/game_theory.md` for governing equations, peer-reviewed citations, stability bounds, and domains of validity.

## 2. Developer Instructions

Run the crate's unit, integration, and documentation tests:

```bash
cargo test -p domain_economics
cargo test --doc -p domain_economics
```

Quick example computing a Myerson optimal reserve price:

```rust
# use domain_economics::__doctest_facade as oxidizemath;
use oxidizemath::economics::game_theory::mechanism_design::distribution::Uniform;
use oxidizemath::economics::game_theory::mechanism_design::optimal_reserve_price;

let dist = Uniform::new(0.0, 100.0).unwrap();
let r_star = optimal_reserve_price(&dist, 0.0, 100.0);
assert!((r_star - 50.0).abs() < 1e-4);
```
