# `domain_finance`

Tier 3 vertical domain crate (`crates/03_domains/domain_finance`) providing verified quantitative finance, optimal wagering, derivative pricing, dependence modeling, and competitive rating solvers for OxidizeMath.

## 1. Overview & Architecture

`domain_finance` sits at Tier 3 (`03_domains`) in OxidizeMath's strict five-tier downward DAG (`apps -> 04_bindings -> 03_domains -> 02_engines -> 01_pure -> 00_foundation`). It delegates all Cholesky factorizations and PSD decompositions to `#![no_std]` `engine_linalg`, depends on zero direct `nalgebra`, `rustfft`, or `statrs` crates, and is re-exported to consumers through `oxidizemath::finance` (and compatibility shims under `oxidizemath::pure_math::statistics` and `oxidizemath::applied::portfolio`).

### Modules

- `finance::portfolio`: Markowitz mean-variance portfolio optimization, unconstrained and long-only efficient frontiers, and tangency portfolios backed by `engine_linalg::cholesky_factor`.
- `finance::kelly`: Single-bet, push, quarter-line, mutually exclusive market, simultaneous slate, drawdown-constrained, and covariance-adjusted Kelly sizing.
- `finance::black_scholes`: European Black-Scholes-Merton option pricing, analytical Greeks, and implied volatility inversion.
- `finance::copula`: Multivariate Gaussian copula dependence modeling, PSD correlation Cholesky via `engine_linalg::cholesky_semidefinite`, and zero-allocation correlated parlay simulation.
- `finance::market_pricing`: Bookmaker overround removal (multiplicative, additive, power, Shin), `+EV` evaluation, Dutching, hedging, and spread/total middles.
- `finance::elo` & `finance::glicko2`: Competitive rating systems with validated parameter domains.

### Quickstart Example

```rust
# use domain_finance::__doctest_facade as oxidizemath;
use oxidizemath::finance::kelly::{Odds, UnitInterval, kelly_fraction};

let prob = UnitInterval::new(0.55).unwrap();
let odds = Odds::new(2.0).unwrap();
let f = kelly_fraction(&prob, &odds).unwrap().value();
assert!((f - 0.10).abs() < 1e-12);
```

## 2. Developer Instructions

Run the crate's unit, integration, and zero-allocation verification tests:

```bash
cargo test -p domain_finance --all-targets
```

Run isolated facade verification through `oxidizemath`:

```bash
cargo test -p oxidizemath --no-default-features --features finance
```

All public mathematical models and solvers follow the 4-part mathematical docstring contract documented in [`docs/math_specs/domain_finance.md`](../../../docs/math_specs/domain_finance.md).
