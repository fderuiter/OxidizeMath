# `engine_prob`

Canonical `#![no_std]` Tier 2 probability distributions, conjugate Bayesian inference, preallocated zero-allocation MCMC/HMC/NUTS/ADVI solvers, and optimal transport engine for OxidizeMath.

## 1. Overview & Architecture

`engine_prob` lives in Tier 2 (`02_engines`) of OxidizeMath's strict five-tier downward DAG (`apps -> 04_bindings -> 03_domains -> 02_engines -> 01_pure -> 00_foundation`), depending only on Tier 0/1 substrates (`math_commons`, `math_rng`, `math_diagnostics`, `verified_engine`, `libm`, and optional `engine_symbolic` for Wengert-tape AD).

- **Continuous & Discrete Distributions**: Unified `LogDensity`, `Quantile`, `SeededSampler`, `ContinuousDistribution`, and `DiscreteDistribution` traits covering 11 continuous families (`Normal`, `LogNormal`, `StudentT`, `ChiSquared`, `Beta`, `Gamma`, `Exponential`, `Uniform`, `Weibull`, `Gpd`, `Gev`) and 7 discrete families (`Bernoulli`, `Binomial`, `Geometric`, `Poisson`, `NegativeBinomial`, `Zip`, `Categorical`).
- **Conjugate Bayesian Models**: Exact closed-form updates, credible intervals, posterior predictives, and log marginal likelihoods (`BetaBinomial`, `GammaPoisson`, `NormalNormal`, `NormalInverseGamma`, `DirichletMultinomial<const K: usize>`).
- **Zero-Allocation MCMC & Variational Inference**: Caller-supplied scratch-buffer `RandomWalkMh`, `hmc_sample_into` (with optional `TapeLogDensity`), `nuts_sample_into`, `mean_field_advi_into`, and Vehtari `split_r_hat` / `effective_sample_size` diagnostics.
- **Optimal Transport**: Zero-allocation 1D Wasserstein-1 (`wasserstein_1d_into`, `wasserstein_1d_f32_inplace`) and log-domain Sinkhorn-Knopp (`sinkhorn_ot_into`).

## 2. Developer Instructions

```rust
use engine_prob::{BetaBinomial, ContinuousDistribution, Normal, Quantile};

let normal = Normal::new(0.0, 1.0).unwrap();
assert!((normal.cdf(0.0) - 0.5).abs() < 1e-12);
assert!((normal.quantile(0.5).unwrap()).abs() < 1e-12);

let post = BetaBinomial::new(1.0, 1.0).unwrap().update(7, 10).unwrap();
assert!((post.posterior_mean() - 8.0 / 12.0).abs() < 1e-12);
```

### Build & Verification Commands

- Bare-metal `#![no_std]` check: `cargo check -p engine_prob --no-default-features --target thumbv7em-none-eabihf`
- Full feature & zero-allocation test suite: `cargo test -p engine_prob --all-features -- --test-threads=1`
- Canonical mathematical specification: [`docs/math_specs/engine_prob.md`](../../../docs/math_specs/engine_prob.md)
