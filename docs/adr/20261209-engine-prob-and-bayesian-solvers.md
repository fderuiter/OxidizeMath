# ADR 20261209: Canonical `#![no_std]` Tier 2 `engine_prob`, `rand_distr` Ban, and `ProbabilityBayesianTab`

## Status

Accepted (2026-12-09)

## Context

Probability distributions, special functions, and Bayesian/optimal-transport primitives were previously fragmented across `pure_math`, `rand_distr` (external crate), and four domain crates (`domain_economics`, `domain_actuarial`, `domain_medicine`, `domain_climate`). At the same time, OxidizeMath lacked a canonical `#![no_std]` Tier 2 engine for conjugate Bayesian models, zero-allocation MCMC/HMC/NUTS/ADVI inference, and entropic optimal transport, and `math_explorer_gui` lacked an interactive Probability & Bayesian workbench.

## Decision

1. **Promote `#![no_std]` Special Functions & Categorical Sampling to Tier 1 (`math_commons`)**:
   - Added `math_commons::special_functions` (`ln_gamma`, `ln_beta`, `digamma`, `erf`, `erfc`, `erfc_inv`, `reg_lower_incomplete_gamma`, `reg_incomplete_beta`) and `math_commons::math_kernel::types::sample_categorical_index`.
   - Delegated `pure_math::pure_math::special_functions::gamma_beta` to `math_commons::special_functions` while preserving the strict downward DAG (`pure_math` never depends on Tier 2 `engine_prob`).
2. **Eliminate and Fail-Closed Ban `rand_distr`**:
   - Replaced all remaining production `rand_distr` usages in `pure_math` (`exact_solver.rs`, `hmm/generation.rs`) and `domain_finance` (`parlay.rs`) with `math_commons::math_kernel::types::{sample_standard_normal, sample_categorical_index}`.
   - Removed `rand_distr` from workspace `Cargo.toml` and added `("rand_distr", ...)` to `FORBIDDEN_EXTERNAL_DEPS` in `apps/unified_verification/src/dag_gate.rs` with unit policy coverage.
3. **Introduce Tier 2 `#![no_std]` `crates/02_engines/engine_prob`**:
   - Unified traits (`LogDensity`, `Quantile`, `SeededSampler`, `ContinuousDistribution`, `DiscreteDistribution`) and typed `ProbError`.
   - 11 continuous distributions (`Normal`, `LogNormal`, `StudentT`, `ChiSquared`, `Beta`, `Gamma`, `Exponential`, `Uniform`, `Weibull`, `Gpd`, `Gev`) and 7 discrete distributions (`Bernoulli`, `Binomial`, `Geometric`, `Poisson`, `NegativeBinomial`, `Zip`, `Categorical`/`CategoricalOwned`).
   - 5 conjugate Bayesian models (`BetaBinomial`, `GammaPoisson`, `NormalNormal`, `NormalInverseGamma`, `DirichletMultinomial<const K: usize>`).
   - Zero-allocation preallocated MCMC/VI solvers (`RandomWalkMh`, `hmc_sample_into`, `nuts_sample_into`, `mean_field_advi_into`, `split_r_hat`, `effective_sample_size`, `summarize_chains`) with optional `engine_symbolic::ReverseTape` AD integration (`TapeLogDensity`).
   - Zero-allocation 1D Wasserstein-1 and log-domain Sinkhorn optimal transport (`engine_prob::ot`).
4. **Consolidate Siloed Domain Implementations**:
   - Delegated `domain_economics` (`mechanism_design_dist.rs`), `#![no_std]` `domain_actuarial` (`gpd.rs`, `gev.rs`), `domain_medicine` (`freesurfer/segmentation.rs`), and `domain_climate` (`loss.rs`) to `engine_prob` without breaking public domain APIs or `#![no_std]` compatibility.
5. **Re-export & Add Interactive GUI Workbench**:
   - Re-exported `engine_prob` and `ProbError` from `oxidizemath` (and transitively `math_explorer`).
   - Added auto-discovered `ProbabilityBayesianTab` in `apps/math_explorer_gui` with `DistributionExplorerTool`, `ConjugateUpdaterTool`, and `McmcDiagnosticsTool`, 6 starter presets, 3-theme WCAG palettes, and `AccessKit` graphics semantics.

## Consequences

- Zero remaining production dependencies on `rand_distr`; `check-dag` fails closed if `rand_distr` is reintroduced.
- Both `engine_prob` and `domain_actuarial` build cleanly for bare-metal `thumbv7em-none-eabihf` with `--no-default-features`.
- All hot-path sampling, MCMC, ADVI, and OT kernels are verified zero-allocation under `VerifiedAllocator`.
