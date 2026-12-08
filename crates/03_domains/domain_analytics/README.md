# `domain_analytics`

> **Maturity Tier:** `Validated` — deterministic scientific analytics, multi-competitor ranking, psychometrics, mathematical demography, quantitative stylometry, mathematical music theory, and competitive sports/market pricing solvers backed by [`docs/math_specs/domain_analytics.md`](../../../docs/math_specs/domain_analytics.md) and zero-allocation `OwnedByteArena` verification under `VerifiedAllocator`.

## 1. Overview & Architecture

`domain_analytics` is an isolated Tier 3 scientific domain crate (`crates/03_domains/domain_analytics`) with strictly downward dependencies on Tier 0–2 crates (`math_memory`, `math_scalars`, `math_diagnostics`, `scientific_metadata`, `verified_engine`, `math_commons`, `pure_math`, `engine_linalg`, `engine_opt`) and **zero peer `domain_*` dependencies**.

It exposes ten sub-domains under `oxidizemath::analytics` (gated by `--features analytics`):

- **`rankings`**: Stagewise Plackett-Luce and pairwise Bradley-Terry log-likelihood, exact Fisher information, Hunter's MM estimator, and damped Cholesky Newton-Raphson solver.
- **`psychometrics`**: `1PL`, `2PL`, and `3PL` Item Response Theory, Samejima Graded Response Model (`GRM`), `EAP` and `MAP` ability estimation, zero-allocation Fisher-information Computerized Adaptive Testing (`CAT`), Cronbach's $\alpha$, and McDonald's $\omega$.
- **`demography`**: Age-structured `LeslieMatrix` and stage-structured `LefkovitchMatrix` projections, Euler-Lotka net reproductive rate ($R_0$) and intrinsic growth rate ($r$) solvers, and thin-SVD `LeeCarterModel` mortality forecasting.
- **`stylometry`**: Burrows's Delta authorship attribution, Yule's characteristic $K$, `ZipfMandelbrotFit` via `engine_opt::fit::levenberg_marquardt`, and preallocated FNV-1a character/word $n$-gram attribution.
- **`music_theory`**: Exact rational prime-limit tuning lattices, Pythagorean and syntonic commas, neo-Riemannian Tonnetz `P`/`L`/`R` involutions, Bjorklund Euclidean rhythms, and Plomp-Levelt sensory roughness.
- **`elo`**, **`glicko2`**, **`market_pricing`**, **`match_models`**, and **`favoritism`** (`Experimental`): Relocated sports ratings, bookmaker devigging/hedging/arbitrage, 2D Poisson/bivariate-Poisson/Dixon-Coles match models, and favoritism scoring, preserved under legacy `oxidizemath::pure_math::statistics::*` and `oxidizemath::applied::favoritism` facade shims when `analytics` is enabled.

## 2. Developer Instructions

Run unit tests, integration tests, and doctests for `domain_analytics`:

```bash
cargo test -p domain_analytics --all-targets
cargo test -p domain_analytics --doc
```

Verify isolated single-domain feature compilation through the public facade:

```bash
cargo test -p oxidizemath --no-default-features --features analytics
```

All hot-loop solvers take caller-owned `math_memory::OwnedByteArena` workspaces and are verified for zero heap allocations under `verified_engine::allocator::VerifiedAllocator`.

Quick example evaluating a Plackett-Luce stagewise ordering probability:

```rust
# use domain_analytics::__doctest_facade as oxidizemath;
use oxidizemath::analytics::rankings::plackett_luce_order_probability;

let worths = [4.0, 2.0, 1.2, 0.8];
let prob = plackett_luce_order_probability(&worths, &[0, 1, 2, 3]).unwrap();
assert!((prob - 0.15).abs() < 1e-12);
```
