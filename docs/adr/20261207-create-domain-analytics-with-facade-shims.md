# ADR: Create `domain_analytics` Tier 3 Crate with `#[cfg(feature = "analytics")]` Facade Shims

## Status

Accepted — 2026-12-07

## Context

Prior to this change, sports rating systems (`elo`, `glicko2`), bookmaker market pricing (`market_pricing`), calibrated 2D score-grid match models (`match_models`), and the satirical `favoritism` model were scattered across `domain_finance`, `pure_math`, and `domain_applied`. Meanwhile, OxidizeMath lacked a dedicated Tier 3 domain for scientific analytics, multi-competitor rankings, psychometrics, mathematical demography, quantitative stylometry, and mathematical music theory.

Additionally, `dixon_coles_rho_bounds` in `match_models` had swapped lower/upper feasibility expressions and `calibration.rs` clamped $\rho$ to `[-0.129476, 0.129476]`, preventing high-scoring match MLEs from converging to their true negative $\rho$ optimum.

## Decision

1. **Create `crates/03_domains/domain_analytics`**:
   - Tier 3 crate (`tier = "03_domains"`, `facade_role = "domain"`, `facade_module = "analytics"`, `maturity = "Validated"`, `wasm_target = true`).
   - Strictly downward dependency DAG with **zero peer `domain_*` edges** and **no direct `nalgebra` dependency** (uses `engine_linalg` with its `nalgebra` feature and `engine_opt` for Levenberg-Marquardt).
2. **Relocate Existing Solvers & Fix Dixon-Coles Bounds**:
   - Move `elo`, `glicko2`, and `market_pricing` out of `domain_finance` (decoupling `market_pricing/ev.rs` from `domain_finance::kelly` via `pure_math::pure_math::statistics::wager_types`).
   - Move `match_models` and `error/sports.rs` out of `pure_math`, fixing `dixon_coles_rho_bounds` to $\bigl(-\frac{1}{\max(\lambda,\mu)}, \min(\frac{1}{\lambda\mu}, 1)\bigr)$ and clamping MLE $\rho$ to the exact feasible interior.
   - Move `favoritism` (preserving `Experimental` maturity) out of `domain_applied`.
3. **Implement Five New Analytics Sub-Domains**:
   - `rankings` (Plackett-Luce & Bradley-Terry), `psychometrics` (1PL/2PL/3PL IRT, Samejima GRM, EAP/MAP, Fisher CAT, Cronbach's $\alpha$, McDonald's $\omega$), `demography` (Leslie/Lefkovitch, Euler-Lotka, SVD Lee-Carter), `stylometry` (Burrows's Delta, Yule's $K$, Zipf-Mandelbrot, n-grams), and `music_theory` (prime-limit tuning, Tonnetz, Bjorklund Euclidean rhythms, Plomp-Levelt roughness), all verified zero-allocation on hot loops via `OwnedByteArena` and `VerifiedAllocator`.
4. **Facade Shims & Feature Isolation**:
   - Expose `oxidizemath::analytics` and preserve legacy paths `oxidizemath::pure_math::statistics::{elo, glicko2, market_pricing, match_models}` and `oxidizemath::applied::favoritism` under `#[cfg(feature = "analytics")]`.
   - Keep `dep:domain_analytics` strictly out of `oxidizemath/pure_math` and all peer domain features.

## Consequences

- `domain_finance`, `domain_applied`, and `pure_math` become cleaner and more cohesive with zero peer domain coupling.
- Callers enabling `--features analytics` retain backward-compatible import paths while gaining the canonical `oxidizemath::analytics` namespace.
- Certified API baselines are regenerated (`regenerate-baseline --allow-breaking-certified`) to record the relocation of `match_models` from `pure_math` to `domain_analytics`.
