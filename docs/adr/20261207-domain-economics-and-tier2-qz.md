# ADR 20261207: Introduce `domain_economics` and Tier 2 `engine_linalg::qz`

## Status

Accepted

## Context

OxidizeMath lacked a dedicated Tier 3 `domain_economics` crate for econometrics, multivariate time series, linear rational-expectations `DSGE` and heterogeneous-agent `HANK` macroeconomics, and social choice. Meanwhile, 116 strategic game-theory and mechanism-design signatures resided in `domain_applied::game_theory` with a lower-tail virtual-valuation bug (`+v` when density vanished below `1e-9`), sealed blanket `ValuationDistribution`, and no convex-hull ironing; `pure_math::statistics::zip_regression` lacked covariate `fit_em`/`fit_mle` estimators and discarded sample variance in `simple_zip_fit`; and Tier 2 `engine_linalg` lacked a `#![no_std]` generalized real Schur (`QZ`) decomposition for singular matrix pencils.

## Decision

1. **Tier 2 `engine_linalg::qz`**: Add a `#![no_std]`, zero-allocation generalized real Schur (`QZ`) decomposition (`qz_schur`, `qz_reorder_by`, `qz_reorder_stable`) and `SolverWorkspace`-backed `nalgebra_ops::decomposition` wrappers for regular and singular matrix pencils.
2. **Tier 3 `domain_economics`**: Create `crates/03_domains/domain_economics` with `tier = "03_domains"`, `facade_module = "economics"`, `maturity = "Validated"`, zero peer `domain_*` edges, and zero direct `nalgebra` dependencies (routing linear algebra through `engine_linalg`).
3. **Relocate `game_theory`**: Move `domain_applied::applied::game_theory` (`Validated` maturity) into `domain_economics::economics::game_theory`, unseal `ValuationDistribution`, return `f64::NEG_INFINITY` when lower-tail density vanishes with $F(v) < 1$, add Myerson (1981) quantile-space convex-hull ironing and multi-item `VCG` Clarke pivot mechanisms, and preserve backward compatibility via `#[cfg(feature = "economics")] pub use ::domain_economics::economics::game_theory;` inside `oxidizemath::applied`.
4. **Repair `pure_math` ZIP estimators**: Fix `simple_zip_fit` using exact method-of-moments $\lambda = \mu + s^2/\mu - 1$ while preserving all `Certified` `0.5.0` signatures, and add covariate `ZipRegression::fit_em` and `ZipRegression::fit_mle`.
5. **Specifications & Baseline**: Add `docs/math_specs/domain_economics.md` and `docs/math_specs/game_theory.md`, register `economics` across `traceability.toml`, `oxidizemath`, `math_explorer`, and `math_explorer_gui`, and regenerate the sharded API baseline.

## Consequences

- `domain_economics` is isolated behind `--features economics` with zero sideways `domain_*` dependencies.
- `engine_linalg` passes `xtask check-no-std` on host and `thumbv7em-none-eabihf` with full `QZ` support.
- `Beta(4.0, 4.0)` through `Beta(8.0, 8.0)` and irregular bimodal mixtures recover exact Myerson reserves and revenue without reserve collapse.
