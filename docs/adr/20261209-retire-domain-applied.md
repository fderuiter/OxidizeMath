# ADR 20261209: Retire `domain_applied` into Target Domain Crates and Preserve Facade Shims

## Status

Accepted

## Context

The legacy Tier-3 crate `crates/03_domains/domain_applied` retained three leftover modules (`algorithms/sorting`, `algorithms/kalman` plant observer models, and `engineering/upo_control`), blocking completion of the five-tier workspace decomposition. Keeping `domain_applied` also forced `domain_medicine` to duplicate `pk_rhs_and_jac` and `pk_q_diag` with a drifted covariance floor, left `KalmanSystem` implementations without state-slice bounds checks or `alloc_ok` annotations, allowed `information_theoretic_bound` to return negative values for `n <= 2`, and kept dead dependencies in `domain_applied/Cargo.toml`.

## Decision

1. Move `algorithms/sorting` into `domain_cs::cs::algorithms::sorting` and fix `information_theoretic_bound` so `n <= 1` returns `0.0`, `n == 2` returns `1.0`, and Stirling values clamp to `0.0`.
2. Move `PkKalmanModel` and `pk_rhs_and_jac` into `domain_medicine::medicine::pharmacokinetics::kalman`, unifying `pk_rhs_and_jac`, `pk_q_diag`, and the canonical `PK_MIN_COV_DIAG = engine_diffeq::ekf::MIN_COV_DIAG` covariance floor with `PkClosedLoopTwin`.
3. Move `SeirKalmanModel` and `seir_rhs_and_jac` into `domain_epidemiology::epidemiology::compartmental::kalman`.
4. Move `LorenzKalmanModel`, `lorenz_rhs_and_jac`, and `upo_control` into `domain_physics::physics::chaos::{kalman, upo_control}` so UPO control and Lorenz Kalman models stay in one Tier-3 crate with zero peer-domain edges.
5. Share `nalgebra`-gated `DVector`/`DMatrix` helper conversions in `engine_diffeq::ekf`, validate state slice lengths before indexing in all three `KalmanSystem` implementations, and annotate allocating `KalmanSystem` methods with `#[verified_engine::verified(alloc_ok = "batch_alloc")]`.
6. Retire `crates/03_domains/domain_applied`, remove its workspace and baseline entries, transfer its 9 doctest floors in `verification_whitelist.toml` to the receiving crates, and retain backward-compatible `oxidizemath::applied` and `oxidizemath::error::AppliedError` compatibility shims gated on the owning domain features.

## Consequences

- `domain_applied` is removed from the workspace with zero Tier-3 peer-domain edges and zero direct `nalgebra` dependencies in Tier-3 crates.
- Downstream consumers using `oxidizemath::applied` or `math_explorer::applied` remain source-compatible while migrating to canonical domain paths.
- API baselines and `docs/architecture/system_overview.md` are regenerated to reflect the retired crate and relocated public items.
