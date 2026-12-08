# ADR: Promote Core Solvers to Tier 2 Engines and Split Vertical Domains (`domain_finance`, `domain_medicine`)

- **Date**: 2026-12-07
- **Status**: Accepted
- **Workspace Release**: `0.5.0`

## Context

Prior to `0.5.0`, several numerical kernels and domain verticals were duplicated or co-located across tiers:

1. Stack-allocated `FastEkf` and `rk4_step_with_jacobian` lived in `domain_applied`, preventing `#![no_std]` and `wasm32` consumers (`oxidize_wasm`) and sibling domains (`domain_medicine`) from reusing them without sideways dependencies.
2. Custom Cholesky kernels were duplicated across `kelly/cholesky.rs`, `copula/psd_cholesky.rs`, and `portfolio/linalg.rs` instead of delegating to `engine_linalg`.
3. Exact fraction-free Bareiss determinant elimination was duplicated between `pure_math` (`bareiss_ibig.rs`) and `domain_physics` (`kirchhoff.rs`).
4. `pure_math` and `domain_applied` acted as catch-all buckets for quantitative finance (`portfolio`, `kelly`, `black_scholes`, `copula`, `market_pricing`, `elo`, `glicko2`), clinical medicine (`clinical_trials`, `pharmacokinetics`, `win_ratio`, `freesurfer`), AI (`lorahub`, `grpo`), and ecology (`cannibalism`), and depended directly on `statrs`.

## Decision

1. **Tier 1 & Tier 2 Solver Consolidation**:
   - Consolidated exact Bareiss determinant elimination into `#![no_std]` `math_commons::bareiss` and delegated `pure_math` and `domain_physics` callers to it.
   - Unified `#![no_std]` stack `FastEkf`, `rk4_step_with_jacobian`, and shared control telemetry (`PlantStepOutput`, `positive_control_fraction`, `quantize_bin`) in `engine_diffeq`, and exposed deterministic ODE + Kalman estimation in `oxidize_wasm` (`WasmKalmanWorkspace`).
   - Replaced all three custom Cholesky kernels in `domain_finance` (`kelly`, `copula`, `portfolio`) with `engine_linalg::{cholesky_factor, cholesky_solve_factored, cholesky_semidefinite}`.
   - Removed `statrs` workspace-wide by routing special functions and distributions through pure-Rust `pure_math::pure_math::special_functions::gamma_beta` and `distributions`.

2. **Vertical Domain Extraction**:
   - Extracted `crates/03_domains/domain_finance` (`portfolio`, `kelly`, `black_scholes`, `copula`, `market_pricing`, `elo`, `glicko2`) and `crates/03_domains/domain_medicine` (`clinical_trials`, `pharmacokinetics`, `win_ratio`, `freesurfer`), neither of which depends directly on `nalgebra`, `rustfft`, or `statrs`.
   - Relocated `lorahub` and `grpo` to `domain_ai`, and `cannibalism` to `domain_biology`.
   - Wired isolated `finance` and `medicine` Cargo features across `oxidizemath`, `math_explorer`, `math_explorer_gui`, and `oxidize-cli`, preserving historical `oxidizemath::applied::*` and `oxidizemath::pure_math::statistics::*` compatibility paths.

3. **Dependency Policy Enforcement & SemVer `0.5.0`**:
   - Extended `apps/unified_verification/src/dag_gate.rs` to reject any direct `rustfft` or `statrs` dependency and any new direct `nalgebra` dependency in `03_domains` and `apps`.
   - Bumped `[workspace.package].version` from `0.4.0` to `0.5.0` and regenerated `traceability.toml` and `apps/unified_verification/api_baseline/*.json`.

## Consequences

- Downstream consumers can opt into `oxidizemath` with `--no-default-features --features finance` or `--features medicine` without pulling unrelated domain crates.
- Zero `statrs` or `rustfft` dependencies remain in the workspace, reducing duplicate crate families in `Cargo.lock`.
- New `03_domains` and `apps` crates are statically prevented by `check-dag` from re-introducing direct `nalgebra`, `rustfft`, or `statrs` dependencies.
