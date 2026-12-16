# ADR: Reorder `pure_math` Above `02_engines` and Unify Numerical Solvers

## Status

Accepted

- **Date**: 2026-12-16
- **Scope**: PR 12a (1 of 3) — DAG tier reordering, `engine_opt` promotion, `pure_math` solver delegation, and subfield feature gating

## Context

Previously, `apps/unified_verification/src/dag_gate.rs` ranked the entire `01_pure` directory (`math_commons`, `oxidize_core`, `pure_math`) strictly below `02_engines`. Because `pure_math` sits in `crates/01_pure/pure_math` while containing higher-level numerical algorithms (two-phase Simplex LP, active-set QP, L-BFGS-B, ISTA/FISTA, Nelder-Mead, explicit/implicit ODE integrators, and univariate polynomial GCD), it could not depend on `02_engines` (`engine_linalg`, `engine_diffeq`, `engine_opt`, `engine_symbolic`).

This architectural inversion caused three compounding defects:

1. **Solver Duplication**: `pure_math` maintained private dense Gaussian elimination loops (`solve_dense_gaussian_in_place` in `qp_kkt.rs`, `solve_linear_in_place` in `ode/implicit_newton.rs`), standalone LP/QP/L-BFGS-B/ISTA/FISTA/Nelder-Mead kernels, and duplicate ODE/polynomial routines parallel to `02_engines`.
2. **WASM & `#![no_std]` Blind Spot**: Because the LP/QP/L-BFGS-B/proximal/Nelder-Mead kernels lived in `std`-only `pure_math`, `crates/04_bindings/oxidize_wasm` could not link or expose them to WebAssembly callers.
3. **Monolithic Feature Surface**: All `03_domains` crates depended on `pure_math` unconditionally with all subfields enabled (including `petgraph`), even when a domain crate only required `analysis` or `statistics`.

## Decision

1. **Rank `pure_math` Between `Engines02` and `Domains03` in the DAG Gate**:
   - Introduce `DagTier::PureMath` strictly above `DagTier::Engines02` and strictly below `DagTier::Domains03` in `apps/unified_verification/src/dag_gate.rs` and `apps/unified_verification/src/doc_audit/manifest_dag_checks.rs`.
   - Keep `math_commons` and `oxidize_core` in `DagTier::Pure01` strictly below `DagTier::Engines02`, preserving the `#![no_std]` foundation/engine invariant (no `02_engines` crate may depend on `pure_math`).

2. **Promote `#![no_std]`/`alloc` Optimization Kernels to `engine_opt` and Link `oxidize_wasm`**:
   - Promote box projection (`box_bounds`), two-phase Simplex LP (`lp`, `lp_tableau`), active-set convex QP (`qp`, `qp_kkt`, `qp_validation`, using `engine_linalg::{lu_factor_in_place, lu_solve_factored}`), L-BFGS-B (`lbfgsb`), proximal ISTA/FISTA (`proximal`, `proximal_kernels`), and Nelder-Mead (`nelder_mead`) into `crates/02_engines/engine_opt/src/` while maintaining `--no-default-features` and `--no-default-features --features alloc` compatibility.
   - Link `engine_opt` (`default-features = false, features = ["alloc"]`) in `crates/04_bindings/oxidize_wasm/Cargo.toml` and expose `WasmOptWorkspace` (LP Simplex, active-set QP, FISTA LASSO, and box projection) in `crates/04_bindings/oxidize_wasm/src/opt.rs`.

3. **Delegate `pure_math` Solvers to `02_engines` Without Breaking `Certified` APIs**:
   - Replace custom linear elimination in `ode/implicit_newton.rs` with `engine_linalg::{lu_factor_in_place, lu_solve_factored}`.
   - Delegate `pure_math` optimization wrappers (`lp`, `qp`, `lbfgsb`, `proximal`, `direct_search`, box projection) to `engine_opt` via zero-allocation borrowed views (`LpRef`, `QpRef`, slice bounds), removing duplicated `lp_tableau.rs`, `qp_kkt.rs`, `qp_validation.rs`, and `proximal_kernels.rs` from `pure_math`.
   - Delegate forward `f64`-slice ODE steps in `pure_math::analysis::ode::{Euler, Heun, RungeKutta4}` to `engine_diffeq::{EulerStepper, HeunStepper, Rk4Stepper}`.
   - Delegate real polynomial GCD (`Polynomial<f64>::gcd_real`, `extended_gcd_real`) in `algebra/polynomial/euclid.rs` to `engine_symbolic::poly::gcd::{poly_gcd_into, poly_extended_gcd_into}`.
   - Preserve `[workspace.package].version` and `[semver_lock].certified_baseline_version` at `0.5.0` with zero `Certified` public API removals.

4. **Default-On `pure_math` Subfield Features and Minimal `03_domains` Manifests**:
   - Gate `pure_math` submodules behind default-on Cargo features (`algebra`, `analysis`, `geometry`, `topology`, `discrete`, `statistics`) and make `petgraph` optional under `discrete`.
   - Update all 12 `03_domains` consumers of `pure_math` to `default-features = false` with explicit minimal subfield features.

## Consequences

- **Positive**: Eliminates duplicated LP/QP/proximal/L-BFGS-B/Nelder-Mead and dense LU code; unlocks constrained optimization in `oxidize_wasm`; reduces transitive compilation surface for `03_domains` crates; keeps all `0.5.0` `Certified` public APIs intact.
- **Follow-up (Out of Scope for PR 12a)**: Splitting `domain_physics` (PR 12b) and removing transitive `nalgebra` / direct `rand` & `num-complex` edges from domains and apps (PR 12c) remain separate PRs.
