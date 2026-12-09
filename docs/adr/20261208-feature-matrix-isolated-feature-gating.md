# 20261208 — Isolated Feature-Matrix Gating for `oxidizemath` and `math_explorer_gui`

## Status

Accepted

## Context

The CI `feature-matrix` job executes `cargo run -p xtask -- test-features <domain>` for each isolated domain feature (`core-only`, `pure_math`, `economics`, `applied`, `ai`, `physics`, `biology`, `epidemiology`, `finance`, `analytics`, `climate`, `actuarial`, `cs`, `engineering`, `medicine`, `or`).

Two categories of feature-gating mismatches caused `feature-matrix` legs to fail:
1. After `nalgebra` became an optional feature on `oxidizemath` (ADR `20261208-owned-matrix-geometry-types-and-nalgebra-removal`), six integration test files and one README doctest still referenced `oxidizemath::nalgebra` or `DMatrix`/`DVector`/`Vector3` without `#[cfg(feature = "nalgebra")]`. In addition, `applied::game_theory` and `applied::win_ratio` checks assumed `economics` and `medicine` were always active alongside `applied`.
2. In `math_explorer_gui`, `cargo clippy --no-deps -p math_explorer_gui --bins --tests --no-default-features [--features <domain>] -- -D warnings` failed on isolated feature legs because `tabs::game_theory`, `tabs::paradox_lab`, and shared game-node budget helpers in `app::data_bus` were gated only on `feature = "applied"` (despite requiring `economics`), and test-only accessors/helpers in `app/test_accessors.rs`, `framework/state_guard.rs`, `framework/url_share.rs`, `app/session/persistence.rs`, `async_sim/webgpu/mod.rs`, `tabs/analysis/ode.rs`, and domain test modules were enabled under feature combinations where their callers were compiled out.

## Decision

1. **Gate `oxidizemath` Optional-Interop Tests & Doctests**:
   - Gate `nalgebra`-specific integration test code and README doctest blocks behind `#[cfg(feature = "nalgebra")]`.
   - Gate `applied::game_theory` test assertions behind `feature = "economics"` and the `applied::win_ratio` README doctest behind `all(feature = "applied", feature = "medicine")`.
2. **Align `math_explorer_gui` Module & Test-Helper Feature Gates**:
   - Gate `tabs::game_theory`, `tabs::paradox_lab`, and the shared game-node budget helpers in `app/data_bus/{mod.rs,types.rs,ui.rs}` on `all(feature = "applied", feature = "economics")`.
   - Tighten `#[cfg(...)]` attributes on test-only helpers, imports, and domain-specific tests (`app/test_accessors.rs`, `framework/state_guard.rs`, `framework/url_share.rs`, `app/session/persistence.rs`, `async_sim/webgpu/mod.rs`, `tabs/analysis/ode.rs`, `async_sim/fault_and_seed_tests.rs`, `async_sim/atlas/domain_tests_ext.rs`, `framework/persistence_extras_tests.rs`, `interactive_tools_tests.rs`, `main.rs`) to match their exact test callers without introducing any `#[allow(dead_code)]` or `#[allow(unused_imports)]` suppressions.
   - Relocate the test-only `SimulationFramework::copy_active_share_link` helper from `framework/export_queue.rs` to `framework/url_share.rs` to preserve the 500-line file ceiling across all modified Rust files.

## Consequences

- Every `xtask test-features <domain>` leg compiles and passes `oxidizemath` tests/doctests and `math_explorer_gui` clippy (`-D warnings`) cleanly in isolation.
- Full `--all-features` test and clippy suites (native and `wasm32-unknown-unknown`) continue to execute all `nalgebra` and cross-domain tests without regressions.
- No dead-code or unused-import lint suppressions are introduced, preserving `unified_verification test-policy-audit` compliance.
