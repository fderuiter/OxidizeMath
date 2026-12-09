# ADR 20261208: Shared Declarative Umbrella Macro and Sharded Facade Errors

## Status

Accepted

* **Date:** 2026-12-08

## Context

Following [ADR 20261123](./20261123-hierarchical-umbrella-errors-and-diagnostic-bus-helpers.md) and [ADR 20261207](./20261207-declarative-facade-macro-and-call-graph-umbrellas.md), two structural maintenance hazards remained in error plumbing:

1. `crates/04_bindings/oxidizemath/src/error.rs` grew to 465 lines (35 lines below the 500-line ceiling enforced by `check-file-lengths`), causing every new domain error to create merge contention in a single hotspot file.
2. `crates/00_foundation/math_diagnostics` provided the `#![no_std]` `Diagnostic` trait without a shared umbrella macro, forcing 13 crate `src/error/umbrella.rs` files to duplicate ~1,892 lines of manual `as_diagnostic`, `Diagnostic`, and transitive `From` boilerplate. Three newer domains (`domain_analytics`, `domain_finance`, and `domain_medicine`) drifted from ADR 20261123 by using `#[error(transparent)]`, omitting `#[non_exhaustive]`, and recording `"domain"` instead of `"umbrella_type"`.

## Decision

1. **Shared `#![no_std]` `define_umbrella_error!` Macro**: Add `define_umbrella_error!` in `crates/00_foundation/math_diagnostics/src/macros.rs` with zero new dependencies and full `#![no_std]` support. The macro always emits `#[non_exhaustive]`, supports optional `#[cfg(...)]` variant gates, custom derives, optional method attributes (`#[verified_engine::verified]`), and transitive `From` conversions while generating `Display`, `core::error::Error::source`, direct/transitive `From`, and zero-allocation `Diagnostic` recording `"umbrella_type"`.
2. **Migrate All 13 Crate Umbrellas and Fix ADR 20261123 Drift**: Migrate all 13 `src/error/umbrella.rs` files across `math_commons`, `pure_math`, and `crates/03_domains/*` to `define_umbrella_error!`, preserving 100% of `Certified` crate public APIs (`math_commons`, `pure_math`, `domain_epidemiology`) and fixing `AnalyticsError`, `FinanceError`, and `MedicineError` to carry `#[non_exhaustive]`, preserve `.source()`, and record `"umbrella_type"`.
3. **Shard `oxidizemath/src/error.rs`**: Move feature-gated re-exports into `crates/04_bindings/oxidizemath/src/error/reexports.rs` and compose `define_sharded_facade_error!` from domain-grouped `macro_rules!` fragment modules (`core_variants.rs`, `domains_analytical.rs`, `domains_scientific.rs`, `pure_math_variants.rs`) under `crates/04_bindings/oxidizemath/src/error/`, keeping every file well below 300 lines while preserving 100% of `oxidizemath::error::Error` variants and one-hop `From<E>` conversions.
4. **Static Verification Gates in `apps/unified_verification`**: Extend `api_drift/visitor.rs`, `api_drift/facade_errors.rs`, `api_drift/facade_umbrella.rs`, and `api_drift/umbrella_contracts.rs` to recognize `define_umbrella_error!` and `define_sharded_facade_error!`, scan sharded `oxidizemath/src/error/*.rs` files, and fail CI if any `src/error/umbrella.rs` uses `#[error(transparent)]`, omits `#[non_exhaustive]`, or records `"domain"` instead of `"umbrella_type"`.

## Consequences

* **Positive:** All 13 crate umbrellas share a single zero-allocation declarative macro, `oxidizemath/src/error.rs` drops from 465 lines to ~35 lines with domain-isolated shards, and ADR 20261123 drift is prevented statically in CI.
* **Positive:** Zero `Certified` crate APIs or `Certified` `api_baseline/*.json` shards are modified.
* **Trade-offs:** Adding a new error type in a domain crate adds one line to that crate's `define_umbrella_error!` table and one line to that domain's shard under `crates/04_bindings/oxidizemath/src/error/`.
