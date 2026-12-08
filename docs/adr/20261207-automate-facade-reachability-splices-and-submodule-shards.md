# ADR 20261207: Automate Facade Reachability, Splices, and Submodule Shards

## Status

Accepted

## Context

Public API evolution in OxidizeMath previously required manual leaf-by-leaf updates across `crates/04_bindings/oxidizemath/src/pure_math_facade.rs`, `crates/04_bindings/oxidizemath/src/lib.rs`, `crates/04_bindings/math_explorer/Cargo.toml`, and `#[doc(hidden)] pub mod __doctest_facade` shims. Meanwhile:

1. Named re-export lists in `pure_math_facade.rs` silently dropped newly added items such as `FastCvKalman`, and `oxidizemath` omitted direct `pub use` paths for `math_commons` (including `math_commons::error`) and `math_diagnostics`.
2. `math_explorer/Cargo.toml` drifted from `oxidizemath/Cargo.toml` by omitting the `runtime-metrics` feature, and `check-dag` did not enforce feature parity between primary and compatibility facades.
3. `api_drift` checked only `tier2_engine_pkgs` against top-level `oxidizemath/src/lib.rs` exports rather than walking `oxidizemath`'s `pub use` trees against all `foundation`, `engine`, and `domain` workspace crates.
4. `facade_imports.rs` rejected owning-crate rustdoc snippets in Tier 1 (`pure_math`) and Tier 3 (`domain_*`) crates, forcing contributors to rely on fragile shims while `pure_math` lacked a direct Tier 1 `diagnostics` dependency.
5. Per-crate `api_baseline/<crate>.json` files concentrated large crates into single JSON hotspots (such as a 10,413-line `pure_math.json`), causing parallel PR merge conflicts.

## Decision

1. **Module-Globbed Facade Splices**: Replace manual named leaf re-export lists in `crates/04_bindings/oxidizemath/src/pure_math_facade.rs` and `crates/04_bindings/oxidizemath/src/lib.rs` with module globs and explicit child modules (plus targeted disambiguators for `LinearAlgebraError`, `EngineOdeSystem`, and `BoundaryCondition`), and directly re-export `math_commons`, `math_diagnostics`, and `math_rng` from `oxidizemath`.
2. **Facade Feature Parity Gate**: Forward `runtime-metrics = ["oxidizemath/runtime-metrics"]` in `crates/04_bindings/math_explorer/Cargo.toml` and enforce primary/compat facade feature parity in `apps/unified_verification/src/dag_gate.rs`.
3. **AST `pub use` Reachability Gate**: Walk `oxidizemath`'s `pub use` trees (inline and out-of-line modules) in `apps/unified_verification/src/api_drift/facade.rs` and fail closed if any `foundation`, `engine`, or `domain` crate lacks a `pub use` path.
4. **Owning-Crate Rustdoc & Doctest Shim Sync**: Permit owning-crate paths in Tier 1 and Tier 3 rustdoc snippets in `apps/unified_verification/src/doc_audit/facade_imports.rs` while continuing to reject raw internal imports in Markdown guides. Promote `diagnostics` into `pure_math`'s `[dependencies]` and synchronize `pure_math::__doctest_facade` and `domain_applied::__doctest_facade` without removing any `0.4.0` `Certified` signatures.
5. **`format_version = 3` Per-Submodule API Baseline Shards**: Upgrade `apps/unified_verification/src/api_drift/storage.rs` to `format_version = 3` and partition baselines into deterministic `apps/unified_verification/api_baseline/<crate>/<submod>.json` files, decomposing `pure_math.json` while keeping `[semver_lock]` at `0.4.0`.

## Consequences

- Adding new public items to Tier 0/1/2/3 crates no longer requires editing manual leaf lists in `oxidizemath`, and `FastCvKalman`, `math_rng`, `math_diagnostics`, and `math_commons::error` are automatically reachable through both `oxidizemath` and `math_explorer`.
- Parallel PRs touching distinct submodules of `pure_math` or `domain_*` modify disjoint `api_baseline/<crate>/<submod>.json` files without merge conflicts.
- `0.4.0` compatibility is preserved across `math_explorer` and all `Certified` crates with zero breaking overrides.
