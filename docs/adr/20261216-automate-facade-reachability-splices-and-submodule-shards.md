# ADR 20261216: Automate Facade Reachability, Module-Globbed Splices, and Submodule-Sharded API Baselines

## Status

Accepted

## Context

Maintaining public API exports and baselines across OxidizeMath previously required manual updates across dual Tier 4 facades (`oxidizemath` and `math_explorer`), named splice leaf lists in `crates/04_bindings/oxidizemath/src/pure_math_facade.rs` and `crates/04_bindings/oxidizemath/src/lib.rs`, and 14 `__doctest_facade` shims. Meanwhile:

- `math_explorer/Cargo.toml` omitted `runtime-metrics` from `oxidizemath/Cargo.toml`, and `dag_gate` did not enforce exact feature-key parity between primary and compatibility facades.
- `api_drift/facade.rs` checked only top-level exported identifiers for `REQUIRED_ROOT_EXPORTS` and Tier 2 engines, without walking `oxidizemath` `pub use` trees to verify actual reachability of `foundation`, `engine` (including `math_commons`), and `domain` modules.
- `doc_audit/facade_imports.rs` rejected owning-crate imports in Tier 1 (`pure_math`) and Tier 3 (`domain_*`) rustdoc snippets, while `pure_math` lacked a runtime dependency on Tier 1 `diagnostics`.
- Flat per-crate baseline files under `apps/unified_verification/api_baseline/<crate>.json` concentrated thousands of signatures into single files (such as `pure_math.json`), increasing merge conflict probability across parallel pull requests.

## Decision

1. **Foundation/Facade Exports & Feature Parity**: Export `math_diagnostics` and `math_commons` from `crates/04_bindings/oxidizemath/src/lib.rs` (alongside `math_rng` and existing root modules so `oxidizemath::math_commons::error` and all `facade_role = "foundation"` crates are reachable), forward `runtime-metrics` in `crates/04_bindings/math_explorer/Cargo.toml`, and enforce exact feature-key parity between primary and compatibility facades in `apps/unified_verification/src/dag_gate.rs`.
2. **Module-Globbed Splices**: Replace manual named splice leaf lists in `crates/04_bindings/oxidizemath/src/pure_math_facade.rs` and `crates/04_bindings/oxidizemath/src/lib.rs` with module globs (`pub use ...::*;`) paired with explicit child splice modules.
3. **AST `pub use` Reachability**: Add `apps/unified_verification/src/api_drift/facade/reachability.rs` to walk `oxidizemath` `pub use` trees (including inline and out-of-line `pub mod` modules) and fail closed when any `foundation`, `engine`, or `domain` crate/module lacks a `pub use` reachability path.
4. **Owning-Crate Rustdoc & Doctest Shim Sync**: Update `apps/unified_verification/src/doc_audit/facade_imports.rs` (and `staged_guides.rs`) to permit owning-crate imports in Tier 1 (`pure_math`) and Tier 3 (`domain_*`) rustdoc while keeping raw internal imports banned in guides and cross-crate rustdoc. Wire Tier 1 `diagnostics` into `crates/01_pure/pure_math/Cargo.toml`, sync `pure_math::__doctest_facade` with `oxidizemath::prelude`, and re-export `::pure_math::__doctest_facade::*` across active `pure_math`-backed Tier 3 `domain_*` shims.
5. **Submodule-Sharded API Baselines (`format_version = 3`)**: Upgrade `apps/unified_verification/src/api_drift/storage.rs` to `format_version = 3` and write deterministic per-submodule shards at `apps/unified_verification/api_baseline/<crate>/<submod>.json` without a shared root manifest file, decomposing large crates such as `pure_math` by top-level submodule.

## Consequences

- Adding new public items to re-exported submodules no longer requires manual splice list edits in `oxidizemath` or synchronized edits across 13 domain `__doctest_facade` shims.
- Missing `foundation`, `engine`, or `domain` re-exports and facade Cargo feature drift now fail closed in `check-api-drift` and `check-dag`.
- Parallel pull requests touching distinct submodules within `pure_math` or large domain crates update disjoint `api_baseline/<crate>/<submod>.json` files instead of colliding on a single crate shard.
- Existing `0.5.0` `[semver_lock]` invariants for `Certified` crates remain intact without removing any certified public signatures.
