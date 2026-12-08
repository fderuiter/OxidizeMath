# ADR 20261207: Extract `oxidize_traceability` Crate and Gate `traceability.toml` Staging to WebAssembly

## Status

Accepted

## Context

`crates/01_pure/oxidize_core` previously mixed runtime mathematical primitives (`boundary`, `iteration`, `mesh`, `rng`) with static analysis and governance infrastructure (`ast_visitor`, `path_utils`, `traceability`, `vfs`, `workspace`, and `traceability_cli`). This caused two structural problems:

1. **Feature unification across the workspace**: Enabling `oxidize_core/ast-analysis` in host governance consumers (`unified_verification`, `scientific_verification`, and `math_explorer_gui`) unified parser dependencies (`syn`, `proc-macro2`, `toml`, `futures`) into `oxidize_core` during workspace builds, coupling 14+ downstream mathematical crates to compiler/AST machinery.
2. **Host rebuild cascades on `traceability.toml` edits**: `crates/01_pure/oxidize_core/build.rs` unconditionally emitted `cargo:rerun-if-changed` directives for `traceability.toml`, root `Cargo.toml`, and every workspace member manifest, causing routine `traceability.toml` updates to recompile `oxidize_core` and all downstream scientific crates on host targets.

## Decision

1. **Extract `crates/01_pure/oxidize_traceability`**:
   - Move `ast_visitor`, `path_utils`, `traceability`, `vfs`, `workspace`, `traceability_cli`, and the `ast-analysis` feature into `crates/01_pure/oxidize_traceability` at Tier `01_pure` (`pure01_subrank = 0`, `release_role = "internal"`, `maturity = "Validated"`, `wasm_target = true`).
   - Keep `boundary`, `iteration`, `mesh`, and `rng` in `crates/01_pure/oxidize_core`, delete `crates/01_pure/oxidize_core/build.rs`, and remove all parser/AST and browser-VFS dependencies from `oxidize_core`.
   - Provide a lightweight pure-`std` `oxidize_core::verify_module_registered` helper (backed by `workspace_manifest` on host targets) so `Certified` macros in `pure_math` (`__macro_deps`) and `math_commons` preserve their contracts without depending on `oxidize_traceability`.
2. **Restrict `traceability.toml` staging to `wasm32`**:
   - Update `crates/01_pure/oxidize_traceability/build.rs` to watch and stage `traceability.toml` and `crate_maturities.toml` into `OUT_DIR` only when `CARGO_CFG_TARGET_ARCH == "wasm32"`.
   - Gate `EMBEDDED_TRACEABILITY_TOML` and `EMBEDDED_CRATE_MATURITIES_TOML` in `maturity.rs` to `wasm32`, and cache host disk loads in `MaturityRegistry::embedded()` via `OnceLock` with a graceful non-panicking fallback to an empty registry outside the workspace.
3. **Rewire governance consumers**:
   - Point `unified_verification`, `scientific_verification`, and `math_explorer_gui` governance/traceability imports to `oxidize_traceability`, while keeping `oxidize_core` for runtime `mesh` and `rng` primitives.

## Consequences

- **Positive**: `oxidize_core` has zero `syn`/`proc-macro2`/`toml`/`futures` dependencies and no build script. Editing `traceability.toml` triggers zero host recompilations of `oxidize_core` or downstream mathematical crates.
- **Positive**: WebAssembly builds still embed `traceability.toml` and `crate_maturities.toml` into `oxidize_traceability` so offline `MaturityRegistry::embedded()` lookups and `wasm32` browser tests continue to pass.
- **Neutral**: Workspace member count advances from `37` to `38` crates, and sharded API baselines are updated to split `oxidize_core.json` and `oxidize_traceability.json`.
