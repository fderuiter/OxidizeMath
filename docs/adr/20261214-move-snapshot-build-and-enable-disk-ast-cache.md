# Move Traceability Snapshot Generation to `math_explorer_gui` and Enable Persistent Disk AST Cache

## Status
Accepted

## Context
Previously, `apps/gui_framework/build.rs` generated `traceability_manifest.json` at build time and embedded it via `include_str!`. Because `gui_framework` sits at the base of the GUI crate dependency graph, any change to watched workspace sources invalidated `gui_framework` and forced Cargo to recompile `gui_framework` along with all six downstream `gui_workbench_*` crates and `math_explorer_gui`. In addition, `TraceabilityEngine::scan_repository` and `evaluate_workspace_maturity` initialized an ephemeral in-memory `AstCache::new()` by default instead of reusing the persistent workspace disk AST cache, causing repeated `syn` parsing across builds and verification runs.

## Decision
1. Move `build_snapshot.rs` and `traceability_manifest.json` generation from `apps/gui_framework` to the leaf application crate `apps/math_explorer_gui`, keeping `apps/gui_framework/build.rs` limited to zero-watch `OXIDIZE_GUI_ENABLED_FEATURES` emission from `CARGO_FEATURE_*` and removing unused `futures` and `ast-analysis` build-dependencies from `apps/gui_framework/Cargo.toml`.
2. Scope `cargo:rerun-if-changed` directives in `apps/math_explorer_gui/build_snapshot.rs` strictly to traceable package directories and manifest metadata (`build.rs`, `build_snapshot.rs`, `src/tabs/mod.rs`, `traceability.toml`, `papers`, `verification_trust.json`, `verification_whitelist.toml`), excluding `Cargo.toml`, `unified_verification`, `ci_verification`, `markdown_tests`, `oxidize_wasm`, `verified_engine`, `verified_engine_macros`, and `xtask`.
3. Replace compile-time `include_str!` manifest embedding in `apps/gui_framework` with a runtime manifest provider (`TraceabilityManifestProvider` via `inventory` plus `register_embedded_manifest_json`) in `apps/gui_framework/src/tabs/traceability/web_snapshot.rs` (extracting scrollable maturity/diagnostics/matrix rendering helpers into `apps/gui_framework/src/tabs/traceability/report_view.rs` to stay within the 500-line ceiling), backed by a lightweight standalone fallback manifest for isolated `gui_framework` unit tests and registered by `apps/math_explorer_gui` on both native and `wasm32`.
4. Enable `AstCache::with_workspace_disk_cache()` by default in `TraceabilityEngine::scan_repository` (`crates/01_pure/oxidize_traceability/src/traceability.rs`) and `evaluate_workspace_maturity` (`crates/01_pure/oxidize_traceability/src/traceability/qualification.rs`), preserving `OXIDIZE_NO_AST_CACHE=1`/`true` opt-out and zero-IO `wasm32` fallback.
5. Update build and rerun verification tests in `apps/math_explorer_gui/src/tabs/build_tests.rs` and `apps/ci_verification/src/workflow_linter/build_script_rerun_tests.rs` to assert leaf-crate snapshot ownership, scoped rerun directives, and `gui_framework` build-script isolation.

## Consequences
- Incremental edits to individual `gui_workbench_*` crates no longer invalidate `gui_framework` or sibling workbenches, reducing incremental GUI check times to only the touched workbench and `math_explorer_gui`.
- `gui_framework` unit tests remain runnable standalone without requiring a full workspace traceability snapshot build.
- Native traceability scans and qualification checks automatically reuse `target/verification/ast_summary_cache.json` across invocations while still supporting `OXIDIZE_NO_AST_CACHE=1` and `wasm32`.
- All `gui_framework` source files remain within the 500-line workspace ceiling.
