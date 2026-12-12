# ADR: Unify GUI Crate Discovery via `workspace_manifest` Metadata

## Status

Accepted

## Context

Following the extraction of `gui_framework` and the six `gui_workbench_*` crates from `math_explorer_gui`, four verification runners and staged hooks still hardcoded `math_explorer_gui` paths or omitted `--all-features` on `wasm32-unknown-unknown` test invocations:

1. `workspace_manifest::build_wasm_cargo_test_invocations` omitted `--all-features`, leaving 44 `#[wasm_bindgen_test]` tests in `gui_workbench_*` crates uncompiled because all six workbench manifests preserve `default = []`.
2. `xtask::features::cargo_invocations_for_selector` hardcoded `math_explorer_gui --bins --tests`, skipping `--lib` on `math_explorer_gui` as well as `gui_framework` and all `gui_workbench_*` crates.
3. `xtask::staged::crate_touches_wasm32_sources` only treated `math_explorer_gui` and `oxidize_wasm` as unconditional WASM Clippy targets.
4. `unified_verification::doc_audit::staged_guides` hardcoded `math_explorer_gui/src/` for staged GUI `.rs` scans and `math_explorer_gui/src/{framework,tabs}/mod.rs` for trait-contract escalation.

## Decision

1. Extend `[package.metadata.oxidize]` in `workspace_manifest` with `gui_role` (`GuiRole::{None, Shell, Framework, Workbench}`) and annotate `math_explorer_gui` (`shell`), `gui_framework` (`framework`), and all six `gui_workbench_*` crates (`workbench`) while preserving `default = []` in all workbench manifests.
2. Add pure-`std` `[features]` key parsing (`parse_feature_keys_std`) and metadata-driven GUI crate discovery (`GuiCrateSpec`, `discover_gui_crates_std`, `find_gui_crate_by_role_std`) to `workspace_manifest` (re-exported by `oxidize_traceability::workspace`) with zero new external dependencies.
3. Append `--all-features` to `build_wasm_cargo_test_invocations` in `workspace_manifest::wasm` so all feature-gated workbench WASM tests compile and execute.
4. Drive `xtask::features`, `xtask::staged`, and `unified_verification::doc_audit::{staged_guides, trait_contracts}` from `workspace_manifest` GUI discovery rather than hardcoded crate path lists, never passing undeclared Cargo feature names to workbench crates and preserving `--no-deps` on feature-matrix Clippy invocations.
5. Refresh the `workspace_manifest` and `oxidize_traceability` SemVer API baseline shards in the same change.

## Consequences

- All eight GUI crates participate automatically in `test-wasm`, `test-features`, `lint-staged`, and `batch-staged` without manual allowlist maintenance.
- Future GUI workbench extractions only need `gui_role = "workbench"` in `[package.metadata.oxidize]` to enter full CI and pre-commit verification coverage.
