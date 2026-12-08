# 20261208 — CI Root-Cause Fixes, WASM `proptest` Gating, and Static Gate Restoration

## Status

Accepted

## Context

Following the merge of `domain_economics` Tier 2 and concurrent `main` updates, several CI gates failed across Pre-flight Checks, Linux Native, and Web/WASM:

1. **Web/WASM Compilation Failure**: `domain_economics` declared `proptest` in unconditional `[dev-dependencies]`, transitively pulling `getrandom v0.4.3` without a `wasm32` backend when building workspace tests for `wasm32-unknown-unknown`.
2. **Rust 1.99.1 Rustdoc Broken Intra-Doc Links**: Four crates (`math_commons`, `domain_finance`, `domain_ai`, `domain_or`) failed `RUSTDOCFLAGS="-D warnings" cargo doc` due to unqualified or outer-vs-inner module-scope intra-doc links.
3. **Static Gate 3 (500-Line Ceiling)**: Five source files (`palette_dispatch.rs`, `rollback.rs`, `story_hud.rs`, `custom_spec.rs`, and `unified_verification/src/report.rs`) exceeded the 500-line ceiling.
4. **Static Gates 6 & 7**: `math_commons/src/error/math_serde.rs` was missing the `NumericalError` reason literal used by `domain_physics/src/physics/stat_mech/graph_ising.rs`; `domain_ai/src/ai/calibration_tests.rs` was missing its `// [cite:supervised_calibration]` header after extraction; `verification_whitelist.toml` lacked an explicit `build_contract.rs` GUI opt-out entry and needed tight `[verification_debt]` cap calibration (`gui_tool = 9208`, `math_explorer_gui = 9303`).
5. **Workspace Clippy & Unit Tests**: `math_explorer_gui` had two `clippy::too_many_lines` violations (`gaussian_splatting_scene.rs`, `derivatives_surface/mod.rs`), one `clippy::field_reassign_with_default` violation (`gaussian_splatting_tests.rs`), and hardcoded `Color32` regressions in `derivatives_surface/plots.rs` and `yield_microstructure/plots.rs`. `unified_verification::batch::tests::test_batch_staged_enforces_adr_for_staged_core_changes` still wrote 1 line against the updated 5-line ADR threshold.

## Decision

1. **Gate `proptest` on Non-WASM Targets (`domain_economics`)**:
   - Move `proptest` in `crates/03_domains/domain_economics/Cargo.toml` to `[target.'cfg(not(target_arch = "wasm32"))'.dev-dependencies]` and guard the `proptest!` block in `tests/test_myerson_ironing_vcg.rs` with `#[cfg(not(target_arch = "wasm32"))]`.
2. **Fix Rustdoc Intra-Doc Links**:
   - Qualify intra-doc links in `math_commons/src/bareiss.rs`, `domain_ai/src/ai/grpo/controller.rs`, and `domain_or/src/or/mod.rs`, and remove redundant one-line outer `///` comments on submodules in `domain_finance/src/finance/mod.rs` that already declare `//!` inner docs.
3. **Modularize Over-Length Files & Clippy Functions**:
   - Split helpers out of `palette_dispatch.rs`, `rollback.rs`, `story_hud.rs`, `custom_spec.rs`, and `unified_verification/src/report.rs` so every file stays under the 500-line ceiling.
   - Decompose `project_lensed_into` (`gaussian_splatting_scene.rs`) and `recompute_smiles` (`derivatives_surface/mod.rs`) under the 60-line function limit, and use struct update syntax in `gaussian_splatting_tests.rs`.
4. **Restore Static Gates, SemanticPalette Compliance, and Tight Debt Caps**:
   - Register `"CSR graph slices failed structural or finiteness validation"` in `KNOWN_NUMERICAL_REASONS`, restore `// [cite:supervised_calibration]` in `calibration_tests.rs`, replace hardcoded `Color32` constants/literals with `SemanticPalette::from_visuals(ui.visuals())` in `derivatives_surface/plots.rs` and `yield_microstructure/plots.rs`, update `test_batch_staged_enforces_adr_for_staged_core_changes` to write 6 production Rust lines, whitelist `math_explorer_gui:build_contract.rs`, and calibrate `gui_tool` / `math_explorer_gui` opt-out caps in `verification_whitelist.toml`.

## Consequences

- Native and `wasm32-unknown-unknown` Clippy, workspace rustdoc (`-D warnings`), `cargo fmt --check`, security/markdown checks, and all non-Lean static verification gates pass cleanly without weakening any test or policy.
- No `Certified` public APIs or verification floors are weakened.
