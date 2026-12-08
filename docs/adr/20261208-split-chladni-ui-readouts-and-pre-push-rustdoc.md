# ADR 20261208: Split Chladni Wave Tank UI Readouts and Add Scoped Pre-Push Rustdoc Checks

## Status

Accepted

## Context

1. `apps/math_explorer_gui/src/tabs/analysis/chladni_wave_tank/ui.rs` grew to the 500-line `FILE_LENGTH_MAX_LINES` ceiling (exceeding `FILE_LENGTH_WARN_LINES = 450`), leaving no headroom for routine control-panel maintenance without tripping Static Gate 3 (`check-file-lengths`).
2. Local pre-push hooks in `apps/xtask/src/staged/push.rs` ran host Clippy, WebAssembly Clippy, scoped library doctests, markdown doctest policy audits, and traceability checks, but omitted `cargo doc` with `RUSTDOCFLAGS="-D warnings"`. As a result, unresolved intra-doc links only surfaced later in CI `pre-flight` (`.github/workflows/ci.yml`).
3. Pre-commit hooks (`apps/xtask/src/staged.rs`) must remain fast during local iteration and therefore continue to omit `cargo doc`.

## Decision

1. **Split Chladni Wave Tank Readout Helpers (`apps/math_explorer_gui/src/tabs/analysis/chladni_wave_tank/ui_readouts.rs`)**:
   - Move `draw_visual_and_metric_readouts`, `draw_secondary_plot_selector`, and `draw_metric_cards` out of `ui.rs` into a sibling submodule `ui_readouts.rs` declared via `mod ui_readouts;` in `chladni_wave_tank.rs`.
   - Preserve identical UI layout, widget IDs, accessibility labels, feature guards, and runtime behavior while keeping both `ui.rs` and `ui_readouts.rs` well below `FILE_LENGTH_WARN_LINES` (450 lines).

2. **Add Scoped Rustdoc Verification to `xtask lint-push` (`apps/xtask/src/staged/push.rs`)**:
   - Extend `PushLintPlan` with `rustdoc_args: Option<Vec<String>>` populated by `build_rustdoc_args`.
   - On root-config escalation (`full_workspace == true`), set `rustdoc_args` to `CARGO_DOC_ARGS` (`doc --workspace --no-deps --all-features`). Otherwise scope `cargo doc --no-deps --all-features` with `-p <pkg>` flags to the reverse-dependent `affected_crates`.
   - Execute the planned rustdoc command inside `lint_push` using `run_cmd_in_dir_with_env` with `RUSTDOCFLAGS="-D warnings"`.
   - Keep `lint_staged` unchanged so pre-commit latency remains low.
   - Add dedicated unit tests in `apps/xtask/src/staged/push_tests.rs` (keeping `apps/xtask/src/staged/tests.rs` within the 500-line ceiling).

## Consequences

- `ui.rs` (367 lines) and `ui_readouts.rs` (140 lines) both sit well below the 450-line warning threshold and 500-line ceiling.
- Broken intra-doc links in touched crates or their reverse dependents are caught locally by `xtask lint-push` before reaching CI `pre-flight`.
- No public API surface or user-visible GUI behavior changes.
