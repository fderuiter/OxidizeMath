# ADR: Scope `egui_plot` Verification Exemptions and Move Plot State into `egui::Context`

## Status

Accepted (2026-12-17)

## Context

`crates/04_bindings/egui_plot` contains a vendored fork of upstream `egui_plot` (`0.34.1`, pinned via `[patch.crates-io]` in the workspace `Cargo.toml`) alongside first-party OxidizeMath extensions (`commands.rs`, `context_state.rs`, `export_types.rs`, `format.rs`, `hooks.rs`, `items/callout.rs`, `items/shared_points.rs`).

Previously, two architectural gaps existed:

1. **Blanket directory exemptions**: `apps/unified_verification` skipped the entire `egui_plot` crate across file-length (`utils.rs`), Clippy/cohesion (`policy_audit/lint_policy.rs`, `policy_audit.rs`, `staged_member.rs`), `missing_docs` (`policy_audit/missing_docs.rs`), clone detection (`ast_visitor.rs`), allocation auditing (`alloc_audit.rs`), and public API drift (`api_drift.rs`). Any first-party code added inside `crates/04_bindings/egui_plot` was shielded from all of those gates.
2. **Process-global / thread-local plot side-channels**: Both `egui_plot` and `plot_workbench` stored per-frame captures and host callbacks in `static` / `thread_local!` containers (`LAST_PLOT_DATASETS`, `PENDING_CANVAS_CALLOUTS`, `PLOT_LIVE_ANNOUNCER`, `LAST_PLOT_DATASETS_3D`, `LAST_PLOT_PRIMITIVES`, and `CUSTOM_FIT_CALLBACK`), risking cross-context contamination between panes, tests, and WASM instances.

## Decision

1. **Per-file `[vendored_files]` manifest**:
   - Add an explicit `[vendored_files]` table to [`verification_whitelist.toml`](../../verification_whitelist.toml) enumerating only the 11 upstream vendored files in `egui_plot` (`src/lib.rs`, `src/axis.rs`, `src/legend.rs`, `src/memory.rs`, `src/plot_ui.rs`, `src/transform.rs`, `src/items/mod.rs`, `src/items/bar.rs`, `src/items/box_elem.rs`, `src/items/rect_elem.rs`, `src/items/values.rs`).
   - Clear `[missing_docs].vendored_crates` and replace all blanket `"egui_plot"` / `ReleaseRole::Vendored` directory skips in `apps/unified_verification` with per-file `is_vendored_file` checks.
   - Preserve explicit `[lints.rust]` / `[lints.clippy]` manifest validation and `version = "0.34.1"` / `[patch.crates-io]` invariants for `egui_plot`.
   - Track non-vendored public modules inside `egui_plot` (`commands`, `context_state`, `export_types`, `format`, `hooks`, `items/callout`, `items/shared_points`) in `apps/unified_verification/api_baseline/egui_plot/`.

2. **`egui::Context`-scoped plot state**:
   - Replace all six production `static` / `thread_local!` plot side-channels in `egui_plot` and `plot_workbench` with typed `PlotFrameCapture` and `PlotHostServices` structs stored in `egui::Context::data` (`context_state.rs` in both crates).
   - Remove the unreferenced orphaned `.rs` files left in `crates/04_bindings/egui_plot/src/` after the `plot_workbench` extraction and eliminate the `#[allow(clippy::too_many_arguments)]` attribute in `hooks.rs` via `HoverPoiParams`.
   - Extend `ToolExporter` and `InteractiveToolExt` in `apps/gui_framework` with `export_datasets_with_ctx`, `export_datasets_3d_with_ctx`, and `export_plot_primitives_with_ctx`, and bind `egui::Context` on `SimulationFramework` sessions so multi-pane shells and headless tests remain isolated per context.

## Consequences

- Any new or modified first-party file inside `crates/04_bindings/egui_plot` is automatically enforced under the 500-line file ceiling, 60-line function limit, Clippy bypass prohibition, `missing_docs`, clone detection, allocation auditing, and API drift tracking.
- Plot dataset captures, 3D sidecars, export primitives, pending callouts, live-region announcers, and custom-fit callbacks are strictly isolated per `egui::Context` across native desktop, `wasm32-unknown-unknown`, and parallel unit tests.
- Existing `PlotWorkbenchError` types, `plot_workbench::install_plot_chrome_hooks()`, `egui_plot` `0.34.1` versioning, and `[patch.crates-io]` remain intact.
