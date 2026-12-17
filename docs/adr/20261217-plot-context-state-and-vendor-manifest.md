# ADR-20261217: Context-Scoped Plot State and Explicit Vendor File Manifest

## Status

Accepted (Part 2 of 2) — 2026-12-17 (Follow-up to [ADR-20261217: Extract `plot_workbench` Crate from Vendored `egui_plot`](./20261217-extract-plot-workbench-crate.md))

## Context

Part 1 extracted first-party plotting workbench modules out of vendored `crates/04_bindings/egui_plot` into governed `crates/04_bindings/plot_workbench`. Two architectural gaps remained:

1. **Process-global / thread-local plot side-channels**: `egui_plot` and `plot_workbench` still communicated frame captures, pending canvas callouts, live screen-reader announcers, 3D sidecar datasets, offscreen export primitives, custom curve-fit callbacks, async file-dialog queues, and registered `PlotChromeHooks` through `static` and `thread_local!` singletons (`LAST_PLOT_DATASETS`, `PENDING_CANVAS_CALLOUTS`, `PLOT_LIVE_ANNOUNCER`, `LAST_PLOT_DATASETS_3D`, `LAST_PLOT_PRIMITIVES`, `CUSTOM_FIT_CALLBACK`, `REGISTERED_HOOKS`, `HOOKS_INSTALLED`, and `OnceLock` queues in `file_io/queue.rs`). These side-channels broke multi-context isolation in parallel tests and headless sessions.
2. **Blanket `"egui_plot"` directory exemptions**: `apps/unified_verification` still skipped the entire `crates/04_bindings/egui_plot/` directory for file-length checks, Clippy-bypass / cohesion / `missing_docs` policy audits, clone detection, allocation audits, API drift tracking, and ADR trigger evaluation, allowing unmanifested first-party files inside `egui_plot` to bypass governance.

## Decision

1. **Move all production plot side-channel state into `egui::Context` temporary data**:
   - Introduce `crates/04_bindings/egui_plot/src/context_state.rs` providing `PlotFrameCapture` and `PlotHostServices` stored in `ctx.data_mut(|d| ...)` with `egui::Id`-keyed per-context entries, eliminating all production `static`, `thread_local!`, `OnceLock`, and `LazyLock` state in `egui_plot/src`.
   - Migrate `plot_workbench` (`a11y`, `sidecar_3d`, `export_primitives`, `fit_overlay`, `file_io/queue`, `hooks_impl`, `post_paint`, `modals`, `session`, `runtime_cache`, `snapshot/scope`) and all GUI consumers (`gui_framework`, `gui_workbench_*`, `math_explorer_gui`) to pass `&egui::Context` explicitly, removing orphaned Part 1 files from `egui_plot/src`.
2. **Scope `unified_verification` vendored exemptions to an explicit 11-file `[vendored_files]` manifest**:
   - Add `[vendored_files]` in `verification_whitelist.toml` listing the exact 11 upstream vendored `egui_plot` files from commit `68188e89`.
   - Remove blanket `"egui_plot"` directory skips from `utils.rs`, `policy_audit`, `ast_visitor.rs`, `alloc_audit.rs`, `api_drift`, and `records/trigger_policy.rs`, gating exemptions on `VerificationWhitelist::is_vendored_file(path)`.
   - Add negative unit tests in `apps/unified_verification/src/policy_audit/vendored_files_tests.rs` proving that an unmanifested file exceeding 500 lines or containing a Clippy bypass inside `crates/04_bindings/egui_plot/` fails verification.
   - Regenerate `apps/unified_verification/api_baseline/` to include first-party `egui_plot` modules (`commands`, `context_state`, `export_types`, `format`, `hooks`) and updated `plot_workbench` signatures.

## Consequences

- Independent `egui::Context` instances maintain isolated plot datasets, callouts, announcers, 3D sidecars, export primitives, fit callbacks, file-I/O queues, and chrome hooks without cross-talk or manual global resets.
- Only the 11 upstream vendored files in `crates/04_bindings/egui_plot/` remain exempt from first-party verification rules; every first-party file inside `egui_plot` is governed identically to the rest of the workspace.
- `crates/04_bindings/egui_plot` remains free of upward DAG dependencies on `plot_workbench` or `apps/*`, while preserving 2D/3D rendering, WCAG 2.2 AA contrast, AccessKit semantics, `PlotMemory` serde compatibility, and native/WASM export parity.
