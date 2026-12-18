# ADR-20261217: Stabilize Workspace Verification, Typed `plot_workbench` Errors, and GUI Test Gates

## Status

Accepted — 2026-12-17

## Context

Following the `#2126`–`#2138` merge wave on `main` (`2d21f662`), `CI Gate` failed in `pre-flight` and several latent workspace regressions prevented a clean end-to-end verification pass:

1. **`unified_verification` whitelist path resolution timeout**: `apps/unified_verification/src/whitelist.rs::path_matches_lossy` invoked `oxidize_traceability::workspace::find_workspace_root_from` and re-parsed all 61 workspace `Cargo.toml` manifests via `find_package_member_path_std` on every non-matching whitelist pattern across 2,306 `.rs` files, causing `test-policy-audit` and `batch-static` to exceed CI timeouts.
2. **Untyped string errors and panicking `.expect(...)` in `plot_workbench`**: `crates/04_bindings/plot_workbench` returned `Result<_, String>` across public export, clipboard, primitive-rendering, and GIF-streaming APIs and used `.expect(...)` in `PlotUi3DExt::sidecar_3d_mut`, violating error-contract and no-panic invariants.
3. **Unused dependency in `gui_workbench_climate`**: `apps/gui_workbench_climate/Cargo.toml` declared an unused `plot_workbench` dependency, causing `test-policy-audit` and `system_overview.md` drift.
4. **Zero-allocation regression in `gui_workbench_biology`**: `apps/gui_workbench_biology/src/tabs/epidemiology/sir/metrics.rs::compute_epidemic_peak` collected `&[PlotPoint]` into a heap-allocated `Vec<[f64; 2]>` before calling `oxidizemath::poi::peak_extremum`, aborting `test_sir_epidemic_peak_and_logistic_fit_r2` under `VerifiedAllocator`.
5. **Missing plot chrome hook installation in standalone `InteractiveToolExt::show`**: `apps/gui_framework/src/framework/pane_scope.rs::render_default_tool_root` rendered tools without calling `plot_workbench::install_plot_chrome_hooks()`, leaving `egui_plot::get_last_plot_datasets()` empty in `gui_workbench_ai::tabs::ai::calibration_workbench::tests::test_all_views_render_and_populate_plot_exports`.
6. **Layout-shift hover probe in `accessibility_status_tests`**: After the `epaint_default_fonts` `0.38.0` update, undoing `split_ratio = 0.65` to `0.50` crossed the compact-toolbar breakpoint and slid the Export menu button under the stationary hover probe in `test_global_shortcuts_ctrl_z_f6_and_ctrl_shift_d_preserve_status_under_active_tooltips`.

## Decision

1. **Cache workspace package discovery and short-circuit non-package patterns in `apps/unified_verification/src/whitelist.rs`**: Skip workspace root traversal when a pattern is not a `<pkg>:<rel>` or bare `<pkg>` token, and cache `ws_root -> package_name -> member_path` keyed by `(ws_root, Cargo.toml mtime)`.
2. **Introduce `PlotWorkbenchError` in `crates/04_bindings/plot_workbench/src/error.rs`**: Replace public `Result<_, String>` signatures across `export`, `export_primitives`, and `gif_stream` with `Result<_, PlotWorkbenchError>`, add `From<PlotWorkbenchError> for GuiError`, make `PlotUi3DExt::sidecar_3d_mut` return `Option<&mut Plot3DSeriesSidecar>` without `.expect(...)`, and regenerate `apps/unified_verification/api_baseline/plot_workbench/`.
3. **Remove unused `plot_workbench` dependency from `apps/gui_workbench_climate/Cargo.toml`** and regenerate `docs/architecture/system_overview.md` via `xtask generate-overview`.
4. **Eliminate heap allocation in `compute_epidemic_peak`** using a zero-cost `PlotPointSlice` wrapper implementing `oxidizemath::prelude::PointSeries`.
5. **Install `plot_workbench::install_plot_chrome_hooks()` via `std::sync::Once` in `render_default_tool_root`** so standalone `tool.show(ctx)` calls register plot capture hooks without repeated allocations.
6. **Keep the hover probe stationary across Undo in `accessibility_status_tests.rs`** by using `split_ratio = 0.52` so the Undo action does not flip the compact-toolbar breakpoint underneath the pointer.

## Consequences

- `unified_verification batch-static` and `test-policy-audit` complete in seconds instead of timing out in CI.
- `plot_workbench` adheres to typed domain error contracts and panic-free invariants with updated API baseline shards.
- All host, `wasm32-unknown-unknown`, `no_std`, documentation, script-linting, packaging dry-run, and GUI workbench tests pass cleanly.
