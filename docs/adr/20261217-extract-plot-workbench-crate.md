# ADR-20261217: Extract `plot_workbench` Crate from Vendored `egui_plot`

- **Date**: 2026-12-17
- **Status**: Accepted (Part 1 of 2)
- **Related**: Solution `e050c8ae-beb7-596f-ae1e-60e79e7d5bf6`

## Context

`crates/04_bindings/egui_plot` was vendored at `0.34.1` via `[patch.crates-io]` and gradually accumulated ~17,000+ lines of first-party OxidizeMath plotting workbench features (LaTeX math layout, WCAG 2.2 AA tooltips and axis controls, modal lifecycle management, curve fitting and codegen, critical-point detection, 3D sidecar mapping, CSV import/export, offscreen PNG/SVG/GIF primitive rendering, data table modals, and overlay persistence snapshots). Because `egui_plot` carried `release_role = "vendored"` and blanket verification exemptions, first-party code lived outside standard `500`-line file, `60`-line function, complexity, and rustdoc governance, while `egui_plot/Cargo.toml` pulled in first-party engine crates (`engine_opt`, `latex_math`, `math_commons`, `oxidize_core`) and media/clipboard/WASM crates.

## Decision

1. **Create governed `crates/04_bindings/plot_workbench`** (`tier = "04_bindings"`, `release_role = "internal"`, `version = "0.1.0"`, `[lints] workspace = true`) containing all first-party plotting workbench modules decomposed into `<= 500`-line files and `<= 60`-line functions with full rustdoc coverage and zero unwhitelisted `#[allow(...)]`.
2. **Introduce a narrow `PlotChromeHooks` extension trait** in `crates/04_bindings/egui_plot/src/hooks.rs` and pure `export_types.rs` data structures so `plot_workbench` injects toolbar, context-menu, modal, LaTeX label layout, accessibility, curve-fit, POI, callout, and export workflows into `egui_plot` without upward DAG edges (`egui_plot` never depends on `plot_workbench` or `apps/*`).
3. **Strip first-party-only dependencies from `crates/04_bindings/egui_plot/Cargo.toml`** (`engine_opt`, `latex_math`, `math_commons`, `oxidize_core`, `png`, `image`, `rfd`, `arboard`, `wasm-bindgen`, `wasm-bindgen-futures`, `js-sys`, `web-sys`) while keeping `version = "0.34.1"` and root `[patch.crates-io]`.
4. **Defer side-channel removal and `[vendored_files]` whitelist scoping to Part 2 (PR #13b/2)** so each PR remains reviewable and independently green.

## Consequences

- `egui_plot` returns to a minimal, dependency-clean vendored plotting core.
- All first-party plotting features live under full OxidizeMath governance (`plot_workbench`).
- Workspace GUI apps (`gui_framework`, `gui_workbench_*`, `math_explorer_gui`) install `plot_workbench::install_plot_chrome_hooks()` and import workbench APIs directly from `plot_workbench`.
