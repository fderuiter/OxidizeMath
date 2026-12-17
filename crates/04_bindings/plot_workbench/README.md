# `plot_workbench`

![Maturity: Experimental](https://img.shields.io/badge/maturity-Experimental-d29922.svg)

> **Maturity Tier:** `Experimental` — governed Tier 4 first-party plotting chrome, LaTeX math layout, curve fitting, critical-point detection, interactive data tables, WCAG 2.2 AA accessibility helpers, 3D sidecars, and multi-format export pipelines injected into vendored `egui_plot` via `PlotChromeHooks`.

## 1. Overview & Architecture

`plot_workbench` isolates all first-party OxidizeMath plotting extensions outside the vendored `crates/04_bindings/egui_plot` crate so upstream `egui_plot` updates remain minimal while first-party plotting code obeys all workspace quality gates (`<= 500`-line files, `<= 60`-line functions, `missing_docs`, AST clone detection, and `[lints] workspace = true`).

- **Chrome Hook Inversion (`install_plot_chrome_hooks`)**: Registers `WorkbenchPlotChromeHooks` with `egui_plot::register_plot_chrome_hooks` so `egui_plot` never depends upward on `plot_workbench` or `apps/*`.
- **LaTeX Math Layout & Speech (`latex`)**: Renders `latex_math` ASTs into `egui::text::LayoutJob` values for axis labels, legends, callouts, and inline prose, plus screen-reader speech formatting.
- **Exporters & File I/O (`export`, `export_primitives`, `export_modal`, `csv_import`)**: Provides CSV/JSON/SVG/PNG/GIF offscreen rendering, streaming GIF encoding, clipboard transfer, and native/WASM file dialogs backed by `oxidize_core`.
- **Scientific Analysis (`fit`, `fit_overlay`, `fit_export`, `poi`)**: Integrates `engine_opt` nonlinear/polynomial curve fitting and `math_commons` critical-point and intersection detection.
- **Interactive Overlays & Accessibility (`data_table`, `plot_overlays`, `snapshot`, `sidecar_3d`, `a11y`, `modal_lifecycle`)**: Supplies 2D/3D data inspection tables, docked toolbars, overlay persistence snapshots, modal input masking, and WCAG 2.2 AA contrast/focus/tooltip helpers.

```rust
use plot_workbench::latex::format_math_for_speech;

let spoken = format_math_for_speech(r"\alpha + \beta");
assert!(!spoken.is_empty());
```

## 2. Developer Instructions

Run unit tests, doctests, Clippy, and WebAssembly checks from the workspace root:

```bash
cargo test -p plot_workbench --all-features
cargo test --doc -p plot_workbench --all-features
cargo clippy -p plot_workbench --all-targets --all-features -- -D warnings
cargo check -p plot_workbench --target wasm32-unknown-unknown --all-features
```
