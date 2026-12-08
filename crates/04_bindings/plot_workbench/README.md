# Plot Workbench (`plot_workbench`)

![License](https://img.shields.io/badge/license-AGPL-blue.svg)
![Language](https://img.shields.io/badge/language-Rust-orange.svg)

First-party interactive plotting workbench extensions for OxidizeMath, decoupled from the vendored upstream `egui_plot` crate via `egui_plot::PlotChromeHooks`, `egui_plot::PlotFrameCapture`, and `egui_plot::PlotHostServices`.

## 1. Overview & Architecture

`plot_workbench` lives in Tier `04_bindings` (`release_role = "internal"`) and houses all first-party plotting subsystems previously embedded inside `crates/04_bindings/egui_plot`:

- **LaTeX & Math Label Layout** (`latex`): Inline math, fractions, superscripts/subscripts, delimiters, and Greek/operator glyphs.
- **Exporters & File I/O** (`export`, `export_modal`, `export_primitives`, `csv_import`, `gif_stream`, `file_io`): PNG, SVG, GIF, CSV, and JSON figure/dataset export on native and `wasm32-unknown-unknown`.
- **Curve Fitting & Overlays** (`fit`, `fit_overlay`, `fit_export`): Built-in and custom nonlinear regression models powered by `engine_opt` and `math_commons`.
- **Interactive Modals & Overlays** (`data_table`, `plot_overlays`, `modal_lifecycle`, `snapshot`, `poi`, `poi_interaction`, `runtime_cache`, `callout`): Data tables, docked toolbars, critical-point navigation, and preset snapshot sync.
- **3D Sidecars & Accessibility** (`sidecar_3d`, `a11y`, `commands`): World-coordinate 3D series formatting, WCAG 2.2 AA contrast/focus rings, AccessKit announcements, and keyboard command registration.

All cross-crate frame captures and host services are stored in `egui::Context` data (`PlotFrameCapture` and `PlotHostServices`) rather than global `static` or `thread_local!` channels.

## 2. Developer Instructions

### Installing Workbench Hooks on an `egui::Context`

```rust
use plot_workbench::format::format_axis_tick;

let label = format_axis_tick(2.5, 0.5);
assert_eq!(label, "2.5");
```

### Running Tests and Verification

```bash
cargo test -p plot_workbench --all-features
cargo clippy -p plot_workbench --all-targets --all-features -- -D warnings
```

See [CONTRIBUTING.md](../../../CONTRIBUTING.md) and [AGENTS.md](../../../AGENTS.md) for workspace size, lint, and verification rules.
