# ADR: Extract First-Party Plotting Workbench into `plot_workbench` Crate

## Status

Accepted (2026-12-07)

## Context

`crates/04_bindings/egui_plot` started as a vendored fork of upstream `egui_plot 0.34.1`, but accumulated ~20,000+ lines of first-party OxidizeMath plotting infrastructure (curve fitting, critical-point detection, high-res PNG/SVG/GIF export, CSV/TSV import overlays, accessible data tables, LaTeX math typesetting, modal lifecycle, callouts, and plot snapshot persistence). Because `egui_plot` was blanket-exempt from workspace lint inheritance, the 500-line file limit, Clippy bypass audits, and clone detection, all first-party plotting code lived outside workspace governance. Additionally, `egui_plot` relied on process-global `static`/`thread_local!` buffers to pass datasets, primitives, and live-region announcements between plots and `math_explorer_gui`.

## Decision

1. **Extract `crates/04_bindings/plot_workbench`**: Move all first-party plotting subsystems out of `egui_plot` into a dedicated Tier `04_bindings` workspace crate (`plot_workbench`) with `[lints] workspace = true`, strict `<= 500` line files, `<= 60` line functions, and zero blanket verification exemptions.
2. **Trim `egui_plot` to the 11 upstream vendor files**: Remove first-party dependencies (`engine_opt`, `math_commons`, `png`, `image`, `rfd`, `arboard`, `wasm-bindgen`, `web-sys`, etc.) from `egui_plot/Cargo.toml` and keep only the 11 upstream source files plus minimal `PlotChromeHooks`, `PlotHostServices`, and `PlotFrameCapture` extension points.
3. **Replace global channels with `egui::Context`-scoped state**: Move frame-captured 2D datasets, 3D sidecar series, export primitives, pending callouts, live-region announcers, and chrome hooks into `egui::Context` temp data (`PlotFrameCapture` and `PlotHostServices`), eliminating cross-context global state leakage.
4. **Replace blanket `"egui_plot"` verification skips with `[vendored_files]`**: Add an explicit 11-file `[vendored_files]` manifest in `verification_whitelist.toml` enforced by `unified_verification` across file-length checks, Clippy-bypass audits, and clone detection so any new file added inside `crates/04_bindings/egui_plot` is subject to full first-party governance.

## Consequences

- First-party plotting code is now governed by workspace lints, API baseline tracking, file-length limits, and WASM coverage checks.
- `egui_plot` is a thin vendored dependency that is straightforward to rebase against upstream releases.
- `apps/math_explorer_gui` installs `plot_workbench::install_plot_workbench(ctx)` and reads frame-captured datasets/primitives through `egui::Context`-scoped APIs, improving test isolation and multi-context safety.
