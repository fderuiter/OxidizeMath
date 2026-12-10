# `gui_workbench_climate`

Interactive climate dynamics and energy-balance workbench for OxidizeMath.

## 1. Overview & Architecture

`gui_workbench_climate` (`tier = "apps"`) is one of the six `AcademicDomain` GUI workbench crates built atop `gui_framework` and `oxidizemath`. Isolating domain tabs into per-domain library crates enables parallel feature development and incremental Cargo compilation without rebuilding unrelated scientific domains.

### Registered Domain Tabs

- `climate` (`#[cfg(feature = "climate")]`)

All tabs register their [`gui_framework::tabs::TabDescriptor`] entries via `inventory::submit!`, and cross-tab handoffs route through [`gui_framework::handoffs`] and `gui_framework::app::WorkspaceBus`.

## Dependency Policy

- Mathematical solvers and numeric kernels are imported strictly through the `oxidizemath` facade (`crates/04_bindings/oxidizemath`).
- Shared UI widgets, `InteractiveTool` capability traits, `SimulationFramework`, async workers, camera, audio, accessibility, and URL codecs are imported from `gui_framework`.
- All domain features default to off (`default = []`) so single-domain feature builds on `math_explorer_gui` activate at most one `crates/03_domains/*` crate.

```text
gui_workbench_climate::register_workbench();
```

## 2. Developer Instructions

```bash
cargo check -p gui_workbench_climate --all-features
cargo test -p gui_workbench_climate --all-features
```
