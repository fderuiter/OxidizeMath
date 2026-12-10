# `gui_workbench_biology`

Interactive biology and epidemiology workbench (biochemical kinetics, cannibalism, epidemiology, morphogenesis, neuroscience) for OxidizeMath.

## 1. Overview & Architecture

`gui_workbench_biology` (`tier = "apps"`) is one of the six `AcademicDomain` GUI workbench crates built atop `gui_framework` and `oxidizemath`. Isolating domain tabs into per-domain library crates enables parallel feature development and incremental Cargo compilation without rebuilding unrelated scientific domains.

### Registered Domain Tabs

- `biochemical` (`#[cfg(feature = "biology")]`)
- `cannibalism` (`#[cfg(feature = "biology")]`)
- `epidemiology` (`#[cfg(feature = "epidemiology")]`)
- `morphogenesis` (`#[cfg(feature = "biology")]`)
- `neuroscience` (`#[cfg(feature = "biology")]`)

All tabs register their [`gui_framework::tabs::TabDescriptor`] entries via `inventory::submit!`, and cross-tab handoffs route through [`gui_framework::handoffs`] and `gui_framework::app::WorkspaceBus`.

## Dependency Policy

- Mathematical solvers and numeric kernels are imported strictly through the `oxidizemath` facade (`crates/04_bindings/oxidizemath`).
- Shared UI widgets, `InteractiveTool` capability traits, `SimulationFramework`, async workers, camera, audio, accessibility, and URL codecs are imported from `gui_framework`.
- All domain features default to off (`default = []`) so single-domain feature builds on `math_explorer_gui` activate at most one `crates/03_domains/*` crate.

```text
gui_workbench_biology::register_workbench();
```

## 2. Developer Instructions

```bash
cargo check -p gui_workbench_biology --all-features
cargo test -p gui_workbench_biology --all-features
```
