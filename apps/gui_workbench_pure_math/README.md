# `gui_workbench_pure_math`

Interactive pure mathematics and quantitative finance workbench (algorithmic information, analysis, elliptic curves, financial math, geometry & topology, graph theory, hyperbolic geometry, number theory, stochastic processes) for OxidizeMath.

## 1. Overview & Architecture

`gui_workbench_pure_math` (`tier = "apps"`) is one of the six `AcademicDomain` GUI workbench crates built atop `gui_framework` and `oxidizemath`. Isolating domain tabs into per-domain library crates enables parallel feature development and incremental Cargo compilation without rebuilding unrelated scientific domains.

### Registered Domain Tabs

- `algorithmic_information` (`#[cfg(feature = "pure_math")]`)
- `analysis` (`#[cfg(feature = "pure_math")]`)
- `elliptic_curves` (`#[cfg(feature = "pure_math")]`)
- `financial_math` (`#[cfg(feature = "finance")]`)
- `geometry_topology` (`#[cfg(feature = "pure_math")]`)
- `graph_theory` (`#[cfg(feature = "pure_math")]`)
- `hyperbolic_geometry` (`#[cfg(feature = "pure_math")]`)
- `number_theory` (`#[cfg(feature = "pure_math")]`)
- `stochastic_processes` (`#[cfg(feature = "pure_math")]`)

All tabs register their [`gui_framework::tabs::TabDescriptor`] entries via `inventory::submit!`, and cross-tab handoffs route through [`gui_framework::handoffs`] and `gui_framework::app::WorkspaceBus`.

## Dependency Policy

- Mathematical solvers and numeric kernels are imported strictly through the `oxidizemath` facade (`crates/04_bindings/oxidizemath`).
- Shared UI widgets, `InteractiveTool` capability traits, `SimulationFramework`, async workers, camera, audio, accessibility, and URL codecs are imported from `gui_framework`.
- All domain features default to off (`default = []`) so single-domain feature builds on `math_explorer_gui` activate at most one `crates/03_domains/*` crate.

```text
gui_workbench_pure_math::register_workbench();
```

## 2. Developer Instructions

```bash
cargo check -p gui_workbench_pure_math --all-features
cargo test -p gui_workbench_pure_math --all-features
```
