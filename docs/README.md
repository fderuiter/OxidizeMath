# OxidizeMath Documentation

Welcome to the OxidizeMath documentation directory.

## `#![no_std]` & Bare-Metal Quick Start

The primary [`oxidizemath`](../crates/04_bindings/oxidizemath/README.md) facade ships with `default = []` and compiles without `std` or a heap allocator on bare-metal targets (such as `thumbv7em-none-eabihf`):

```toml
[dependencies]
# Bare-metal #![no_std] with zero-alloc actuarial kernels and serde (omit `features` for core engines only):
oxidizemath = { git = "https://github.com/fderuiter/OxidizeMath.git", tag = "v0.5.0", default-features = false, features = ["actuarial", "serde"] }
```

Enable `alloc`, `serde`, or `actuarial` on `#![no_std]` targets, or enable `std` and any host domain feature for desktop/server builds.

## Architecture Guides

The [Architecture Guide Suite](architecture/README.md) provides centralized blueprints, diagrams, and developer walkthroughs:

- **[System Overview & Crate Topology](architecture/system_overview.md)**: Architectural layers, crate dependency graphs, and catalog across all workspace crates.
- **[CERA Framework Guide](architecture/cera_framework.md)**: Climate-invariant Encoding through Representation Alignment and climate modeling pipelines.
- **[Zero-Allocation Runtime Guide](architecture/zero_allocation_runtime.md)**: NASA Power of 10 Rule 3 enforcement, `VerifiedAllocator`, and verified engine execution rules.
- **[Interactive Tool Walkthrough](architecture/interactive_tool_walkthrough.md)**: Step-by-step developer guide to implement interactive simulations with `InteractiveTool`.

## Mathematical Specifications

The [Canonical Mathematical Specifications](math_specs/README.md) document governing equations, bibliography citations, numerical stability bounds, and domains of validity across the 20 mathematical and solver crates:

- **[`math_commons`](math_specs/math_commons.md)**
- **[`engine_linalg`](math_specs/engine_linalg.md)**
- **[`engine_diffeq`](math_specs/engine_diffeq.md)**
- **[`engine_pde`](math_specs/engine_pde.md)**
- **[`engine_prob`](math_specs/engine_prob.md)**
- **[`engine_spectral`](math_specs/engine_spectral.md)**
- **[`engine_symbolic`](math_specs/engine_symbolic.md)**
- **[`pure_math`](math_specs/pure_math.md)**
- **[`domain_ai`](math_specs/domain_ai.md)**
- **[`domain_analytics`](math_specs/domain_analytics.md)**
- **[`domain_applied`](math_specs/domain_applied.md)**
- **[`domain_biology`](math_specs/domain_biology.md)**
- **[`domain_climate`](math_specs/domain_climate.md)**
- **[`domain_cs`](math_specs/domain_cs.md)**
- **[`domain_economics`](math_specs/domain_economics.md)**
- **[`domain_engineering`](math_specs/domain_engineering.md)**
- **[`domain_epidemiology`](math_specs/domain_epidemiology.md)**
- **[`domain_finance`](math_specs/domain_finance.md)**
- **[`domain_medicine`](math_specs/domain_medicine.md)**
- **[`domain_or`](math_specs/domain_or.md)**
- **[`domain_physics`](math_specs/domain_physics.md)**

## Architectural Decision Records (ADRs)

Accepted architectural design decisions for OxidizeMath live as individual Markdown files in `docs/adr/` (`docs/adr/YYYYMMDD-<slug>.md`) and are discovered and validated directly by `unified_verification` without editing shared index tables. See the [Architectural Decision Records Guide](adr/README.md) for naming, section, and validation rules.

## Contributing

For guidelines on coding style, safety standards, and repository workflows, see the [Contributing Guide](../CONTRIBUTING.md).
