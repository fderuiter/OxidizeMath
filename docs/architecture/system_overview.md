# System Overview and Crate Topology

This document describes the high-level system architecture and crate topology of OxidizeMath.

## System Architecture

OxidizeMath organizes scientific computation and interactive visualization into five clear architectural layers:

```mermaid
graph TD
    UI[Layer 5: User Interface and Applications]
    Domain[Layer 4: Domain Simulation Engines]
    Math[Layer 3: Mathematical Infrastructure]
    Core[Layer 2: Core Foundations and Verification]
    Tooling[Layer 1: Developer Tooling and Quality Gates]

    UI --> Domain
    UI --> Math
    Domain --> Math
    Domain --> Core
    Math --> Core
    Tooling -.-> Core
    Tooling -.-> Math
    Tooling -.-> Domain
    Tooling -.-> UI

    style UI fill:#bbf,stroke:#333,stroke-width:1px
    style Domain fill:#bfb,stroke:#333,stroke-width:1px
    style Math fill:#fbf,stroke:#333,stroke-width:1px
    style Core fill:#fbb,stroke:#333,stroke-width:1px
    style Tooling fill:#ddd,stroke:#333,stroke-width:1px
```

### Architectural Layers

1. **Developer Tooling (Layer 1)**: Tools execute pre-commit checks, verify code traceability, and test documentation examples.
2. **Core Foundations and Verification (Layer 2)**: Crates provide memory allocators, runtime verification, and macro definitions.
3. **Mathematical Infrastructure (Layer 3)**: Crates provide numerical types, constants, theorem metadata, and mathematical primitives.
4. **Domain Simulation Engines (Layer 4)**: Crates implement domain-specific mathematical models for AI, physics, biology, and climate.
5. **User Interface and Applications (Layer 5)**: Applications combine domain simulations into interactive visual tools.

## Crate Dependency Topology

The following Mermaid diagram shows the primary dependency graph across all workspace crates:

<!-- BEGIN GENERATED: crate-topology -->
```mermaid
graph TD
    subgraph Apps_and_Tooling["apps/ & Developer Tooling"]
        pkg_benchmarks[benchmarks]
        pkg_ci_verification[ci_verification]
        pkg_gui_framework[gui_framework]
        pkg_gui_workbench_ai[gui_workbench_ai]
        pkg_gui_workbench_applied[gui_workbench_applied]
        pkg_gui_workbench_biology[gui_workbench_biology]
        pkg_gui_workbench_climate[gui_workbench_climate]
        pkg_gui_workbench_physics[gui_workbench_physics]
        pkg_gui_workbench_pure_math[gui_workbench_pure_math]
        pkg_math_explorer_gui[math_explorer_gui]
        pkg_oxidize_cli["oxidize-cli"]
        pkg_unified_verification[unified_verification]
        pkg_xtask[xtask]
    end

    subgraph Tier_04_Bindings["crates/04_bindings"]
        pkg_egui_plot[egui_plot]
        pkg_markdown_tests[markdown_tests]
        pkg_math_explorer[math_explorer]
        pkg_oxidize_ffi[oxidize_ffi]
        pkg_oxidize_py[oxidize_py]
        pkg_oxidize_wasm[oxidize_wasm]
        pkg_oxidizemath[oxidizemath]
        pkg_plot_workbench[plot_workbench]
        pkg_scientific_verification[scientific_verification]
    end

    subgraph Tier_03_Domains["03_domains (Isolated Scientific Domains)"]
        pkg_domain_actuarial[domain_actuarial]
        pkg_domain_ai[domain_ai]
        pkg_domain_analytics[domain_analytics]
        pkg_domain_biology[domain_biology]
        pkg_domain_climate[domain_climate]
        pkg_domain_cs[domain_cs]
        pkg_domain_economics[domain_economics]
        pkg_domain_engineering[domain_engineering]
        pkg_domain_epidemiology[domain_epidemiology]
        pkg_domain_finance[domain_finance]
        pkg_domain_medical_physics[domain_medical_physics]
        pkg_domain_medicine[domain_medicine]
        pkg_domain_or[domain_or]
        pkg_domain_physics[domain_physics]
        pkg_domain_quantum[domain_quantum]
    end

    subgraph Tier_02_Engines["02_engines (#![no_std] Solver Engines)"]
        pkg_engine_diffeq[engine_diffeq]
        pkg_engine_graph[engine_graph]
        pkg_engine_linalg[engine_linalg]
        pkg_engine_opt[engine_opt]
        pkg_engine_pde[engine_pde]
        pkg_engine_prob[engine_prob]
        pkg_engine_spectral[engine_spectral]
        pkg_engine_symbolic[engine_symbolic]
    end

    subgraph Tier_01_Pure["01_pure (Core Infrastructure & Pure Mathematics)"]
        pkg_diagnostics[diagnostics]
        pkg_federated_registry[federated_registry]
        pkg_math_commons[math_commons]
        pkg_oxidize_core[oxidize_core]
        pkg_oxidize_traceability[oxidize_traceability]
        pkg_pure_math[pure_math]
    end

    subgraph Tier_00_Foundation["00_foundation (#![no_std] Primitives & Verification)"]
        pkg_latex_math[latex_math]
        pkg_math_diagnostics[math_diagnostics]
        pkg_math_diagnostics_derive[math_diagnostics_derive]
        pkg_math_memory[math_memory]
        pkg_math_rng[math_rng]
        pkg_math_scalars[math_scalars]
        pkg_oxidize_ed25519[oxidize_ed25519]
        pkg_scientific_metadata[scientific_metadata]
        pkg_verified_engine[verified_engine]
        pkg_verified_engine_macros[verified_engine_macros]
        pkg_workspace_manifest[workspace_manifest]
    end

    pkg_benchmarks --> pkg_oxidizemath
    pkg_ci_verification -.-> pkg_workspace_manifest
    pkg_gui_framework --> pkg_egui_plot & pkg_federated_registry & pkg_oxidize_traceability & pkg_oxidizemath & pkg_plot_workbench
    pkg_gui_workbench_ai --> pkg_egui_plot & pkg_gui_framework & pkg_oxidizemath & pkg_plot_workbench
    pkg_gui_workbench_applied --> pkg_egui_plot & pkg_federated_registry & pkg_gui_framework & pkg_oxidizemath & pkg_plot_workbench
    pkg_gui_workbench_biology --> pkg_egui_plot & pkg_gui_framework & pkg_oxidizemath & pkg_plot_workbench
    pkg_gui_workbench_climate --> pkg_egui_plot & pkg_gui_framework & pkg_oxidizemath
    pkg_gui_workbench_physics --> pkg_egui_plot & pkg_gui_framework & pkg_oxidizemath & pkg_plot_workbench
    pkg_gui_workbench_pure_math --> pkg_egui_plot & pkg_federated_registry & pkg_gui_framework & pkg_oxidizemath & pkg_plot_workbench
    pkg_math_explorer_gui --> pkg_egui_plot & pkg_federated_registry & pkg_gui_framework & pkg_gui_workbench_ai & pkg_gui_workbench_applied & pkg_gui_workbench_biology & pkg_gui_workbench_climate & pkg_gui_workbench_physics & pkg_gui_workbench_pure_math & pkg_oxidize_traceability & pkg_oxidizemath & pkg_plot_workbench
    pkg_oxidize_cli --> pkg_oxidize_traceability & pkg_oxidizemath
    pkg_unified_verification -.-> pkg_ci_verification & pkg_oxidize_traceability & pkg_scientific_verification & pkg_verified_engine & pkg_workspace_manifest
    pkg_xtask -.-> pkg_latex_math & pkg_workspace_manifest
    pkg_markdown_tests -.-> pkg_ci_verification & pkg_diagnostics & pkg_domain_actuarial & pkg_domain_ai & pkg_domain_analytics & pkg_domain_biology & pkg_domain_climate & pkg_domain_cs & pkg_domain_economics & pkg_domain_engineering & pkg_domain_epidemiology & pkg_domain_finance & pkg_domain_medical_physics & pkg_domain_medicine & pkg_domain_or & pkg_domain_physics & pkg_domain_quantum & pkg_engine_diffeq & pkg_engine_graph & pkg_engine_linalg & pkg_engine_opt & pkg_engine_pde & pkg_engine_prob & pkg_engine_spectral & pkg_engine_symbolic & pkg_federated_registry & pkg_latex_math & pkg_math_commons & pkg_math_diagnostics & pkg_math_diagnostics_derive & pkg_math_explorer & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_oxidize_ed25519 & pkg_oxidize_ffi & pkg_oxidize_py & pkg_oxidize_traceability & pkg_oxidize_wasm & pkg_oxidizemath & pkg_plot_workbench & pkg_pure_math & pkg_scientific_metadata & pkg_unified_verification & pkg_verified_engine & pkg_verified_engine_macros & pkg_workspace_manifest
    pkg_math_explorer --> pkg_oxidizemath
    pkg_oxidize_ffi --> pkg_math_diagnostics & pkg_oxidizemath
    pkg_oxidize_py --> pkg_math_diagnostics & pkg_oxidizemath
    pkg_oxidize_wasm --> pkg_engine_diffeq & pkg_engine_graph & pkg_engine_linalg & pkg_engine_opt & pkg_engine_pde & pkg_engine_spectral & pkg_engine_symbolic & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_scalars & pkg_oxidize_core
    pkg_oxidizemath --> pkg_diagnostics & pkg_domain_actuarial & pkg_domain_ai & pkg_domain_analytics & pkg_domain_biology & pkg_domain_climate & pkg_domain_cs & pkg_domain_economics & pkg_domain_engineering & pkg_domain_epidemiology & pkg_domain_finance & pkg_domain_medical_physics & pkg_domain_medicine & pkg_domain_or & pkg_domain_physics & pkg_domain_quantum & pkg_engine_diffeq & pkg_engine_graph & pkg_engine_linalg & pkg_engine_opt & pkg_engine_pde & pkg_engine_prob & pkg_engine_spectral & pkg_engine_symbolic & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_scientific_metadata & pkg_verified_engine
    pkg_plot_workbench --> pkg_egui_plot & pkg_engine_opt & pkg_latex_math & pkg_math_commons & pkg_math_scalars & pkg_oxidize_core
    pkg_scientific_verification -.-> pkg_domain_actuarial & pkg_domain_ai & pkg_domain_analytics & pkg_domain_biology & pkg_domain_climate & pkg_domain_cs & pkg_domain_economics & pkg_domain_engineering & pkg_domain_epidemiology & pkg_domain_finance & pkg_domain_medical_physics & pkg_domain_medicine & pkg_domain_or & pkg_domain_physics & pkg_domain_quantum & pkg_engine_linalg & pkg_engine_opt & pkg_engine_pde & pkg_math_commons & pkg_oxidize_core & pkg_oxidize_traceability & pkg_pure_math & pkg_verified_engine
    pkg_domain_actuarial --> pkg_engine_prob & pkg_math_diagnostics & pkg_oxidize_core & pkg_verified_engine
    pkg_domain_ai --> pkg_engine_diffeq & pkg_engine_linalg & pkg_engine_opt & pkg_engine_symbolic & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_verified_engine
    pkg_domain_analytics --> pkg_engine_linalg & pkg_engine_opt & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_verified_engine
    pkg_domain_biology --> pkg_engine_diffeq & pkg_engine_linalg & pkg_engine_pde & pkg_engine_spectral & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_scientific_metadata & pkg_verified_engine
    pkg_domain_climate --> pkg_engine_linalg & pkg_engine_prob & pkg_engine_symbolic & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_verified_engine
    pkg_domain_cs --> pkg_engine_linalg & pkg_engine_spectral & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_oxidize_ed25519 & pkg_pure_math & pkg_verified_engine
    pkg_domain_economics --> pkg_engine_diffeq & pkg_engine_linalg & pkg_engine_opt & pkg_engine_pde & pkg_engine_prob & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_verified_engine
    pkg_domain_engineering --> pkg_engine_diffeq & pkg_engine_linalg & pkg_engine_opt & pkg_engine_spectral & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_verified_engine
    pkg_domain_epidemiology --> pkg_engine_diffeq & pkg_engine_graph & pkg_engine_linalg & pkg_math_commons & pkg_math_diagnostics & pkg_math_rng & pkg_oxidize_core & pkg_pure_math & pkg_verified_engine
    pkg_domain_finance --> pkg_engine_diffeq & pkg_engine_linalg & pkg_engine_opt & pkg_engine_pde & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_verified_engine
    pkg_domain_medical_physics --> pkg_engine_linalg & pkg_engine_opt & pkg_engine_spectral & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_scalars & pkg_pure_math & pkg_verified_engine
    pkg_domain_medicine --> pkg_engine_diffeq & pkg_engine_linalg & pkg_engine_opt & pkg_engine_prob & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_verified_engine
    pkg_domain_or --> pkg_engine_opt & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_scalars & pkg_pure_math & pkg_verified_engine
    pkg_domain_physics --> pkg_engine_diffeq & pkg_engine_linalg & pkg_engine_opt & pkg_engine_pde & pkg_engine_symbolic & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_pure_math & pkg_scientific_metadata & pkg_verified_engine
    pkg_domain_quantum --> pkg_engine_linalg & pkg_engine_pde & pkg_engine_spectral & pkg_engine_symbolic & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_scalars & pkg_pure_math & pkg_scientific_metadata & pkg_verified_engine
    pkg_engine_diffeq --> pkg_engine_linalg & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_verified_engine
    pkg_engine_graph --> pkg_engine_linalg & pkg_math_diagnostics & pkg_math_memory & pkg_math_scalars & pkg_verified_engine
    pkg_engine_linalg --> pkg_math_memory & pkg_math_scalars
    pkg_engine_opt --> pkg_engine_linalg & pkg_engine_pde & pkg_math_diagnostics & pkg_math_scalars & pkg_scientific_metadata & pkg_verified_engine
    pkg_engine_pde --> pkg_engine_linalg & pkg_engine_spectral & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_verified_engine
    pkg_engine_prob --> pkg_engine_symbolic & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_verified_engine
    pkg_engine_spectral --> pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_scalars & pkg_verified_engine
    pkg_engine_symbolic --> pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_scalars
    pkg_diagnostics --> pkg_math_diagnostics
    pkg_federated_registry --> pkg_diagnostics
    pkg_math_commons --> pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_verified_engine
    pkg_oxidize_core --> pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_verified_engine & pkg_workspace_manifest
    pkg_oxidize_traceability --> pkg_oxidize_ed25519 & pkg_scientific_metadata & pkg_workspace_manifest
    pkg_pure_math --> pkg_diagnostics & pkg_engine_diffeq & pkg_engine_graph & pkg_engine_linalg & pkg_engine_opt & pkg_engine_symbolic & pkg_math_commons & pkg_math_diagnostics & pkg_math_memory & pkg_math_rng & pkg_math_scalars & pkg_oxidize_core & pkg_scientific_metadata & pkg_verified_engine
    pkg_math_diagnostics --> pkg_math_diagnostics_derive
    pkg_math_memory --> pkg_math_diagnostics
    pkg_math_rng --> pkg_math_diagnostics & pkg_math_scalars
    pkg_math_scalars --> pkg_math_diagnostics & pkg_math_memory
    pkg_verified_engine --> pkg_scientific_metadata & pkg_verified_engine_macros

    style pkg_ci_verification fill:#eee,stroke:#333
    style pkg_math_explorer fill:#cde,stroke:#333
    style pkg_math_explorer_gui fill:#cde,stroke:#333
    style pkg_oxidize_wasm fill:#cde,stroke:#333
    style pkg_oxidizemath fill:#cde,stroke:#333
    style pkg_unified_verification fill:#eee,stroke:#333
    style pkg_verified_engine fill:#fed,stroke:#333
```
<!-- END GENERATED: crate-topology -->

## Workspace Crate Catalog

The workspace contains all member crates declared in `Cargo.toml`:

<!-- BEGIN GENERATED: crate-catalog -->
| Crate Directory | Primary Role | Documentation Reference |
| :--- | :--- | :--- |
| `crates/00_foundation/latex_math` | Zero-dependency bounded LaTeX math parser, headless MathNode AST, and unified symbol tables for OxidizeMath. | [latex_math](../../crates/00_foundation/latex_math/README.md) |
| `crates/00_foundation/math_diagnostics` | Zero-allocation no_std diagnostic traits and severity contracts for OxidizeMath engines and domain solvers. | [math_diagnostics](../../crates/00_foundation/math_diagnostics/README.md) |
| `crates/00_foundation/math_diagnostics_derive` | Procedural derive macro implementing zero-allocation math_diagnostics::Diagnostic for OxidizeMath error types. | [math_diagnostics_derive](../../crates/00_foundation/math_diagnostics_derive/README.md) |
| `crates/00_foundation/math_memory` | Zero-unsafe #![no_std] bytemuck byte arena, boolean views, and unified SolverWorkspace substrate | [math_memory](../../crates/00_foundation/math_memory/README.md) |
| `crates/00_foundation/math_rng` | Zero-allocation Tier 0 no_std ChaCha8 PRNG streams, generic IEEE-754 samplers, and 64D static-table QMC views. | [math_rng](../../crates/00_foundation/math_rng/README.md) |
| `crates/00_foundation/math_scalars` | Tier 0 no_std algebraic scalar hierarchy, 0-ULP libm IEEE-754 kernels, dual numbers, and solver workspace primitives. | [math_scalars](../../crates/00_foundation/math_scalars/README.md) |
| `crates/00_foundation/oxidize_ed25519` | Zero-dependency, no_std, constant-time RFC 8032 Ed25519 and FIPS 180-4 SHA-512 primitives for OxidizeMath. | [oxidize_ed25519](../../crates/00_foundation/oxidize_ed25519/README.md) |
| `crates/00_foundation/scientific_metadata` | Standardized no_std metadata contracts, maturity tier descriptors, parameter constraints, and citations for OxidizeMath. | [scientific_metadata](../../crates/00_foundation/scientific_metadata/README.md) |
| `crates/00_foundation/verified_engine` | Zero-allocation runtime verification harness, NASA Power of 10 enforcement, and complexity tracking for OxidizeMath. | [verified_engine](../../crates/00_foundation/verified_engine/README.md) |
| `crates/00_foundation/verified_engine_macros` | Static analysis procedural macros enforcing NASA Power of 10 rules and scientific theory metadata for OxidizeMath. | [verified_engine_macros](../../crates/00_foundation/verified_engine_macros/README.md) |
| `crates/00_foundation/workspace_manifest` | Pure-std zero-dependency Cargo workspace topology and crate metadata discovery for OxidizeMath. | [workspace_manifest](../../crates/00_foundation/workspace_manifest/README.md) |
| `crates/01_pure/diagnostics` | High-integrity diagnostic trait, panic-isolated event bus, and telemetry hooks for OxidizeMath. | [diagnostics](../../crates/01_pure/diagnostics/README.md) |
| `crates/01_pure/federated_registry` | Federated simulation registry and plugin discovery traits for OxidizeMath workbenches. | [federated_registry](../../crates/01_pure/federated_registry/README.md) |
| `crates/01_pure/math_commons` | Standardized mathematical constants, spatial indexing, colormaps, curve solvers, and primitive geometry for OxidizeMath. | [math_commons](../../crates/01_pure/math_commons/README.md) |
| `crates/01_pure/oxidize_core` | Deterministic random generation, indexed 3D meshes, and spatial iteration utilities for OxidizeMath. | [oxidize_core](../../crates/01_pure/oxidize_core/README.md) |
| `crates/01_pure/oxidize_traceability` | AST analysis, workspace traceability scanning, maturity registries, and Cargo workspace discovery for OxidizeMath. | [oxidize_traceability](../../crates/01_pure/oxidize_traceability/README.md) |
| `crates/01_pure/pure_math` | Verified abstract algebra, number theory, differential geometry, analysis, and statistical algorithms for OxidizeMath. | [pure_math](../../crates/01_pure/pure_math/README.md) |
| `crates/02_engines/engine_diffeq` | Zero-allocation no_std ordinary, stochastic, and geometric Langevin differential equation solvers for OxidizeMath. | [engine_diffeq](../../crates/02_engines/engine_diffeq/README.md) |
| `crates/02_engines/engine_graph` | Zero-allocation #![no_std] CSR graph traversals, shortest paths, network flows, matching, connectivity, planarity, centrality, and Laplacian spectral solvers | [engine_graph](../../crates/02_engines/engine_graph/README.md) |
| `crates/02_engines/engine_linalg` | Zero-allocation #![no_std] dense and sparse numerical linear algebra engine | [engine_linalg](../../crates/02_engines/engine_linalg/README.md) |
| `crates/02_engines/engine_opt` | Zero-allocation #![no_std] polynomial and damped Levenberg-Marquardt curve-fitting engine | [engine_opt](../../crates/02_engines/engine_opt/README.md) |
| `crates/02_engines/engine_pde` | Zero-allocation no_std continuum partial and stochastic partial differential equation solvers for OxidizeMath. | [engine_pde](../../crates/02_engines/engine_pde/README.md) |
| `crates/02_engines/engine_prob` | Zero-allocation #![no_std] probability distributions, conjugate Bayesian inference, MCMC/NUTS/ADVI solvers, and optimal transport | [engine_prob](../../crates/02_engines/engine_prob/README.md) |
| `crates/02_engines/engine_spectral` | Zero-allocation #![no_std] radix-2, Bluestein arbitrary-length FFT, RFFT, CZT, STFT, and discrete wavelet engine | [engine_spectral](../../crates/02_engines/engine_spectral/README.md) |
| `crates/02_engines/engine_symbolic` | Zero-allocation #![no_std] arena-backed symbolic DAG, univariate polynomial algebra, and flat Wengert reverse-mode AD tape | [engine_symbolic](../../crates/02_engines/engine_symbolic/README.md) |
| `crates/03_domains/domain_actuarial` | Zero-allocation #![no_std] actuarial mathematics crate for life contingencies, collective risk, loss reserving, credibility, and extreme value theory | [domain_actuarial](../../crates/03_domains/domain_actuarial/README.md) |
| `crates/03_domains/domain_ai` | Verified neural architectures, attention mechanisms, reinforcement learning, and generative models for OxidizeMath. | [domain_ai](../../crates/03_domains/domain_ai/README.md) |
| `crates/03_domains/domain_analytics` | Verified rating systems, statistical analytics, and decision-support models for OxidizeMath. | [domain_analytics](../../crates/03_domains/domain_analytics/README.md) |
| `crates/03_domains/domain_biology` | Computational biology solvers from molecular kinetics and Hodgkin-Huxley neuroscience to morphogenesis and evolution. | [domain_biology](../../crates/03_domains/domain_biology/README.md) |
| `crates/03_domains/domain_climate` | Climate modeling and CERA representation-alignment autoencoder framework for OxidizeMath. | [domain_climate](../../crates/03_domains/domain_climate/README.md) |
| `crates/03_domains/domain_cs` | Algorithmic geometry, marching cubes isosurface extraction, and computational science kernels for OxidizeMath. | [domain_cs](../../crates/03_domains/domain_cs/README.md) |
| `crates/03_domains/domain_economics` | Economic modeling, econometrics, time series, macroeconomics, and game theory solvers for OxidizeMath. | [domain_economics](../../crates/03_domains/domain_economics/README.md) |
| `crates/03_domains/domain_engineering` | RF/mmWave radar DSP, electrochemical battery degradation, CNC tool-life prognostics, and UART calculators. | [domain_engineering](../../crates/03_domains/domain_engineering/README.md) |
| `crates/03_domains/domain_epidemiology` | Deterministic and stochastic disease transmission models across compartmental and network systems. | [domain_epidemiology](../../crates/03_domains/domain_epidemiology/README.md) |
| `crates/03_domains/domain_finance` | Verified quantitative finance, stochastic pricing, and portfolio optimization solvers for OxidizeMath. | [domain_finance](../../crates/03_domains/domain_finance/README.md) |
| `crates/03_domains/domain_medical_physics` | Medical physics, radiotherapy dose kernels, IMRT fluence optimization, optical motion tracking, respiratory gating, and MRI Bloch/k-space reconstruction solvers. | [domain_medical_physics](../../crates/03_domains/domain_medical_physics/README.md) |
| `crates/03_domains/domain_medicine` | Verified clinical biostatistics, survival analysis, win ratio, and pharmacokinetics solvers for OxidizeMath. | [domain_medicine](../../crates/03_domains/domain_medicine/README.md) |
| `crates/03_domains/domain_or` | Operations research solvers for vehicle routing, network flows, shop scheduling, and dynamic programming. | [domain_or](../../crates/03_domains/domain_or/README.md) |
| `crates/03_domains/domain_physics` | Classical, continuum, and statistical physics solvers spanning astrophysics, chaos, fluid dynamics, optics, and statistical mechanics. | [domain_physics](../../crates/03_domains/domain_physics/README.md) |
| `crates/03_domains/domain_quantum` | Quantum mechanics, relativistic high-energy astrophysics, nuclear physics, solid-state superconductivity, and Standard Model solvers. | [domain_quantum](../../crates/03_domains/domain_quantum/README.md) |
| `crates/04_bindings/egui_plot` | Immediate mode plotting for the egui GUI library | [egui_plot](../../crates/04_bindings/egui_plot/README.md) |
| `crates/04_bindings/markdown_tests` | Workspace-wide markdown test harness validating code blocks across all documentation manuals | [markdown_tests](../../crates/04_bindings/markdown_tests/README.md) |
| `crates/04_bindings/math_explorer` | Transitional compatibility facade crate re-exporting the primary oxidizemath library namespace. | [math_explorer](../../crates/04_bindings/math_explorer/README.md) |
| `crates/04_bindings/oxidize_ffi` | C99/C++ ABI bindings (cdylib/staticlib) with cbindgen header and stack diagnostic buffers for OxidizeMath solvers | [oxidize_ffi](../../crates/04_bindings/oxidize_ffi/README.md) |
| `crates/04_bindings/oxidize_py` | Zero-copy PyO3 (abi3-py311) and NumPy Python bindings for OxidizeMath solvers | [oxidize_py](../../crates/04_bindings/oxidize_py/README.md) |
| `crates/04_bindings/oxidize_wasm` | Standalone zero-allocation WebAssembly and TypeScript numerical SDK for OxidizeMath engines | [oxidize_wasm](../../crates/04_bindings/oxidize_wasm/README.md) |
| `crates/04_bindings/oxidizemath` | Unified public facade crate re-exporting verified no_std mathematical engines and feature-gated scientific domains. | [oxidizemath](../../crates/04_bindings/oxidizemath/README.md) |
| `crates/04_bindings/plot_workbench` | First-party scientific plotting workbench chrome, LaTeX math layout, curve fitting, critical-point analysis, data tables, accessibility, and multi-format export extensions for egui_plot. | [plot_workbench](../../crates/04_bindings/plot_workbench/README.md) |
| `crates/04_bindings/scientific_verification` | Host-only 6-tier scientific verification harness, solver convergence engine, and proof-certificate generator for the OxidizeMath workspace | [scientific_verification](../../crates/04_bindings/scientific_verification/README.md) |
| `apps/benchmarks` | Centralized performance regression suite for the `oxidizemath` Tier 2 numerical engines and Tier 3 scientific domain solvers | [benchmarks](../../apps/benchmarks/README.md) |
| `apps/ci_verification` | Zero-AST internal CI verification library enforcing GitHub Actions workflow contracts, release tag SemVer/WiX parity, and supply-chain security gates for OxidizeMath | [ci_verification](../../apps/ci_verification/README.md) |
| `apps/gui_framework` | Shared GUI framework, capability traits, async simulation runtime, camera, audio, accessibility, and URL state primitives for OxidizeMath workbenches | [gui_framework](../../apps/gui_framework/README.md) |
| `apps/gui_workbench_ai` | Interactive artificial intelligence and computer science workbench (AI/ML, Gaussian splatting, reinforcement learning, algorithms & data structures) for OxidizeMath | [gui_workbench_ai](../../apps/gui_workbench_ai/README.md) |
| `apps/gui_workbench_applied` | Interactive applied mathematics workbench (actuarial, battery degradation, clinical trials, economics, favoritism, game theory, operations research, optimization, paradox lab) for OxidizeMath | [gui_workbench_applied](../../apps/gui_workbench_applied/README.md) |
| `apps/gui_workbench_biology` | Interactive biology and epidemiology workbench (biochemical kinetics, cannibalism, epidemiology, morphogenesis, neuroscience) for OxidizeMath | [gui_workbench_biology](../../apps/gui_workbench_biology/README.md) |
| `apps/gui_workbench_climate` | Interactive climate dynamics and energy-balance workbench for OxidizeMath | [gui_workbench_climate](../../apps/gui_workbench_climate/README.md) |
| `apps/gui_workbench_physics` | Interactive physics domain workbench (astrophysics, chaos, fluid dynamics, medical physics, MRI, optics, quantum, relativity, solid state) for OxidizeMath | [gui_workbench_physics](../../apps/gui_workbench_physics/README.md) |
| `apps/gui_workbench_pure_math` | Interactive pure mathematics and quantitative finance workbench (algorithmic information, analysis, elliptic curves, financial math, geometry & topology, graph theory, hyperbolic geometry, number theory, stochastic processes) for OxidizeMath | [gui_workbench_pure_math](../../apps/gui_workbench_pure_math/README.md) |
| `apps/math_explorer_gui` | Interactive scientific simulation and mathematical visualization desktop and web GUI | [math_explorer_gui](../../apps/math_explorer_gui/README.md) |
| `apps/oxidize-cli` | Command-line application, offline verification tool, and runnable example suite for OxidizeMath. | [oxidize-cli](../../apps/oxidize-cli/README.md) |
| `apps/unified_verification` | Unified verification CLI and quality gate enforcing architecture records, file lengths, and code traceability | [unified_verification](../../apps/unified_verification/README.md) |
| `apps/xtask` | Workspace automation runner orchestrating pre-commit hooks, batched verification gates, feature-matrix testing, WebAssembly smoke suites, and paper builds | [xtask](../../apps/xtask/README.md) |
<!-- END GENERATED: crate-catalog -->

## Related Documentation

- [CERA Framework Guide](cera_framework.md)
- [Zero-Allocation Runtime Guide](zero_allocation_runtime.md)
- [Interactive Tool Walkthrough](interactive_tool_walkthrough.md)
- [Architecture Decision Records](../adr/0001-dynamic-workspace-discovery.md)
- [Project Contributing Guide](../../CONTRIBUTING.md)
