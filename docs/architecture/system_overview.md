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

```mermaid
graph TD
    subgraph Apps_and_Tooling["apps/ & Developer Tooling"]
        Xtask[xtask]
        Verify[unified_verification]
        Cli["oxidize-cli"]
        GUI[math_explorer_gui]
    end

    subgraph Tier_04_Bindings["crates/04_bindings"]
        Plot[egui_plot]
        Facade[oxidizemath]
        WasmSdk[oxidize_wasm]
        Explorer[math_explorer]
        SciVerify[scientific_verification]
        MdTests[markdown_tests]
    end

    subgraph Tier_03_Domains["03_domains (Isolated Scientific Domains)"]
        Act[domain_actuarial]
        AI[domain_ai]
        Ana[domain_analytics]
        Phys[domain_physics]
        Bio[domain_biology]
        App[domain_applied]
        Clim[domain_climate]
        Cs[domain_cs]
        Econ[domain_economics]
        Eng[domain_engineering]
        Epi[domain_epidemiology]
        Fin[domain_finance]
        Med[domain_medicine]
        Or[domain_or]
    end

    subgraph Tier_02_Engines["02_engines (#![no_std] Solver Engines)"]
        DiffEq[engine_diffeq]
        Pde[engine_pde]
        Opt[engine_opt]
        Linalg[engine_linalg]
        Spec[engine_spectral]
        Sym[engine_symbolic]
    end

    subgraph Tier_01_Pure["01_pure (Core Infrastructure & Pure Mathematics)"]
        Pure[pure_math]
        Commons[math_commons]
        Diag[diagnostics]
        Registry[federated_registry]
        CoreCrate[oxidize_core]
        TraceCrate[oxidize_traceability]
    end

    subgraph Tier_00_Foundation["00_foundation (#![no_std] Primitives & Verification)"]
        MathDiag[math_diagnostics]
        Mem[math_memory]
        Scalars[math_scalars]
        Rng[math_rng]
        Meta[scientific_metadata]
        Macros[verified_engine_macros]
        Engine[verified_engine]
        WsManifest[workspace_manifest]
    end

    Xtask -.-> Verify & WsManifest
    Verify -.-> SciVerify & TraceCrate & WsManifest
    SciVerify -.-> AI & Phys & Bio & App & Clim & Eng & Epi & Fin & Med & Pure & Pde & Opt & Commons & CoreCrate & TraceCrate & Engine
    MdTests -.-> Facade & WasmSdk & Explorer & Meta & CoreCrate & TraceCrate & Registry & Linalg & Opt & DiffEq & Pde & Spec & Sym & Mem & Rng & Scalars

    Cli --> Facade
    GUI --> Explorer & Plot & Meta & Registry & Diag & Linalg & Opt & Sym & Commons & CoreCrate & TraceCrate & Engine & Mem
    Plot --> Opt & Commons
    Explorer --> Facade
    WasmSdk --> Commons & Linalg & DiffEq & Pde & Spec & Sym & Scalars & Rng & MathDiag & Engine
    Facade --> Act
    Facade --> AI
    Facade --> Ana
    Facade --> App
    Facade --> Bio
    Facade --> Clim
    Facade --> Cs
    Facade --> Econ
    Facade --> Eng
    Facade --> Epi
    Facade --> Fin
    Facade --> Med
    Facade --> Or
    Facade --> Phys
    Facade --> Pure
    Facade --> Commons & Linalg & Opt & DiffEq & Pde & Spec & Sym & Mem & Scalars & Diag & Meta & Engine & CoreCrate

    Act --> MathDiag & Engine
    AI --> DiffEq & Linalg & Opt & Sym & Pure & Commons & CoreCrate & Mem & MathDiag & Engine
    Ana --> Linalg & Opt & Pure & Commons & CoreCrate & Mem & Rng & Scalars & MathDiag & Engine
    Phys --> DiffEq & Pde & Opt & Linalg & Spec & Sym & Pure & Commons & CoreCrate & Meta & Mem & MathDiag & Engine
    Bio --> Pde & Spec & Pure & Commons & CoreCrate & Meta & Mem & MathDiag & Engine
    App --> DiffEq & Pde & Opt & Linalg & Pure & Commons & CoreCrate & Scalars & Mem & MathDiag & Engine
    Clim --> Sym & Pure & Commons & CoreCrate & MathDiag & Engine
    Cs --> Linalg & Spec & Pure & Commons & CoreCrate & Scalars & Rng & Mem & MathDiag & Engine
    Econ --> DiffEq & Pde & Opt & Linalg & Pure & Commons & CoreCrate & Scalars & Mem & MathDiag & Engine
    Eng --> DiffEq & Opt & Linalg & Spec & Pure & Commons & Mem & MathDiag & Engine
    Epi --> Linalg & Pure & Commons & CoreCrate & MathDiag & Engine
    Fin --> Opt & Linalg & Pure & Commons & CoreCrate & Scalars & Mem & MathDiag & Engine
    Med --> DiffEq & Opt & Linalg & Pure & Commons & CoreCrate & Scalars & Mem & MathDiag & Engine
    Or --> Opt & Pure & Commons & Scalars & Mem & MathDiag & Engine

    DiffEq --> Commons & Mem & Rng & MathDiag & Engine
    Pde --> Spec & Commons & Mem & Rng & MathDiag & Engine
    Opt --> Linalg & Pde & Scalars & Meta & MathDiag & Engine
    Linalg --> Mem & Scalars & Engine
    Spec --> Commons & Mem & Scalars & MathDiag & Engine
    Sym --> Commons & Mem & Scalars & MathDiag

    Pure --> Commons & CoreCrate & Mem & Scalars & Rng & Meta & MathDiag & Engine
    Commons --> Mem & Scalars & Rng & MathDiag & Engine
    Registry --> Diag
    Diag --> MathDiag
    CoreCrate --> Mem & Scalars & Rng & Engine & WsManifest
    TraceCrate --> Meta & WsManifest
    Rng --> Scalars & MathDiag
    Scalars --> Mem & MathDiag
    Mem --> MathDiag
    Engine --> Macros & Meta

    style GUI fill:#cde,stroke:#333
    style Facade fill:#cde,stroke:#333
    style WasmSdk fill:#cde,stroke:#333
    style Explorer fill:#cde,stroke:#333
    style Engine fill:#fed,stroke:#333
    style Clim fill:#dfd,stroke:#333
    style Verify fill:#eee,stroke:#333
```

## Workspace Crate Catalog

The workspace contains all member crates declared in `Cargo.toml`:

| Crate Directory | Primary Role | Documentation Reference |
| :--- | :--- | :--- |
| `crates/00_foundation/math_diagnostics` | `#![no_std]` zero-allocation diagnostic visitor contract | [math_diagnostics](../../crates/00_foundation/math_diagnostics/README.md) |
| `crates/00_foundation/math_memory` | `#![no_std]` `bytemuck`-backed `ByteArena`, `FlagSlice`/`BitSlice`, and `SolverWorkspace` trait | [math_memory](../../crates/00_foundation/math_memory/README.md) |
| `crates/00_foundation/math_scalars` | `#![no_std]` algebraic scalar traits, `0`-ULP `libm` IEEE-754 kernels, dual numbers, and workspace slices | [math_scalars](../../crates/00_foundation/math_scalars/README.md) |
| `crates/00_foundation/math_rng` | `#![no_std]` ChaCha8 stream PRNG, generic float/index samplers, and 64D QMC views | [math_rng](../../crates/00_foundation/math_rng/README.md) |
| `crates/00_foundation/scientific_metadata` | Theory descriptors and citation metadata | [scientific_metadata](../../crates/00_foundation/scientific_metadata/README.md) |
| `crates/00_foundation/verified_engine_macros` | Attribute macros (`#[theory]`, `#[verified]`, `#[embed_theory]`) | [verified_engine_macros](../../crates/00_foundation/verified_engine_macros/README.md) |
| `crates/00_foundation/verified_engine` | Zero-allocation runtime and execution tracking | [zero_allocation_runtime](zero_allocation_runtime.md) |
| `crates/00_foundation/workspace_manifest` | Zero-dependency pure-`std` workspace manifest, metadata, dependency graph, and WASM discovery crate | [workspace_manifest](../../crates/00_foundation/workspace_manifest/README.md) |
| `crates/01_pure/diagnostics` | Static analysis diagnostics and reporting | [diagnostics](../../crates/01_pure/diagnostics/README.md) |
| `crates/01_pure/federated_registry` | Distributed model discovery and registration | [federated_registry](../../crates/01_pure/federated_registry/README.md) |
| `crates/01_pure/oxidize_core` | Deterministic RNG, 3D mesh export, and grid boundary/iteration primitives | [oxidize_core](../../crates/01_pure/oxidize_core/README.md) |
| `crates/01_pure/oxidize_traceability` | AST analysis, workspace traceability, maturity registry, VFS, and manifest discovery | [oxidize_traceability](../../crates/01_pure/oxidize_traceability/README.md) |
| `crates/01_pure/math_commons` | Tolerances, constant registries, numeric traits | [math_commons](../../crates/01_pure/math_commons/README.md) |
| `crates/01_pure/pure_math` | Pure mathematics and numerical algorithms | [pure_math](../../crates/01_pure/pure_math/README.md) |
| `crates/02_engines/engine_linalg` | `#![no_std]` numerical linear algebra engine | [engine_linalg](../../crates/02_engines/engine_linalg/README.md) |
| `crates/02_engines/engine_opt` | `#![no_std]` zero-allocation curve-fitting, shooting `iLQR`/`MPC`, Howard `DP`, Mann `MFG`, and Nash equilibrium engine | [engine_opt](../../crates/02_engines/engine_opt/README.md) |
| `crates/02_engines/engine_diffeq` | `#![no_std]` Itô/Stratonovich SDE and BAOAB Langevin solvers | [engine_diffeq](../../crates/02_engines/engine_diffeq/README.md) |
| `crates/02_engines/engine_pde` | `#![no_std]` 1D/2D/3D stencils, SPDE steppers, and radix-2 Fourier solvers | [engine_pde](../../crates/02_engines/engine_pde/README.md) |
| `crates/02_engines/engine_spectral` | `#![no_std]` Bluestein arbitrary-length 1D/2D FFT/RFFT, CZT, STFT, cross-correlation, and Haar/`db4` wavelets | [engine_spectral](../../crates/02_engines/engine_spectral/README.md) |
| `crates/02_engines/engine_symbolic` | `#![no_std]` hash-consed `ByteArena` DAG, univariate polynomial algebra, and flat Wengert `ReverseTape` AD | [engine_symbolic](../../crates/02_engines/engine_symbolic/README.md) |
| `crates/03_domains/domain_actuarial` | `#![no_std]` life contingencies, Thiele ODE, Panjer/ruin, Mack Chain-Ladder, credibility, and EVT copulas | [domain_actuarial](../../crates/03_domains/domain_actuarial/README.md) |
| `crates/03_domains/domain_ai` | Neural networks, transformers, and RL models | [domain_ai](../../crates/03_domains/domain_ai/README.md) |
| `crates/03_domains/domain_analytics` | Rankings, psychometrics, demography, stylometry, music theory, and sports/market analytics | [domain_analytics](../../crates/03_domains/domain_analytics/README.md) |
| `crates/03_domains/domain_applied` | Control plants and applied algorithms | [domain_applied](../../crates/03_domains/domain_applied/README.md) |
| `crates/03_domains/domain_biology` | Neuroscience, morphogenesis, and kinetics | [domain_biology](../../crates/03_domains/domain_biology/README.md) |
| `crates/03_domains/domain_climate` | Climate modeling and CERA framework | [cera_framework](cera_framework.md) |
| `crates/03_domains/domain_cs` | 3D geometry/isosurfaces, computer vision, DSP, streaming sketches, distributed systems, post-quantum cryptography, error-correcting & entropy coding, and SAT/SMT/automata/temporal verification | [domain_cs](../../crates/03_domains/domain_cs/README.md) |
| `crates/03_domains/domain_economics` | Econometrics, time series, DSGE/HANK macroeconomics, game theory, mechanism design, and social choice | [domain_economics](../../crates/03_domains/domain_economics/README.md) |
| `crates/03_domains/domain_engineering` | FMCW/MUSIC radar, battery degradation, and CNC/UART calculators | [domain_engineering](../../crates/03_domains/domain_engineering/README.md) |
| `crates/03_domains/domain_epidemiology` | Compartmental disease transmission models | [domain_epidemiology](../../crates/03_domains/domain_epidemiology/README.md) |
| `crates/03_domains/domain_finance` | Portfolio QP, Kelly criterion, Black-Scholes, copulas, market pricing, Elo, and Glicko-2 | [domain_finance](../../crates/03_domains/domain_finance/README.md) |
| `crates/03_domains/domain_medicine` | Clinical trials, pharmacokinetics, win ratio, and FreeSurfer neuroimaging | [domain_medicine](../../crates/03_domains/domain_medicine/README.md) |
| `crates/03_domains/domain_or` | Combinatorial routing, network flows, scheduling, and stochastic/DP inventory control | [domain_or](../../crates/03_domains/domain_or/README.md) |
| `crates/03_domains/domain_physics` | Fluid dynamics, quantum, and MRI models | [domain_physics](../../crates/03_domains/domain_physics/README.md) |
| `crates/04_bindings/egui_plot` | Interactive plotting library | [egui_plot](../../crates/04_bindings/egui_plot/Cargo.toml) |
| `crates/04_bindings/oxidizemath` | Primary `default = []` library facade unifying engines and domain modules | [oxidizemath](../../crates/04_bindings/oxidizemath/README.md) |
| `crates/04_bindings/oxidize_wasm` | Standalone `wasm-bindgen` JS/TS WebAssembly numerical SDK wrapping Tier 2 engines | [oxidize_wasm](../../crates/04_bindings/oxidize_wasm/README.md) |
| `crates/04_bindings/math_explorer` | Transitional compatibility facade re-exporting `oxidizemath` | [math_explorer](../../crates/04_bindings/math_explorer/README.md) |
| `crates/04_bindings/markdown_tests` | Markdown test harness and doctest validation | [markdown_tests](../../crates/04_bindings/markdown_tests/README.md) |
| `crates/04_bindings/scientific_verification` | 6-tier scientific verification pyramid and proof certificates | [scientific_verification](../../crates/04_bindings/scientific_verification/README.md) |
| `apps/oxidize-cli` | CLI runner and 32 runnable domain simulation examples | [oxidize-cli](../../apps/oxidize-cli/README.md) |
| `apps/math_explorer_gui` | Interactive GUI for visualization and simulation | [interactive_tool_walkthrough](interactive_tool_walkthrough.md) |
| `apps/unified_verification` | Unified verification and compliance gate | [unified_verification](../../apps/unified_verification/README.md) |
| `apps/xtask` | Build automation, code generation, and linting | [xtask](../../apps/xtask/README.md) |

## Related Documentation

- [CERA Framework Guide](cera_framework.md)
- [Zero-Allocation Runtime Guide](zero_allocation_runtime.md)
- [Interactive Tool Walkthrough](interactive_tool_walkthrough.md)
- [Architecture Decision Records](../adr/0001-dynamic-workspace-discovery.md)
- [Project Contributing Guide](../../CONTRIBUTING.md)
