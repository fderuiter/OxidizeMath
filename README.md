<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-banner.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-banner.svg">
  <img alt="OxidizeMath wave emblem on coordinate axes with wordmark" src="docs/assets/hero-banner.svg" width="640">
</picture>

<h1>OxidizeMath</h1>

<p>Verified <code>#![no_std]</code> Rust mathematical engines, interactive desktop/WASM workbench, and polyglot bindings.</p>

<p>
  <a href="https://github.com/fderuiter/OxidizeMath/actions/workflows/ci.yml"><img alt="Rust CI status" src="https://github.com/fderuiter/OxidizeMath/actions/workflows/ci.yml/badge.svg"></a>
  <a href="Cargo.toml"><img alt="Workspace version 0.5.0" src="https://img.shields.io/badge/version-0.5.0-blue.svg"></a>
  <a href="LICENSE"><img alt="License AGPL-3.0-or-later" src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg"></a>
  <a href="https://fderuiter.github.io/OxidizeMath/"><img alt="Live WebAssembly Workbench" src="https://img.shields.io/badge/demo-WASM_Workbench-2563eb.svg"></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#features">Features</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="#documentation">Docs</a> &middot;
  <a href="#contributing">Contributing</a>
</p>

</div>

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workbench-hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/workbench-hero-light.svg">
    <img alt="Math Explorer interactive workbench showing Lorenz attractor phase-space projection, parameter controls, and verified telemetry" src="docs/assets/workbench-hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <sub>Interactive <code>math_explorer_gui</code> workbench (desktop &amp; WebAssembly). Vector preview shown above; live WebGL light and dark PNG captures are generated on demand via <code>scripts/capture_readme_assets.py</code>.</sub>
</p>

## Features

OxidizeMath separates low-level numerical kernels from scientific domains and user interfaces. Each layer compiles cleanly in isolation and traces back to written mathematical specifications, deterministic reference fixtures, and machine-checked proofs.

<table>
  <tr>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bento-core-engines.svg">
        <source media="(prefers-color-scheme: light)" srcset="docs/assets/bento-core-engines.svg">
        <img alt="No-std Rust solver engines across linear algebra, ODEs, PDEs, optimization, probability, spectral, and symbolic math" src="docs/assets/bento-core-engines.svg" width="100%">
      </picture>
      <h3><code>#![no_std]</code> Numerical Engines</h3>
      <p>Seven core solver crates in <code>crates/02_engines/</code> cover dense and sparse linear algebra, ODE/SDE integration, PDEs, optimization, probability, FFT/spectral transforms, and symbolic differentiation. Core kernels enforce post-init zero heap allocation via <code>VerifiedAllocator</code> and compile for <code>x86_64</code>, <code>wasm32</code>, and bare-metal <code>thumbv7em-none-eabihf</code>.</p>
    </td>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bento-domains.svg">
        <source media="(prefers-color-scheme: light)" srcset="docs/assets/bento-domains.svg">
        <img alt="Fifteen feature-gated scientific and quantitative domain crates" src="docs/assets/bento-domains.svg" width="100%">
      </picture>
      <h3>15 Feature-Gated Domains</h3>
      <p>Pick only the domain crates your project needs from <code>crates/03_domains/</code>: <code>physics</code> (chaos, astrophysics, fluid dynamics, optics, statistical mechanics), <code>quantum</code> (quantum mechanics, nuclear, solid state, high energy, Standard Model), <code>medical_physics</code> (MRI, clinical radiotherapy), <code>biology</code> (Hodgkin-Huxley, morphogenesis), <code>engineering</code> (FMCW/MUSIC radar, battery degradation), <code>epidemiology</code>, <code>finance</code>, <code>actuarial</code>, <code>ai</code>, <code>analytics</code>, <code>cs</code>, <code>economics</code>, <code>medicine</code>, <code>or</code>, and experimental <code>climate</code> (CERA, marked <code>Experimental</code>). Tier 1 <code>pure_math</code> and the <code>applied</code> meta-feature are also available as opt-in Cargo features.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bento-workbench.svg">
        <source media="(prefers-color-scheme: light)" srcset="docs/assets/bento-workbench.svg">
        <img alt="Native desktop and WebAssembly interactive simulation workbench" src="docs/assets/bento-workbench.svg" width="100%">
      </picture>
      <h3>Native &amp; WebAssembly Workbench</h3>
      <p><code>math_explorer_gui</code> runs on desktop and in the browser via <code>eframe</code>/<code>egui</code> and WebGL2. Heavy PDE, chaos, and Monte Carlo sweeps run on background workers, simulation states serialize into shareable URLs, AccessKit exposes screen-reader semantics, and CI enforces a 5.5 MB compressed WebAssembly bundle budget.</p>
    </td>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bento-bindings.svg">
        <source media="(prefers-color-scheme: light)" srcset="docs/assets/bento-bindings.svg">
        <img alt="Polyglot bindings for Python, WebAssembly, C FFI, Julia, and R alongside verified papers and Lean 4 proofs" src="docs/assets/bento-bindings.svg" width="100%">
      </picture>
      <h3>Polyglot Bindings &amp; Verified Papers</h3>
      <p>Call the Rust core from Python (<code>oxidize_py</code> PyO3 <code>abi3</code> wheels), JavaScript/TypeScript (<code>oxidize_wasm</code> 250 KB SDK), C/C++ (<code>oxidize_ffi</code>), or Julia and R wrappers in <code>bindings/</code>. Every registered module links via <code>traceability.toml</code> to 34 LaTeX manuscripts in <code>papers/</code> and <code>sorry</code>-free Lean 4 proof digests in <code>proofs/</code>.</p>
    </td>
  </tr>
</table>

## Quick Start

Add the `oxidizemath` facade crate to your `Cargo.toml` from a release tag with the domain features you want:

```toml
[dependencies]
oxidizemath = { git = "https://github.com/fderuiter/OxidizeMath.git", tag = "v0.5.0", features = ["physics", "ai"] }
```

> [!NOTE]
> `oxidizemath` enables no features by default (`default = []`) and is `#![no_std]`-compatible out of the box for bare-metal / embedded targets such as `thumbv7em-none-eabihf`. Enable `alloc`, `std`, `serde`, `actuarial`, or host domain features explicitly:
>
> ```toml
> [dependencies]
> oxidizemath = { git = "https://github.com/fderuiter/OxidizeMath.git", tag = "v0.5.0", default-features = false }
> ```

Or clone the repository and run a verified Quantum Mechanics example in under a minute:

```bash
git clone https://github.com/fderuiter/OxidizeMath.git
cd OxidizeMath
cargo run --package oxidize-cli --features quantum --example hello_world
```

Expected result from `hello_world` (Clebsch-Gordan coefficient for `j1=1.5, m1=-0.5, j2=1.0, m2=1.0, J=2.5, M=0.5`):

```text
Result:
   <j1 m1; j2 m2 | J M> = 0.547723

Calculation successful and verified.
```

Launch the interactive desktop workbench (all domain tabs enabled by default):

```bash
cargo run --release --package math_explorer_gui
```

Or evaluate every Tier 2 numerical engine and Tier 3 domain solver directly from the command line via [`oxidize-cli`](apps/oxidize-cli/README.md) (all domain solvers enabled by default):

```bash
cargo run --package oxidize-cli -- --version
cargo run --package oxidize-cli -- list-solvers
cargo run --package oxidize-cli -- describe analytics_glicko2
printf '{"num_levels":6}\n' | cargo run --package oxidize-cli -- run --solver climate_cera --input -
cargo run --package oxidize-cli -- run --solver opt_linear_fit --format csv
cargo run --package oxidize-cli -- check-fixtures
cargo run --package oxidize-cli -- verify-certificate --cert Verification_Certificate.json --sums SHA256SUMS
```

Explore all 32 runnable CLI examples in [apps/oxidize-cli/examples/README.md](apps/oxidize-cli/examples/README.md).

<details>
<summary>Contributor setup and Git hooks (<code>xtask setup</code>)</summary>

Run `xtask setup` once after cloning to configure version-controlled Git hooks (`.githooks/pre-commit` and `.githooks/pre-push`), add the `wasm32-unknown-unknown` target, and type-check the workspace:

```bash
# Full setup (hooks + wasm32 target + cargo check --workspace)
cargo run -p xtask -- setup

# Instant hook installation only
cargo run -p xtask -- setup --hooks-only

# Require WASM/Playwright browser tooling
cargo run -p xtask -- setup --web
```

Before opening a pull request, run `cargo run -p xtask -- lint-all` to execute formatting, AST verification, Clippy (host and `wasm32`), rustdoc, doctests, link checks, and security gates.

</details>

<details>
<summary>Cargo feature flags for <code>oxidizemath</code></summary>

| Feature | Scope | Notes |
| :--- | :--- | :--- |
| `pure_math` | Algebra, number theory, elliptic curves, statistics, differential geometry | Auto-enabled by all domain features |
| `physics` | Chaos, astrophysics, fluid dynamics, optics, statistical mechanics | Classical and continuum physics |
| `quantum` | Quantum mechanics, high energy, nuclear, solid state, Standard Model | `nuclear` and `solid_state` submodules are `Experimental` |
| `medical_physics` | Clinical radiotherapy dose/gating and MRI physics | Standalone medical physics crate |
| `biology` | Hodgkin-Huxley neuroscience, morphogenesis, reaction-diffusion, evolution | `Certified` core solvers |
| `engineering` | FMCW/MIMO/MUSIC radar, battery degradation, CNC tool life, UART | Includes zero-allocation radar DSP |
| `epidemiology` | SIR/SEIR compartmental, network spread, stochastic Gillespie | Backed by Lean 4 conservation proofs |
| `finance` | Quantitative finance models and stochastic pricing | Paired with `pure_math` |
| `actuarial` | Survival, reserving, and actuarial risk models | Supports optional `serde` feature |
| `ai` | Transformers, reinforcement learning, calibration | NeRF-Diffusion (SDS) is `Experimental` |
| `analytics` | Glicko-2 rating systems and statistical analytics | Used by `sports_analytics_demo` |
| `applied` | Clinical trials, pharmacokinetics, win ratio, game theory | `favoritism`, `LoraHub`, and `GRPO` are `Experimental` |
| `cs` | Marching cubes isosurface extraction and algorithmic geometry | Pure Rust mesh extraction |
| `economics` | Micro/macro economic equilibrium models | Standalone domain crate |
| `medicine` | Pharmacokinetics and clinical trial statistics | Paired with `applied` |
| `or` | Operations research and combinatorial optimization | Built on `engine_opt` |
| `climate` | CERA representation alignment research prototype | Marked `Experimental` in `traceability.toml` |
| `nalgebra`, `serde`, `runtime-metrics` | Interoperability and allocator telemetry | Optional cross-cutting flags |

</details>

<details>
<summary>Compiling the 34 academic papers with TeXLive</summary>

Compiling LaTeX manuscripts into PDFs and interactive HTML requires TeXLive (`pdflatex` and `bibtex`):

```bash
sudo apt-get update && sudo apt-get install -y \
  texlive-latex-base texlive-latex-recommended texlive-fonts-recommended \
  texlive-latex-extra texlive-science texlive-binaries

cargo run -p xtask -- compile-papers
```

Clean generated build outputs before committing with `rm -rf papers/output`.

</details>

## Architecture

OxidizeMath enforces a strict 5-tier downward dependency graph (`crates/00_foundation` through `crates/04_bindings` and `apps/*`). `xtask dag-gate` rejects upward or sideways dependency cycles across tiers.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-5tier.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-5tier.svg">
    <img alt="OxidizeMath 5-tier downward dependency diagram from 00_foundation through 01_pure, 02_engines, 03_domains, to 04_bindings and apps" src="docs/assets/architecture-5tier.svg" width="100%">
  </picture>
</p>

### Maturity Tiers and Qualification Gates

Every registered mathematical crate and module in `traceability.toml` declares an explicit [`MaturityTier`](crates/00_foundation/scientific_metadata/src/theory.rs) checked by `cargo run -p xtask -- check-maturity` and `check-api-drift`:

| Tier | Badge | Required Evidence | API &amp; SemVer Policy |
| :--- | :--- | :--- | :--- |
| **Experimental** | `[EXP]` | Compiles cleanly with explicit registration in `traceability.toml` (default for research prototypes such as `domain_climate` / `Cera` and `favoritism`). | Breaking changes allowed without baseline bumps. |
| **Validated** | `[VAL]` | Non-stub implementations, assertion density `>= 0.40` asserts/fn, seeded `OxidizeRng` / `ChaCha8Rng` determinism, and golden reference fixtures. | Public signatures tracked in `api_baseline.json`. |
| **Certified** | `[CERT]` | All `Validated` gates plus non-vacuous deterministic `theory_verification!` contracts and `VerifiedAllocator` / `VerifiedEngine::run_verified` zero-allocation proofs. | SemVer-locked; removing public items requires bumping `[workspace.package].version`. |

> [!IMPORTANT]
> Modules promoted to `Certified` are SemVer-locked and audited for zero heap allocation during solver execution. Check the `[EXP]`, `[VAL]`, or `[CERT]` badge in the workbench or `traceability.toml` before depending on a module in production.

### 6-Tier Scientific Verification Pyramid

`cargo run -p xtask -- verify-pyramid` runs six independent verification layers across the solver suite:

1. **Method of Manufactured Solutions (MMS):** checks numerical convergence orders against analytical derivatives.
2. **Property-based sweeps:** tests algebraic invariants, monotonicity, and bounds via `proptest`.
3. **Golden reference fixtures:** compares solver outputs against deterministic reference tables (`oxidize-cli check-fixtures`).
4. **Stochastic moment bounds:** validates seeded Monte Carlo and SDE statistics with `ChaCha8Rng`.
5. **Outward-rounded interval enclosures:** verifies certified numeric bounds recorded in `verification_trust.json`.
6. **Formal Lean 4 proofs:** checks `sorry`-free Lean 4 proof digests bound to Rust modules in `proofs/`.

## Documentation

Full guides live in `docs/` so this README stays focused on onboarding and navigation:

- [Documentation Index](docs/README.md): entry point for all architecture guides, math specs, and ADRs.
- [System Overview &amp; Crate Topology](docs/architecture/system_overview.md): auto-generated workspace dependency graph and crate catalog.
- [Zero-Allocation Runtime Guide](docs/architecture/zero_allocation_runtime.md): NASA Power of 10 Rule 3 enforcement, `VerifiedAllocator`, and `VerifiedEngine`.
- [Interactive Tool Walkthrough](docs/architecture/interactive_tool_walkthrough.md): tutorial for adding new simulation tabs to `math_explorer_gui`.
- [Math Explorer GUI Guide](apps/math_explorer_gui/README.md): desktop and WebAssembly shell architecture, presets, and worker pipeline.
- [Oxidize CLI Guide](apps/oxidize-cli/README.md): headless engine/domain solver execution, parameter schema discovery, golden fixtures, and offline certificate verification.
- [CLI Examples Catalog](apps/oxidize-cli/examples/README.md): all 32 runnable examples and their feature flags.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. The codebase follows NASA's Power of 10 safety guidelines, a 500-line Rust file ceiling, and strict documentation rules ("Code explains HOW; Docs explain WHY").

- **Security policy and supply-chain verification:** see [SECURITY.md](SECURITY.md).
- **Automated quality gates:** run `cargo run -p xtask -- lint-all` locally before submitting a PR.
- **License:** OxidizeMath is licensed under **AGPL-3.0-or-later**. See [LICENSE](LICENSE) for full terms. Third-party vendored code in [`crates/04_bindings/egui_plot/`](crates/04_bindings/egui_plot/README.md) retains its upstream **MIT OR Apache-2.0** attribution notices ([LICENSE-MIT](crates/04_bindings/egui_plot/LICENSE-MIT), [LICENSE-APACHE](crates/04_bindings/egui_plot/LICENSE-APACHE)) alongside the workspace **AGPL-3.0-or-later** license.
