<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img src="docs/assets/banner.svg" width="100%" alt="OxidizeMath mark next to a damped oscillator trace and a Lorenz attractor projection">
</picture>

<h1>OxidizeMath</h1>

<p>Scientific computing in Rust, with every solver gated by CI checks and runnable in your browser.</p>

[![CI](https://github.com/fderuiter/OxidizeMath/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/fderuiter/OxidizeMath/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-0.5.0-blue.svg)
[![License](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![Live app](https://img.shields.io/badge/live%20app-GitHub%20Pages-2563eb.svg)](https://fderuiter.github.io/OxidizeMath/)

[Quick Start](#quick-start) · [Features](#features) · [Architecture](#architecture) · [Docs](#docs) · [Contributing](#contributing)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/chaos-attractor-dark.webp">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/screenshots/chaos-attractor-light.webp">
  <img src="docs/assets/screenshots/chaos-attractor-light.webp" width="100%" alt="Math Explorer web app showing the Lorenz attractor plotter in the Chaos Theory tab, with parameter controls on the left and the tool list on the right">
</picture>

OxidizeMath is a Rust workspace of numerical engines and domain models: linear algebra, ODE and PDE solvers, probability, spectral methods, symbolic math, and models for physics, biology, finance, epidemiology, and more. You can use it three ways. Pull the `oxidizemath` crate into your own code, drive solvers from the `oxidize-cli` command line, or open Math Explorer, an interactive app that runs natively and in the browser from the same Rust source.

The part that's unusual is the gatekeeping. Crates sit in strict tiers, every tool carries a maturity label, and CI rejects code that breaks the tier graph, drifts the public API, or exceeds function and file size limits. A handful of invariants are also proved in Lean 4.

## Features

<table>
<tr>
<td width="50%" valign="top">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/starter-gallery-dark.webp">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/screenshots/starter-gallery-light.webp">
  <img src="docs/assets/screenshots/starter-gallery-light.webp" width="100%" alt="Starter and Challenge Gallery dialog listing simulation templates, each tagged EXP or VAL">
</picture>
</td>
<td width="50%" valign="top">

### Math Explorer, in the browser or on the desktop

One egui codebase builds a native desktop app and a WebAssembly app, and CI deploys the web build to [GitHub Pages](https://fderuiter.github.io/OxidizeMath/). Tabs cover physics, pure math, applied math, biology, climate, AI, and computer science.

A first visit opens a gallery of starter templates, guided stories, and challenges. Each tool shows its maturity tier (`EXP`, `VAL`, or `CERT`). Results export as CSV, JSON, PNG, or WAV, 3D scenes as STL, PLY, or OBJ, and a share link encodes the active tab and parameters in the URL fragment.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### A CLI that prints JSON

`oxidize-cli` runs the same engine and domain solvers headlessly. `list-solvers` shows what's available, `run` takes JSON or CSV input and writes JSON, CSV, or OBJ, and `check-fixtures` replays golden outputs. Grid sizes, iteration counts, and tolerances are capped, so one bad input can't ask for an unbounded run.

The CLI also ships 32 runnable examples, from Hodgkin-Huxley neurons to Transformer encoders. See the [examples catalog](apps/oxidize-cli/examples/README.md).

</td>
<td width="50%" valign="top">
<img src="docs/assets/cli-demo.svg" width="100%" alt="Terminal session: oxidize-cli list-solvers prints a table of solvers with their tier and crate, then run --solver physics_quantum_cg prints a JSON result with coefficient 0.5477">
</td>
</tr>
<tr>
<td width="50%" valign="top">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/quantum-wave-dark.webp">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/screenshots/quantum-wave-light.webp">
  <img src="docs/assets/screenshots/quantum-wave-light.webp" width="100%" alt="Wave Simulator plot showing a Gaussian wavepacket probability density inside an infinite potential well">
</picture>
</td>
<td width="50%" valign="top">

### One library, several languages

The `oxidizemath` facade re-exports the engines and puts each domain behind a Cargo feature, so a finance user doesn't compile the climate models. The same kernels are exposed through:

- a PyO3 wheel with zero-copy NumPy input ([`oxidize_py`](crates/04_bindings/oxidize_py/README.md))
- a C ABI with a cbindgen header ([`oxidize_ffi`](crates/04_bindings/oxidize_ffi/README.md)), wrapped by thin [Julia](bindings/julia/OxidizeMath.jl/README.md) and [R](bindings/r/oxidizemath/README.md) packages
- a standalone JS/TS WebAssembly SDK held under 250 KB compressed ([`oxidize_wasm`](crates/04_bindings/oxidize_wasm/README.md))

</td>
</tr>
</table>

## Quick Start

You need a Rust toolchain from [rustup](https://rustup.rs). The repo pins Rust 1.99.1 in `rust-toolchain.toml`, and rustup installs it on first build.

```bash
git clone https://github.com/fderuiter/OxidizeMath.git
cd OxidizeMath
cargo run --package oxidize-cli --features physics --example hello_world
```

The first build takes a few minutes. The example computes a Clebsch-Gordan coefficient and ends with:

```text
Result:
   <j1 m1; j2 m2 | J M> = 0.547723
```

Then try the CLI and the desktop app:

```bash
cargo run --package oxidize-cli --all-features -- list-solvers
cargo run --package oxidize-cli --all-features -- run --solver physics_quantum_cg
cargo run --release --package math_explorer_gui
```

### Use the library

OxidizeMath isn't on crates.io yet, so depend on it through Git and enable the domains you need:

```toml
[dependencies]
oxidizemath = { version = "0.5.0", git = "https://github.com/fderuiter/OxidizeMath", features = ["physics"] }
```

```rust
use oxidizemath::physics::quantum::clebsch_gordan;

// <3/2, -1/2; 1, 1 | 5/2, 1/2> = sqrt(3/10)
let c = clebsch_gordan(1.5, -0.5, 1.0, 1.0, 2.5, 0.5);
assert!((c - 0.3_f64.sqrt()).abs() < 1e-12);
```

Domain features: `actuarial`, `ai`, `analytics`, `applied`, `biology`, `climate`, `cs`, `economics`, `engineering`, `epidemiology`, `finance`, `medicine`, `or`, `physics`, and `pure_math`. Add `serde` for serializable solver state and `nalgebra` for nalgebra interop. Nothing is on by default.

<details>
<summary>Run the web app locally</summary>

Install the WebAssembly target and [Trunk](https://trunkrs.dev), then serve from the app directory:

```bash
rustup target add wasm32-unknown-unknown
cargo install trunk --version 0.22.2 --locked
cd apps/math_explorer_gui
trunk serve --release
```

CI uses `trunk build --release` and fails the build if the compressed bundle exceeds 5 MB.

</details>

<details>
<summary>Build the Python, C, Julia, and R bindings</summary>

```bash
# Python wheel (needs maturin)
maturin develop --manifest-path crates/04_bindings/oxidize_py/Cargo.toml

# C shared library and header (needs cbindgen)
cargo build --release -p oxidize_ffi
cbindgen --config crates/04_bindings/oxidize_ffi/cbindgen.toml --crate oxidize_ffi --output crates/04_bindings/oxidize_ffi/include/oxidizemath.h
```

The Julia and R packages load `liboxidize_ffi` from `target/release`. Their READMEs list the environment variables they read.

</details>

<details>
<summary>Set up a contributor checkout</summary>

```bash
cargo run -p xtask -- setup
```

This installs the repo's Git hooks, adds the `wasm32-unknown-unknown` target, warns about missing optional browser tools, and runs `cargo check --workspace`. Pass `--hooks-only` to skip the check, or `--web` to require the WASM and Playwright tooling. Compiling the LaTeX papers also needs TeX Live.

</details>

## Architecture

The workspace has five crate tiers plus `apps/`. A crate may depend only on tiers below it, and domain crates can't depend on each other. `unified_verification` enforces both rules in CI.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img src="docs/assets/architecture.svg" width="100%" alt="Crate tiers stacked from apps at the top down to foundation, with arrows pointing down and a column of CI gates beside them">
</picture>

Here's how one solver reaches each surface:

```mermaid
flowchart LR
    E["Tier 2 engines<br/>linalg, diffeq, pde, prob"] --> D["Tier 3 domains<br/>physics, biology, finance, ..."]
    E --> F["oxidizemath facade"]
    D --> F
    F --> CLI["oxidize-cli"]
    F --> GUI["Math Explorer<br/>desktop + WASM"]
    F --> PY["oxidize_py<br/>Python wheel"]
    F --> FFI["oxidize_ffi<br/>C ABI, Julia, R"]
    E --> SDK["oxidize_wasm<br/>JS/TS SDK"]
    GUI --> PAGES["GitHub Pages"]
```

Every registered module carries a maturity tier, and the tier decides what CI demands of it:

| Tier | Evidence CI requires | API policy |
| :--- | :--- | :--- |
| `Experimental` | Compiles and is registered in `traceability.toml` | Free to change |
| `Validated` | Non-stub functions, assertion density of at least 0.40 per function, seeded RNGs, golden fixtures | Tracked in the API baseline |
| `Certified` | Everything above, plus deterministic `theory_verification!` contracts and zero-allocation proofs under `VerifiedAllocator` | SemVer-locked |

The Lean 4 proofs in [`proofs/`](proofs/) settle a few invariants by proof instead of by test: quantum unitarity, symplectic composition, and conservation in compartmental models among them.

> [!NOTE]
> Some engine and foundation crates are `#![no_std]` and CI builds them for a bare-metal `thumbv7em-none-eabihf` target. The GUI, CLI, and bindings need `std`.

## Docs

The README stays short on purpose. Details live here:

| Topic | Where |
| :--- | :--- |
| Crate topology, layer rules | [System overview](docs/architecture/system_overview.md) |
| Governing equations, stability bounds, citations | [Math specifications](docs/math_specs/README.md) |
| Zero-allocation runtime rules | [Zero-allocation runtime guide](docs/architecture/zero_allocation_runtime.md) |
| Adding a tool to Math Explorer | [Interactive tool walkthrough](docs/architecture/interactive_tool_walkthrough.md) |
| Why things are the way they are | [Architecture decision records](docs/adr/README.md) |
| Every CI gate and how to run it locally | [AGENTS.md](AGENTS.md) |
| LaTeX write-ups behind the models | [`papers/`](papers/) |

## Project status

OxidizeMath is at version 0.5.0 and hasn't cut a tagged release. CI already builds `.deb`, `.dmg`, and `.msi` installers, CLI archives, Python wheels, and C libraries on every main build, and a `v*` tag publishes them as a GitHub Release.

Things it doesn't try to do:

- It isn't a replacement for BLAS, LAPACK, or SciPy. The engines aim for zero-allocation, checkable code, and the repo doesn't publish speed comparisons against those libraries.
- Julia and R wrappers are thin and aren't exercised in CI. Python and C are.
- The web app needs WebGL. Without it, the page shows recovery steps instead of the app.

The images in this README are generated, not drawn. [`scripts/readme/`](scripts/readme/) renders the SVGs, runs `oxidize-cli` for the terminal capture, and screenshots the web build in light and dark mode. The [README maintenance workflow](.github/workflows/readme-maintenance.yml) checks links and prose on every change and can refresh the captures on demand.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) first. The short version: code ships with docs and tests, functions stay under 60 lines, files stay under 500, and a new crate goes in the tier that matches its dependencies.

Before you open a pull request, run the full local gate:

```bash
cargo run -p xtask -- lint-all
```

> [!IMPORTANT]
> Please report vulnerabilities privately. [SECURITY.md](SECURITY.md) explains how.

## License

[AGPL-3.0-or-later](LICENSE) © OxidizeMath contributors
