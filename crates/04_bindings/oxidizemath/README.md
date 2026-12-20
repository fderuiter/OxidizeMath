# OxidizeMath Facade Crate

![License](https://img.shields.io/badge/license-AGPL-blue.svg)
![Language](https://img.shields.io/badge/language-Rust-orange.svg)
![Maturity](https://img.shields.io/badge/maturity-Validated%20%2F%20Certified%20Kernels-2ea44f.svg)

Unified public facade crate re-exporting verified mathematical kernels, `#![no_std]` Tier 2 numerical engines, runtime verification primitives, and feature-gated scientific domain modules.

> **Note:** This is the primary library facade crate. For the full repository context, see the [Project Root README](../../../README.md).

## 1. Overview & Architecture

The `oxidizemath` crate serves as the primary library entrypoint for downstream Rust consumers, CLI demonstrations (`oxidize-cli`), benchmarks, and the compatibility `math_explorer` crate. It is conditionally `#![no_std]` (`#![cfg_attr(not(feature = "std"), no_std)]`) with `default = []`, unifying `#![no_std]` foundational primitives (`math_commons`, `math_diagnostics`, `math_memory`, `math_rng`, `math_scalars`, `scientific_metadata`, `verified_engine`) and all 7 Tier 2 engines (`engine_diffeq`, `engine_graph`, `engine_linalg`, `engine_opt`, `engine_pde`, `engine_prob`, `engine_spectral`, `engine_symbolic`) with explicit `alloc`, `std`, and 15 domain feature flags.

### Module Structure

- **Core Always-On (`default = []`, `#![no_std]` Bare-Metal Safe)**:
  - `error` & `prelude`: Unified `core::error::Error` umbrella `Error` and `Result`, `MathError`, `MathResult`, `LinalgError`, `OptError`, `DiffeqError`, `PdeError`, `ProbError`, `SpectralError`, `SymbolicError`, `GraphError`, bounded numeric primitives (`PositiveFloat`, `NonNegativeFloat`, `UnitInterval`), `math_rng` (`rng`), and `math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity}`.
  - `constants`, `fit`, `geometry`, `math_kernel`, `poi`, `primitives`, `registry`, `series`, `stochastic`, `wigner`: Zero-allocation curve fitting, critical-point solvers, physical constants, tolerances, and Clebsch-Gordan coefficients.
  - `engine_diffeq`, `engine_graph`, `engine_linalg`, `engine_opt`, `engine_pde`, `engine_prob`, `engine_spectral`, `engine_symbolic`: `#![no_std]` numerical linear algebra, graph algorithms, nonlinear optimization, differential equation steppers, PDE/SPDE solvers, probability/Bayesian inference, spectral transforms, and arena-backed symbolic DAG / Wengert reverse-AD tape.
  - `math_diagnostics`, `math_memory`, `math_rng` (also aliased as `rng`), `math_scalars`: `#![no_std]` zero-alloc diagnostic visitor traits, bump arenas, deterministic ChaCha8 & 64D QMC streams, compensated accumulators, and forward-mode dual numbers.
  - `verified_engine` & `scientific_metadata`: Zero-allocation runtime verification harness (`VerifiedEngine`), `#[verified]`, `#[derive(Theory)]`, and `#[embed_theory]`.
  - `solvers`: Fallible slice-based boundary helpers (`fit_curve_f64`, `fft_1d_inplace_f64` always-on; heap-workspace helpers enabled by `alloc`).
- **Capability & Runtime Features**:
  - **`alloc`**: Enables heap-backed containers and solvers across core crates (`ast`, `DenseMatrix`, `DenseVector`, `OwnedByteArena`, heap-workspace `solvers::*`, and `domain_actuarial/alloc` when `actuarial` is active) without pulling `std`.
  - **`std`**: Implies `alloc` and unlocks host `diagnostics` (`DiagnosticBus`, `DiagnosticError`), `oxidize_core::{boundary, export, mesh}`, `TheoryDescribable`, and `error::Error::Io(std::io::Error)` without pulling `pure_math` or `nalgebra`.
  - **`serde`**: Opt-in `#![no_std]`-compatible `serde` serialization across foundational primitives, Tier 2 engines, `domain_actuarial` (when enabled), and active `std` re-exports (`pure_math`, `nalgebra`, `num_complex`, `rand`).
  - **`nalgebra`**: Enables `nalgebra` re-exports and `engine_linalg`/`engine_diffeq`/`pure_math` interoperability.
  - **`runtime-metrics`**: Enables `verified_engine/runtime-metrics` hardware-counter and allocation telemetry instrumentation.
- **Feature-Gated Domain Modules (15 Domains + `pure_math` + `applied`)**:
  - **`actuarial`** *(bare-metal `#![no_std]` compatible; decoupled from `pure_math`)*: Actuarial science, reserving, ruin theory, mortality tables, and Extreme Value Theory (`GpdDistribution`).
  - **`ai`** *(implies `std` / `pure_math`)*: Artificial Intelligence primitives, including Transformer components, Reinforcement Learning, GRPO, LoRAHub, and NeRF-Diffusion.
  - **`analytics`** *(implies `std` / `pure_math`)*: Multi-competitor rankings (Plackett-Luce, Elo, Glicko-2), demography, psychometrics, market pricing, music theory, and stylometry.
  - **`applied`** *(implies `std` / `pure_math`)*: Compatibility namespace exposing `applied::algorithms::kalman`, `applied::error::AppliedError`, and cross-domain shims when peer features are active.
  - **`biology`** *(implies `std` / `pure_math`)*: Computational biology, including **Neuroscience** (Hodgkin-Huxley), enzyme kinetics, and **Morphogenesis** (Turing Reaction-Diffusion).
  - **`climate`** *(implies `std` / `pure_math`)*: Experimental climate modeling featuring the **CERA** representation-alignment autoencoder framework.
  - **`cs`** *(implies `std` / `pure_math`)*: Computer science primitives including error-correcting codes, post-quantum cryptography, DSP, formal verification, streaming sketches (`HyperLogLog`), sorting, computer vision, and isosurface extraction.
  - **`economics`** *(implies `std` / `pure_math`)*: Econometrics, macroeconomics, time series, social choice, and mechanism design / evolutionary game theory.
  - **`engineering`** *(implies `std` / `pure_math`)*: Engineering physics and embedded calculators, including **Battery Degradation**, **FMCW Radar**, **CNC Machining**, and **UART Throughput**.
  - **`epidemiology`** *(implies `std` / `pure_math`)*: Disease transmission modeling across **SIR/SEIR** compartmental ODEs, stochastic Gillespie processes, and contact networks.
  - **`finance`** *(implies `std` / `pure_math`)*: Quantitative finance including Kelly sizing, Black-Scholes-Merton, implied volatility, rough volatility, copulas, yield curves, microstructure, and Markowitz portfolios.
  - **`medical_physics`** *(implies `std` / `pure_math`)*: MRI Bloch spin dynamics, radiation dose-fluence, and clinical respiratory beam gating (exposed under `physics::*`).
  - **`medicine`** *(implies `std` / `pure_math`)*: Clinical biostatistics including **Clinical Trials**, **Win Ratio**, **Pharmacokinetics**, and FreeSurfer cortical metrics.
  - **`or`** *(implies `std` / `pure_math`)*: Operations Research including vehicle routing (TSP/CVRP), network flow, scheduling (Johnson's rule), and inventory control.
  - **`physics`** *(implies `std` / `pure_math`)*: Classical physics spanning **Chaos Theory** (Lorenz), **Astrophysics**, **Fluid Dynamics**, **Optics**, and **Statistical Mechanics**.
  - **`pure_math`** *(implies `std`)*: Foundational mathematics covering **Abstract Algebra**, **Number Theory**, **Graph Theory**, **Analysis**, **Statistics** (`monte_carlo`, `qmc`, `bootstrap`), **Topology/TDA**, and **Differential Geometry**.
  - **`quantum`** *(implies `std` / `pure_math`)*: Quantum mechanics, high-energy general relativity, nuclear physics, solid-state BCS superconductivity, and Standard Model kernels (exposed under `physics::*`).

### Maturity Tiers & Module Matrix

| Facade Namespace | Default Tier | Promoted / Submodule Highlights | Verification & SemVer Contract |
| :--- | :--- | :--- | :--- |
| `fit`, `poi`, `math_kernel`, `wigner` | `[CERT] Certified` | `FitModel`, Hermite/Lagrange `poi`, Clebsch-Gordan | Non-vacuous `theory_verification!`, `VerifiedAllocator` zero-alloc proofs, SemVer-locked |
| `engine_diffeq`, `engine_graph`, `engine_linalg`, `engine_opt`, `engine_pde`, `engine_prob`, `engine_spectral`, `engine_symbolic` | `[VAL] Validated` | `#![no_std]` QR/SVD, CSR graphs, SDE steppers, PDE stencils, Bayesian/MCMC, Bluestein FFT, arena symbolic DAG | `#![no_std]` bare-metal & `wasm32` verified; errors unified in `error::Error` |
| `math_diagnostics`, `math_memory`, `math_rng`, `math_scalars` | `[VAL] Validated` | `DiagnosticVisitor`, `ByteArena`, `OxidizeRng`, `HaltonView`, `CompensatedSum`, `Dual` | `#![no_std]` bare-metal & `wasm32` verified |
| `scientific_metadata`, `verified_engine` | `[CERT] Certified` | `MaturityTier`, `TheoryDescribable` (`std`), `VerifiedEngine::run_verified` | Deterministic metadata & zero-allocation runtime harness, SemVer-locked |
| `pure_math` | `[VAL] Validated` | `[CERT]` `analysis::ode`, `roots`, `wave_2d`, `algebra`, `number_theory`, `elliptic_curves` | `Certified` solvers SemVer-locked; `Validated` modules seeded & golden-tested |
| `actuarial` | `[VAL] Validated` | `#![no_std]` `evt` (`GpdDistribution`), `mortality`, `reserving`, `ruin` | Bare-metal `#![no_std]` verified without `pure_math` or `std` |
| `ai`, `analytics`, `biology`, `cs`, `economics`, `engineering`, `epidemiology`, `finance`, `medical_physics`, `medicine`, `or`, `physics`, `quantum` | `[VAL] Validated` | Domain-specific solvers with single-domain DAG isolation | Deterministic seeded reference fixtures & unified `Diagnostic` errors |
| `applied` | `[VAL] Validated` | Compatibility shims (`applied::algorithms::kalman`, `applied::error::AppliedError`) | Preserves legacy paths without cross-domain feature leakage |
| `climate` | `[EXP] Experimental` | `[EXP]` `cera` (`Cera` representation-alignment autoencoder) | Exploratory research prototype; fluid API evolution |

---

## 2. Developer Instructions

### Installation & Feature Selection

Add `oxidizemath` to your `Cargo.toml`. With `default = []`, `oxidizemath` compiles in `#![no_std]` bare-metal environments (e.g., `thumbv7em-none-eabihf`) with zero `std` or `alloc` dependencies:

```toml
[dependencies]
# Bare-metal / embedded (#![no_std], zero heap allocation):
oxidizemath = { git = "https://github.com/fderuiter/OxidizeMath.git", tag = "v0.5.0", default-features = false }

# Bare-metal with #![no_std] actuarial kernels + serde:
# oxidizemath = { git = "https://github.com/fderuiter/OxidizeMath.git", tag = "v0.5.0", default-features = false, features = ["actuarial", "serde"] }

# Host application with std diagnostics/meshes and selected domains:
# oxidizemath = { git = "https://github.com/fderuiter/OxidizeMath.git", tag = "v0.5.0", features = ["std", "biology", "physics", "pure_math", "ai"] }
```

### Example: Zero-Allocation Curve Fitting & Critical Points (Default Features, `#![no_std]`)

Fit polynomial or nonlinear models and locate sub-segment crossings without enabling `std`, `alloc`, or any domain features:

```rust
use oxidizemath::fit::{FitModel, fit_model};
use oxidizemath::poi::{closest_threshold_crossing, intersect_polylines_into};

let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
let ys = [1.0, 2.7182818, 7.3890561, 20.085537, 54.59815];
let series = (&xs[..], &ys[..]);

let fit = fit_model(&series, FitModel::Exponential, false).expect("exponential fit");
assert!(fit.r_squared > 0.999_999);

let root_x = closest_threshold_crossing(&series, 10.0, 2.0).expect("threshold root");
assert!((root_x - 10.0_f64.ln()).abs() < 0.02);

let ref_line = [[0.0, 15.0], [4.0, 15.0]];
let mut hits = [[0.0_f64; 2]; 4];
let count = intersect_polylines_into(&series, &ref_line, [0.0, 4.0], &mut hits);
assert_eq!(count, 1);
```

### Example: Deterministic RNG Streams (`rng` / `math_rng`, Default Features)

```rust
use oxidizemath::rng::{BASE_SEED, OxidizeRng, sample_closed_open};

let mut rng = OxidizeRng::new(BASE_SEED);
let u: f64 = sample_closed_open(&mut rng);
assert!((0.0..1.0).contains(&u));
```

### Feature-Gated Domain Examples (All 15 Domains + `pure_math` + `applied`)

Every feature can be enabled independently (`--no-default-features --features <feature>`):

#### `actuarial` (`#![no_std]` compatible)

```rust
# #[cfg(feature = "actuarial")]
fn main() {
    use oxidizemath::actuarial::evt::GpdDistribution;

    let gpd = GpdDistribution::new(8.0, 0.40).unwrap();
    let scr_995 = gpd.var_at(10.0, 0.20, 0.995).unwrap();
    assert!((scr_995 - 77.47).abs() < 0.10);
}
# #[cfg(not(feature = "actuarial"))]
# fn main() {}
```

#### `pure_math`

```rust
# #[cfg(feature = "pure_math")]
fn main() {
    use oxidizemath::pure_math::algebra::fields::Fp;
    use oxidizemath::pure_math::number_theory::primes::primes_up_to;

    assert_eq!(primes_up_to(10), vec![2, 3, 5, 7]);
    assert_eq!(Fp::<7>::new(3) + Fp::<7>::new(5), Fp::<7>::new(1));
}
# #[cfg(not(feature = "pure_math"))]
# fn main() {}
```

#### `applied`

```rust
# #[cfg(feature = "applied")]
fn main() {
    use oxidizemath::applied::algorithms::kalman::FastCvKalman;

    let mut kf = FastCvKalman::with_unit_covariance(0.0, 0.025, 3.0e-4, 2.0e-5);
    kf.predict();
    assert!(kf.predict_ahead(0.1).is_finite());
}
# #[cfg(not(feature = "applied"))]
# fn main() {}
```

#### `ai`

```rust
# #[cfg(feature = "ai")]
fn main() {
    use oxidizemath::ai::activations::relu;
    use oxidizemath::engine_linalg::DenseMatrix;

    let mut m = DenseMatrix::try_from_row_vec(2, 2, vec![-1.5, 0.0, 2.0, -0.5]).unwrap();
    relu(&mut m);
    assert_eq!(m[(0, 0)], 0.0);
    assert_eq!(m[(1, 0)], 2.0);
}
# #[cfg(not(feature = "ai"))]
# fn main() {}
```

#### `analytics`

```rust
# #[cfg(feature = "analytics")]
fn main() {
    use oxidizemath::analytics::rankings::plackett_luce_order_probability;

    let worths = [4.0, 2.0, 1.2, 0.8];
    let prob = plackett_luce_order_probability(&worths, &[0, 1, 2, 3]).unwrap();
    assert!((prob - 0.15).abs() < 1e-12);
}
# #[cfg(not(feature = "analytics"))]
# fn main() {}
```

#### `biology` (Neuroscience)

Simulate a neuron's membrane potential using the Hodgkin-Huxley model via `oxidize-cli`:

```bash
cargo run --release --package oxidize-cli --features biology --example hodgkin_huxley_demo
```

```rust
# #[cfg(feature = "biology")]
fn main() {
    use oxidizemath::biology::neuroscience::HodgkinHuxleyNeuron;

    let mut neuron = HodgkinHuxleyNeuron::new(-65.0);
    let dt = 0.01;
    for _ in 0..100 {
        neuron.update(dt, 10.0);
    }
    assert!(neuron.v().is_finite());
}
# #[cfg(not(feature = "biology"))]
# fn main() {}
```

#### `climate`

```rust
# #[cfg(feature = "climate")]
fn main() {
    use oxidizemath::climate::config::CeraConfig;

    let config = CeraConfig {
        in_channels: 2,
        latent_channels: 4,
        aligned_channels: 2,
        num_levels: 5,
        output_size: 3,
        epochs: 1,
        batch_size: 2,
        learning_rate: 0.01,
        lambda_pred: 1.0,
        lambda_emd: 0.1,
    };
    assert_eq!(config.latent_channels, 4);
}
# #[cfg(not(feature = "climate"))]
# fn main() {}
```

#### `cs`

```rust
# #[cfg(feature = "cs")]
fn main() {
    use oxidizemath::cs::coding::crc32_ieee;

    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
}
# #[cfg(not(feature = "cs"))]
# fn main() {}
```

#### `economics`

```rust
# #[cfg(feature = "economics")]
fn main() {
    use oxidizemath::economics::game_theory::mechanism_design::distribution::Uniform;
    use oxidizemath::economics::game_theory::mechanism_design::optimal_reserve_price;

    let dist = Uniform::new(0.0, 100.0).unwrap();
    let r_star = optimal_reserve_price(&dist, 0.0, 100.0);
    assert!((r_star - 50.0).abs() < 1e-4);
}
# #[cfg(not(feature = "economics"))]
# fn main() {}
```

#### `engineering`

```rust
# #[cfg(feature = "engineering")]
fn main() {
    use oxidizemath::engineering::battery_degradation::DepthOfDischarge;
    use oxidizemath::engineering::radar::FmcwConfig;

    let radar = FmcwConfig::iwr6843_default();
    assert!((radar.range_resolution() - 0.0375).abs() < 1e-4);
    assert!(DepthOfDischarge::new(0.6).is_ok());
}
# #[cfg(not(feature = "engineering"))]
# fn main() {}
```

#### `epidemiology`

```rust
# #[cfg(feature = "epidemiology")]
fn main() {
    use oxidizemath::epidemiology::SIRModel;

    let mut model = SIRModel::new(1000.0, 10.0, 0.5, 0.1).expect("valid SIR parameters");
    model.step(0.1);
    assert!(model.state().i > 10.0);
}
# #[cfg(not(feature = "epidemiology"))]
# fn main() {}
```

#### `finance`

```rust
# #[cfg(feature = "finance")]
fn main() {
    use oxidizemath::finance::kelly::{Odds, UnitInterval, kelly_fraction};

    let prob = UnitInterval::new(0.55).unwrap();
    let odds = Odds::new(2.0).unwrap();
    let f = kelly_fraction(&prob, &odds).unwrap().value();
    assert!((f - 0.10).abs() < 1e-12);
}
# #[cfg(not(feature = "finance"))]
# fn main() {}
```

#### `medical_physics`

```rust
# #[cfg(feature = "medical_physics")]
fn main() {
    use oxidizemath::engine_linalg::Vec3;
    use oxidizemath::physics::mri::bloch::BlochSimulator;
    use oxidizemath::pure_math::analysis::ode::TimeStepper;

    let mut bloch = BlochSimulator::new(Vec3::new(1.0, 0.0, 0.0), 1.0);
    bloch.set_b_field(Vec3::new(0.0, 0.0, 1.5));
    bloch.set_relaxation(0.8, 0.1);
    bloch.step(1e-4);
    assert!(bloch.magnetization.as_slice().iter().all(|v| v.is_finite()));
}
# #[cfg(not(feature = "medical_physics"))]
# fn main() {}
```

#### `medicine` (Clinical Trials & Win Ratio)

```rust
# #[cfg(feature = "medicine")]
fn main() {
    use oxidizemath::medicine::clinical_trials::sample_size::calculate_sample_size_means;
    use oxidizemath::medicine::win_ratio::pair_comparison::CensoredOutcome;

    assert!(CensoredOutcome::new(5.0, false).is_ok());
    assert!(CensoredOutcome::new(-1.0, false).is_err());
    let n_per_group = calculate_sample_size_means(0.05, 0.80, 0.5, 1.0).unwrap();
    assert!(n_per_group >= 60);
}
# #[cfg(not(feature = "medicine"))]
# fn main() {}
```

#### `or`

```rust
# #[cfg(feature = "or")]
fn main() {
    use oxidizemath::or::OrScratch;
    use oxidizemath::or::routing::solve_tsp_held_karp;

    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let dist = [
        0.0, 10.0, 15.0, 20.0,
        10.0, 0.0, 35.0, 25.0,
        15.0, 35.0, 0.0, 30.0,
        20.0, 25.0, 30.0, 0.0,
    ];
    let tsp = solve_tsp_held_karp(4, &dist, &mut scratch).unwrap();
    assert!((tsp.total_cost - 80.0).abs() < 1e-12);
}
# #[cfg(not(feature = "or"))]
# fn main() {}
```

#### `physics`

```rust
# #[cfg(feature = "physics")]
fn main() {
    use oxidizemath::physics::chaos::lorenz::{LorenzBuilder, LorenzState};

    let state = LorenzState::new(10.0, 10.0, 10.0);
    let mut lorenz = LorenzBuilder::new()
        .sigma(10.0)
        .rho(28.0)
        .beta(8.0 / 3.0)
        .build(state);
    lorenz.step(0.01);
    assert!(lorenz.state.vec.x.is_finite());
}
# #[cfg(not(feature = "physics"))]
# fn main() {}
```

#### `quantum`

```rust
# #[cfg(feature = "quantum")]
fn main() {
    use oxidizemath::physics::quantum::clebsch_gordan;

    let cg = clebsch_gordan(1.5, -0.5, 1.0, 1.0, 2.5, 0.5);
    assert!((cg - 0.3_f64.sqrt()).abs() < 1e-9);
}
# #[cfg(not(feature = "quantum"))]
# fn main() {}
```

---

## 3. Ecosystem Integration

Please refer to [CONTRIBUTING.md](../../../CONTRIBUTING.md) in the project root for contributor standards and facade export hygiene rules.

To run the comprehensive test suite across all domain modules:

```bash
cargo test -p oxidizemath --all-features
```
