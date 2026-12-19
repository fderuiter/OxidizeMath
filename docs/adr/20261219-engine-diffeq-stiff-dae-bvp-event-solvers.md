# ADR 20261219: Stiff BDF, Rosenbrock-W2, Index-1 DAE, BVP, and Event Solvers in `engine_diffeq`

## Status

Accepted

## Context

Following [ADR 20261207](20261207-core-ode-pde-engines-and-shims.md) and [ADR 20261208](20261208-symmetrize-neumann-cg-and-guard-implicit-ode-solvers.md), [`engine_diffeq`](../../crates/02_engines/engine_diffeq/README.md) provided explicit RK/DOPRI5, 2-stage SDIRK2, Implicit Midpoint, and Gauss-Legendre 4 steppers, but still lacked:

1. Higher-order stiff multistep (`BDF1`–`BDF5`) and linearly implicit Rosenbrock-W (`ROS2`) solvers.
2. Index-1 constant mass-matrix Differential-Algebraic Equation (`DAE`) solving ($M y' = f(t, y)$) with consistent algebraic manifold initialization.
3. Two-point Boundary Value Problem (`BVP`) shooting and collocation solvers.
4. Zero-crossing event detection over cubic Hermite dense output (`try_hermite_interpolate`).

In addition, Tier 3 ODE callers in `domain_biology` (`cannibalism/two_dimensional_ode.rs`) and `domain_epidemiology` (`compartmental/macros.rs`) still carried duplicated RK4 stepping or stage-accumulation logic, and `oxidize_wasm` needed optional feature-gated stiff BDF and event bindings that keep the default WebAssembly SDK under its `256,000`-byte compressed budget.

## Decision

1. **Extend `engine_diffeq` with `#![no_std]` Zero-Allocation Solvers**:
   - Add [`BdfStepper`](../../crates/02_engines/engine_diffeq/src/bdf.rs) (orders 1–5 with caller-owned Nordsieck history, Pascal prediction, variable-step rescaling, and `engine_linalg` LU Newton solves) behind the `linalg` feature.
   - Add [`RosenbrockW2Stepper`](../../crates/02_engines/engine_diffeq/src/rosenbrock.rs) (2-stage 2nd-order L-stable `ROS2` with $\gamma = 1 - \sqrt{2}/2$, single LU factorization, and finite-difference time derivative) behind the `linalg` feature.
   - Add [`DaeSystem` / `DaeJacobian` / `DaeSolver`](../../crates/02_engines/engine_diffeq/src/dae.rs) supporting consistent index-1 algebraic initialization and Newton-converged Nordsieck BDF1–BDF5 steps behind the `linalg` feature.
   - Add [`BvpSystem` / `BvpReport` / `BvpSolver`](../../crates/02_engines/engine_diffeq/src/bvp.rs) supporting single shooting (`Rk4Stepper` + damped Newton) and 2-stage Lobatto IIIA (trapezoidal) collocation behind the `linalg` feature.
   - Add [`EventFunction` / `EventDirection` / `EventLocation` / `EventDetector`](../../crates/02_engines/engine_diffeq/src/event.rs) implementing Brent root-finding over `try_hermite_interpolate` in `#![no_std]` with `default = []`.
   - Reuse `ode_implicit::build_linear_system` and Nordsieck history helpers across modules to avoid AST clone duplication.
2. **Migrate Tier 3 ODE Callers While Preserving Public & Certified APIs**:
   - Delegate `CannibalismModel::step_rk4` in [`two_dimensional_ode.rs`](../../crates/03_domains/domain_biology/src/biology/cannibalism/two_dimensional_ode.rs) to `engine_diffeq::Rk4Stepper` over a stack `ScalarWorkspace`, keeping its `pure_math::...::OdeSystem<Vec2<f64>>` impl and public signature intact.
   - Remove hand-rolled `rk4_stage1_init` / `rk4_stage_accum_prepare` overrides from [`macros.rs`](../../crates/03_domains/domain_epidemiology/src/epidemiology/compartmental/macros.rs), inheriting `VectorOperations` defaults while preserving all Certified `domain_epidemiology` signatures.
3. **Gate New `oxidize_wasm` Entry Points Behind `stiff-ode`**:
   - Add an opt-in `stiff-ode` Cargo feature (`default = []`) to [`oxidize_wasm`](../../crates/04_bindings/oxidize_wasm/Cargo.toml) exposing [`WasmStiffOdeWorkspace`](../../crates/04_bindings/oxidize_wasm/src/diffeq_stiff.rs) for BDF1–BDF5 and Hermite/Brent threshold event detection without increasing the default WASM binary size.

## Consequences

- **Positive**: Closes the stiff ODE, index-1 DAE, BVP, and event-detection gaps in Tier 2 `engine_diffeq` with zero heap allocations under `VerifiedAllocator`, `#![no_std]` (`default = []`) and `serde` parity, verified on Robertson DAE, stiff Van der Pol, Rosenbrock-W2, Bratu BVP, and harmonic zero-crossing benchmarks.
- **Neutral**: Preserves the 5-tier DAG (`pure_math` above `02_engines`), all Certified `domain_epidemiology` and `domain_biology` public signatures, and the `< 256,000`-byte default `oxidize_wasm` WebAssembly bundle budget.
