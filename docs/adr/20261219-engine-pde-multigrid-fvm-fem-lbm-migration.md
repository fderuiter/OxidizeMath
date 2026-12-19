# ADR 20261219: Multigrid, FVM, Cotangent FEM, and D2Q9 LBM Engines in `engine_pde` with Tier 3 & WASM Migration

## Status

Accepted

## Context

Following [ADR 20261207](20261207-core-ode-pde-engines-and-shims.md), [ADR 20261207 bridge substrates](20261207-bridge-substrates-grid-csr-kernels.md), and Part 1 ([ADR 20261219 `engine_diffeq`](20261219-engine-diffeq-stiff-dae-bvp-event-solvers.md)), [`engine_pde`](../../crates/02_engines/engine_pde/README.md) provided CG/spectral Poisson, Crank-Nicolson, ADI, Verlet wave, and SPDE stencil/Fourier steppers, but still lacked:

1. A `#![no_std]` geometric V-cycle multigrid 2D Poisson solver reusing `math_scalars::GridBoundary` and `PoissonReport`.
2. Conservative 1D and 2D Finite Volume Method (`FVM`) shock-capturing steppers with TVD limiters and SSP-RK2 integration.
3. Unstructured 2D triangular P1 cotangent-weight Finite Element Method (`FEM`) assembly and solving over `engine_linalg::CsrMatrixView`.
4. A promoted `#![no_std]` D2Q9 BGK Lattice Boltzmann kernel (`engine_pde::lbm`) and a 1D complex unitary Cayley Crank-Nicolson tridiagonal kernel (`engine_pde::cayley_1d`).

In addition, Tier 3 modules in `domain_biology` (`fd2d/iteration.rs` and `fd2d/mod.rs`), `domain_physics` (`lattice_boltzmann/model.rs` and `algorithms_d2q9.rs`), and `domain_quantum` (`crank_nicolson.rs` via `tridiagonal_workspace.rs`) still carried duplicated stepping or lattice kernels, and `oxidize_wasm` needed an opt-in multigrid binding that keeps the default WebAssembly SDK strictly below its `256,000`-byte compressed budget.

## Decision

1. **Extend `engine_pde` with `#![no_std]` Zero-Allocation Solvers**:
   - Add [`MultigridPoissonSolver`](../../crates/02_engines/engine_pde/src/multigrid.rs) implementing an iterative Red-Black Gauss-Seidel V-cycle hierarchy over `SolverWorkspace`, reusing `math_scalars::GridBoundary` and `PoissonReport`.
   - Add an optional `linalg` Cargo feature (`dep:engine_linalg`) to [`engine_pde`](../../crates/02_engines/engine_pde/Cargo.toml) alongside [`FvmConservationStepper`](../../crates/02_engines/engine_pde/src/fvm.rs) (1D and 2D MUSCL/Rusanov/SSP-RK2) and [`CotangentFemSolver`](../../crates/02_engines/engine_pde/src/fem.rs) over `engine_linalg::CsrMatrixView` and `engine_linalg::cg_solve`.
   - Promote the core D2Q9 constants, equilibrium, macroscopic moments, BGK relaxation, Guo forcing, and flat-SoA pull-stream/collide stepper into `#![no_std]` [`engine_pde::lbm`](../../crates/02_engines/engine_pde/src/lbm.rs).
   - Add `#![no_std]` complex unitary Cayley tridiagonal factorization and sweep kernels in [`engine_pde::cayley_1d`](../../crates/02_engines/engine_pde/src/cayley_1d.rs).
2. **Migrate Tier 3 PDE & LBM Callers While Preserving Public & Certified APIs**:
   - Delegate 2D diffusion stencil application in `domain_biology` ([`iteration.rs`](../../crates/03_domains/domain_biology/src/biology/diffusion/fd2d/iteration.rs) and [`mod.rs`](../../crates/03_domains/domain_biology/src/biology/diffusion/fd2d/mod.rs)) to `engine_pde::StencilOperators`.
   - Delegate D2Q9 lattice tables, equilibrium, BGK relaxation, and macroscopic moments in `domain_physics` ([`model.rs`](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/model.rs) and [`algorithms_d2q9.rs`](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/algorithms_d2q9.rs)) to `engine_pde::lbm`.
   - Add `engine_pde` to [`domain_quantum`](../../crates/03_domains/domain_quantum/Cargo.toml) and delegate 1D unitary Cayley Crank-Nicolson factorization and sweeping in [`tridiagonal_workspace.rs`](../../crates/03_domains/domain_quantum/src/quantum/quantum/tridiagonal_workspace.rs) (backing [`crank_nicolson.rs`](../../crates/03_domains/domain_quantum/src/quantum/quantum/crank_nicolson.rs)) to `engine_pde::cayley_1d`.
3. **Gate New `oxidize_wasm` Entry Points Behind `multigrid`**:
   - Add an opt-in `multigrid` Cargo feature (`default = []` unchanged) to [`oxidize_wasm`](../../crates/04_bindings/oxidize_wasm/Cargo.toml) exposing [`WasmMultigridWorkspace`](../../crates/04_bindings/oxidize_wasm/src/pde_multigrid.rs) without increasing the default `wasm-release` binary size.

## Consequences

- **Positive**: Completes Part 2 of 2 for Tier 2 PDE/LBM solver coverage with `#![no_std]` (`default = []`), `serde`, and `linalg` parity, verified with `VerifiedAllocator` zero-allocation tests and convergence benchmarks on 2D multigrid Poisson, 1D/2D shock-capturing FVM, unstructured triangular cotangent FEM, and D2Q9 LBM Poiseuille flow.
- **Neutral**: Preserves strict 5-tier DAG isolation, all Certified `0.4.0` Tier 1 and Tier 3 public API signatures, and the `< 256,000`-byte default `oxidize_wasm` gzipped WebAssembly bundle budget.
