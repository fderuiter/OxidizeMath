# ADR 20261201: Row-Major SoA Lattice Boltzmann Grids and Fused Single-Pass Stepping

## Status

Accepted (supersedes the column-major LBM storage note in [ADR 20261123](20261123-coupled-lbm-upwind-advection-morphogenesis.md))

## Context

`LatticeState<Q>` in [state.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/state.rs) previously stored distribution populations (`f`, `f_new`), macroscopic fields (`rho`, `ux`, `uy`), and obstacle masks (`obstacles`) in column-major `nalgebra::DMatrix` buffers (`idx(x, y) = x * height + y`), while:

1. `LatticeBoltzmann::stream` in [algorithms.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/algorithms.rs) scanned rows (`for y { for x }`), incurring large strided memory jumps per horizontal step and performing a separate second pass (`macroscopic_and_collision`) over `f_new` with per-direction `i32 as f64` casts.
2. `try_project_velocity_row_major_into` and `try_project_obstacles_row_major_into` in [aerodynamics_projection.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/aerodynamics_projection.rs) had to transpose column-major grids into row-major slices for coupled morphogenesis advection.
3. `LbmUnified::step` in [lattice_boltzmann.rs](../../apps/math_explorer_gui/src/tabs/fluid_dynamics/lattice_boltzmann.rs) executed per-step vorticity (`compute_vorticity_into`), aerodynamic force (`compute_aerodynamic_coefficients`), and three-slice finiteness (`velocity_x`, `velocity_y`, `density`) scans on every intermediate worker substep.

## Decision

1. **Row-Major SoA `LatticeState<Q>` (`domain_physics`)**:
   - Store `f` and `f_new` as `[Vec<f64>; Q]` (Q contiguous row-major directional planes indexed by `flatten_2d_index(x, y, width)`) and `rho`, `ux`, `uy`, and `obstacles` as row-major `Vec` buffers.
   - Track per-row obstacle occupancy (`row_has_obstacle: Vec<bool>`) and cached finiteness (`is_finite: bool`) across edits and steps while keeping every public type and method signature in `api_baseline.json` unchanged.

2. **Fused Single-Pass Pull-Stream, Moments, Bounce-Back, and Collision (`domain_physics`)**:
   - Split stepping kernels out of [algorithms.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/algorithms.rs) into [algorithms_d2q9.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/algorithms_d2q9.rs) and [algorithms_generic.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/algorithms_generic.rs) so every file remains under 500 lines and every function under 60 lines.
   - Unroll `D2Q9::equilibrium` in [model.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/model.rs) without runtime `i32` casts and dispatch obstacle-free interior rows (`!row_has_obstacle[y-1..=y+1]`) to a branchless unit-stride clean-row kernel.
   - Keep a cast-free generic `Lattice2D<Q>` fallback for non-`D2Q9` lattices.

3. **Contiguous Row-Major Aerodynamics, Forces, and Projection (`domain_physics`)**:
   - Update [aerodynamics.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/aerodynamics.rs), [forces.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/forces.rs), and [aerodynamics_projection.rs](../../crates/03_domains/domain_physics/src/physics/fluid_dynamics/lattice_boltzmann/aerodynamics_projection.rs) for contiguous row-major access, skipping obstacle-free rows during force integration and using `copy_from_slice` for clean-row velocity and obstacle projections.
   - Surface cached non-finiteness through `hydrodynamic_forces()` (`(f64::NAN, f64::NAN)` when `!state.is_finite`) so callers can check finiteness in $O(1)$ without breaking the `Validated` API baseline.

4. **Deferred GUI Snapshot Diagnostics (`math_explorer_gui`)**:
   - Defer vorticity curl evaluation in [lattice_boltzmann.rs](../../apps/math_explorer_gui/src/tabs/fluid_dynamics/lattice_boltzmann.rs) and [render.rs](../../apps/math_explorer_gui/src/tabs/fluid_dynamics/lattice_boltzmann/render.rs) to `get_snapshot()`.
   - Update `LbmUnified::latest_aero` in $O(1)$ from in-pass `hydrodynamic_forces()` during `step()`, and check cached finiteness in $O(1)$ in `LbmUnified::is_finite_state()` and `MorphoWindTunnel::is_finite_state()`.

## Consequences

- **Throughput**: Single-pass unit-stride SoA stepping cuts wall time of `bench_lbm_custom` by over 3.4x while conserving total mass (`10000.000000` within `1e-6`) and maintaining zero heap allocations under `VerifiedAllocator`.
- **API Stability**: Zero changes to `apps/unified_verification/api_baseline.json` or `domain_physics` public signatures.
- **Multiphysics & Interactive Latency**: `MorphoWindTunnel` velocity and obstacle projections copy contiguous row-major slices instead of transposing column-major matrices, and intermediate GUI worker substeps eliminate redundant vorticity, force, and three-slice finiteness scans.

## Verification

```bash
cargo run --release -p oxidize-cli --features physics --example bench_lbm_custom
cargo test -p domain_physics --lib lattice_boltzmann
cargo test -p domain_physics --test bench_lbm_custom -- --test-threads=1
cargo test -p domain_physics --test test_spatial_sculpt_physics -- --test-threads=1
cargo test -p scientific_verification --lib --tests
cargo test -p math_explorer_gui --bin math_explorer_gui --all-features -- recovery_tests
cargo test -p math_explorer_gui --bin math_explorer_gui --all-features -- lbm_tests
cargo test -p math_explorer_gui --bin math_explorer_gui --all-features -- advection_tests -- --test-threads=1
```
