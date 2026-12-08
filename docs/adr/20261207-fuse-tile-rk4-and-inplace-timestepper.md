# ADR 20261207: Fuse and Tile RK4 with In-Place TimeStepper

## Status

Accepted

## Context

Profiling `apps/oxidize-cli/examples/bench_rk4_alloc.rs` and auditing `TimeStepper` callers across `pure_math`, `domain_biology`, `domain_epidemiology`, `domain_physics`, and `math_explorer_gui` revealed two structural bottlenecks:

1. **Multi-Pass RK4 Memory Sweeps & Cache Thrashing**:
   - [`solvers.rs`](../../crates/01_pure/pure_math/src/pure_math/analysis/ode/solvers.rs) copied `state` into `initial_state` before stage 1 and performed separate `scale_add` and `copy_from_scaled` sweeps per stage (12 full-vector passes on `VecState`, 15 on `TuringState<2>`, and 16 via `StandardSolverAdapter::step_at`).
   - Large decoupled vectors (e.g. 1,000,000 `f64` values = 8 MB per buffer, 32 MB total across 4 buffers) exceeded L1d and L2 caches on every stage sweep.
2. **Per-Step Heap Allocations in `TimeStepper` Callers**:
   - Default [`TimeStepper::step`](../../crates/01_pure/pure_math/src/pure_math/analysis/ode/stepper.rs) allocated a fresh `RungeKutta4::new` plus `solver.solve` per step (4 clones), and default `TimeStepper::step_with` cloned the state twice even on `OdeModel`, violating NASA Power of 10 Rule 3 under `VerifiedAllocator`.
   - Physics steppers (`BlochSimulator`, `LorenzSystem`, `FluidParticleSystem`, `PotentialTracerSystem`) and GUI attractor flows (`CompiledFlowJob::rk4_step`, `BoundFlowView::rk4_step`) inherited cloning defaults or constructed `RungeKutta4::new` on every step.

## Decision

1. **Fused 8-Pass RK4 & 4-Pass Heun Stage Operations**:
   - Add defaulted `rk4_stage1_init` and `rk4_stage_accum_prepare` methods to `VectorOperations` in [`traits.rs`](../../crates/01_pure/pure_math/src/pure_math/analysis/ode/traits.rs) and defaulted `step_from` to `Solver`.
   - Implement single-loop `copy_from_scaled`, `rk4_stage1_init`, and `rk4_stage_accum_prepare` across `VecState`, `ArrayState<N>`, `Vector2<f64>`, `Vector3<f64>`, `DVector<f64>`, `impl_vector_operations!`, `impl_compartmental_ops!`, `TuringState<N>`, and `ChemicalState`.
   - Rewrite `RungeKutta4::step`, `RungeKutta4::step_from`, `RungeKutta4::try_step_with`, and `Heun::step` to keep `state` read-only as `y_n` until stage 4, cutting `RungeKutta4::step` to 8 passes and removing the extra `copy_from` in `StandardSolverAdapter::step_at`.
2. **L1-Cache-Tiled Slice RK4 (`TiledRungeKutta4`)**:
   - Add [`tiled.rs`](../../crates/01_pure/pure_math/src/pure_math/analysis/ode/tiled.rs) exposing `SliceOdeSystem` and stack-tiled `TiledRungeKutta4` (`TILE = 1024` `f64` values = 32 KiB L1d working set, zero heap scratch) and migrate `apps/oxidize-cli/examples/bench_rk4_alloc.rs` to it.
3. **Zero-Allocation In-Place `TimeStepper` Paths**:
   - Override `TimeStepper::step_with` in place on `OdeModel`, add `SplitTimeStepper` for disjoint heap-backed states, and add stack-resident `rk4_step_copy` for `Copy` states.
   - Update `BlochSimulator`, `LorenzSystem`, `FluidParticleSystem`, `PotentialTracerSystem`, and GUI attractor flows (`CompiledFlowJob::rk4_step`, `BoundFlowView::rk4_step`) to step in place without heap clones or per-step solver construction.

## Consequences

- **Positive**: Cuts coupled RK4 sweeps from 12/15/16 passes to 8 passes, eliminates heap scratch for decoupled slice ODEs with L1d-resident 32 KiB tiles, and restores zero-allocation execution under `VerifiedEngine::run_verified` across `OdeModel`, physics steppers, and GUI loops.
- **Neutral**: Preserves every existing `Certified` `0.4.0` public API signature (purely additive defaulted trait methods and new types), keeps `pure_math` in `DagTier::Pure01`, and maintains numerical equivalence within `<= 1e-14` of classical RK4.
