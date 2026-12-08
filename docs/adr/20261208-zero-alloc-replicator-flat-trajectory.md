# ADR 20261208: Zero-Allocation Replicator Kernel and Flat Trajectory API

## Status

Accepted

## Context

Profiling `apps/oxidize-cli/examples/bench_replicator.rs` identified three allocation and inner-loop bottlenecks in `crates/01_pure/pure_math/src/pure_math/analysis/evolutionary/`:

- Inherent `ReplicatorDynamics::derivative` forwarded to `OdeSystem::derivative`, which allocates a fresh `DVector::zeros(x.len())` on every call; callers lacked an inherent zero-allocation `derivative_in_place` entry point.
- `MatrixPayoff::fitness` routed every small square payoff evaluation through `DenseMatrix::mul_to`, while `OdeSystem::derivative_in_place` performed separate `DVector::dot` and iterator passes instead of direct contiguous slice loops.
- `ReplicatorDynamics::integrate_checked_steps` cloned `current_x` (`DVector<f64>`) on every RK4 step, producing `steps + 1` heap allocations per trajectory.

## Decision

1. **Small-Matrix Slice Kernel (`strategies.rs`)**:
   - Assert conformable `x` and `out` lengths in `MatrixPayoff::fitness` and handle `n == 0` without panicking.
   - For square matrices with `n <= 64`, evaluate $\mathbf{f}(\mathbf{x}) = \mathbf{A}\mathbf{x}$ directly over the contiguous row-major `self.payoff_matrix.as_slice().chunks_exact(n)` and `x.as_slice()` slices into `out.as_mut_slice()`, falling back to `self.payoff_matrix.mul_to(x, out)` for `n > 64`.
2. **Inherent In-Place Derivative & Slice Replicator Pass (`replicator.rs`)**:
   - Add inherent `ReplicatorDynamics::derivative_in_place(&self, x: &DVector<f64>, out: &mut DVector<f64>)` while keeping `ReplicatorDynamics::derivative` unchanged.
   - Rewrite `OdeSystem::derivative_in_place` to assert equal lengths and accumulate mean fitness and excess-fitness scaling directly on `x.as_slice()` and `out.as_mut_slice()`.
3. **Flat-Buffer Trajectory Simulation (`replicator.rs`, `bench_replicator.rs`)**:
   - Add `ReplicatorDynamics::simulate_flat_with_strategy` returning `(Vec<f64>, Vec<f64>)` (timestamps and flat row-major state buffer of checked length `(steps + 1) * n`), sharing `clamped_step_count` and `renormalize_simplex` helpers with `simulate_with_strategy`.
   - Split replicator unit tests into sibling `replicator_tests.rs` to stay well under the 500-line file ceiling and update `bench_replicator.rs` to exercise `derivative_in_place` and `simulate_flat_with_strategy`.

## Consequences

- **Positive**: Eliminates per-call derivative allocations and per-step trajectory clones while preserving bit-for-bit numerical parity, simplex renormalization, step capping (`200_000`), and all existing `Certified` public signatures.
- **API Baseline**: Adds four backwards-compatible public methods (`MatrixPayoff::try_fitness`, `ReplicatorDynamics::derivative_in_place`, `ReplicatorDynamics::simulate_flat_with_strategy`, and `ReplicatorDynamics::try_simulate_flat_with_strategy`), reflected in `apps/unified_verification/api_baseline/pure_math.json`.
