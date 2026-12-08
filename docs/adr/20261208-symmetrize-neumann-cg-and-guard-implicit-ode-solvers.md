# ADR 20261208: Symmetrize Neumann CG and Guard Implicit ODE Solvers

## Status

Accepted

## Context

Numerical verification of [`engine_diffeq`](../../crates/02_engines/engine_diffeq/README.md) and [`engine_pde`](../../crates/02_engines/engine_pde/README.md) surfaced three numerical stability and workspace sizing defects:

1. **Non-Finite Implicit ODE Newton False Convergence**:
   - In [`ode_implicit.rs`](../../crates/02_engines/engine_diffeq/src/ode_implicit.rs) and [`gl4.rs`](../../crates/02_engines/engine_diffeq/src/gl4.rs), `inf_norm` maps `NaN`/`Inf` entries to `T::INFINITY`. Comparing `inf_norm(res) <= tol * scale` and `inf_norm(delta) <= tol * scale` evaluated `T::INFINITY <= T::INFINITY` as `true`, returning `Ok` on diverged or non-finite states.
2. **Alignment-Unaware `f32` Workspace Sizing on 64-Bit Targets**:
   - Hardcoded scalar counts in `Sdirk2Stepper::scratch_len`, `ImplicitMidpointStepper::scratch_len`, `GaussLegendre4Stepper::scratch_len`, and `stage_buf` omitted `size_of::<usize>()` and `align_of::<usize>()` padding required by `ByteCursor::alloc_slice::<usize>` in [`arena.rs`](../../crates/00_foundation/math_memory/src/arena.rs), causing `f32` solves on 64-bit targets to fail with workspace exhaustion.
3. **Asymmetric `SymmetricNeumann` CG Operators and Masked Residuals**:
   - Node-centered reflection in `GridBoundary::SymmetricNeumann` ([`boundary.rs`](../../crates/00_foundation/math_scalars/src/boundary.rs)) makes the discrete Laplacian asymmetric, causing unweighted zero-mean projection and symmetric CG in [`poisson.rs`](../../crates/02_engines/engine_pde/src/poisson.rs), [`poisson_kernels.rs`](../../crates/02_engines/engine_pde/src/poisson_kernels.rs), and [`crank_nicolson.rs`](../../crates/02_engines/engine_pde/src/crank_nicolson.rs) to stall or mask boundary residuals.

## Decision

1. **Guard Non-Finite Norms in Implicit ODE Newton Loops**:
   - Check `is_finite()` on stage, residual, tolerance threshold, step update, and updated stage norms in `solve_single_stage_newton` (`ode_implicit.rs`) and `solve_gl4_stages` (`gl4.rs`), returning `Err(DiffeqError::ConvergenceFailed { iterations: iter })` immediately without mutating caller `y`.
2. **Compute Alignment-Aware `usize` Pivot Workspace Capacities**:
   - Add `const fn pivot_scratch_scalars<T>(count: usize) -> usize` using `core::mem::size_of` and `core::mem::align_of` to convert `count` `usize` pivots plus worst-case alignment padding into `T` scalar units, and use it across `scratch_len` and `stage_buf` sizing in `ode_implicit.rs` and `gl4.rs`.
3. **Symmetrize `SymmetricNeumann` CG Systems with Trapezoidal Weights**:
   - Apply diagonal trapezoidal weights $W$ (`0.5` per boundary axis, `0.25` at 2D corners, `0.125` at 3D corners, without double-halving on `len == 2`) to `b` and `apply_a` for `BoundaryCondition::SymmetricNeumann` in `poisson.rs` and `crank_nicolson.rs`.
   - Project `b` to $W$-weighted zero mean in singular 2D/3D Poisson solves so $W A u = W b$ is symmetric positive semi-definite with constant nullspace.
   - Compute the true unweighted Euclidean norm $\|W^{-1} \tilde{r}\|_2$ in `poisson_kernels.rs::run_cg_loop` for stopping and `PoissonReport::residual_norm` with zero additional workspace memory.

## Consequences

- **Positive**: Rejects non-finite implicit ODE states deterministically without mutating caller buffers, guarantees exact `scratch_len` sufficiency for both `f32` and `f64` across 32-bit and 64-bit targets, and restores exact SPD/SPSD CG convergence and unmasked residuals for `SymmetricNeumann` 2D/3D Poisson and 2D Crank-Nicolson solves.
- **Neutral**: Preserves `#![no_std]`, zero heap allocations under `VerifiedAllocator`, existing `engine_pde` workspace capacities, all other boundary conditions, and all public API signatures in `apps/unified_verification/api_baseline.json`.
