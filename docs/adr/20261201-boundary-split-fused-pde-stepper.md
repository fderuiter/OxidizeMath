# Boundary-Split Interior Loops and Fallible Stepping in `FusedStencilStepper`

## Status

Accepted

## Context

`FusedStencilStepper` in `crates/02_engines/engine_pde/src/fused_stepper.rs` previously evaluated every cell of 1D, 2D, and 3D coupled Neumann reaction-diffusion grids inside a single loop that performed per-cell index clamping and per-species `gather_state` slice bounds checks. Those 8 to 22 branches per cell prevented LLVM from auto-vectorizing the interior stencil sweeps, causing `bench_morphogenesis` to run slower than unfused two-pass Euler stepping and prompting a private `N == 2` bypass (`fd2d/fused_pair.rs`) in `domain_biology`.

Additionally, `FiniteDifference1D` reconstructed `FusedStencilStepper::new(self.dx)` on every call to `step_fused`, repeating reciprocal divisions on each time step.

## Decision

1. **Fallible coupled Neumann entrypoints**: Add `try_step_1d_coupled_neumann`, `try_step_2d_coupled_neumann`, and `try_step_3d_coupled_neumann` returning `Result<(), PdeError>` on `FusedStencilStepper`, validating grid dimension products with `checked_mul` (`PdeError::InvalidGridDimension`) and trimming `src`/`dst` slice lengths once up front (`PdeError::BufferTooSmall`). Existing infallible `step_*_coupled_neumann` signatures remain unchanged and delegate to their fallible counterparts.
2. **Modular boundary-split kernels**: Split `fused_stepper` into focused submodules (`step_1d.rs`, `step_2d.rs`, `step_3d.rs`) in 100% safe `#![no_std]` Rust with zero `unsafe`, zero `unwrap`, and zero `alloc` dependencies:
   - **1D**: Peel `i = 0`, sweep branch-free exact sub-slices over `1..n - 1`, and peel `i = n - 1`.
   - **2D**: Clamp row offsets `(up, mid, down)` once per row `y`, peel `x = 0`, sweep branch-free exact sub-slices over `1..width - 1`, and peel `x = width - 1`.
   - **3D**: Clamp slab offsets `(zm, mid, zp)` once per `z` and row offsets `(ym, mid, yp)` once per `y`, peel `x = 0`, sweep branch-free exact sub-slices over `1..width - 1`, and peel `x = width - 1`.
3. **Consolidate `domain_biology` callers**: Delete the private `N == 2` bypass `crates/03_domains/domain_biology/src/biology/diffusion/fd2d/fused_pair.rs` so `FiniteDifference2D::step_fused` routes directly through `engine_pde`, and cache `FusedStencilStepper` inside `FiniteDifference1D` to reuse precomputed spatial reciprocals across steps.

## Consequences

- LLVM emits packed `f64` SIMD instructions for 1D, 2D, and 3D interior loops in `-C opt-level=3` builds, improving `bench_morphogenesis` throughput by more than 2x while beating unfused Euler with zero heap allocations.
- 1D, 2D, and 3D trajectories match the previous clamped-index evaluation to `0.0` maximum absolute difference across degenerate (`0`, `1`, `2`) and interior sinusoidal grids.
- All callers (`oxidize-cli`, `domain_biology`, `math_explorer_gui` 3D Volumetric Field Studio, and `oxidize_wasm`) inherit branch-free interior loops without caller API breakage.
