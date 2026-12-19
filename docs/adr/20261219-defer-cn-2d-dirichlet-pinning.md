# ADR: Defer 2D Dirichlet Boundary Pinning After RHS Assembly in Crank-Nicolson

## Status

Accepted (2026-12-19)

## Context

`CrankNicolsonStepper::step_2d` in `crates/02_engines/engine_pde/src/crank_nicolson.rs` mutated `u[idx] = val` on Dirichlet boundary cells inside the row-major RHS assembly loop while interior cells still sampled `u` via `bc.sample_2d`. Consequently, interior cells adjacent to the top and left boundaries read the newly pinned Dirichlet value `val`, whereas interior cells adjacent to the bottom and right boundaries read the original unpinned input `u`. Unlike `CrankNicolsonStepper::step_1d`, which keeps `u` read-only during RHS construction, this in-place mutation broke rotational and reflection symmetry whenever initial boundary values differed from `val`.

## Decision

1. **Keep 2D RHS assembly read-only for `u`**:
   - Remove the `u[idx] = val` write from the row-major RHS assembly loop in `CrankNicolsonStepper::step_2d`, writing only `b[idx] = val` on Dirichlet boundary cells so every interior cell samples the unmodified input state `u`.
2. **Pin Dirichlet boundaries after RHS assembly and before CG setup**:
   - Add a private `#[verified_engine::verified]` helper `pin_dirichlet_boundary_2d` in `crates/02_engines/engine_pde/src/crank_nicolson.rs` that pins perimeter cells of `&mut u[..cells]` to `val` in `O(width + height)` time with zero heap allocations, leaving any trailing slice elements beyond `width * height` untouched.
   - Invoke `pin_dirichlet_boundary_2d` after the RHS assembly loop and before `apply_cn_lhs_2d` when `bc` is `BoundaryCondition::Dirichlet(val)` so initial boundary residuals remain zero and `run_cg_loop` stays on the symmetric interior subspace.

## Consequences

- `CrankNicolsonStepper::step_2d` preserves exact rotational and reflection symmetry under Dirichlet boundary conditions, matching `step_1d` semantics.
- `2x2` Dirichlet grids and `diffusivity == 0.0` steps converge in zero CG iterations with boundaries pinned to `val`, interior cells unchanged (for `diffusivity == 0.0`), and trailing slice elements untouched.
- Non-Dirichlet boundary conditions (`Periodic`, `Neumann`, `SymmetricNeumann`), `#![no_std]` support, zero-allocation execution, `scratch_len_2d`, and `semver_lock` public API signatures remain unchanged.
