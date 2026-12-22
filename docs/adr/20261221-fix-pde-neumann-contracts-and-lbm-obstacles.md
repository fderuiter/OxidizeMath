# ADR: Fix Neumann Contracts in Multigrid/FVM and Obstacle Outputs in LBM

## Status

Accepted (2026-12-21)

## Context

Three localized boundary and obstacle contract defects were identified in `engine_pde` (`crates/02_engines/engine_pde/`):

1. **`MultigridPoissonSolver` (`src/multigrid.rs`)**: `init_fine_system` applied unweighted `project_zero_mean(b0)` for all singular boundaries. Because node-centered `GridBoundary::SymmetricNeumann` uses mirrored boundary stencils whose discrete Laplacian left nullspace is weighted by 2D trapezoidal weights, unweighted projection broke solvability compatibility on compatible inputs (such as $\cos(2\pi x)\cos(2\pi y)$) and caused `PdeError::ConvergenceFailed`.
2. **`FvmConservationStepper` (`src/fvm.rs`)**: `eval_rhs_1d`, `sweep_x_faces_2d`, and `sweep_y_faces_2d` evaluated nonzero Rusanov fluxes across outer domain faces under `GridBoundary::Neumann` and `GridBoundary::SymmetricNeumann`, violating documented discrete mass conservation.
3. **`D2Q9BgkStepper` (`src/lbm.rs`)**: `step_soa` zeroed `ux_out[idx]` and `uy_out[idx]` on obstacle cells without writing `rho_out[idx]` or checking `drag.is_finite() && lift.is_finite()` before returning `LbmStepReport`. In addition, `init_equilibrium` did not validate finiteness of `rho0`, `ux0`, and `uy0`, and both `init_equilibrium` and `step_in_place` used unchecked `9 * cells` instead of `cells.checked_mul(9)`.

## Decision

1. **Trapezoidal RHS projection in `multigrid.rs`**:
   - Select `CgWeighting::Trapezoidal2D { width, height }` for `GridBoundary::SymmetricNeumann` and `CgWeighting::Uniform` for other singular boundaries (mirroring `solve_cg_2d` in `src/poisson.rs`), and call `project_weighted_zero_mean` on fine `b0` in `init_fine_system` and on restricted coarse `b_c` in `smooth_and_restrict` to prevent coarse-level roundoff drift.
2. **Strict zero-flux outer Neumann walls in `fvm.rs`**:
   - Skip outer boundary faces (`face == 0` and `face == len`) for `GridBoundary::Neumann | GridBoundary::SymmetricNeumann` in `eval_rhs_1d`, `sweep_x_faces_2d`, and `sweep_y_faces_2d`, while retaining clamped ghost sampling in `sample_1d_cell` and `sample_2d_cell` for interior-face MUSCL slope reconstruction.
3. **Deterministic obstacle density and checked validation in `lbm.rs`**:
   - Write `rho_out[idx] = 0.0` alongside `ux_out[idx] = 0.0` and `uy_out[idx] = 0.0` on obstacle cells in `step_soa`, and include `drag.is_finite() && lift.is_finite()` in `LbmStepReport::all_finite`.
   - Validate finiteness of `rho0`, `ux0`, and `uy0` in `init_equilibrium` (returning `PdeError::InvalidParameter`) and use `cells.checked_mul(9)` in `init_equilibrium`, `step_in_place`, and `validate_lbm_buffers`.
4. **Regression verification**:
   - Preserve all public signatures, scratch bounds, `#![no_std]` compatibility, file-length limits, and zero-heap-allocation guarantees, and add `VerifiedEngine::run_verified` regression tests in `tests/multigrid_fvm_fem_lbm_verification.rs`.

## Consequences

- `MultigridPoissonSolver` achieves mesh-independent $O(N)$ second-order convergence on `GridBoundary::SymmetricNeumann` grids.
- `FvmConservationStepper` strictly conserves discrete mass under `Neumann` and `SymmetricNeumann` boundaries in 1D and 2D while remaining TVD.
- `D2Q9BgkStepper` deterministically zeroes obstacle densities, reports non-finite hydrodynamic forces, rejects non-finite equilibrium parameters, and avoids unchecked buffer-size multiplication overflow.
