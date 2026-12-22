# ADR: Make BDF and DAE Steps Transactional and Unscale Algebraic Constraint Rows

## Status

Accepted (2026-12-21)

## Context

Five correctness and numerical robustness defects were identified in `engine_diffeq` (`crates/02_engines/engine_diffeq/`):

1. **Non-transactional stepping (`BdfStepper::step_impl`, `DaeSolver::step_impl`)**: Both steppers initialized or rescaled caller-owned `history`, overwrote `self.last_dt`, and applied in-place `nordsieck_predict` before workspace carving and Newton convergence succeeded. Any `BufferTooSmall` or `ConvergenceFailed` error corrupted `history` and solver metadata, causing subsequent retries with smaller step sizes or larger workspaces to fail.
2. **Scaled algebraic rows (`build_dae_matrix`, `eval_dae_residual`)**: Algebraic constraint rows (where row $i$ of mass matrix $M$ is zero) were evaluated as $-\beta \Delta t f_i$ with Jacobian $-\beta \Delta t J_{i,\cdot}$ instead of unscaled $f_i$ and $J_{i,\cdot}$. At small step sizes ($\Delta t = 10^{-6}$), this weakened algebraic constraint enforcement by $(\beta \Delta t)^{-1}$ and caused `f32` LU factorization to trip its $16 \varepsilon$ pivot threshold.
3. **Premature Newton exit and small-$\Delta t$ freeze (`solve_dae_bdf_newton`)**: Returning `Ok(1)` before any Newton update when `res_norm <= threshold` combined with zeroed `z1` from `DaeSolver::try_init_history` to freeze small-$\Delta t$ steps without advancing differential state, while returning solely on `inf_norm(delta) <= threshold` without checking the post-update residual could accept nonlinear algebraic drift.
4. **Row-index differential pinning (`DaeSolver::init_consistent_impl`)**: Setting `mat[i, i] = 1` for non-zero mass rows pinned variables by row index rather than enforcing $M \Delta y = 0$, failing on permuted or coupled mass matrices.

## Decision

1. **Extract shared Nordsieck kernels (`nordsieck.rs`) and make `step_impl` transactional**:
   - Carve all workspace buffers before mutating `history`, `y`, or `self`.
   - Compute `y_pred` and `z1_pred` read-only via `nordsieck_predict_y_z1` (or from `y` and `rhs` when uninitialized).
   - Commit initialization, `nordsieck_rescale`, `nordsieck_predict`, `nordsieck_correct`, order ramp, `self.last_dt`, and `y` via `nordsieck_commit_step` only after Newton returns `Ok`.
2. **Keep algebraic rows unscaled in `dae_kernels.rs`**:
   - Set `res[i] = rhs_val[i]` in `eval_dae_residual` and copy `jac[row..row + d]` directly into `mat` in `build_dae_matrix` whenever `is_algebraic_row(mass, i, d)` holds.
3. **Require one Newton update and post-update residual verification in `solve_dae_bdf_newton`**:
   - Gate the pre-solve `res_norm <= threshold` early return on `iter > 1`.
   - Verify that the post-update residual norm also satisfies `tol * (1 + ||y_curr||_\infty)` before returning `Ok(iter)`.
4. **Use normalized mass rows in `DaeSolver::init_consistent_impl`**:
   - Replace `mat[i, i] = 1` with `mass[row..row + d]` normalized by its row infinity norm so Newton enforces $M \Delta y = 0$ across diagonal, permuted, coupled, and arbitrarily scaled mass matrices.
5. **Preserve API, `#![no_std]`, and zero-allocation invariants**:
   - Keep all public signatures, `scratch_len`, `history_len`, and `#[verified_engine::verified]` bounds unchanged and add `VerifiedAllocator` regression tests.

## Consequences

- Failed steps (`BufferTooSmall` or `ConvergenceFailed`) in `BdfStepper` and `DaeSolver` leave `history`, `y`, and solver state untouched for safe retries.
- Algebraic constraints in `DaeSolver` hold to unscaled Newton tolerance across `f32` and `f64` without small-$\Delta t$ freezes or spurious `f32` singular LU failures.
- `DaeSolver::try_initialize_consistent` and `try_initialize_consistent_with_jacobian` support diagonal, permuted, coupled, and scaled mass matrices with zero heap allocations.
