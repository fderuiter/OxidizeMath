# ADR 20261212: Scrub QZ Reordering Diagonals, Scale Sylvester LU Tolerance, and Fix Partial-Zero 2x2 Extraction

## Status

Accepted (2026-12-12)

## Context

In `engine_linalg`, the `#![no_std]` generalized real Schur (`QZ`) reordering and eigenvalue extraction routines exhibited three numerical defects:

1. **Infinite-eigenvalue corruption across QZ block swaps**: Orthogonal updates in `swap_1x1_1x1` and `cleanup_swapped_t_blocks` (`crates/02_engines/engine_linalg/src/qz_reorder.rs`) zeroed only subdiagonals, leaving $O(\varepsilon \|T\|)$ roundoff on relocated zero diagonals of `T`. Because `extract_qz_eigenvalues` (`crates/02_engines/engine_linalg/src/qz.rs`) read `T[i, i]` without relative scrubbing and `GeneralizedEigenvalue::modulus` checks `beta.abs() == T::ZERO`, infinite eigenvalues were misclassified as large finite values, and `-0.0` on `T[i, i]` could propagate into `beta`.
2. **Scale-dependent Sylvester LU failure on 2x2 swaps**: `swap_adjacent_qz_blocks` passed an unscaled absolute tolerance `T::EPSILON * 1e-2` to `lu_factor_in_place`, causing well-separated small-scale 2x2 block swaps (such as `1e-20` in `f64` or `1e-10` in `f32`) to fail with `LinalgError::SingularMatrix`.
3. **Partial-zero 2x2 block misclassification**: `extract_2x2_qz_eigenvalues` returned two infinite eigenvalues whenever either `t11` or `t22` was negligible, discarding the finite root of the linear characteristic polynomial when only one diagonal is zero or when `t11 = t22 = 0` with `s21 * t12 != 0`.

## Decision

1. **Relative `T`-Diagonal Scrubbing and `-0.0` Normalization**:
   - Add `scrub_t_diag_range` in `crates/02_engines/engine_linalg/src/qz_reorder.rs` to zero diagonals with `|T[i, i]| <= floor_t` (normalizing `-0.0` to `+0.0`).
   - Pass `floor_t = max_abs(t_mat) * T::EPSILON` from `qz_reorder_by` into `swap_adjacent_qz_blocks`, `swap_1x1_1x1`, and `cleanup_swapped_t_blocks`, and scrub `0..n` before final eigenvalue extraction.
   - Compute `t_floor = max_abs(t_mat) * T::EPSILON` in `extract_qz_eigenvalues` so 1x1 diagonals within `t_floor` emit exact `beta = +0.0`.
2. **Scale-Invariant Sylvester Pivot Tolerance**:
   - Compute `sys_norm` as the maximum absolute entry of the generalized Sylvester matrix in `swap_adjacent_qz_blocks` and pass `tol = sys_norm * T::EPSILON * T::from_f64(1e-2)` to `lu_factor_in_place` (which continues to reject `sys_norm == 0` or subnormal underflow via `best_val == T::ZERO`).
3. **Partial-Zero 2x2 Eigenvalue Extraction**:
   - Add private helper `extract_singular_2x2_qz` in `crates/02_engines/engine_linalg/src/qz.rs` to evaluate the scaled linear characteristic polynomial when `t11` or `t22` is within `t_tol = (scale_t * T::EPSILON).max(t_floor)`, returning one finite eigenvalue (`beta >= 0`) and one infinite eigenvalue when `beta_s` is non-negligible, or two infinite eigenvalues otherwise.

## Consequences

- Public APIs, `api_baseline`, `#![no_std]` compatibility, `alloc`-optional builds, and zero-allocation workspace requirements are preserved.
- Infinite eigenvalues remain exact across repeated QZ block swaps, 2x2 block swaps are scale-invariant across `f32` and `f64`, and partial-zero 2x2 blocks extract accurate finite and infinite roots.
