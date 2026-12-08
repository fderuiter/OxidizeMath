# ADR 20261208: Fix Determinant, Jacobi Symmetry, and Pivot Bounds in `engine_linalg`

## Status

Accepted

## Context

Numerical audits of [`engine_linalg`](../../crates/02_engines/engine_linalg/README.md) identified three local defects in dense determinant evaluation, symmetric Jacobi eigensolving, and factored LU/QR permutation indexing:

1. **Dense LU Determinant Tolerance and Singular Handling**:
   - `lu_determinant_dense` in [`dense_ops.rs`](../../crates/02_engines/engine_linalg/src/dense_ops.rs) passed `T::EPSILON` to `lu_factor_in_place` and propagated `LinalgError::SingularMatrix`. As a result, singular matrices returned an error instead of `Ok(T::ZERO)`, while well-conditioned small-scale matrices with pivots below `T::EPSILON` were falsely rejected as singular.
2. **Unchecked Symmetry and Zero-Sweep Failure in Cyclic Jacobi**:
   - `symmetric_eigen_jacobi` in [`svd_jacobi.rs`](../../crates/02_engines/engine_linalg/src/svd_jacobi.rs) omitted symmetry validation before running cyclic Jacobi rotations and initialized `converged = false`, causing already-diagonal matrices to return `Err(LinalgError::NonConvergence)` when `max_sweeps == 0`.
3. **Unchecked Permutation Indices in Factored LU and QR Solvers**:
   - `lu_solve_factored` and `lu_solve_transpose_factored` in [`lu.rs`](../../crates/02_engines/engine_linalg/src/lu.rs), and `qr_solve_r_pivoted` and `qr_solve_rt_permuted` in [`qr.rs`](../../crates/02_engines/engine_linalg/src/qr.rs), indexed caller slices directly with `pivots[i]` and `col_perm[j]` without bounds validation, risking out-of-bounds panics on invalid caller-supplied permutations.

## Decision

1. **Align `lu_determinant_dense` with `lu_solve`/`lu_inverse` and Return Zero on Singularity**:
   - Pass `T::ZERO` to `lu_factor_in_place` in `lu_determinant_dense` and map `Err(LinalgError::SingularMatrix)` to `Ok(T::ZERO)` while propagating `LinalgError::InvalidInput` and `LinalgError::DimensionMismatch`.
2. **Validate Symmetry and Detect Already-Diagonal Inputs in `symmetric_eigen_jacobi`**:
   - Add `validate_symmetric_and_scale` in [`svd_jacobi.rs`](../../crates/02_engines/engine_linalg/src/svd_jacobi.rs) to compute the entrywise maximum magnitude `scale`, verify $|a_{ij} - a_{ji}| \le \text{DEFAULT\_TOL\_SCALE} \cdot \varepsilon \cdot \max(\text{scale}, 1)$ (returning `Err(LinalgError::InvalidInput)` on asymmetry), and record the maximum upper off-diagonal magnitude `max_off`.
   - Initialize `converged = max_off <= tol` so already-diagonal matrices succeed with `max_sweeps == 0` while non-diagonal matrices continue returning `Err(LinalgError::NonConvergence)`.
3. **Validate Permutation Bounds in Factored Solvers**:
   - Add `#![no_std]` helper `check_permutation_bounds` in [`types.rs`](../../crates/02_engines/engine_linalg/src/types.rs) returning `Err(LinalgError::InvalidInput)` if any index is `>= n`, and invoke it before indexing in `lu_solve_factored`, `lu_solve_transpose_factored`, `qr_solve_r_pivoted`, and `qr_solve_rt_permuted`.

## Consequences

- **Positive**: Singular dense determinants return `Ok(T::ZERO)`, small-scale nonsingular matrices succeed, asymmetric Jacobi inputs are rejected deterministically, diagonal matrices converge with zero sweeps, and invalid caller-supplied permutations return `Err(LinalgError::InvalidInput)` instead of panicking.
- **Neutral**: Preserves `#![no_std]` compatibility, optional `alloc` gating, file/function length limits (`<= 500` lines per file, `<= 60` lines per function), and all existing public API signatures.
