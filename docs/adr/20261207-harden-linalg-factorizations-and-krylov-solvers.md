# ADR 20261207: Harden Linear Algebra Factorizations and Krylov Solvers

## Status

Accepted

## Context

Numerical stress testing across [`engine_linalg`](../../crates/02_engines/engine_linalg/README.md), [`pure_math::statistics::copula`](../../crates/01_pure/pure_math/src/pure_math/statistics/copula/core.rs), and [`oxidize_wasm`](../../crates/04_bindings/oxidize_wasm/README.md) against the [canonical `engine_linalg` mathematical specification](../../docs/math_specs/engine_linalg.md) surfaced four classes of conditioning, breakdown, and workspace-capacity defects on rank-deficient, wide, and multi-scale inputs:

1. **Unscaled SVD Sweeps, Premature Nullspace Orthogonalization & Wide Workspace Under-Sizing**:
   - [`svd_jacobi.rs`](../../crates/02_engines/engine_linalg/src/svd_jacobi.rs) called `fill_orthogonal_zero_col` against `0..j` before populating later active singular columns `k > j` (producing non-orthogonal left factors such as `U = [[1, 1], [0, 0]]` on `[[0, 1], [0, 0]]`) and omitted max-norm input equilibration.
   - [`svd_bidiag.rs`](../../crates/02_engines/engine_linalg/src/svd_bidiag.rs) and [`tikhonov.rs`](../../crates/02_engines/engine_linalg/src/tikhonov.rs) squared unscaled entries (`1e160_f64`, `1e-165_f64`, `1e20_f32`, `1e-23_f32`), causing overflow or premature underflow.
   - Wide (`m < n`) workspace formulas under-counted actual buffer carvings (`svd_jacobi_workspace_len(9, 10)` returned `351` vs `432`; `svd_bidiagonal_workspace_len(9, 10)` returned `378` vs `459`), while [`oxidize_wasm/src/linalg.rs`](../../crates/04_bindings/oxidize_wasm/src/linalg.rs) evaluated scratch capacity only at square `(max_dim, max_dim)` instead of wide `(max_dim - 1, max_dim)` peaks.
2. **Unchecked GMRES Unhappy Breakdown & Unverified Sparse Residuals**:
   - [`krylov.rs`](../../crates/02_engines/engine_linalg/src/krylov.rs) checked only exact `diag == 0.0` in `update_gmres_x` and trusted Givens-rotated `|g[j + 1]| <= stop` without recomputing `||b - A x||_2`, dividing by $O(\varepsilon)$ Hessenberg diagonal roundoff on rank-deficient inconsistent systems (`1e17` solution blowups with `residual_norm: 0.0`).
3. **Unpivoted PSD Cholesky Off-Diagonal Covariance Erasure**:
   - [`cholesky.rs`](../../crates/02_engines/engine_linalg/src/cholesky.rs) (`cholesky_semidefinite`) and [`psd_cholesky.rs`](../../crates/01_pure/pure_math/src/pure_math/statistics/copula/psd_cholesky.rs) (`factor_psd_cholesky_in_workspace`) snapped intermediate diagonals `<= 1e-12` to zero without pivoting larger trailing Schur complement diagonals, skipping sub-columns and erasing off-diagonal covariances.
4. **Global LU Pivot Cutoffs, Unscaled Normal Systems & Diagonal-Only QR Rank**:
   - [`lu.rs`](../../crates/02_engines/engine_linalg/src/lu.rs) rejected valid multi-scale pivots via a global `n * eps * max_abs` floor, while [`tikhonov.rs`](../../crates/02_engines/engine_linalg/src/tikhonov.rs) (`solve_damped_normal`) passed unscaled multi-scale normal equations directly to partial-pivoted LU.
   - [`qr.rs`](../../crates/02_engines/engine_linalg/src/qr.rs) carved `qt_b` and `z_work` before `qr_factor_pivoted` reborrowed `n` column-norm scalars and estimated rank solely from `|R_{ii}|`, missing exponential inverse growth on Kahan matrices and skipping SVD fallback in [`svd_ops.rs`](../../crates/02_engines/engine_linalg/src/svd_ops.rs) (`qr_or_svd_solve`).

## Decision

1. **Equilibrated SVD, Active-First Two-Pass MGS Nullspace Completion & Exact Wide Capacities**:
   - Scale non-zero inputs by `max |A_{ij}|` in `svd_jacobi_tall` and `svd_bidiagonal_tall`, rescale singular values on exit, and return zero singular values with thin identity factors on zero matrices.
   - Normalize active columns and sort singular triplets via `sort_thin_svd` before completing trailing zero modes via two-pass Modified Gram-Schmidt in `svd_jacobi_tall`.
   - Extract `svd_bidiag/qr_sweep.rs` with locally equilibrated Wilkinson shift bulge initialization and normalize `sigma / max(sigma, lambda)` filter ratios in `tikhonov_solve`.
   - Update wide (`m < n`) formulas to `3*m*n + 2*m*m` (`svd_jacobi_workspace_len`) and `3*m*n + 2*m*m + 3*m` (`svd_bidiagonal_workspace_len`), and include `(max_dim - 1, max_dim)` peaks in `oxidize_wasm::linalg::required_linalg_scratch`.
2. **Scale-Relative GMRES Breakdown Guards & True CSR Residual Verification**:
   - Guard SpMV cancellation noise in `arnoldi_mgs_step`, reject rank-deficient upper-triangular Hessenberg diagonals relative to `max |R_{ii}|` in `update_gmres_x`, and always recompute `||b - A x||_2` in `gmres_solve`—converging on verified nonsingular prefix updates for consistent singular systems and returning `Err(LinalgError::SingularMatrix)` on inconsistent breakdowns.
3. **Complete-Pivoted PSD Cholesky with Row-Echelon Householder Recovery**:
   - Factor PSD matrices via complete diagonal pivoting on the Schur complement followed by right orthogonal row-echelon Householder triangularization in existing workspace slices across both `engine_linalg::cholesky::cholesky_semidefinite` and `pure_math::statistics::copula` so $L$ is lower-triangular with $L_{ii} \ge 0$, zero sub-columns wherever $L_{ii} = 0$, and $L L^T = A$.
4. **Componentwise LU Noise Floors, Equilibrated Damped Normal Solves & Incremental QR Rank**:
   - Bound `lu_factor_in_place` pivot cutoffs by componentwise elimination noise $n \cdot \text{DEFAULT\_TOL\_SCALE} \cdot \varepsilon \sum_{p < k} |L_{ip}| |U_{pk}|$ and symmetrically equilibrate damped normal equations in `solve_damped_normal` within `2 * n * n` scratch scalars.
   - Extract `qr/rank.rs` (`qr::rank`) for incremental smallest-singular-value condition bounds in `col_norms`, and carve `qt_b` and `z_work` after `qr_factor_pivoted` reborrows in `qr_solve_least_squares` so `qr_or_svd_solve` falls back to truncated SVD on Kahan rank-deficient systems.

## Consequences

- **Positive**: Restores orthogonal SVD factors, scale-invariant singular values across `f32`/`f64` exponent ranges, exact wide scratch budgets, verified sparse GMRES residuals without `1e17` breakdown blowups, covariance-preserving lower-triangular PSD Cholesky factors, multi-scale LU/Marquardt accuracy, and conditioned rank-revealing QR/SVD fallback.
- **Neutral**: Preserves `#![no_std]`, zero dynamic heap allocations under `VerifiedAllocator`, and all public API signatures in `apps/unified_verification/api_baseline.json`.
