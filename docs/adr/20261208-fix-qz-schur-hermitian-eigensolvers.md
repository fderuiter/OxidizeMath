# ADR 20261208: Fix QZ, Francis Schur, and Hermitian Jacobi Eigensolver Algebra, Scaling, and Validation

## Status

Accepted

## Context

Numerical analysis of the `#![no_std]` eigensolvers in [`engine_linalg`](../../crates/02_engines/engine_linalg/README.md) identified four classes of defects affecting generalized Schur (`QZ`), real Francis Schur, and complex Hermitian Jacobi factorizations:

1. **Missing $S T^{-1}$ Coupling Term in $2 \times 2$ QZ Kernels**:
   - [`qz.rs`](../../crates/02_engines/engine_linalg/src/qz.rs) (`extract_2x2_qz_eigenvalues`) and [`qz_steps.rs`](../../crates/02_engines/engine_linalg/src/qz_steps.rs) (`split_real_2x2_qz` and `double_shift_bulge`) computed $a_{22} = s_{22} / t_{22}$ instead of $(s_{22} - a_{21} t_{12}) / t_{22}$, corrupting eigenvalues, $2 \times 2$ splitting, and bulge initialization whenever $t_{12} \ne 0$.
2. **Scale-Dependent Thresholds and Missing Slice Validation in QZ**:
   - `GeneralizedEigenvalue::modulus`, `GeneralizedEigenvalue::is_stable`, `extract_2x2_qz_eigenvalues`, and [`qz_reorder.rs`](../../crates/02_engines/engine_linalg/src/qz_reorder.rs) (`swap_1x1_1x1`) compared raw denominators or quadratic products against absolute or dimensionally inconsistent tolerances, misclassifying valid small-scale finite eigenvalues and skipping $1 \times 1$ swaps near $10^{-17}$.
   - `extract_qz_eigenvalues` used unchecked `n * n`, and `qz_reorder_by` omitted `q_orth`/`z_orth` length checks and finiteness validation.
3. **Zero-Centered Exceptional Shifts and Unscaled Quadratics in Francis Schur & QZ**:
   - [`schur_francis.rs`](../../crates/02_engines/engine_linalg/src/schur_francis.rs) (`francis_shifts`) and [`qz_steps.rs`](../../crates/02_engines/engine_linalg/src/qz_steps.rs) (`double_shift_bulge`) centered exceptional shifts near zero rather than the bottom-right diagonal entry, stalling on heavily shifted cyclic matrices such as $P_4 + 10^8 I$.
   - Unscaled quadratic expressions in `split_real_2x2_block`, `francis_double_shift_step`, and `extract_quasi_triangular_eigenvalues` overflowed or underflowed on extreme-norm matrices ($10^{\pm 200}$).
4. **Unscaled Hermitian Jacobi Symmetrization and Sweeps**:
   - [`eigen_hermitian.rs`](../../crates/02_engines/engine_linalg/src/eigen_hermitian.rs) computed `T::HALF * (upper.re + lower.re)` and ran unscaled Jacobi rotations, overflowing `tau` and intermediate sums to `NaN` on near-`f64::MAX` Hermitian inputs.

## Decision

1. **Exact Scaled $2 \times 2$ QZ Algebra**:
   - Restore `a22 = (s22 - a21 * t12) / t22` across `extract_2x2_qz_eigenvalues`, `split_real_2x2_qz`, and `double_shift_bulge`.
   - Normalize local $S$ and $T$ blocks by their max-abs norms before forming $S T^{-1}$, scaled discriminants, and `beta = scale_t * (|t11s|.sqrt() * |t22s|.sqrt())`, checking `t11`/`t22` against `scale_t * T::EPSILON`.
2. **Scale-Invariant QZ Thresholds & Complete Input Validation**:
   - Update `GeneralizedEigenvalue::modulus` to return `None` only when `beta == 0` or `|alpha| / |beta|` is non-finite, and update `is_stable` to reject `|beta| == 0`.
   - Normalize `swap_1x1_1x1` by local $S$/$T$ block norms with a dimensionally consistent threshold, use `n.checked_mul(n)` in `extract_qz_eigenvalues`, and validate `q_orth`/`z_orth` lengths and finiteness in `qz_reorder_by`.
3. **Diagonal-Centered Exceptional Shifts & Scaled Francis/QZ Bulges**:
   - Center exceptional shifts around `h[m, m]` in `francis_shifts` and `s[m, m] / t[m, m]` (with `|t[m - 1, m - 1]|` scaling) in `double_shift_bulge` using standard LAPACK offsets, and evaluate double-shift bulge vectors in shifted-difference scaled form.
   - Normalize $2 \times 2$ Schur blocks by max-abs in `split_real_2x2_block` and `extract_quasi_triangular_eigenvalues`.
4. **Workspace Scaling in Hermitian Jacobi**:
   - Symmetrize via `T::HALF * upper.re + T::HALF * lower.re` and `T::HALF * upper.im - T::HALF * lower.im` using componentwise max-abs `scale`, scale `work` by `scale` when `scale > 0`, run sweeps with `tol = T::DEFAULT_TOL_SCALE * T::EPSILON`, and rescale final diagonal eigenvalues by `scale`.

## Consequences

- **Positive**: Restores accurate $2 \times 2$ QZ eigenvalues and factorizations with $t_{12} \ne 0$, reliable convergence on shifted cyclic and extreme-norm Schur/QZ/Hermitian matrices, scale-invariant QZ stability and $1 \times 1$ block swaps, and full input validation in `qz_reorder_by`.
- **Neutral**: Preserves `#![no_std]`, zero dynamic heap allocations, ascending Hermitian eigenvalue ordering, workspace capacity formulas, and all public API signatures.
