# ADR: Harden DenseMatrix Norms, Matrix Exponential, and Direct Linear Solvers

## Status

Accepted (2027-01-01)

## Context

Four numerical reliability defects were identified in `crates/00_foundation/math_scalars`:

1. `DenseMatrix::norm_squared` was implemented on `Ring` as $\sum_{i,j} A_{ij}^2$ returning `T`, so complex matrices with orthogonal real and imaginary components produced wrong (even zero) squared norms, diverging from `DenseVector::norm_squared` on `ComplexField`.
2. `DenseMatrix::norm` accumulated unscaled `v.norm_sqr()`, overflowing above $\approx 1.34 \times 10^{154}$ in `f64` and $\approx 1.84 \times 10^{19}$ in `f32` and underflowing tiny entries.
3. `DenseMatrix::try_exp` returned `Ok(all-NaN)` on non-finite inputs and capped scaling-and-squaring at `s < 60`, causing divergence to `Inf` or `NaN` when $\|A\|_F > 2.88 \times 10^{17}$ without returning an error.
4. `DenseMatrix::solve_linear`, `DenseMatrix::try_inverse`, and `StaticMat::try_inverse` used a hardcoded absolute `1e-15` pivot cutoff and skipped input/output finiteness validation, rejecting well-conditioned micro-scale matrices (such as $10^{-16} I_2$), missing singular `f32` matrices, and returning non-finite outputs on overflow or non-finite right-hand sides.

## Decision

1. **Complex-safe and scale-invariant Frobenius norms (`dense/matrix.rs`)**:
   - Move `DenseMatrix::norm_squared` into `impl<T: ComplexField + Copy>` returning `T::Real` via `v.norm_sqr()`, matching `DenseVector::norm_squared`.
   - Update `DenseMatrix::norm` to check `NaN` and infinite entries explicitly and scale entries by the maximum `v.modulus()` before squaring, matching `Vec3::norm`.
   - Extract `Index`/`IndexMut` impls into private `dense/matrix_index.rs` to stay within the 500-line file ceiling.
2. **Hardened scaling-and-squaring in `DenseMatrix::try_exp` (`dense/solve.rs`)**:
   - Reject any non-finite entry at entry with `Err(LinalgError::InvalidInput)` while preserving `Ok(zeros(0, 0))` for `0x0` matrices.
   - Remove the `s < 60` cap and iteratively halve `scaled` and `scaled_norm` with `T::from_real(T::Real::HALF)` until `scaled_norm <= 0.25` (with a stall guard at zero).
   - Validate finiteness of `sum` after the degree-18 Taylor series and after every squaring step, returning `Err(LinalgError::NonConvergence)` on overflow.
3. **Scale-relative pivoting and finiteness validation (`dense/solve.rs`, `geometry/static_array.rs`)**:
   - Reject non-finite inputs, empty matrices, and all-zero matrices with `None` in `DenseMatrix::solve_linear`, `DenseMatrix::try_inverse`, and `StaticMat::try_inverse`.
   - Scale working matrices by maximum entry magnitude before partial pivoting (and scale `rhs` in `solve_linear`), replace the hardcoded `1e-15` threshold with `T::from_usize(n).rel_tol()` (`DEFAULT_TOL_SCALE * EPSILON * n`), rescale outputs, and return `None` if any output entry is non-finite.
   - Preserve zero-allocation stack storage in `StaticMat::try_inverse` for `#![no_std]` targets, and move trailing trait impls into private `geometry/static_array_ops.rs` to stay within the 500-line ceiling.

## Consequences

- `DenseMatrix::norm_squared` now requires `ComplexField` and returns `T::Real` (identical to `T` for `f32`/`f64`; API baseline updated accordingly).
- Frobenius norms, matrix exponentials, and direct linear solvers are scale-invariant across `f32`/`f64` micro/macro regimes, complex-safe, `#![no_std]`-compatible, and fail-closed on non-finite inputs or overflowing outputs.
