# 20261208 — Harden `math_scalars` Dense Invariants and Scaled Geometry Operations

## Status

Accepted

## Context

In `crates/00_foundation/math_scalars`:

1. `DenseMatrix` and `DenseVector` relied on `debug_assert!` / `debug_assert_eq!` for indexing, construction, and arithmetic shape guards, and several matrix operators fell back to zero matrices/vectors or silently truncated mismatched slices in release builds. Derived `serde::Deserialize` on `DenseMatrix` bypassed `nrows * ncols == data.len()` validation, and `DenseMatrix::column` did not perform its documented out-of-bounds clamping.
2. `Vec3::norm` squared components without rescaling, causing tiny rotation axes to underflow to zero and large axes to overflow. As a result, `Mat3::from_axis_angle` and `Quat::from_axis_angle` produced singular matrices or non-unit quaternions on degenerate or underflowing axes.
3. `Mat2::try_inverse`, `Mat3::try_inverse`, and `Mat4::try_inverse` checked only `det == T::zero()`, passing `NaN`/`Inf` entries through and failing under extreme matrix scales (`1e±100`).

## Decision

1. **Runtime Dense Invariants (`dense/matrix.rs`, `dense/serde_impl.rs`, `dense/ops.rs`, `dense/vector.rs`)**:
   - Promote shape and bounds checks in `DenseMatrix` (`Index`, `IndexMut`, `from_row_slice`, `from_column_slice`, `column_vec`, `row_vec`, `component_mul`), `dense/ops.rs` (`mul_to`, `Add`, `AddAssign`, `Sub`, `SubAssign`, `Mul`), and `DenseVector` (`dot`, `component_mul`) from `debug_assert!` to runtime `assert!` / `assert_eq!`, removing silent zero-matrix/zero-vector fallbacks.
   - Clamp `c` to `self.ncols - 1` in `DenseMatrix::column` and return an empty `DenseVector` when `self.ncols == 0`.
   - Replace derived `serde::Deserialize` on `DenseMatrix` with a validated implementation in `dense/serde_impl.rs` (gated on `#[cfg(feature = "serde")]`) delegating to `DenseMatrix::try_from_row_vec` so `nrows.checked_mul(ncols) == Some(data.len())` is enforced.
2. **Scaled Geometry Operations (`geometry/vec.rs`, `geometry/mat2.rs`, `geometry/mat3.rs`, `geometry/mat4.rs`, `geometry/quat.rs`)**:
   - Check `NaN` and non-finite components first in `Vec3::norm`, then rescale by `m = max(|x|, |y|, |z|)` before squaring. Guard `Vec3::try_normalize` against non-finite norms and `!(n > eps)`.
   - Update `Mat3::from_axis_angle` and `Quat::from_axis_angle` to call `axis.try_normalize(T::zero())` and return `Self::identity()` on `None`.
   - Update `Mat2`/`Mat3`/`Mat4::try_inverse` to reject non-finite entries and zero matrices up front, scale entries by `scale = max |a_ij|` prior to computing determinants and cofactors, rescale each cofactor product by `scale` cleanly, and return `None` if the determinant, reciprocal, or any output entry is non-finite.

## Consequences

- Invalid shapes, out-of-bounds indices, and malformed `serde` payloads fail fast in both debug and release builds without changing any public API signatures.
- `geometry` remains `#![no_std]` without `alloc`, `dense` remains gated on `alloc`, and all touched source files stay within the 500-line file ceiling and 60-line function ceiling.
