# ADR: Dynamic Even Exponent Rescaling in `CompensatedDot::push_rescaled`

## Status

Accepted (2026-12-30)

## Context

`CompensatedDot::push_rescaled` in `crates/00_foundation/math_scalars/src/accumulators.rs` previously rescaled `self.sum` and `self.comp` by a hardcoded `ldexp(-256)` shift whenever `self.sum.ilogb_exp()` exceeded `half_max` (`(T::MAX_VALUE.ilogb_exp() / 2) - 16`). For `f32`, `half_max` equals `47`, so shifting exponents in `48..=105` by `-256` dropped them below the smallest `f32` subnormal ($2^{-149}$) and silently flushed `self.sum` and `self.comp` to `0.0`. Downstream generic `f32` callers in `engine_linalg` (`norm_frobenius::<f32>`, `CsrMatrixView::<f32>::spmv`, and `cg_solve::<f32>`) could therefore silently return `0.0` or terminate at iteration `0` on finite mixed-scale inputs.

## Decision

1. **Dynamic even shift in `CompensatedDot::push_rescaled`**:
   - When `self.sum != T::ZERO`, compute `let sum_exp = self.sum.ilogb_exp();`.
   - When `sum_exp > half_max`, compute `let shift = sum_exp & !1;` and guard `if shift > 0` before calling `ldexp(-shift)` on `self.sum` and `self.comp` and adding `shift` to `self.scale_exp`.
   - This mirrors the existing underflow lift `let lift = -(s_exp & !1);`, keeps `self.scale_exp` even, and re-centers `|self.sum|` in $[1.0, 4.0)$ for `f32`, `f64`, and any `#![no_std]` `RealField` type.
2. **Zero-allocation `f32` regression coverage**:
   - Add `VerifiedEngine::run_verified` `f32` tests in `math_scalars` (`tests_accumulators.rs`) covering mixed small/normal inputs, negative sums, near-overflow (`1e25_f32`), near-underflow (`1e-25_f32`), `sqrt_nonneg`, `is_positive`, `ratio`, and `f64` parity.
   - Add `VerifiedEngine::run_verified` `f32` tests in `engine_linalg` (`tests.rs` / `tests/f32_rescaling.rs`) covering `norm_frobenius::<f32>`, `CsrMatrixView::<f32>::spmv`, and `cg_solve::<f32>`.
3. **Preserve `#![no_std]` compatibility and public APIs**:
   - Keep all public signatures and API baselines unchanged.

## Consequences

- Eliminates silent zero-underflow for `CompensatedDot<f32>` and all generic `f32` linear algebra callers while preserving `f64` accuracy and single-step re-centering for high-exponent `f64` sums.
- Maintains `#![no_std]`, zero-heap-allocation, 500-line file, and 60-line function invariants with zero public API churn.
