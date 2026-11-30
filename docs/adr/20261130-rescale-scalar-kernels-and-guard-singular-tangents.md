# ADR 20261130: Rescale Scalar Kernels and Guard Singular Tangents

## Status

Accepted

## Context

In Tier 0 [`math_scalars`](../../crates/00_foundation/math_scalars/README.md) and Tier 2 [`engine_linalg`](../../crates/02_engines/engine_linalg/README.md), several foundational scalar kernels exhibited IEEE-754 boundary hazards without violating basic mid-range unit tests:

1. **Subnormal Hypotenuse Double Rounding & Real Kernel Cutoffs**: `hypot_f64` evaluated `libm::scalbn(r + rem / (2.0 * r), exp)` across subnormal operands, rounding to 53-bit normal precision before shifting into subnormal precision and causing 1-ULP double rounding on ~21.20% of uniform subnormal pairs. In addition, `<f64 as RealField>::diff_of_products` used an asymmetric FastTwoSum without operand magnitude ordering and dropped Dekker splitting above `1e145`, `rem_euclid` rounded tiny negative remainders (`r + |rhs|`) up to `|rhs|`, and `ComplexField::powi` accumulated multi-ULP binary-squaring error on real floats.
2. **Unscaled `Complex<T>` Division, Roots, Exponentials, Logarithms, and Inverse Trigonometry**: `smith_div` and `Field::try_inv` omitted dyadic pre-scaling and underflow-safe ratio fallback (`r == 0`), overflowing or underflowing near `MAX_VALUE` and `MIN_POSITIVE`. `complex_sqrt` dropped negative zero on pure-real inputs (`Complex::new(4.0, -0.0)`) and overflowed near `MAX_VALUE`, `complex_exp` overflowed prematurely above `ln(MAX)` when `exp(re / 2) * cos(im)` remained finite, `complex_ln` suffered catastrophic cancellation near the unit circle (`|z| ≈ 1`), pure-axis `sin`/`cos`/`sinh`/`cosh` produced `0.0 * inf = NaN`, large-argument `tan`/`tanh` overflowed to `NaN`, and logarithmic `asin`/`acos`/`atan` cancelled near branch points and overflowed near `MAX_VALUE`.
3. **Squared Scales & Unguarded Zero Tangents in `Dual<T>`**: `Dual::ref_div`, `Dual::try_inv`, and `Dual::tanh` squared primal scales (`rhs.re * rhs.re`, `inv_re * inv_re`, `cosh(re)^2`), prematurely overflowing or underflowing derivatives above `sqrt(MAX)`. Furthermore, `Dual` `sqrt`, `tan`, `asin`, `acos`, `powf`, `powc`, and `powi` divided unguarded zero tangents (`0.0 / 0.0` or `0.0 * inf = NaN`) on constant operands at singular base points.
4. **Trailing-Column Overflow in `StreamingQr::push_row`**: `StreamingQr::push_row` in [`qr.rs`](../../crates/02_engines/engine_linalg/src/qr.rs) checked `hyp` against hardcoded `1e-140..1e140` bounds only on the pivot column `j`, allowing `1e150` entries on trailing columns to hit the `diff_of_products` cutoff or overflow `rjj * old_w` prior to division by `hyp`.

## Decision

1. **Exact Subnormal `isqrt` Hypotenuse & Dyadic Dekker Real Kernels (`math_scalars`)**:
   - Extract error-free floating-point helpers into `src/dekker.rs` and route `hypot_f64` when `hi < f64::MIN_POSITIVE` through exact 128-bit integer square-root rounding (`u128::isqrt` with tie-free `rem > root` increment), preserving `+INFINITY` precedence over `NaN` and carrying `2^52` seamlessly into biased exponent `1` (`f64::MIN_POSITIVE`).
   - Replace asymmetric `diff_of_products` with `libm::ilogb` + `libm::scalbn` dyadic normalization, Dekker `two_prod`, and symmetric Knuth `two_sum` across the full finite `f64` exponent range (with widened `f64` + round-to-odd protection for `f32`).
   - Clamp negative `rem_euclid` shifts via `(r + abs_rhs).min(abs_rhs.next_down())` strictly below `|rhs|` and evaluate real `ComplexField::powi` via `libm::pow` (widened to `f64` for `f32`).

2. **Baudin-Smith `Complex<T>` Rescaling & Hull-Fairgrieve-Tang Inverse Trigonometry (`math_scalars`)**:
   - Implement Baudin-Smith dyadic threshold rescaling and underflow-safe `r == 0` ratio fallback in `smith_div` and `Field::try_inv`.
   - Pre-scale `complex_sqrt` by an even dyadic exponent while preserving signed zero via `copysign`, split `complex_exp` above `ln(MAX)` via `h = (re * 0.5).exp()`, and evaluate unit-circle `complex_ln` via `RealField::diff_of_products` and Goldberg `log1p` compensation.
   - Extract `src/complex_trig.rs` with pure-axis zero guards in `sin`/`cos`/`sinh`/`cosh`, `exp(-2|re|)`-scaled `tanh` and `tan(z) = -i tanh(i z)`, Hull-Fairgrieve-Tang `asin`/`acos`, and rescaled `atan`.

3. **Singular-Tangent Guards & Unsquared `Dual<T>` Derivatives (`math_scalars`)**:
   - Evaluate `Dual::ref_div` via `(self.eps - q * rhs.eps) / rhs.re`, `Dual::try_inv` via `-inv_re * (self.eps * inv_re)`, and large-argument `Dual::tanh` via `sech = 2 exp(-|re|) / (1 + exp(-2|re|))` with zero-tangent short-circuits.
   - Extract `src/dual_elementary.rs` guarding `eps == 0`, zero bases, and out-of-domain `|re| > 1` (`NaN` primal and derivative on `asin`/`acos`, `0.0` derivative on `Dual::constant(0.0).sqrt()`, and `+INFINITY` derivative on `Dual::variable(0.0).sqrt()`).

4. **Trailing-Column `StreamingQr` Guards (`engine_linalg`)**:
   - Check both pivot `hyp` and trailing column pair magnitudes against dynamic `MIN_POSITIVE.sqrt()` and `MAX_VALUE.sqrt()` bounds inside `StreamingQr::push_row`, falling back to rescaled `RealField::diff_of_products(c, old_w, s, old_r)` outside safe product range.

## Consequences

- **Positive**: Restores `0`-ULP `hypot_f64` accuracy across subnormal bit patterns, full-range cancellation-free `diff_of_products`, strict `[0, |rhs|)` `rem_euclid` bounds, overflow-safe `Complex<T>` elementary functions, `NaN`-free `Dual<T>` singular constant derivatives, and accurate `StreamingQr` least-squares solves at `1e150` scale without heap allocations.
- **Positive**: Preserves all public trait signatures in [`traits.rs`](../../crates/00_foundation/math_scalars/src/traits.rs), `#![no_std]` bare-metal and `wasm32-unknown-unknown` compatibility, and the 500-line file / 60-line function ceilings.
- **Trade-offs**: Adds private internal submodules (`dekker.rs`, `complex_trig.rs`, `dual_elementary.rs`) within `math_scalars` to keep every source file modular and well under 500 lines.
