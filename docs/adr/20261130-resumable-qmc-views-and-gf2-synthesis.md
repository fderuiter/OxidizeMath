# ADR 20261130: Resumable QMC Views, Error-Free `TwoSum` Torus Shifts, and Bit-Parallel `GF(2)` Synthesis

## Status
Accepted (2026-11-30)

## Context

Post-deployment bit-exact auditing of the 64-dimensional Quasi-Monte Carlo (QMC) views in `crates/00_foundation/math_rng` and their domain wrappers in `crates/03_domains/pure_math` identified four defects:

1. **Non-zero Gray-code `seek` state corruption:** `SobolView::seek(index)` and `NiederreiterView::seek(index)` populated `state` with `raw(gray(index))` instead of `raw(gray(index - 1))` (with `0` at `index == 0`), causing the subsequent `next_point` call (`step_bit = ctz(index)`) to XOR column `ctz(index)` onto `gray(index)` rather than transitioning `gray(index - 1) -> gray(index)`. `HaltonView` also lacked `seek`.
2. **Open-interval `(0.0, 1.0)` boundary rounding and wrapping:** `radical_inverse` and `eval_halton_axis` could round accumulated geometric series sums up to `1.0` on inputs of the form $p^k - 1$ (`44` of the first `64` prime bases), while `torus_shift_open` and `dyadic_53_to_shifted_open` subtracted `1.0` whenever `fl(unit + shift) == 1.0` even when the exact mathematical sum was strictly below `1`, wrapping values near `1` down to `2^-54`.
3. **Slow byte-slice Niederreiter LFSR column synthesis:** `niederreiter_data.rs` cached only `FAST_COLS = 4` columns and re-evaluated 63-byte LFSR arrays per uncached bit, incurring millions of inner-loop iterations on multi-bit Gray-code `seek` and `point_at` queries.
4. **Slice-zeroing constructors and unscrambled copula QMC:** `SobolView::new`, `NiederreiterView::new`, and `HaltonView::new` unconditionally zeroed caller-supplied slices, preventing `pure_math::statistics::qmc` from resuming borrowed internal buffers, capping `pure_math`'s `SobolSequence` cursor at `u32::MAX`, and leaving `pure_math::statistics::copula::qmc` on unscrambled `radical_inverse` draws with high-dimensional prime collinearity.

## Decision

1. **Gray-code `seek` invariant and resumable `from_parts` views in `math_rng`:**
   - Update `SobolView::seek` and `NiederreiterView::seek` to zero `state` at `index == 0` and store `raw(gray(index - 1))` for `index > 0`, and add `seek(&mut self, index: u64)` to `HaltonView`, `SobolSequence`, `NiederreiterSequence`, and `HaltonSequence`.
   - Add fallible `from_parts` constructors on `SobolView`, `NiederreiterView`, and `HaltonView` that validate dimension and slice lengths without zeroing active `state` or `shifts` buffers, plus explicit `NiederreiterView::scrambled` and `NiederreiterSequence::scrambled` builders.
2. **Open-unit clamping and error-free `TwoSum` torus wrapping:**
   - Clamp `radical_inverse` and `eval_halton_axis` sums to `f64::from_bits(0x3fef_ffff_ffff_ffff)` (`1.0 - 2^-53`) before returning.
   - Use error-free `TwoSum` residuals in `torus_shift_open` and `dyadic_53_to_shifted_open` so mathematical sums strictly below `1` that round to `1.0` clamp to `1.0 - 2^-53` rather than wrapping near `0`, while preserving the cross-target stream digest `0x59d1_6243_5f14_5673` on interior points.
3. **Bit-parallel `GF(2)` Niederreiter synthesis within `< 16 KiB` `.rodata`:**
   - Raise `FAST_COLS` from `4` to `6` (`total_qmc_static_table_bytes() == 15,573 < 16,384` bytes), pack the length-`63` LFSR recurrence into a single `u64` parity word (`count_ones() & 1`), and fuse 53-bit Gray-word row dot products in `niederreiter_mul_gray_53`.
4. **`pure_math` QMC delegation and scrambled copula Halton integration (SemVer `0.4.0`):**
   - Delegate `pure_math::statistics::qmc::{SobolSequence, NiederreiterSequence, HaltonSequence}` stepping, `seek`, `reset_index`, and `point_at` to `math_rng` `from_parts` views with zero hot-loop allocations.
   - Upgrade `pure_math`'s `SobolSequence` internal cursor to `u64` (`index_u64`, `seek`, `point_at_u64`) while preserving existing `u32` signatures, and add `NiederreiterSequence::unscrambled`.
   - Route canonical copula QMC axes `< 64` in `pure_math::statistics::copula::qmc` through Faure + Owen scrambled `HaltonView::from_parts` and Richtmyer tail axes `>= 64` through `torus_shift_open`, preserving zero heap allocations for `d <= 12` and preallocated `CopulaQmcWorkspace` runs.

## Consequences

- **Positive:** `seek(k)` followed by `next_point` matches `point_at(k + m)` bit-for-bit across all 64 dimensions and across `u32::MAX`, boundary draws stay strictly inside `(0.0, 1.0)` without wrapping, worst-case 64D Niederreiter synthesis drops by `> 200x` inside `15,573` `.rodata` bytes, and 64-leg Gaussian copula QMC RMSE drops by `> 5x`.
- **Neutral:** Additive methods in `math_rng` and `pure_math` require regenerating `apps/unified_verification/api_baseline.json` while keeping `pure_math` SemVer-compatible at `0.4.0`.
