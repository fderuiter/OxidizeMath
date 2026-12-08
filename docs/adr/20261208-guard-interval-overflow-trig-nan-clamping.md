# ADR 20261208: Guard Interval Overflow, Trigonometric Extrema, and NaN Domain Clamping

## Status

Accepted

## Context

An audit of `Interval` in [`interval.rs`](../../crates/01_pure/math_commons/src/primitives/interval.rs) identified three soundness and panic-safety defects:

1. **Overflow-induced `NaN` panics**: `Add`, `Sub`, `Mul`, and `checked_div` asserted `assert!(lo <= hi)` after computing IEEE-754 endpoints. When finite intervals overflowed to infinity and entered a subsequent operation producing `NaN` (such as `0 * Inf`, `Inf - Inf`, or `Inf / Inf`), the assertion panicked; in `Mul`, `f64::min` also silently dropped `NaN` corner products on mixed intervals like `[0.0, 1.0] * [1.0, +inf]`. Additionally, `Interval::midpoint` evaluated `0.5 * lo + 0.5 * hi`, yielding `NaN` on `[-inf, +inf]`.
2. **Fixed-slack trigonometric extremum checks**: `Interval::cos` tested interior extrema with a fixed `1e-15` slack that falls below 1 ULP for `|x| >= 8.0`, missing interior extrema at large magnitudes, and called `libm::cos` on non-finite endpoints. `Interval::sin` shifted by scalar `FRAC_PI_2` rather than an outward-rounded enclosure of $\pi/2$.
3. **Unchecked `NaN` bounds in `clamp_domain`**: `Interval::clamp_domain` passed `min_bound` and `max_bound` directly to `f64::max` and `f64::min`, which ignore `NaN` and returned `Some(self)` unchanged.

## Decision

1. Add private `Interval::entire()` (`[-inf, +inf]`) and `Interval::from_bounds_or_entire(lo, hi)` helpers in [`interval.rs`](../../crates/01_pure/math_commons/src/primitives/interval.rs), replacing `assert!(lo <= hi)` in `Add`, `Sub`, `Mul`, and `checked_div` and returning `[-inf, +inf]` whenever any intermediate corner product/quotient or endpoint is `NaN` or unordered. Guard `Interval::midpoint` to return `0.0` on `[-inf, +inf]`.
2. Guard `Interval::cos` and `Interval::sin` to return `[-1.0, 1.0]` immediately on non-finite endpoints (or `self.hi - self.lo >= TAU`), replace the `1e-15` extremum checks in `cos` with outward-rounded constant enclosures `[TAU, TAU.next_up()]` and `[PI, PI.next_up()]`, and subtract `[FRAC_PI_2, FRAC_PI_2.next_up()]` in `sin` before delegating to `cos`.
3. Return `None` early in `Interval::clamp_domain` when `min_bound.is_nan() || max_bound.is_nan() || min_bound > max_bound`, while keeping valid half-infinite clamps working.

## Consequences

- **Positive**: `Interval` arithmetic is panic-free across overflow chains, mathematically sound for `cos`/`sin` at all magnitudes, and strict against `NaN` or inverted domain clamps.
- **Neutral**: Preserves all public signatures (`check-api-drift`), `#![no_std]` compatibility, `serde` roundtrips, and the 500-line file and 60-line function ceilings.
