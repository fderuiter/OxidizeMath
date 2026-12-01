# ADR 20261130: Harden Weierstrass, Modular $q$-Series, and BQF Invariants

## Status

Accepted

## Context

In Tier 3 [`pure_math`](../../crates/03_domains/pure_math/README.md) (`elliptic_curves`, `number_theory`, `algebra::traits`) and Tier 4 [`math_explorer_gui`](../../apps/math_explorer_gui/README.md), boundary stress testing under the release profile (`overflow-checks = true`, `panic = "abort"`) uncovered algebraic invariant drift and integer/IEEE-754 boundary hazards:

1. **Real Weierstrass & Singular Cubic Classification Mismatch**: `WeierstrassCurve::new` rejected curves via unscaled `(4.0 * a.powi(3) + 27.0 * b.powi(2)).abs() <= 1e-12`, rejecting smooth curves such as `(-1e-5, 0.0)` while `RealSingularCubic::classify` rejected them as smooth, and misclassifying exact integer crunodes/acnodes `(-3t^2, ±2t^3)` above `t >= 5629` due to `4a^3 + 27b^2` catastrophic cancellation or `a^3`/`b^2` overflow/underflow. In addition, `WeierstrassCurve::add` treated distinct vertical points (`|dx| <= 1e-12`) as equal, rejected steep secants/tangents, and returned `(NaN, NaN)` when $m^2$ overflowed `f64::MAX`, while `RealSingularCubic::is_singular_vertex` misidentified points with `|x| <= 1e-9` on the origin cusp as singular.
2. **Bypassable Struct Invariants & Unguarded $\mathbb{F}_p$ Kernels**: Public fields and derived `Deserialize` on `WeierstrassCurve`, `PrimeWeierstrassCurve`, `WeierstrassCurveFp`, and `FpSingularCubic` permitted constructing singular curves or zero moduli (`p = 0`), triggering `SIGABRT` on `.rem_euclid(self.p)`. Standalone `modular_fp` helpers (`mod_reduce`, `mod_pow_fp`, `shortest_torus_direction`, `tonelli_shanks_fp`), `AffinePointFp::from_coords`, and `prime_factors(u64::MAX)` also panicked or wrapped on invalid moduli or extreme `u64`/`i64` inputs.
3. **Truncating `QSeries::checked_div`, Trailing `pow` Squaring, and `i64` Modular $q$-Series Overflow**: `QSeries::checked_div` truncated non-zero `EuclideanDomain` remainders (`1 / (2 - q)` returned `0` instead of an error), `QSeries::pow` unconditionally squared `base` after consuming the MSB of `exp`, and `ramanujan_delta_q_series`, `eisenstein_e4_q_series`, and `j_invariant_q_scaled` overflowed `i64` at moderate precisions ($n = 438$, $n = 479$, and $n = 15$).
4. **Indefinite/Boundary `BQF::is_reduced` & `i64` Discriminant Overflows**: `BQF::is_reduced` accepted negative-definite (`(-1, 0, -2)`), indefinite (`(1, 0, -2)`), parabolic (`(1, 2, 1)`), and boundary negative-$b$ (`(1, -1, 1)`) forms while aborting on `b = i64::MIN`. `BQF::discriminant`, `frobenius_discriminant`, `principal_bqf_for_discriminant`, `class_number`, `hurwitz_class_number`, and `verify_summation_formula` overflowed `i64` or truncated `(f64).sqrt() as i64` on extreme inputs.

## Decision

1. **Shared Dyadically Rescaled Compensated Discriminant & Real Slope Kernel**:
   - Extract zero-allocation `scale_pow2`, `compensated_discriminant_scaled`, and `real_secant_or_tangent_slope` into `elliptic_curves/singular/helpers.rs`.
   - Partition finite `(a, b)` pairs consistently between `WeierstrassCurve::new` and `RealSingularCubic::classify` using compensated relative residual `|disc_core| <= 16.0 * f64::EPSILON * scale`, exact $(0, 0)$ cusp vertex checks, `singular_x.abs()`-scaled nodal tolerances, and `CurvePoint::Infinity` fallback when real tangent/secant slopes or $(x_3, y_3)$ overflow `f64::MAX`.

2. **Encapsulated Curve Invariants, Validated `serde` `TryFrom`, and Guarded $\mathbb{F}_p$ Kernels**:
   - Privatize fields on `WeierstrassCurve`, `PrimeWeierstrassCurve`, and `FpSingularCubic`, expose `#[verified_engine::verified]` getters (`a()`, `b()`, `p()`, `kind()`, `singular_x()`), and enforce constructor invariants during deserialization via `#[serde(try_from = "...")]` (including `WeierstrassCurveFp`).
   - Guard `p <= 1` and non-odd primes in `modular_fp`, add `AffinePointFp::try_from_coords` alongside `Infinity`-safe `from_coords`, evaluate runtime-prime curve steps through `i128` `mod_reduce`, and replace `i * i <= n` with `i <= n / i` in `prime_factors`.

3. **Checked `EuclideanDomain` Operations, Exact `QSeries::checked_div`, and `QSeries<i128>` Modular Expansions**:
   - Add default-implemented `checked_add`, `checked_sub`, `checked_mul`, `checked_div`, and `checked_rem` methods to `EuclideanDomain` (overridden with checked integer arithmetic on `i32`, `i64`, `i128`, `isize`), and add `InexactQSeriesDivision`, `ArithmeticOverflow`, and `DiscriminantMagnitudeExceedsCap` to `NumberTheoryError`.
   - Reject non-zero remainders and arithmetic overflows in `QSeries::checked_div`, add `QSeries::checked_mul` and `QSeries::checked_pow` while skipping the trailing squaring step in `pow`/`checked_pow`, and widen `ramanujan_delta_q_series`, `eisenstein_e4_q_series`, and `j_invariant_q_scaled` (`MAX_SCALED_J_PRECISION = 48`) to `QSeries<i128>` with `checked_*` companions.

4. **Strict `i128` Positive-Definite `BQF` Reduction & Bounded Class-Number Companions**:
   - Widen `BQF::discriminant` and `frobenius_discriminant` to `i128` (with `BQF::checked_discriminant`), enforce $a > 0$, $c > 0$, $b^2 - 4ac < 0$, $|b| \le a \le c$, and $b \ge 0$ on $|b| = a$ or $a = c$ in `BQF::is_reduced`, and provide `checked_class_number`, `checked_weighted_class_number`, `checked_hurwitz_class_number`, `checked_verify_summation_formula`, and `checked_hurwitz_trace_sum` using exact `u128::isqrt` bounds and `MAX_DISCRIMINANT_MAGNITUDE` / `MAX_HURWITZ_SUM_PRIME` caps.

## Consequences

- **Positive**: Eliminates all 18 release-mode `SIGABRT` paths and all 11 mathematical invariant violations across Weierstrass curves, singular cubics, modular $q$-series, and binary quadratic forms while preserving zero heap allocations inside `#[verified_engine::verified]` kernels.
- **Positive**: Extends overflow-free modular $q$-series expansions across interactive GUI precisions and enforces canonical curve invariants across deserialization boundaries.
- **Trade-offs**: Privatizing curve struct fields and widening modular $q$-series and discriminant return types to `i128` is an intentional certified API refinement recorded via `xtask regenerate-baseline --allow-breaking-certified` and `Verification_Certificate.json`.
