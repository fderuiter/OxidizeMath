# ADR: Harden Bessel Recurrences, Large-Order Asymptotics, and Small-Argument Series

## Status

Accepted (2027-01-01)

## Context

`crates/01_pure/pure_math/src/pure_math/special_functions/bessel.rs` exhibited five numerical and reliability defects on valid finite inputs:

1. Five release-active `assert!(...is_finite())` checks (`bessel_hankel_asymptotic`, `steed_cf1_and_downward`, `temme_small_x`, `steed_cf2_large_x`, `bessel_jy_nonneg`) aborted release builds under `[profile.release]` `panic = "abort"` on extreme-order inputs such as `bessel_j(300.0, 0.1)`.
2. Unscaled downward recurrence in `steed_cf1_and_downward` overflowed `f64`, and the upward `Y` recurrence in `bessel_jy_nonneg` continued after overflowing to `-inf`, subtracting infinities into `NaN` (e.g., `bessel_y(100.0, 0.01)`).
3. Uncapped `nl` step counts in `bessel_jy_nonneg` executed $O(\nu)$ loop iterations, hanging on huge orders such as $\nu = 5 \times 10^6$ or $\nu = 10^{20}$.
4. `steed_cf2_large_x` evaluated `rymu * (p + q / gam)`, producing `0.0 * inf = NaN` at zeros of $Y_\mu(x)$ where `gam == 0.0` (e.g., `bessel_y(2.0, 2.197141326031017)`).
5. `spherical_bessel_j` flushed all $\ell \ge 1$ outputs to `0.0` when $|x| < 10^{-8}$, causing 100% relative error (e.g., `spherical_bessel_j(1, 5e-9)`), and negative-order combinations risked `0.0 * (-inf) = NaN` when trigonometric coefficients vanished.

## Decision

1. **Remove release finiteness panics and rescale recurrences**:
   - Remove all five `assert!(...is_finite())` checks in `bessel.rs`.
   - Rescale `(ril, ripl, ril1)` by `STEED_FPMIN` in `steed_cf1_and_downward` whenever `ril.abs() > 1e250 || ripl.abs() > 1e250`, guarding `ril1 == 0.0` in `bessel_jy_nonneg` so `rj` underflows cleanly to `0.0`.
   - Break early in the upward `Y` loop when `ry_step` becomes non-finite so `bessel_y` returns signed infinity rather than `NaN`.
2. **Bound large-order `nl` loops in $O(1)$ time**:
   - Introduce `crates/01_pure/pure_math/src/pure_math/special_functions/bessel/asymptotics.rs` invoked when `nl > 10_000` in `bessel_jy_nonneg`.
   - Compute the cancellation-free Debye exponent $\nu(\tanh\alpha - \alpha)$ and return `(0.0, f64::NEG_INFINITY)` in $O(1)$ time when it falls below `-746.0`.
   - Evaluate factored Debye polynomials ($U_0 \dots U_4$, DLMF 10.19.3–10.19.4) for exponents $\le -50.0$ and Olver's uniform Airy transition expansion (DLMF 10.20.4–10.20.5) when closer to the turning point.
3. **Eliminate `gam` division and harden small-$x$ / negative-$\nu$ paths**:
   - Replace `rymu * (p + q / gam)` with `rjmu * (gam * p + q)` in `steed_cf2_large_x`.
   - Replace the $|x| < 10^{-8}$ zero flush in `spherical_bessel_j` with the iterative power series $x^\ell / (2\ell + 1)!! \cdot (1 - x^2 / (2(2\ell + 3)))$ with early underflow exit and preserved odd-order sign parity.
   - Use modulo-2 parity and exact-zero `sin_cos_pi` with a `scaled_term` guard in `bessel_j` and `bessel_y` to prevent `0.0 * (-inf) = NaN` and `i64` saturation on large negative orders.
4. **Preserve public APIs, `< 1e-12` accuracy, and zero heap allocation**:
   - Keep all public signatures unchanged and move unit/proptest suites into `bessel/tests.rs` alongside expanded coverage in `scientific_verification/src/proptest_sweeps.rs`.

## Consequences

- `bessel_j`, `bessel_y`, and `spherical_bessel_j` are panic-free across extreme orders, overflow regimes, Neumann zeros, and tiny arguments while remaining zero-allocation and $O(1)$-bounded at large orders.
- All existing golden fixtures (`< 1e-12`) and Wronskian/recurrence invariants continue to pass.
