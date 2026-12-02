# ADR 20261201: Compensated Accumulators, Scale-Relative Tolerances, and Rescaled Recurrences

## Status

Accepted

## Context

Across Tier 0 [`math_scalars`](../../crates/00_foundation/math_scalars/README.md), Tier 2 [`engine_linalg`](../../crates/02_engines/engine_linalg/README.md), [`engine_opt`](../../crates/02_engines/engine_opt/README.md), and [`math_commons`](../../crates/02_engines/math_commons/README.md), and Tier 3 [`domain_physics`](../../crates/03_domains/domain_physics/README.md) and [`pure_math`](../../crates/03_domains/pure_math/README.md), several numerical kernels suffered from uncompensated summation, raw variance identities, hardcoded absolute epsilon cutoffs, or alternating factorial cancellations:

1. **Uncompensated Inner Products, Sums, and Moments**: `math_scalars` held `two_sum`, `fast_two_sum`, and `two_prod` privately inside `dekker.rs`, forcing downstream engines (`engine_linalg` `norm_l1`, `dot`, `norm_l2_sq`, `spmv`, `cg_solve`, `gmres_solve`; `engine_opt` `WeightedOlsAccum`, nonlinear curve-fitting seeds, `CurveFit::fit`, and Levenberg-Marquardt cost/gradient reductions; `math_commons` Ornstein-Uhlenbeck MLE) to accumulate unshifted $\sum x_i^2 - (\sum x_i)^2 / n$ moments or naive sums that suffer catastrophic cancellation at $O(10^8)$–$O(10^{16})$ offsets and overflow/underflow outside $[10^{-150}, 10^{150}]$.
2. **Hardcoded Absolute Thresholds (`1e-12`–`1e-30`)**: Fixed absolute cutoffs in `engine_linalg` (`cg_solve`, `gmres_solve`), `engine_opt` (`fit_polynomial_with_scratch`, `CurveFit::fit`, `LevenbergMarquardt` finite differences, normal-equation damping, and step/gradient checks), and `math_commons` (`parabolic_vertex`, `threshold_crossings_into`, `segment_intersection_2d`, `intersect_polylines_into`, and Ornstein-Uhlenbeck MLE) prematurely terminated valid micro-scale ($10^{-13}$–$10^{-16}$) problems or failed to converge on macro-scale ($10^{16}$–$10^{160}$) inputs.
3. **Alternating Racah Sums & Unchecked Spin Quantum Numbers**: `ClebschGordan::value` in `math_commons::wigner` summed alternating log-factorial terms directly in `f64`, losing precision for $j \gtrsim 20$, and accepted unphysical negative or wrong-parity $(2j, 2m)$ inputs; `coupling.rs` in `domain_physics` likewise converted `f64` spins via `.round()` without verifying half-integer grid membership.
4. **Fixed-Order Asymptotics & Downward Recurrence Overflow in `bessel_jn`**: `wave_2d::bessel::bessel_jn` in `pure_math` switched to a 3-term large-$x$ expansion at `x > 2n + 25` (producing `~4.4e-7` error at `bessel_jn(10, 45.01)`) and ran Miller downward recurrence without dyadic rescaling or high-order small-$x$ power-series dispatch, underflowing at `bessel_jn(80, 0.5)` and losing 2+ digits at `bessel_jn(10, 14.01)`.

## Decision

1. **Tier 0 Error-Free Transforms, Compensated Accumulators, and Relative Tolerances (`math_scalars`)**:
   - Promote error-free `two_sum`, `fast_two_sum`, and overflow-rescaled `two_prod` (exact `f64` widening for `f32`; dyadic `ilogb`/`scalbn` Dekker splitting above `9.9e149` for `f64`) alongside scale-relative `rel_tol`, `approx_eq_rel`, and `is_negligible_rel` onto `RealField` (`f32` and `f64`).
   - Provide `#![no_std]`, `Copy`, zero-allocation `CompensatedSum<T>` (Neumaier error-free summation), `CompensatedDot<T>` (Ogita-Rump-Oishi `Dot2` with dynamic base-2 exponent rescaling across extreme scales without squaring overflow/underflow), and `WeightedMoments<T>` (West/Chan centered online weighted covariance and variance).

2. **Compensated Norms, SpMV, and Scale-Invariant Krylov Solvers (`engine_linalg`)**:
   - Route `norm_l1` through `CompensatedSum`, `dot` and `CsrMatrixView::spmv` through `CompensatedDot`, and `norm_l2_sq`/`norm_l2` through `CompensatedDot::norm_l2_sq`/`norm_l2`.
   - Replace hardcoded `1e-30` residual and `p^T A p` breakdown floors in `cg_solve` and `gmres_solve` with scale-relative thresholds anchored to $\|b\|_2$, $\|x_0\|_2$, and $\|p\|_2 \cdot \|A p\|_2$.

3. **Centered Moments, Domain Equilibration, and Scale-Invariant Levenberg-Marquardt (`engine_opt`)**:
   - Delegate `WeightedOlsAccum` (preserving its `Certified` public signature) to `WeightedMoments<f64>`, shift exponential/sinusoidal seed domains by $x_0$, guard logarithmic/power-law `ln` transforms against non-positive inputs, and accumulate `CurveFit::fit` $R^2$ residuals with `CompensatedSum<f64>` and relative constant-signal variance guards.
   - Normalize polynomial fitting onto $u = (x - \mu_x)/s_x \in [-1, 1]$ with compensated stable-binomial back-transformation to monomial coefficients, and upgrade `LevenbergMarquardt` with scale-aware forward finite differences $h_j = \sqrt{\varepsilon}\max(|p_j|, s_j)$, Jacobi-equilibrated multiplicative Marquardt damping $(J^T J + \lambda D)\delta = J^T r$, and scale-relative gradient/step/cost stopping criteria.

4. **Relative POI Geometry, Centered OU MLE, Bidirectional Schulten-Gordon `ClebschGordan`, and Rescaled `bessel_jn` (`math_commons`, `domain_physics`, `pure_math`)**:
   - Replace fixed `1e-12`/`1e-15`/`1e-18` cutoffs in `poi` (`parabolic_vertex`, `threshold_crossings_into`, `segment_intersection_2d`, `intersect_polylines_into`) and `stochastic::ou` (centered `WeightedMoments<f64>` AR(1) regression + `CompensatedSum` residual variance) with scale-relative tolerances.
   - Enforce strict quantum selection guards in `ClebschGordan::value` and `domain_physics::physics::quantum::coupling` (rejecting non-half-integer `f64` spins), and replace the alternating Racah sum with a `#![no_std]` zero-allocation bidirectional dyadic-rescaled Schulten-Gordon three-term recurrence over $J$ normalized by $\sum_J C(J)^2 = 1$ with exact Condon-Shortley sign at $J_{\max}$.
   - Upgrade `wave_2d::bessel::bessel_jn` with small-$x$/high-order power series, dyadic-rescaled Miller downward recurrence normalized via `CompensatedSum` Neumann identity, and shared `pure_math::special_functions::bessel::bessel_hankel_asymptotic` dispatch for $x > \max(32, n^2/2 + 20)$.

## Consequences

- **Positive**: Eliminates catastrophic cancellation across shifted $10^8$–$10^{16}$ regression/POI/stochastic workloads, removes overflow/underflow in `1e-200`–`1e200` inner products and $10^{160}$ Krylov solves, restores micro-scale ($10^{-16}$) and macro-scale ($10^{16}$) nonlinear/polynomial fitting and POI detection, achieves $< 10^{-12}$ Clebsch-Gordan unitarity up to $j = 90$, and brings `bessel_jn` within `< 10^{-12}` of `bessel_j` across $(n, x)$ regimes.
- **Positive**: Preserves `#![no_std]` and zero-heap-allocation guarantees across all modified kernels, keeps all `Certified` public signatures SemVer-unchanged, and maintains every source file `<= 500` lines and every function `<= 60` lines.
- **Trade-offs**: Adds modular internal files (`accumulators.rs`, `moments.rs`, `seeds_sinusoidal.rs`, `lm_system.rs`, `wigner/tests.rs`) and additive `math_scalars` exports recorded in `api_baseline.json`.
