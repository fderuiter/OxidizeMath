# ADR: Direct Tail Solvers and Taylor Variance Expansions

## Status

Accepted (2026-12-18)

## Context

`math_commons::special_functions::reg_lower_incomplete_gamma` and `betacf` previously capped their series and continued-fraction loops at 300 iterations without verifying convergence, and `reg_upper_incomplete_gamma` double-subtracted `1.0 - (1.0 - q)` in the upper tail. This corrupted far-tail probabilities (e.g., `reg_upper_incomplete_gamma(10.0, 70.0) == 0.0`, breaking `Poisson(100.0).quantile(1e-20)`) and truncated large-parameter incomplete gamma/beta evaluations (`reg_lower_incomplete_gamma(100000.0, 100000.0)`, `reg_incomplete_beta(1e7, 1e7, 0.5)`).

Additionally, `Gev::variance` (for `|xi| >= 1e-8`) and `Weibull::variance` (for large shape `k`) directly subtracted `Gamma(1 + 2e) - Gamma(1 + e)^2`, causing catastrophic cancellation, negative variances, and `NaN` standard deviations.

## Decision

1. **Direct incomplete gamma solvers and Temme expansion (`math_commons`)**:
   - Extract private submodules `special_functions/incomplete_gamma.rs` and `special_functions/incomplete_beta.rs` to stay within the 500-line file and 60-statement function governance ceilings.
   - Evaluate `Q(a, x)` directly via the modified Lentz continued fraction for `x >= a + 1.0`, and `1.0 - P(a, x)` only when `x < a + 1.0`.
   - Replace fixed 300-iteration caps with adaptive iteration budgets and explicit convergence checks.
   - Dispatch `a >= 100.0` near `x = a` (`|x - a| <= 0.25 * a`) to a `#![no_std]` Temme uniform asymptotic expansion reusing `erfc`.

2. **Adaptive `betacf` and 18-point Gauss-Legendre logit quadrature (`math_commons`)**:
   - Replace the fixed 300-iteration cap in `betacf` with a scaled iteration budget and explicit convergence check.
   - Add a `#![no_std]` 2-panel 18-point Gauss-Legendre logit-quadrature path with Stirling's cancellation-free log-normalizer for `a >= 3000.0` and `b >= 3000.0`.

3. **Cumulant Taylor variance expansion (`engine_prob`)**:
   - Add a `pub(crate)` `#![no_std]` helper `gamma_variance_ratio(e)` in `engine_prob::continuous` evaluating `V(e) = (Gamma(1 + 2e) - Gamma(1 + e)^2) / e^2` via the 5-term cumulant series of `ln Gamma(1 + 2e) - 2 ln Gamma(1 + e)`.
   - Use it in `Gev::variance` for `|xi| < 1e-4` and in `Weibull::variance` for `shape > 1e4`.

## Consequences

- Full double-precision tail probabilities, monotonic large-parameter CDFs, and strictly positive variances are restored across all valid finite inputs without changing public APIs or `api_baseline` signatures.
- All kernels remain `#![no_std]`, zero-allocation (`#[verified_engine::verified]`), and `wasm32-unknown-unknown` compatible.
