# ADR 20261130: Stabilize Special Function Recurrences and Poles

## Status

Accepted

## Context

In Tier 3 [`pure_math::special_functions`](../../crates/03_domains/pure_math/README.md), several canonical special-function evaluators exhibited overflow, underflow, `NaN` propagation, and panics outside moderate positive parameter ranges:

1. **Unrescaled Bessel Recurrences, Subnormal `2.0 / x` Overflow, and Negative Half-Integer Reflection (`bessel.rs`)**:
   - `steed_cf1_and_downward` seeded downward recurrence at `1e-300` without dynamic rescaling, overflowing `f64::MAX` and panicking on `assert!(ril.is_finite())` for `|nu| >= 265` at `x = 1.0`.
   - `temme_small_x` evaluated `2.0 / x` and `-(0.5 * x).ln()`, overflowing on subnormal and `f64::MIN_POSITIVE` inputs and panicking on `assert!(rjmu.is_finite() && rymu.is_finite())`.
   - Upward `Y_nu` recurrence in `bessel_jy_nonneg` continued after reaching `-f64::INFINITY`, producing `(-inf) - (-inf) = NaN` for `154 <= nu <= 264` at `x = 1.0`.
   - Negative half-integer reflection via `(abs_nu * PI).sin_cos()` leaked non-zero floating-point `cos((n + 0.5) * PI)` multiples of `Y_{n + 0.5}(x)` into `Y_{-(n + 0.5)}(x)`, while `spherical_bessel_j` flushed all `l >= 1` to `0.0` for `|x| < 1e-8` instead of `x^l / (2l + 1)!!`.
2. **Associated Legendre & Spherical Harmonic Factorial Underflow/Overflow (`legendre.rs`)**:
   - `factorial_ratio_minus_plus` underflowed `1 / (2|m|)!` to `0.0` at `|m| >= 89` while `legendre_p_associated_nonneg` overflowed `(2|m| - 1)!!` to `±inf` at `|m| >= 151`, flushing `real_spherical_harmonic` and negative-`m` `legendre_p_associated` to `0.0` on `89 <= |m| <= 150` and `NaN` (`0.0 * inf`) on `|m| >= 151`.
3. **Unguarded `statrs` Gamma/Beta Poles, Panics, and Premature `factorial` Overflow (`gamma_beta.rs`)**:
   - Delegating directly to `statrs::function::beta::beta` panicked via `unwrap()` whenever `m <= 0` or `n <= 0`, while `statrs::function::gamma::gamma` returned finite `~1e16` artifacts at non-positive integer poles and prematurely overflowed `factorial(169)` and `factorial(170)` to `inf`.
4. **Hermite Zero-Argument `0.0 * (-inf)` `NaN` and Tiny-`x` Recurrence Overflow (`polynomials.rs`)**:
   - `hermite` evaluated `2.0 * x * h_curr - 2.0 * k_f * h_prev` without zero guards or rescaling, producing `NaN` from `0.0 * (-inf)` for all odd degrees `n >= 271` at `x = 0.0` and losing precision or overflowing at tiny non-zero `x`.

## Decision

1. **Rescaled Bessel Recurrences, Log-Series Bypass, and Reflection Guards (`bessel.rs`, `bessel_asymptotics.rs`)**:
   - Extract zero-allocation `#[verified_engine::verified]` asymptotic, log-series, and negative-order reflection helpers into `bessel_asymptotics.rs` (`// [cite:press2007numerical]`) to keep `bessel.rs` well below the 500-line ceiling, and remove all panicking `assert!` calls.
   - Rescale `(ril, ripl)` by `1e-250` whenever magnitudes exceed `1e250` in `steed_cf1_and_downward` and apply accumulated `1e-250` factors after `(rjmu / ril) * ril1`.
   - Bypass `2.0 / x` when `x < 1e-8` or when `nu >= 25.0` with `x * x <= nu + 1.0`, evaluating DLMF 10.7 / 10.19 log-series via `ln_gamma`, subnormal-safe `x.ln() - LN_2`, and `(2.0 / PI) * (x.ln() - LN_2 + EULER_GAMMA)` for tiny-`x` `Y_0(x)`.
   - Stop upward `Y_nu` recurrence cleanly at `-f64::INFINITY`, guard exact integers and negative half-integers (`rem_euclid(2.0)` at `0.5` and `1.5`) during reflection, and evaluate `spherical_bessel_j` for `|x| < 1e-8` via iterative `x / (2k + 1)` prefactors.
2. **Orthonormal `\bar{P}_l^|m|` Recurrence and Two-Step Subnormal Scaling (`legendre.rs`, `mod.rs`)**:
   - Evaluate orthonormalized `\bar{P}_l^|m|(cos_theta)` from diagonal factors `((2k - 1) / (2k)).sqrt() * sin_theta` with `1e250` diagonal underflow rescaling and normalized upward recurrence through `l, |m| >= 1000`.
   - Derive negative-`m` and high-order (`l > 140`) `legendre_p_associated` from `\bar{P}_l^|m|` and `ln_gamma` scale factors, short-circuiting `0.0` when `\bar{P}_l^|m| == 0.0` and using shared two-step subnormal exponentiation (`exp_subnormal_signed`) across `[-746, -700]`.
3. **Pole-Guarded Gamma, Signed `ln_gamma` Beta Reflection, and Iterative Factorials (`gamma_beta.rs`)**:
   - Return `f64::NAN` at non-positive integer poles in `gamma_function`, and evaluate `x < 0.0`, `x < 1e-8`, and `x > 140.0` via Euler reflection and `ln_gamma`.
   - Replace `statrs::function::beta::beta` with signed `ln_gamma` evaluation of `Gamma(m) * Gamma(n) / Gamma(m + n)`, returning `f64::NAN` at `m` or `n` poles and `0.0` at `m + n` poles.
   - Compute `factorial(n)` via iterative `f64` products through `n = 170` and return `f64::INFINITY` for `n > 170`.
4. **Zero-Argument Closed Forms and Rescaled Hermite Recurrence (`polynomials.rs`)**:
   - At `x == 0.0`, return `0.0` for odd `n` and closed-form `(-1)^(n/2) * n! / (n/2)!` via `ln_gamma` for even `n`.
   - Rescale `(h_prev, h_curr)` by `1e-250` during upward recurrence and reapply `1e250` factors afterward so tiny `x` never triggers `0.0 * inf` or `inf - inf`.
5. **Expanded Verification Coverage (`pure_math`, `scientific_verification`)**:
   - Extend integration tests (`test_pde_special_funcs.rs`), deterministic Tier 2 property sweeps (`proptest_sweeps.rs`), and Tier 3 150-digit golden fixtures (`golden.rs`, `special_functions_golden.json`, `generate_golden_fixtures.py`) across negative orders, high orders (`>= 1000`), poles, factorials (`n <= 170`), and subnormals down to `1e-310`.

## Consequences

- **Positive**: Eliminates panics, spurious `NaN` values, and premature overflow/underflow across `bessel`, `legendre`, `gamma_beta`, and `polynomials` while maintaining `< 1e-13` accuracy, zero heap allocations, and identical public API signatures (`api_baseline.json`).
- **Trade-offs**: Extracts `bessel_asymptotics.rs` and shared `exp_subnormal_signed` in `special_functions/mod.rs` to keep every file and function within workspace length and AST-deduplication ceilings.
