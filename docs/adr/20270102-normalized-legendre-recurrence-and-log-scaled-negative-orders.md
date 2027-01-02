# ADR: Normalized Legendre Recurrence and Log-Scaled Negative Orders

## Status

Accepted (2027-01-02)

## Context

`crates/01_pure/pure_math/src/pure_math/special_functions/legendre.rs` evaluated `real_spherical_harmonic` and negative-order `legendre_p_associated` by multiplying two separately computed unnormalized quantities:

1. `factorial_ratio_minus_plus(l, abs_m)` divided `1.0` sequentially by `(l - |m| + 1)..=(l + |m|)` in raw `f64`, underflowing to exact `0.0` starting at `l = m = 89` (`1 / 178!`).
2. `legendre_p_associated_nonneg(l, abs_m, x)` accumulated unnormalized diagonal terms `P_m^m(x) = (-1)^m (2m - 1)!! (1 - x^2)^{m/2}`, overflowing to `-inf` starting at `l = m = 151` (`-(301!!)`).

Multiplying these separate values caused `real_spherical_harmonic` and negative-order `legendre_p_associated` to underflow prematurely to `0.0` from degree `89` and return `0.0 * (-inf) = NaN` from degree `151`.

## Decision

1. **Fold orthonormalization into the Legendre recurrence**:
   - Add a private `#[verified_engine::verified]` helper `legendre_p_normalized(l: u64, m: u64, x: f64) -> f64` in `crates/01_pure/pure_math/src/pure_math/special_functions/legendre.rs`.
   - Initialize at `1.0 / (4.0 * PI).sqrt()`, apply the normalized diagonal step `((2k + 1) / (2k)).sqrt() * (1 - x^2).sqrt()` (returning `0.0` at poles `|x| == 1.0` when `m > 0`), and run the normalized upward recurrence.
2. **Evaluate `real_spherical_harmonic` directly from `legendre_p_normalized`**:
   - Call `legendre_p_normalized(l, abs_m, cos_theta.clamp(-1.0, 1.0))` directly and multiply by `SQRT_2` and `cos(|m| * phi)` / `sin(|m| * phi)` for `m != 0`, preserving the existing phase convention (Condon-Shortley cancellation).
3. **Scale negative-order `legendre_p_associated` in log-space**:
   - For `m < 0`, evaluate `p_norm = legendre_p_normalized(l, abs_m, xc)`, guard `p_norm == 0.0` before `.ln()` so poles return `0.0` instead of `NaN`, and combine `p_norm.abs().ln()` with `0.5 * (ln(4*PI / (2l + 1)) + ln_gamma(l - |m| + 1) - ln_gamma(l + |m| + 1))` using `super::gamma_beta::ln_gamma` before calling `.exp()`.
   - Remove the unused `factorial_ratio_minus_plus` helper while keeping `m >= 0` `legendre_p_associated`, non-finite input guards, and `|m| > l` guards unchanged.

## Consequences

- `real_spherical_harmonic` remains finite and accurate to high degrees (verified through `l = m = 300`), and negative-order `legendre_p_associated` avoids premature underflow and `NaN` while remaining zero-allocation.
- Public API signatures, low-degree identities, and all downstream callers (`hydrogenic_orbital_cartesian`, `volumetric_studio`) preserve exact compatibility.
