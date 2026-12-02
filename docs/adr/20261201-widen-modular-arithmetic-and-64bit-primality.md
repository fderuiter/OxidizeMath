# ADR 20261201: Widen Modular Arithmetic and Add 64-Bit Primality

## Status

Accepted (extends [ADR 20261123](20261123-validate-tool-loaders-and-harden-solver-arithmetic.md) and [ADR 20261124](20261124-stack-core-errors-and-fallible-companion-apis.md))

## Context

Under the workspace `[profile.release]` configuration (`overflow-checks = true` and `panic = "abort"` in [`Cargo.toml`](../../Cargo.toml)), several algebraic and number-theoretic primitives in [`pure_math`](../../crates/03_domains/pure_math/README.md) and [`math_explorer_gui`](../../apps/math_explorer_gui/Cargo.toml) suffered from scalar overflow, unvalidated modulus invariants, and trial-division bottlenecks:

1. **Raw `i64` Finite-Field Overflow & Public Residue Fields (`Fp<P>`, `PrimeWeierstrassCurve`, `modular_bridge`)**: `Fp<P>` exposed `pub value: i64`, accepted `P <= 1` and composite moduli without validation, and evaluated `+`, `-`, `*`, `-x`, and `extended_gcd` in raw `i64` before `rem_euclid(P)`, aborting for primes $P > \lfloor\sqrt{2^{63}-1}\rfloor = 3{,}037{,}000{,}499$ (including `Polynomial<Fp<P>>` and `LaurentPolynomial<Fp<P>>` via `math_scalars::Ring`). Likewise, `PrimeWeierstrassCurve` and `j_invariant_mod_p` summed `i64` residues prior to `rem_euclid(p)`.
2. **Unchecked Cyclic Moduli & Platform `usize` Overflow (`Zn<N>`, `CyclicElement`)**: `Zn<N>` and `CyclicElement` exposed `pub value: usize` / `pub modulo: usize`, added residues in platform `usize` (overflowing near `usize::MAX` on both 32-bit `wasm32` and 64-bit native targets), allowed `Zn::<0>::identity()` to construct an invalid element that divided by zero in `Zn::<0>::operate`, and implemented `Monoid` on `CyclicElement` with an unconditional `panic!` in `CyclicElement::identity()`.
3. **64-Bit Trial-Division Overflow & GUI Factorization Cap (`primes`, `ambs`, `elliptic_curves`, `FactorizationTool`)**: `primes::is_prime`, `ambs::prime_factors`, and `elliptic_curves::prime_factors` evaluated `while i * i <= n` in `u64`, overflowing at $i = 4{,}294{,}967{,}297$ for primes above $(2^{32}-5)^2 = 18{,}446{,}744{,}030{,}759{,}878{,}681$. `ambs::prime_factors(0)` looped $2^{32}$ times before panicking, `ambs::sigma` overflowed `u64` on abundant 64-bit inputs, `primes_up_to` performed unchecked `(limit + 1) as usize` allocations and float `sqrt` bounds, and `FactorizationTool` capped synchronous inputs at `10_000_000_000_000` despite advertising Miller-Rabin certification.

## Decision

1. **Prime-Validated `Fp<P>` & `i128` Weierstrass Reduction (`pure_math`)**:
   - Encapsulate `Fp<P>::value` behind `pub const fn value(&self) -> i64`, add `NumberTheoryError::InvalidPrimeModulus { modulus: i64 }`, and expose `Fp::try_new(value: i64) -> Result<Self, NumberTheoryError>` verifying `P > 1 && is_prime(P as u64)` via compile-time const evaluation (`Self::IS_VALID_PRIME`).
   - Enforce prime `P > 1` across `Fp::new` and algebraic trait implementations while widening `Add`, `Sub`, `Mul`, `Neg`, and `extended_gcd` to `i128`.
   - Widen intermediate residue sums and differences in `PrimeWeierstrassCurve` ([`fp_curve.rs`](../../crates/03_domains/pure_math/src/pure_math/elliptic_curves/weierstrass/fp_curve.rs)) and `j_invariant_mod_p` / `frobenius_discriminant` ([`modular_bridge.rs`](../../crates/03_domains/pure_math/src/pure_math/elliptic_curves/modular_bridge.rs)) to `i128` via `mod_reduce`.
2. **Encapsulated `Zn<N>` & `CyclicElement` with `u128` Addition (`pure_math`, `domain_physics`)**:
   - Hide `Zn<N>::value` and `CyclicElement::{value, modulo}` behind `pub const fn` getters, widen modular additions to `u128`, enforce `N > 0` across `Zn<N>::operate`, `Zn<N>::identity`, and `Zn<N>::inverse` (retaining `Err(NumberTheoryError::ZeroModulus)` on `Zn::<0>::try_new`), remove the panicking `impl Monoid for CyclicElement`, and update `SandpileElement::zn_homomorphism` in [`sandpile/algebra.rs`](../../crates/03_domains/domain_physics/src/physics/stat_mech/sandpile/algebra.rs) to call `k.value()`.
3. **Deterministic 64-Bit Sinclair Miller-Rabin, Guarded Sieve, and Iterative Brent-Pollard Rho (`pure_math`, `math_explorer_gui`)**:
   - Replace trial division in [`primes.rs`](../../crates/03_domains/pure_math/src/pure_math/number_theory/primes.rs) with `pub const fn is_prime(n: u64) -> bool` using Jim Sinclair's 7 deterministic 64-bit Miller-Rabin bases (`[2, 325, 9375, 28178, 450775, 9780504, 1_795_265_022]`) over `u128` with zero heap allocations, and guard `primes_up_to` via `MAX_SIEVE_LIMIT = 16_777_216`, `try_primes_up_to`, `u64::isqrt`, and checked index stepping.
   - Implement stack-only iterative Brent-Pollard rho (`factor_u64_into` with batched GCD, step backtracking, square splitting, and polynomial constant `c` increments on trivial cycles) backing both `ambs::prime_factors` and `elliptic_curves::prime_factors` (returning empty collections on `0` and `1`), and compute `ambs::sigma` from prime-power sums in `u128` saturating to `u64::MAX`.
   - Lift `MAX_SYNC_FACTORIZATION_INPUT` to `u64::MAX` in [`factorization.rs`](../../apps/math_explorer_gui/src/tabs/number_theory/factorization.rs) and format export cells above `i64::MAX` without signed truncation.

## Consequences

- **Positive**: Eliminates release-mode arithmetic aborts across 64-bit prime fields (`Fp::<4_294_967_291>` through `Fp::<9_223_372_036_854_775_783>`), polynomial/Laurent rings over `Fp<P>`, Weierstrass elliptic curves, `Zn<N>`, `CyclicElement`, `is_prime`, `prime_factors`, `sigma`, and `FactorizationTool` up to `u64::MAX` (`18_446_744_073_709_551_615`), while preserving zero-allocation `VerifiedEngine` execution on `Fp<P>`, `Zn<N>`, `is_prime`, and `sigma`.
- **Trade-offs**: External callers reading `.value` or `.modulo` directly migrate to `.value()` / `.modulo()` getters, `CyclicElement` no longer implements `Monoid` (whose static `identity()` previously panicked unconditionally), and [`api_baseline.json`](../../apps/unified_verification/api_baseline.json) is refreshed to reflect the encapsulated getters, `Fp::try_new`, `pub const fn is_prime`, and `try_primes_up_to`.
