# ADR 20261130: Widen Modular Arithmetic and Add 64-Bit Primality

## Status

Accepted

## Context

Under workspace release settings ([`Cargo.toml`](../../Cargo.toml) `[profile.release]` with `overflow-checks = true` and `panic = "abort"`), several foundational modular arithmetic and number-theory routines in Tier 3 [`pure_math`](../../crates/03_domains/pure_math/README.md) and [`math_explorer_gui`](../../apps/math_explorer_gui/Cargo.toml) exhibited 64-bit overflow traps and invariant violations:

1. **Unwidened `i64` Residues and Unvalidated Moduli in `Fp<P>` and Weierstrass Curves**: [`fields.rs`](../../crates/03_domains/pure_math/src/pure_math/algebra/fields.rs) exposed `pub value: i64`, accepted non-prime or zero moduli without validation, and evaluated `+`, `-`, `*`, `-x`, and inherited [`Ring`](../../crates/00_foundation/math_scalars/src/traits.rs) reference operations in raw `i64` before `.rem_euclid(P)`, aborting on primes $P > 3{,}037{,}000{,}499$ (including generic `Polynomial<Fp<P>>` and `LaurentPolynomial<Fp<P>>` callers). Similarly, [`fp_curve.rs`](../../crates/03_domains/pure_math/src/pure_math/elliptic_curves/weierstrass/fp_curve.rs) and [`modular_bridge.rs`](../../crates/03_domains/pure_math/src/pure_math/elliptic_curves/modular_bridge.rs) summed and subtracted reduced `i64` residues prior to `.rem_euclid(p)`.
2. **Public Unreduced Fields, Platform `usize` Overflow, and Panicking `Monoid` on Cyclic Groups**: [`group.rs`](../../crates/03_domains/pure_math/src/pure_math/algebra/group.rs) exposed public `usize` fields on `CyclicElement` and `Zn<N>`, added residues in platform `usize`, implemented an unconditionally panicking `Monoid::identity()` on dynamic `CyclicElement`, and allowed `Zn::<0>::identity()` to construct an invalid zero-modulus element that subsequently divided by zero in `Semigroup::operate`.
3. **Trial-Division `i * i` `u64` Overflow and GUI Input Capping**: `is_prime` in [`primes.rs`](../../crates/03_domains/pure_math/src/pure_math/number_theory/primes.rs), `prime_factors` and `sigma` in [`ambs.rs`](../../crates/03_domains/pure_math/src/pure_math/number_theory/ambs.rs), and `prime_factors` in [`elliptic_curves/mod.rs`](../../crates/03_domains/pure_math/src/pure_math/elliptic_curves/mod.rs) evaluated `while i * i <= n` in `u64` (overflowing when $i = 4{,}294{,}967{,}297$), looped $2^{32}$ iterations on `ambs::prime_factors(0)`, and overflowed `u64` divisor sums on abundant 64-bit inputs. Consequently, [`factorization.rs`](../../apps/math_explorer_gui/src/tabs/number_theory/factorization.rs) capped synchronous inputs at $10^{13}$ despite advertising Miller-Rabin certification.

## Decision

1. **Encapsulate `Fp<P>` and Widen Prime-Field & Elliptic-Curve Arithmetic to `i128`**:
   - Make `Fp::value` private behind `pub const fn value(&self) -> i64` and add `Fp::<P>::try_new(value: i64) -> Result<Self, NumberTheoryError>` returning `NumberTheoryError::InvalidPrimeModulus { modulus: P }` when $P \le 1$ or $P$ is composite (validated at compile time via `const IS_PRIME_MODULUS: bool`).
   - Assert `Self::IS_PRIME_MODULUS` and reduce all `Fp<P>` arithmetic (`Add`, `Sub`, `Mul`, `Neg`, `Ring::{zero, one, ring_ref_add, ring_ref_sub, ring_ref_mul, ring_ref_neg}`, and `extended_gcd`) through `i128`.
   - Widen all residue sums and differences in `PrimeWeierstrassCurve` ([`fp_curve.rs`](../../crates/03_domains/pure_math/src/pure_math/elliptic_curves/weierstrass/fp_curve.rs)) and `j_invariant_mod_p` ([`modular_bridge.rs`](../../crates/03_domains/pure_math/src/pure_math/elliptic_curves/modular_bridge.rs)) through `mod_reduce` over `i128`.

2. **Encapsulate `Zn<N>` and `CyclicElement` with `u128` Addition**:
   - Hide `CyclicElement::{value, modulo}` and `Zn::value` behind `pub const fn` getters (`value(&self)`, `modulo(&self)`), updating callers such as [`sandpile/algebra.rs`](../../crates/03_domains/domain_physics/src/physics/stat_mech/sandpile/algebra.rs).
   - Widen modular addition in `CyclicElement::try_operate` and `Zn::<N>::operate` to `u128`, assert `N > 0` across `Zn<N>` `Semigroup`, `Monoid`, and `Group` methods (while preserving `Zn::<0>::try_new` returning `Err(NumberTheoryError::ZeroModulus)`), and remove the panicking `impl Monoid for CyclicElement`.

3. **Deterministic 64-Bit Sinclair Miller-Rabin & Stack-Only Brent-Pollard $\rho$**:
   - Replace trial division in [`primes.rs`](../../crates/03_domains/pure_math/src/pure_math/number_theory/primes.rs) with a zero-allocation `pub const fn is_prime(n: u64) -> bool` using small-prime wheel filtering and Jim Sinclair's 7-base deterministic Miller-Rabin witness set (`[2, 325, 9375, 28178, 450775, 9780504, 1795265022]`) over `u128`, and guard `primes_up_to` via `try_primes_up_to` and `MAX_SIEVE_LIMIT` (`NumberTheoryError::SieveLimitExceeded`).
   - Add a zero-allocation stack-only Brent-Pollard $\rho$ kernel (`pollard_rho.rs`) backing `ambs::prime_factors`, `ambs::sigma`, `elliptic_curves::prime_factors`, and `elliptic_curves::psi`, returning empty collections immediately on `0` and `1`, incrementing polynomial constant `c` on trivial cycles (such as $n = 4$ or prime squares), computing `ambs::sigma` multiplicatively in `u128` saturating to `u64::MAX`, and lifting `MAX_SYNC_FACTORIZATION_INPUT` in [`factorization.rs`](../../apps/math_explorer_gui/src/tabs/number_theory/factorization.rs) to `u64::MAX`.

## Consequences

- **Positive**: Eliminates 64-bit modular overflow aborts and zero/composite modulus invariant violations across `Fp<P>`, `Zn<N>`, `CyclicElement`, `Polynomial<Fp<P>>`, `LaurentPolynomial<Fp<P>>`, `FpWeierstrassCurve<P>`, `PrimeWeierstrassCurve`, `is_prime`, `prime_factors`, `sigma`, and `FactorizationTool` up to `u64::MAX` while maintaining zero dynamic heap allocations in verified kernels.
- **Trade-offs**: Encapsulating `.value` / `.modulo` behind getters and removing the broken `Monoid` implementation on `CyclicElement` updates the certified `pure_math` public API surface and regenerated [`api_baseline.json`](../../apps/unified_verification/api_baseline.json).
