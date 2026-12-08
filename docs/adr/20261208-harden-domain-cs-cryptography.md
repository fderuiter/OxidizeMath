# ADR 20261208: Harden `domain_cs` Cryptography Primitives in Place

## Status

Accepted

## Context

A cryptographic soundness and side-channel audit of `domain_cs::cs::cryptography` identified six defects spanning Ed25519, ML-DSA, ML-KEM, and Tate pairings:

1. **Ed25519 Verification (`ed25519.rs`)**: `ed25519_verify` checked only `sig.s < L`, omitting canonical `< ED25519_P` coordinate validation, twisted Edwards on-curve membership checks, and small-order public key rejection (`[8]A != O`). This allowed forged signatures under the identity point `(0, 1)` and small-order public keys.
2. **ML-DSA Signing Timing (`ml_dsa.rs`)**: `check_sign_bounds` exited early on `z` and `r0` norm failures, creating secret-dependent control-flow leaks across `s1` and `s2` polynomials.
3. **ML-DSA Sampling & Malleability (`ml_dsa_poly.rs`)**: `sample_bounded_eta` reduced raw bytes via `% (2 * eta + 1)`, introducing modulo bias relative to FIPS 204 nibble rejection sampling. `unpack_polys` reduced 32-bit words modulo `ML_DSA_Q` instead of rejecting non-canonical encodings `>= ML_DSA_Q`, breaking strong unforgeability (SUF-CMA).
4. **ML-KEM Key Validation (`ml_kem.rs`, `ml_kem_poly.rs`)**: `ml_kem_encaps_derand_in_place` omitted the FIPS 203 Section 7.2 encapsulation key modulus check, and `byte_decode_d` reduced 12-bit values via `val % 3329` instead of rejecting values `>= 3329`.
5. **ML-KEM Secret-Dependent Division (`ml_kem_poly.rs`)**: `compress_d` used variable-time integer division `num / q` on secret decryption outputs (KyberSlash), and `ntt_in_place`, `intt_in_place`, and `multiply_ntts` used `% q` reductions.
6. **Tate Pairing Overflow & Bilinearity (`pairings.rs`)**: `Fp2Element::mul` and `Fp2Element::inv` summed unreduced `u128` products and overflowed for primes `p > 2^63.5`. `tate_pairing` omitted vertical line denominators $v_{2T}(Q)$ and $v_{T+P}(Q)$ in Miller's loop, breaking bilinearity for extension points $Q$ with $x_Q.c_1 \neq 0$.

## Decision

1. Add a private `ct_ops.rs` helper module under `crates/03_domains/domain_cs/src/cs/cryptography/` providing constant-time Barrett reduction (`ct_barrett_reduce_3329`), constant-time Barrett division (`ct_div_3329`), branchless modular addition/subtraction/comparison, and canonical word/12-bit decoders.
2. Update `ed25519_verify` in [`ed25519.rs`](../../crates/03_domains/domain_cs/src/cs/cryptography/ed25519.rs) to verify canonical `< ED25519_P` coordinates, twisted Edwards on-curve membership for both `public_key` and `sig.R`, and `[8]A != O` before checking the signature equation.
3. Update `check_sign_bounds` in [`ml_dsa.rs`](../../crates/03_domains/domain_cs/src/cs/cryptography/ml_dsa.rs) to evaluate all `l + k` polynomials with a branchless rejection mask and zero early `Ok(false)` returns.
4. Replace modulo sampling in `sample_bounded_eta` with FIPS 204 `CoeffFromHalfByte` nibble rejection sampling and return `Err(CryptoError::VerificationFailed)` from `unpack_polys` in [`ml_dsa_poly.rs`](../../crates/03_domains/domain_cs/src/cs/cryptography/ml_dsa_poly.rs) whenever any 32-bit word is `>= ML_DSA_Q`.
5. Add FIPS 203 Section 7.2 encapsulation key modulus validation in `ml_kem_encaps_derand_in_place` ([`ml_kem.rs`](../../crates/03_domains/domain_cs/src/cs/cryptography/ml_kem.rs)), reject 12-bit values `>= 3329` with `CryptoError::InvalidParameter` in `byte_decode_d`, and replace `/` and `%` in `compress_d`, `ntt_in_place`, `intt_in_place`, and `multiply_ntts` ([`ml_kem_poly.rs`](../../crates/03_domains/domain_cs/src/cs/cryptography/ml_kem_poly.rs)) with constant-time Barrett helpers from `ct_ops.rs`.
6. Reduce each `u128` product modulo `p` before adding or subtracting in `Fp2Element::mul` and `Fp2Element::inv`, and accumulate vertical line denominators into a separate `f_den` accumulator with a single inversion before final exponentiation in `tate_pairing` ([`pairings.rs`](../../crates/03_domains/domain_cs/src/cs/cryptography/pairings.rs)).

## Consequences

- **Positive**: Closes Ed25519 forgery and small-order attacks, restores ML-DSA SUF-CMA canonicality and FIPS 204 unbiased sampling, enforces FIPS 203 Section 7.2 key validation, eliminates KyberSlash variable-time division on secret ML-KEM intermediates, prevents `u128` overflow in `Fp2Element` arithmetic for large primes, and restores Tate pairing bilinearity across all extension points.
- **Neutral**: Preserves all public signatures in `domain_cs` (`check-api-drift` passes with zero diff against `apps/unified_verification/api_baseline/domain_cs.json`), keeps all `#[verified_engine::verified]` kernels zero-allocation on host and `wasm32`, and adds zero new crate dependencies.
