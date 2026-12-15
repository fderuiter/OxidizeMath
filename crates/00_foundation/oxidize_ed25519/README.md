# `oxidize_ed25519`

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated-0969da.svg)

> **Maturity Tier:** `Validated` — zero-dependency, `#![no_std]`, `#![forbid(unsafe_code)]`, constant-time RFC 8032 Ed25519 and FIPS 180-4 SHA-512 primitives shared across native CLI tools, domain kernels, and `wasm32` targets.

## 1. Overview & Security Properties

`oxidize_ed25519` is a Tier 0 (`crates/00_foundation`) cryptographic foundation crate with zero external dependencies and zero dynamic heap allocations in its default `#![no_std]` configuration.

- **Constant-Time Arithmetic**: Radix-$2^{51}$ field arithmetic over $\mathbb{F}_{2^{255}-19}$ uses fixed addition chains for inversion ($p - 2$) and $(p - 5)/8$ exponentiation, a constant-time Montgomery ladder with `ct_swap` for scalar multiplication, and branchless masked subtraction for scalar reduction modulo $L$.
- **Small-Order Torsion Rejection**: `ed25519_verify` enforces canonical point decoding ($y < p$, on-curve, non-negative zero), canonical scalar bounds ($S < L$), and cofactor-8 small-order public key rejection (rejecting the identity point and all 7 non-trivial torsion points).
- **Safe Secret Zeroization**: Sensitive intermediates (expanded seeds, clamped scalars, nonces, SHA-512 block buffers and message schedules) are cleared on drop using `#![forbid(unsafe_code)]` zeroization guards backed by `core::hint::black_box` and a compiler fence.

## 2. Developer Instructions

```rust
use oxidize_ed25519::{
    decode_hex_fixed, ed25519_public_key, ed25519_sign, ed25519_verify, sha512,
};

let seed: [u8; 32] =
    decode_hex_fixed("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        .expect("valid 32-byte hex seed");
let public_key = ed25519_public_key(&seed);
let signature = ed25519_sign(&seed, b"");
assert!(ed25519_verify(&public_key, b"", &signature));
assert!(!ed25519_verify(&public_key, b"tampered", &signature));

let digest = sha512(b"abc");
assert_eq!(digest[0], 0xdd);
```

## 3. Developer Verification

```bash
cargo check -p oxidize_ed25519 --no-default-features
cargo test -p oxidize_ed25519 --all-features
cargo check -p oxidize_ed25519 --target wasm32-unknown-unknown --no-default-features
```
