# Domain Computer Science (`domain_cs`)

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated-2f81f7.svg)

Arena-backed post-quantum cryptography (NIST FIPS 203 `ML-KEM`, `ML-DSA`, constant-time `ECDSA`/`EdDSA`, bilinear pairings), channel error-correction and entropy codecs (`CRC-32`, Hamming `SECDED`, `GF(2^8)` Reed-Solomon, `LDPC`, Polar, Duda `rANS`/`tANS`), and formal verification solvers (Tseitin `CNF`, watched-literal `CDCL` `SAT`, difference-logic `SMT`, automata, and `CTL`/`LTL` model checking) executing with zero heap allocations in hot loops.

> **Maturity Tier:** `Validated` — deterministic computer science solvers backed by canonical mathematical specifications (`docs/math_specs/domain_cs.md`), zero-allocation hot loops under `VerifiedAllocator`, and deterministic test vectors.

## 1. Overview & Architecture

The `domain_cs` crate provides an isolated Tier 3 Computer Science vertical depending strictly on Tier 0–1 foundations (`math_diagnostics`, `math_memory`, `math_rng`, `math_scalars`, `verified_engine`, `math_commons`, `pure_math`), with zero peer `domain_*` dependencies.

### Module Structure

- **`cs::cryptography`**: NIST FIPS 203 `ML-KEM-512/768/1024`, `ML-DSA-44/65/87`, constant-time 256-bit `ECDSA` (P-256) and `EdDSA` (Ed25519), and bilinear Tate pairings over $\mathbb{F}_{p^2}$.
- **`cs::coding`**: IEEE 802.3 `CRC-32`, extended Hamming `SECDED`, `GF(2^8)` Reed-Solomon, binary `LDPC` belief propagation, Arıkan `Polar` successive cancellation, and Duda `rANS`/`tANS` entropy coding.
- **`cs::formal_verification`**: Tseitin `CNF` transformation, watched-literal `CDCL` `SAT`, difference-logic `SMT`, `DFA`/`NFA` automata, and `CTL`/`LTL` Kripke model checking.

---

## 2. Developer Instructions

```rust
# use domain_cs::__doctest_facade as oxidizemath;
use oxidizemath::cs::CsScratch;
use oxidizemath::cs::coding::{crc32_ieee, hamming_secded_decode, hamming_secded_encode};

let checksum = crc32_ieee(b"123456789");
assert_eq!(checksum, 0xCBF4_3926);

let codeword = hamming_secded_encode(0x0B).expect("4-bit nibble");
let corrupted = codeword ^ (1 << 3);
let decoded = hamming_secded_decode(corrupted).expect("single-bit repair");
assert_eq!(decoded.data, 0x0B);
assert_eq!(decoded.corrected_bit, Some(3));

let mut scratch = CsScratch::with_capacity(64 * 1024);
assert!(scratch.byte_capacity() >= 64 * 1024);
scratch.reset();
```

---

## 3. Ecosystem Integration

`domain_cs` is re-exported through `oxidizemath::cs` and `math_explorer::cs` under the isolated `cs` Cargo feature flag.
