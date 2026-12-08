# Domain Computer Science (`domain_cs`)

[![OxidizeMath Architecture](https://img.shields.io/badge/tier-03__domains-blue)](../../README.md)
[![Maturity](https://img.shields.io/badge/maturity-Validated-brightgreen)](../../../traceability.toml)

> **Maturity Tier:** `Validated` — zero-allocation 3D geometry & isosurface extraction, computer vision, digital signal processing, sublinear streaming sketches, distributed systems, post-quantum cryptography (NIST FIPS 203 `ML-KEM`, `ML-DSA`, constant-time `ECDSA`/`EdDSA`, bilinear pairings), channel/entropy codecs (`CRC-32`, Hamming `SECDED`, `GF(2^8)` Reed-Solomon, `LDPC`, Polar, Duda `rANS`/`tANS`), and formal verification solvers (Tseitin `CNF`, watched-literal `CDCL` `SAT`, difference-logic `SMT`, automata, `CTL`/`LTL` model checking) backed by canonical mathematical specifications (`docs/math_specs/domain_cs.md`) and `VerifiedAllocator` proofs.

## 1. Overview & Architecture

The `domain_cs` crate provides an isolated Tier 3 Computer Science library depending strictly on Tier 0–2 substrates (`math_diagnostics`, `math_memory`, `math_rng`, `math_scalars`, `verified_engine`, `oxidize_core`, `math_commons`, `pure_math`, `engine_linalg`, `engine_spectral`), with zero sideways peer `domain_*` edges.

### Module Structure

- **`cs::geometry`**: Volumetric Marching Cubes `isosurface` extraction (`MarchingCubes`, `VoxelGrid`, `IsosurfaceWorkspace`, capped/solid closure) alongside `FlatBvh` re-exports from `oxidize_core::mesh`.
- **`cs::vision`**: Kabsch-Umeyama alignment, `FlatBvh`-backed point-to-plane `ICP`, pinhole camera calibration, DLT + RANSAC homographies, 8-point fundamental/essential matrices, and linear DLT triangulation.
- **`cs::dsp`**: Arena-backed `StftWorkspace` (`stft_into`, COLA `istft_into`), `MelFilterbank` & `MFCC`, Audio EQ Cookbook `BiquadFilter`, `ButterworthIir`, windowed-sinc `FirFilter`, and Levinson-Durbin `LPC`.
- **`cs::streaming`**: Deterministic `HyperLogLog`, `CountMinSketch`, `BloomFilter`, static `XorFilter`, `TDigest`, and `KllSketch` over `OwnedByteArena`.
- **`cs::systems`**: Open and closed Jackson networks (`engine_linalg`), bounded `VectorClock` partial orders, and `QuorumSystem` intersection analyzers.
- **`cs::cryptography`**: NIST FIPS 203 `ML-KEM-512/768/1024`, `ML-DSA-44/65/87`, constant-time 256-bit `ECDSA` (P-256) and `EdDSA` (Ed25519), and bilinear Tate pairings over $\mathbb{F}_{p^2}$.
- **`cs::coding`**: IEEE 802.3 `CRC-32`, extended Hamming `SECDED`, `GF(2^8)` Reed-Solomon, binary `LDPC` belief propagation, Arıkan `Polar` successive cancellation, and Duda `rANS`/`tANS` entropy coding.
- **`cs::formal_verification`**: Tseitin `CNF` transformation, watched-literal `CDCL` `SAT`, difference-logic `SMT`, `DFA`/`NFA` automata, and `CTL`/`LTL` Kripke model checking.

---

## 2. Developer Instructions

```rust
# use domain_cs::__doctest_facade as oxidizemath;
use oxidizemath::cs::CsScratch;
use oxidizemath::cs::coding::{crc32_ieee, hamming_secded_decode, hamming_secded_encode};
use oxidizemath::cs::streaming::HyperLogLog;

let mut hll = HyperLogLog::new(10).expect("valid HLL precision");
for i in 0..1000_u64 {
    hll.insert_u64(i);
}
let est = hll.estimate();
assert!((est - 1000.0).abs() / 1000.0 < 0.15);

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
