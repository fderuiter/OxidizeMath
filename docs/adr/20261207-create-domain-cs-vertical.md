# ADR 20261207: Create Standalone Tier 3 `domain_cs` Crate with PQC, Coding, and Formal Verification Solvers

## Status

Accepted

## Context

Prior to this decision, OxidizeMath contained 40 workspace crates across five architectural tiers, with `pure_math` providing 63-bit finite fields (`Fp<P>`), generic `Polynomial<T>`, and small-prime elliptic curves (`MAX_LATTICE_PRIME = 997`), but lacked constant-time multi-limb modular arithmetic, slice-backed Number Theoretic Transforms, constant-time projective curve ladders, and a Computer Science domain vertical covering post-quantum cryptography, channel/entropy coding, and formal verification.

## Decision

1. **Extend `pure_math` with Constant-Time Cryptographic Primitives**:
   - `pure_math::algebra::fields`: add fixed-limb constant-time `MontgomeryLimbs<const LIMBS: usize>`, `MontgomeryContext<const LIMBS: usize>`, and constant-time exponentiation/inversion helpers alongside existing `Fp<P>`.
   - `pure_math::algebra::polynomial`: add slice-backed radix-2 forward/inverse NTT transforms (`ntt_forward_in_place`, `ntt_inverse_in_place`), cyclotomic ring reduction (`cyclotomic_reduce_in_place`), and negacyclic multiplication (`ntt_mul_negacyclic_in_place`) alongside `Polynomial<T>`.
   - `pure_math::elliptic_curves`: add constant-time projective curve ladders (`ProjectivePoint<LIMBS>`, `ConstantTimeWeierstrassCurve<LIMBS>`) alongside `weierstrass.rs` and `modular_fp.rs`, preserving `MAX_WEIERSTRASS_PRIME` and `MAX_LATTICE_PRIME = 997` helpers intact.

2. **Create Isolated Tier 3 [`domain_cs`](../../crates/03_domains/domain_cs/README.md)**:
   - Establish `crates/03_domains/domain_cs` (`Validated` maturity tier, `wasm_target = true`, `theory_verified = true`, `facade_module = "cs"`) depending strictly on Tier 0–1 crates (`math_diagnostics`, `math_memory`, `math_rng`, `math_scalars`, `scientific_metadata`, `verified_engine`, `pure_math`) with zero sideways `domain_* -> domain_*` edges.
   - Provide `CsScratch` over `math_memory::OwnedByteArena` implementing `SolverWorkspace` so hot `*_in_place` routines execute with zero heap allocations under `VerifiedAllocator`.
   - Organize solvers into three focused submodules:
     - `cs::cryptography`: NIST FIPS 203 `ML-KEM-512/768/1024`, NIST FIPS 204 `ML-DSA-44/65/87`, constant-time 256-bit `ECDSA` (P-256) and `EdDSA` (Ed25519), and bilinear Tate pairings over $\mathbb{F}_{p^2}$.
     - `cs::coding`: `CRC-32` (IEEE 802.3), Hamming `SECDED`, `GF(2^8)` Reed-Solomon, binary `LDPC` min-sum belief propagation, Arıkan `Polar` successive-cancellation decoding, and Duda `rANS` / `tANS` asymmetric numeral systems.
     - `cs::formal_verification`: Tseitin `CNF` encoding, watched-literal `CDCL` `SAT`, difference-logic `SMT` (`QF_IDL` + lazy `DPLL(T)`), `DFA`/`NFA` automata construction/minimization, and `CTL`/`LTL` Kripke model checking.
   - Define `CryptoError`, `CodingError`, `FormalVerificationError`, and `#[non_exhaustive]` `CsDomainError` implementing `math_diagnostics::Diagnostic`.

3. **Wire Feature-Isolated Facades and Verification Gates**:
   - Wire the `cs` Cargo feature into `oxidizemath`, `math_explorer`, `scientific_verification`, and `markdown_tests`, keeping `cs` isolated from all sibling `domain_*` crates.
   - Register `domain_cs` and `cs` across `Cargo.toml`, `traceability.toml`, `verification_whitelist.toml`, `maturity.rs`, `api_drift/facade_context.rs`, `doc_audit/facade_imports.rs`, `xtask/src/staged/tests.rs`, [`docs/math_specs/domain_cs.md`](../math_specs/domain_cs.md), [`docs/architecture/system_overview.md`](../architecture/system_overview.md), and the regenerated API baseline shards.

## Consequences

- **Positive**: Downstream Rust users can enable `oxidizemath = { features = ["cs"] }` to compile verified zero-allocation cryptography, coding theory, and formal verification solvers without pulling in unrelated scientific domains.
- **Positive**: Reuses `OwnedByteArena`, `OxidizeRng`, and constant-time `pure_math` arithmetic primitives without duplicating foundational math crates.
- **Trade-offs**: Workspace crate count increases from 40 to 41 crates, recorded across `traceability.toml`, `api_baseline.json`, and `Verification_Certificate.json`.
