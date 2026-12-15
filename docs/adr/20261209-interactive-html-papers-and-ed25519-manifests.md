# ADR 20261209: Interactive HTML5 + MathML Academic Papers & Ed25519 Signed Verification Manifests

## Status

Accepted (2026-12-09)

## Context

OxidizeMath publishes academic manuscripts in `papers/*.tex` alongside an interactive WebAssembly explorer (`apps/math_explorer_gui`) and a build-time verification manifest (`Verification_Certificate.json`). Previously:

1. Manuscripts were published only as static PDFs, requiring readers to switch contexts manually to launch the corresponding WebAssembly simulations.
2. `Verification_Certificate.json` carried verification metrics, Tier 5 interval bounds, and Tier 6 Lean 4 proof digests, but lacked cryptographic provenance metadata and signatures; CI signing steps were placeholder `echo` commands.

## Decision

1. **Pure-Rust LaTeX-to-HTML5 + Presentation MathML Compiler (`apps/xtask`)**:
   - Added a zero-external-dependency LaTeX-to-HTML5 + Presentation MathML compiler (`apps/xtask/src/papers/html_compiler.rs`, `html_inline.rs`, `latex_math.rs`, `bib_parser.rs`, `sim_embeds.rs`, `paper_embed_js.rs`) that deterministically compiles all `papers/*.tex` manuscripts with resolved `papers/references.bib` citations into `papers/output/html/` and `docs/papers/`.
   - Each compiled paper embeds an accessible lazy-loaded same-origin simulation sandbox (`<figure class="sim-sandbox">`) controlled by external `paper-embed.js` enforcing at most one active WebGL `<iframe>` at a time and hydrating `../index.html#tab=<tab>&tool=<tool>&state=<state>`.
   - Updated CSP in `apps/math_explorer_gui/index.html`, `Trunk.toml`, and paper pages to permit same-origin framing (`frame-src 'self'` and header `frame-ancestors 'self'`) without permitting inline scripts or external origins.

2. **Pure-Rust RFC 8032 Ed25519 & SHA-512 Certificate Provenance (`crates/01_pure/oxidize_traceability`)**:
   - Implemented pure-Rust, `wasm32`-compatible FIPS 180-4 SHA-512 (`sha512.rs`), RFC 8032 Ed25519 (`ed25519.rs`), and canonical certificate signing/verification (`certificate_crypto.rs`) in `oxidize_traceability` without adding external dependencies.
   - Extended `VerificationCertificate` and `IntegrityReport` to schema v2 (21 keys) with `schema_version`, `git_commit_sha`, `commit_timestamp` (from `git show`, never wall-clock `SystemTime::now()`), `artifact_digests`, `public_key`, and `signature`.
   - Enforced fail-closed Ed25519 signature verification in `unified_verification` (`check-certificate`, `sign-certificate`, `verify-certificate`), `math_explorer_gui` (`TraceabilityTab`, `proof_panel`), `.github/workflows/ci.yml`, and `scripts/ci/assemble_pages_site.sh`.

## Consequences

- Every paper in the catalog and GUI Traceability Portal now offers Interactive HTML, PDF, and `.tex` source links.
- Any tampering with `Verification_Certificate.json` fields or bound artifacts fails closed in CLI, CI, and WASM/native GUI.
- Public API additions in `oxidize_traceability` are recorded in `api_baseline/`.

## Addendum (2026-12-14): Promotion to Tier 0 Foundation Crate (`oxidize_ed25519`)

- Promoted the pure-Rust, zero-external-dependency RFC 8032 Ed25519 and FIPS 180-4 SHA-512 primitives from `crates/01_pure/oxidize_traceability` to a shared Tier 0 foundation crate at `crates/00_foundation/oxidize_ed25519` (`#![no_std]`, `#![forbid(unsafe_code)]`, `wasm_target = true`).
- Hardened the shared implementation with constant-time field inversion/exponentiation addition chains, a constant-time Montgomery ladder (`ct_swap`), branchless masked scalar reduction modulo $L$, RAII secret zeroization (`SecretBytes`), and cofactor-8 small-order torsion public key rejection in `ed25519_verify`.
- Both `crates/01_pure/oxidize_traceability` (preserving all public re-exports and schema v2 certificate wire compatibility) and `crates/03_domains/domain_cs` (replacing its non-standard SHAKE256 twisted Edwards arithmetic with thin RFC 8032 adapters) now delegate to `oxidize_ed25519`.

