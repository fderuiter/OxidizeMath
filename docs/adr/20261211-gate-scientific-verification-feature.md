# ADR 20261211: Gate `scientific_verification` Behind Optional Cargo Feature

## Status

Accepted

## Context

`apps/unified_verification/Cargo.toml` previously linked `scientific_verification` unconditionally on all native targets. Because `scientific_verification` links all 29 workspace math, engine, and domain crates, every static lint or pre-commit check (`xtask lint-staged`, `batch-static`, `check-dag`, `check-docs`, `lint-workflows`, `check-profiles`, etc.) compiled the full mathematical workspace and rebuilt `unified_verification` whenever any math crate changed—even though only 4 of 128 source files in `apps/unified_verification/src/` called `scientific_verification`.

Furthermore, `crates/04_bindings/scientific_verification/src/lean_proofs.rs` depended only on `oxidize_traceability` and `std` (zero math crates), yet forced `apps/unified_verification/src/maturity.rs` to pull in `scientific_verification` solely for Tier 6 Lean 4 kernel verification.

## Decision

1. Move `lean_proofs` (`LeanVerificationSummary`, `verify_lean_proofs_in_workspace`, `verify_lean_proofs`, `verify_and_digest_lean_proofs`, and its tests) into `crates/01_pure/oxidize_traceability/src/lean_proofs.rs`, re-exporting it from `crates/04_bindings/scientific_verification/src/lean_proofs.rs` for backwards compatibility and removing the now-unused `syn` dependency from `scientific_verification`.
2. Declare `scientific_verification` as an optional native dependency in `apps/unified_verification/Cargo.toml` behind an off-by-default `scientific = ["dep:scientific_verification"]` feature, and add a dedicated `[[bin]]` target `unified_verification_scientific` (`required-features = ["scientific"]`) with `default-run = "unified_verification"` so static and scientific binaries never clobber each other in `target/debug/`.
3. Gate live `scientific_verification` calls in `pyramid_cli.rs`, `domain_coverage.rs`, and `report/trust.rs` behind `#[cfg(all(not(target_arch = "wasm32"), feature = "scientific"))]`:
   - Static manifest domain coverage and Lean 4 proof digest/binding checks continue to run in default static builds.
   - Scientific-only CLI verbs (`verify-pyramid`, `verify-tier1` through `verify-tier6`, `verify-suite`, `check-certificate --output-cert`, `--write`, and `--update-trust`/`--write-trust`) fail closed immediately in static-only builds with an explicit `--features scientific` remediation message.
4. Update `apps/xtask/src/gates.rs`, `apps/xtask/src/pyramid.rs`, `apps/xtask/src/papers/bundle.rs`, modular CI workflows (`.github/workflows/ci-preflight.yml`, `ci-native.yml`, `ci-artifacts.yml`), and `scripts/ci/sign_and_verify_cert.sh` to build static gates with default features and scientific gates with `--features scientific`.

## Consequences

- Default builds of `unified_verification` resolve to 5 workspace crates instead of 34, eliminating `unified_verification` rebuilds on math-only commits during `xtask lint-staged` and static gates.
- All scientific pyramid, Tier 1 solver coverage, Tier 5 interval enclosure, certificate emission, and `verify-suite` gates continue to execute unchanged under `--features scientific` in CI and local `xtask` runs.
- `oxidize_traceability` exposes `oxidize_traceability::lean_proofs`, reflected in the regenerated `apps/unified_verification/api_baseline/` shard.
