# ADR: Structured `oxidize-cli` Commands, Parameterized Examples, and Central `benchmarks` Crate

## Status

Accepted (2026-12-09)

## Context

`apps/oxidize-cli` previously shipped only a minimal version banner alongside 32 standalone example binaries, leaving headless users without a structured CLI to list solvers, execute bounded Tier 2/Tier 3 computations from JSON/CSV files, validate golden fixtures, or verify `Verification_Certificate.json` and `SHA256SUMS` manifests offline in air-gapped environments. Meanwhile, solver benchmarks were scattered across individual crates without a unified Criterion + `iai-callgrind` performance suite or release packaging for `oxidize-cli` binaries.

## Decision

1. **Zero-`clap` Structured `oxidize-cli`**:
   - Implemented `list-solvers`, `run`, `check-fixtures`, and `verify-certificate` using `std::env::args`, `serde`, and `serde_json` to keep the dependency footprint minimal and satisfy `verification_whitelist.toml` duplicate-crate-family budgets.
   - All solver execution in `run` routes strictly through the `oxidizemath` facade and caps grid dimensions, iteration budgets, and tolerances against `oxidizemath::registry::{MAX_GRID_SIZE, MAX_ITERATIONS, TOLERANCE_STANDARD}`.
   - `verify-certificate` performs offline, air-gapped verification of standalone 15-key `Verification_Certificate.json` payloads, embedded `traceability_manifest.json` certificates, quality/pyramid bounds, Lean 4 proof digests, and `SHA256SUMS` checksums via `oxidize_traceability`.
2. **Parameterized Examples**:
   - Added a shared `apps/oxidize-cli/examples/common/mod.rs` helper wired across all 32 registered examples so every example accepts optional `--input <path>` and `--output <path>` flags while preserving `MATH_EXPLORER_SMOKE=1` scaling.
3. **Central `apps/benchmarks` Crate**:
   - Added `apps/benchmarks` (`tier = "apps"`, `release_role = "internal"`, `facade_role = "none"`, `traceability = false`, binary-only so `api_baseline.json` remains unchanged).
   - Provides Criterion benchmarks covering all 6 Tier 2 engines (`engines_criterion`) and all 13 Tier 3 domains (`domains_criterion`), plus Linux-gated `iai-callgrind` instruction-count benchmarks (`solvers_callgrind`) that smoke-execute under `cfg(test)` so `xtask check-benches` succeeds without requiring an external `iai-callgrind-runner` binary in `$PATH`.
4. **CI & Release Packaging**:
   - Extended `.github/workflows/ci.yml` (`build-native` and `package`), `scripts/ci/package_cli.sh`, and `scripts/ci/prepare_release_assets.sh` to verify `solvers_callgrind` compilation and `oxidize-cli check-fixtures` on Linux and to package Linux, macOS, and Windows `oxidize-cli` archives alongside `Verification_Certificate.json` and consolidated `SHA256SUMS`.

## Consequences

- Headless and air-gapped users gain deterministic CLI solver execution, golden fixture checks, and offline certificate/checksum verification without pulling `clap` into the dependency graph.
- All 19 solver crates (6 Tier 2 engines + 13 Tier 3 domains) are covered by a central benchmark crate that integrates with `xtask check-benches` and CI.
- `iai-callgrind` introduces two informational unmaintained advisories (`RUSTSEC-2025-0141` for `bincode` and `RUSTSEC-2026-0173` for `proc-macro-error2`), scoped to Linux dev-dependencies and recorded in `verification_whitelist.toml`.
