# Unified Verification

Unified verification CLI and quality gate enforcing architecture records, file lengths, and code traceability.

## 1. Overview & Architecture

The `unified_verification` crate serves as the primary verification gatekeeper and quality engine for the OxidizeMath ecosystem. It enforces strict architectural constraints, documentation standards, and code hygiene policies across all workspace crates.

By consolidating compliance checks into a unified command-line tool, developer workflows remain streamlined while safeguarding repository invariants such as the NASA Power of 10 safety rules, architecture decision tracking, and file length boundaries.

### Module Structure

- **`batch-ast` / `batch-static` / `batch-staged`**: In-process batch verification modes sharing a single `oxidize_core::traceability::AstCache` so each unique `.rs` file is parsed at most once with `syn::parse_file` across clone detection, API drift (`batch-ast`/`batch-static`), error contract verification (`batch-ast`/`batch-static`, rejecting untyped `Result` signatures and uncompanioned panicking public library functions outside trait-contract allowlists), traceability, entropy scanning, policy auditing, and `Verification_Certificate.json` schema & `[verify_suite]` floor verification (`batch-static`), alongside release profile, file length, staged ADR (`batch-staged`), and crate documentation checks in `batch-static` and `batch-staged`. When unescalated, `batch-staged` scopes AST clone detection and `@cite` citation validation to staged `.rs` files, restricts profile and documentation audits to touched crates and staged guides, and scans Rust fences only in staged `.md` files (escalating to workspace-wide checks when root manifests, toolchain configs, `traceability.toml`, or `papers/` change).
- **`verify-suite [--check | --strict-parity | --write | --write-tracked] [--coverage-only] [--output-cert <path>]`, `check-certificate [--check | --strict-parity | --write]`, & `merge-certificate <base> <ours> <theirs>`**: Single-pass AST + `cargo llvm-cov` verification suite (cleaning instrumented `llvm-cov` target artifacts after coverage JSON parsing; pass `--coverage-only` in CI when static and security gates already run in `pre-flight`). Defaults to read-only `--check` mode (enforcing ratcheted `[verify_suite]` floors across `min_native_execution_coverage_pct`, `min_wasm_path_coverage_pct`, `min_total_assertion_density`, `min_verified_assertion_density`, `min_total_production_density`, `min_verified_production_density`, and `min_test_assertion_density` in `verification_whitelist.toml`, certifying the 6-tier scientific verification pyramid, and validating that checked-in `Verification_Certificate.json` satisfies the 15-key schema with `passed == true`, exact `1e-6` deterministic AST/pyramid/proof-binding parity, and `README.md` coverage badge alignment while allowing live `native_execution_coverage_pct` shifts above ratcheted floors and optionally writing the live 15-key certificate artifact to `--output-cert <path>`; pass `--strict-parity` to additionally enforce `coverage_tolerance_pct` snapshot comparison on `native_execution_coverage_pct`); `--write` / `--write-tracked` explicitly refreshes tracked `Verification_Certificate.json` and the `README.md` badge (`check-certificate --write` refreshes deterministic AST densities and 6-tier pyramid telemetry while preserving recorded native execution coverage, and `merge-certificate` implements the `.gitattributes` `verification-cert` 3-way JSON merge driver configured by `xtask setup`). Fails closed on any unwhitelisted unverified crate, unauthorized `opt_out` or exceeded `[verification_debt]` reason/crate/file cap, `*_legacy` function, file-length violation, entropy violation, pyramid or proof-binding drift, or coverage/assertion density below ratcheted floors.
- **`verify-tier1`..`verify-tier6` / `verify-pyramid`**: Executes individual tiers (`verify-mms`, `verify-proptest`, `verify-fixtures`, `verify-stochastic`, `verify-intervals`, `verify-proofs`) or the complete 6-tier scientific verification pyramid (`crates/04_bindings/scientific_verification`), certifying all 55 numerical solvers, outward-rounded interval enclosures, mandatory `lake build` Lean 4 compilation, and kernel-verified theorem bindings (`sorryAx`, `opaque`, `extern`, and `implemented_by` banned).
- **`verify-records`**: Audits git commit ranges (resolving `git merge-base` against `origin/main` or `main` when `BASE_SHA` is unset or zero and failing closed on invalid explicit `BASE_SHA` values) or staged blobs (`--staged` via `git show :<path>`), requiring new ADRs in `docs/adr/` to match `YYYYMMDD-slug.md` with valid calendar dates and unique `<slug>` identifiers, rejecting newly added 4-digit `NNNN-slug.md` files while preserving frozen legacy `NNNN-slug.md` prefixes (checking historical collisions against `[adr_verification]` in `verification_whitelist.toml`), validating `docs/adr/README.md` (`merge=union` ADR index) against missing targets and duplicate entries while requiring active (`--diff-filter=ACMR`) dated ADR updates alongside non-comment code modifications in `crates/` or `math_explorer/`, and enforcing `# ` and `## Status` headings outside code fences.
- **`traceability`**: Invokes `oxidize_core::traceability::TraceabilityEngine` directly in-process as a library to verify literature citation bindings (`papers/`) and module verification attributes without spawning a Cargo subprocess.
- **`check-maturity`**: Evaluates `Experimental`, `Validated` (`>= 0.40` assertion density, seeded determinism, golden fixtures), and `Certified` (non-vacuous `theory_verification!` contract, `VerifiedAllocator` / `run_verified` zero-allocation proof, and `Tier6_Formal` `formal_proof_verification!` binding to compiled Lean 4 kernel theorems) qualification gates across `[crates]` and `[modules]` in `traceability.toml`.
- **`check-file-lengths`**: Enforces the 500-line ceiling per source file across workspace members to maintain modularity.
- **`test-policy-audit`**: Enforces `[lints] workspace = true` inheritance in first-party `Cargo.toml` manifests, detects unauthorized `#[allow(dead_code)]`, `#[allow(unused)]`, or `#[allow(warnings)]` bypasses, bans inner `#![allow(missing_docs)]` / `#![expect(missing_docs)]` attributes in first-party crates while enforcing downward-ratcheted per-file `#[allow(missing_docs)]` caps from `verification_whitelist.toml` (with explicit `vendored_crates` exemption for `egui_plot`), blocks Clippy group suppressions (`all`, `pedantic`, `nursery`, `restriction`, `complexity`, `correctness`, `suspicious`, `style`, `perf`, `cargo`), inner/`mod`/`impl`/`trait` `too_many_lines` and `cognitive_complexity` bypasses, `macro_rules!` lint suppressions, and stale `too_many_lines` attributes on functions of 60 lines or fewer, and audits `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`, and `[target.*]` tables against AST, attribute/derive, and compiled `rustdoc` code blocks.
- **`check-entropy`**: Audits Rust AST and macro token streams, configuration files, `.githooks`, dotfiles (such as `.env`), and extensionless UTF-8 files (such as `Dockerfile`) against leaked secrets and the No-Entropy policy, ensuring that all random number generation relies on explicit seeds via `OxidizeRng`.
- **`check-security`**: Audits `Cargo.lock` external registry sources, crates.io SHA-256 checksums, duplicate crate family ceilings (`max_duplicate_crate_families`), external SPDX license expressions (`cargo metadata --format-version 1 --locked`), OSV advisories against audited `[[security.ignored_advisories]]` entries in `verification_whitelist.toml`, and Tier 5 `tests/security_*.rs` numerical boundary suites across all eight math crates.
- **`check-vulnerabilities`**: Audits workspace dependencies against known vulnerabilities via OSV database.
- **`check-duplicates` / `check-staged-duplicates`**: AST-level code clone detector identifying duplicated logic across crates.
- **`check-api-drift` / `regenerate-baseline`**: Validates reachable public API signatures against the v2 manifest (`api_baseline.json`) and per-crate JSON shards (`api_baseline/<crate>.json`, with legacy v1 flat-map compatibility) to prevent accidental breaking changes and eliminate cross-crate merge conflicts.
- **`check-dag`**: Enforces the strict downward five-tier runtime dependency DAG (`apps -> 04_bindings -> 03_domains -> 02_engines -> 01_pure -> 00_foundation`), forbids peer `domain_* -> domain_*` edges and runtime-to-tooling edges, and validates that every single-domain Cargo feature flag on `oxidizemath`, `math_explorer`, and `math_explorer_gui` activates at most one `domain_*` crate.
- **`check-profiles`**: Verifies workspace `[profile.release]` (`opt-level = 3`, `overflow-checks = true`) and `[profile.wasm-release]` (`inherits = "release"`, `opt-level = "z"`) enforcement, rejects member-level `[profile.release]`, `[profile.wasm-release]`, `[profile.dev]`, and `[profile.test]` overrides, validates `[workspace.package].version` SemVer/WiX bounds (rejecting `+build` metadata), enforces `version.workspace = true` inheritance across all release crates (preserving `0.34.1` on vendored `egui_plot` and `0.1.0` on internal foundation/tooling crates), forbids `[package.metadata.packager].version` overrides, validates `README.md` version parity, and enforces `[lints] workspace = true` inheritance across member manifests (allowing vendored `egui_plot` only with explicit `[lints.rust]` and `[lints.clippy]` tables).
- **`check-release-tag`**: Validates `refs/tags/v*` and `RELEASE_TAG` parity against `[workspace.package].version`, rejects `+build` metadata, maps `alpha.N` (`1000 + N`), `beta.N` (`10000 + N`), and `rc.N` (`20000 + N`) pre-release suffixes within WiX `<= 65535` revision bounds, and emits `is_prerelease` and `wix_version` outputs for CI packaging and release publishing.
- **`check-docs`**: Audits crate READMEs, facade import hygiene, Markdown Cargo CLI target/feature flags, consumer `[dependencies]` feature blocks, `math_explorer/examples` 3-way catalog parity, TeXLive paper & `--all-features` rustdoc gate alignment, canonical `TheoryDescribable` / `InteractiveTool` / `ExplorerTab` trait contracts, approved `rust,ignore` fence caps, binary-only `math_explorer_gui::` import rejection, and workspace crate count / `system_overview.md` catalog parity (excluding historical `docs/adr/` records).
- **`lint-workflows`**: Validates GitHub Actions workflow configurations (including full checks on local reusable workflows) and `.github/actions` composite/Docker manifests, enforcing root and job-level read-only permissions (with scoped deployment exceptions in `verification_whitelist.toml`), event-scoped root and job-level concurrency controls across `on.push.branches`, job timeouts (exempting `jobs.<id>.uses` reusable workflow callers and rejecting schema-invalid `timeout-minutes` on `uses` jobs), commit-pinned actions, and rejecting direct `${{ github.* }}`, `${{ inputs.* }}`, and non-static `${{ env.* }}` expressions across workflow and composite `run` scripts.

---

## 2. Developer Instructions

### Manifest Parsing and Member Inspection

The verification suite inspects workspace members using structured manifest parsers:

```rust
use oxidize_core::workspace::parse_workspace_members;

let manifest_toml = r#"
[workspace]
members = [
    "crates/01_pure/oxidize_core",
    "apps/unified_verification",
]
"#;

let members = parse_workspace_members(manifest_toml).expect("Valid workspace manifest");
assert_eq!(members.len(), 2);
assert_eq!(members[0], "crates/01_pure/oxidize_core");
assert_eq!(members[1], "apps/unified_verification");
```

### Running Verification Gates

Execute specific verification commands from the repository root:

```bash
# Lint GitHub Actions workflows for permissions, pinning, and safe run expressions
cargo run -p unified_verification --release -- lint-workflows

# Verify architecture records for recent changes
cargo run -p unified_verification --release -- verify-records

# Audit source file length limits
cargo run -p unified_verification --release -- check-file-lengths
```

---

## 3. Ecosystem Integration

`unified_verification` is executed in scoped `batch-staged` mode by `.githooks/pre-commit` (`cargo run -p xtask -- lint-staged`), in `traceability` mode by `.githooks/pre-push` (`cargo run -p xtask -- lint-push`), in `batch-static` mode by `cargo run -p xtask -- lint-all`, and within `.github/workflows/ci.yml`, serving as the definitive verification authority for all proposed changes.
