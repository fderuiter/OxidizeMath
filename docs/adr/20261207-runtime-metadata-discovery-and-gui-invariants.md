# ADR 20261207: Runtime Metadata Discovery and Structural GUI Invariants

## Status

Accepted

## Context

Despite [ADR 0001](0001-dynamic-workspace-discovery.md) and [ADR 20261125](20261125-metadata-driven-tier-migration.md), adding a new workspace crate or interactive GUI tool still forced lockstep edits across central rosters, duplicate TOML parsers, CI workflows, and hardcoded GUI count assertions:

- `traceability.toml` (`[crates]`), `verification_whitelist.toml` (`unverified_modules`, `exempt_crates`, `required_security_crates`), and `crates/01_pure/oxidize_traceability/src/traceability/maturity.rs` (`EXPECTED_WORKSPACE_CRATES`) duplicated per-crate metadata already owned by member `Cargo.toml` manifests.
- `apps/unified_verification/api_baseline.json` serialized a central roster of shard filenames, causing merge conflicts whenever two branches added crates.
- Seven overlapping manifest/TOML parsers existed across `oxidize_core`, `apps/xtask`, and `apps/unified_verification`, with diverging host-only exclusion lists (`HOST_ONLY_WORKSPACE_PACKAGES` vs `HOST_ONLY_WORKSPACE_CRATES`) and diverging root escalation path rules (`apps/xtask/src/staged/graph.rs` vs `apps/unified_verification/src/batch.rs`).
- `.github/workflows/ci.yml` hardcoded the domain feature matrix, cache-seed feature, Lean 4 `elan` setup (including Windows `cygpath`), and four copies of `SHA256SUMS` verification.
- Twelve test files in `apps/math_explorer_gui` asserted global totals (`33` tabs, `117` tools, `228` starter presets) and carried incomplete 7-feature `#[cfg(all(...))]` guards.

## Decision

1. **Tier 0 Zero-Dependency `workspace_manifest` Crate**: Extract a pure-`std` crate at `crates/00_foundation/workspace_manifest` with zero external dependencies so `oxidize_core`, `apps/xtask`, and `apps/unified_verification` share one manifest parser, `OxidizeMetadata` schema (`maturity`, `wasm_target`, `theory_verified`, `security_required`), workspace dependency graph, WASM/GUI closure discovery, and root escalation rule (`is_root_escalation_path`, including `traceability.toml` and `proofs/`).
2. **Metadata-Driven Gates & Sharded API Drift**:
   - Declare `maturity`, `wasm_target`, `theory_verified`, and `security_required` in `[package.metadata.oxidize]` across all workspace members; remove `[crates]` from `traceability.toml` and `unverified_modules` / `exempt_crates` / `required_security_crates` from `verification_whitelist.toml`.
   - Delete `apps/unified_verification/api_baseline.json` and scan `apps/unified_verification/api_baseline/<crate>.json` shards directly against discovered library crates, failing closed on missing, orphan, or mismatched shards.
   - Replace static domain/math lists in `dag_gate.rs`, `xtask/src/features.rs`, and `doc_audit/math_contracts.rs` with metadata queries.
3. **Dynamic CI Matrix & Local Composite Actions**:
   - Add `xtask ci-detect-changes` emitting JSON outputs (`feature_matrix`, `cache_seed_feature`, `papers_changed`, `installer_changed`, `is_prerelease`, `wix_version`) consumed by `.github/workflows/ci.yml` (`detect-changes` and `feature-matrix`) with zero hardcoded domain names.
   - Extract Lean 4 `elan` setup (with Windows `cygpath`) into `.github/actions/setup-lean/action.yml` and `SHA256SUMS` generation/verification into `.github/actions/verify-sha256sums/action.yml`.
4. **Structural GUI Invariants**: Replace global tab, tool, preset, and capability totals across all 12 `math_explorer_gui` test files with per-item `inventory` invariants (uniqueness, descriptor parity, valid JSON/URL roundtrips, capability partition completeness) that pass under `core-only`, single-domain, and `--all-features` builds.

## Consequences

- **Positive**: Adding a new domain crate requires only local `Cargo.toml` metadata and one `api_baseline/<crate>.json` shard; adding a new GUI tab, tool, or starter preset requires zero edits to shared count tests. `xtask` remains dependency-free beyond Tier 0 `workspace_manifest` for fast cold-cache CI compilation.
- **Neutral**: Public mathematical solver APIs, `Verification_Certificate.json` schemas, and user-facing GUI screens remain unchanged. Total workspace member count increases from 36 to 37 (`crates/00_foundation/workspace_manifest`).
