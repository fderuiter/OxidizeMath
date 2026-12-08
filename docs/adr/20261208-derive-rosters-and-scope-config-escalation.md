# ADR 20261208: Metadata-Derived Crate Rosters, Shared Config Diff Classification, and Deterministic System Overview Generation

## Status

Accepted

## Context

Even after [ADR 20261125](20261125-metadata-driven-tier-migration.md) introduced declarative `[package.metadata.oxidize]` metadata and `workspace_manifest`, onboarding a new scientific domain crate or GUI tab still caused lockstep churn and full-workspace check escalations:

1. Four hardcoded crate and GUI tab lists had drifted at `HEAD`: the literal `33` tab count in `apps/math_explorer_gui/src/tabs/tests.rs`, the domain heading map in `apps/unified_verification/src/doc_audit/catalog_and_guide_checks.rs`, the 13-crate `#![no_std]` list in `apps/xtask/src/no_std/tests.rs`, and the fallback `release_role` lists in `apps/unified_verification/src/profile/version_sync.rs`.
2. Four additional hardcoded crate rosters required manual updates on every crate addition: `EXPECTED_WEB_CRATES` in `apps/xtask/src/staged/tests.rs`, `DEFAULT_REACHABLE_PKGS` and `DEFAULT_TIER2_ENGINES` in `apps/unified_verification/src/api_drift/facade_context.rs`, `FALLBACK_DOMAIN_NAMES` in `apps/unified_verification/src/doc_audit/facade_imports.rs`, and `MaturityRegistry::crate_owned_module` in `crates/01_pure/oxidize_traceability/src/traceability/maturity.rs`.
3. `apps/xtask/src/staged/graph.rs` and `apps/unified_verification/src/batch/whitelist_diff.rs` duplicated `strip_verification_debt_sections` and escalated routine `[doc_verification.min_src_doctests]` edits and additive `traceability.toml` `[links]` / `[modules]` entries across all workspace crates.
4. `docs/architecture/system_overview.md` required manual edits to its Mermaid topology diagram and workspace crate catalog table whenever a crate was added or its dependencies changed.

## Decision

1. **Derive All Rosters from Metadata & Structural Invariants**:
   - Remove the literal GUI tab count in `apps/math_explorer_gui/src/tabs/tests.rs` while retaining structural parity between filesystem modules, `pub mod` declarations, and `TabDescriptor` submissions.
   - Derive example catalog domain headings in `catalog_and_guide_checks.rs` from `WorkspaceManifestModel` `facade_module` metadata and CLI feature declarations.
   - Replace the hardcoded `#![no_std]` and `EXPECTED_WEB_CRATES` rosters in `xtask` tests with `workspace_manifest` metadata and transitive dependency closure invariants.
   - Remove fallback crate rosters from `version_sync.rs`, `facade_context.rs`, and `facade_imports.rs` / `staged_guides.rs` by relying on `[package.metadata.oxidize]` and `WorkspaceManifestModel`.
   - Derive `MaturityRegistry::crate_owned_module` in `oxidize_traceability` from `[package.metadata.oxidize].facade_module` (staged into `OUT_DIR` for `wasm32`) and package names without altering public signatures.
2. **Consolidate Pure-`std` Config Diff Classification in `workspace_manifest`**:
   - Add `workspace_manifest::config_diff` (`ConfigDiffScope`, `classify_whitelist_diff`, `classify_traceability_diff`, `classify_staged_config_diff`) with zero external crate dependencies, shared by both `xtask` and `unified_verification`.
   - Treat edits limited to `[verification_debt]` / `[verification_debt.*]`, known package keys in `[doc_verification.min_src_doctests]`, or strictly additive `[links]` / `[modules]` entries mapped to workspace crates as `ConfigDiffScope::Scoped(packages)`, expanding checks only to affected crates and their reverse dependents.
   - Fail closed to `ConfigDiffScope::FullWorkspace` whenever `git show` fails, a TOML section is unrecognized, an existing `[links]` or `[modules]` entry is modified or removed, or any global policy section (`[verify_suite]`, `[security]`, `[entropy_guard]`, `[semver_lock]`, etc.) changes.
3. **Deterministic `xtask generate-overview` Generator**:
   - Add `cargo run -p xtask -- generate-overview [--check]` to regenerate fenced `<!-- BEGIN GENERATED: crate-topology -->` and `<!-- BEGIN GENERATED: crate-catalog -->` blocks in `docs/architecture/system_overview.md` directly from `workspace_manifest`, while retaining `audit_system_overview_crate_catalog` in `unified_verification` to enforce parity.

## Consequences

- **Positive**: Adding a new domain crate with `[package.metadata.oxidize]` metadata or a new GUI tab module no longer requires updating hardcoded Rust allowlists, and routine doctest floor or additive traceability updates scope checks to affected crates and reverse dependents.
- **Positive**: `docs/architecture/system_overview.md` stays synchronized with `Cargo.toml` via one deterministic `xtask` command.
- **Trade-off**: Synthetic unit tests in `unified_verification` that invoke `FacadeContext`, `facade_imports`, or `version_sync` must supply minimal `Cargo.toml` manifests with `[package.metadata.oxidize]` rather than relying on hardcoded fallback crate names.
