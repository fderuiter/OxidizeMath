# ADR 20261213: Split Crate-Local Debt Ledgers into Per-Crate `verification_debt.toml` Manifests

## Status
Accepted

## Context
All 55 workspace crates previously shared a single 906-line root `verification_whitelist.toml` file for both workspace-global policy (`[security]`, `[entropy_guard]`, `[workflow_linter]`, `[adr_verification]`, global assertion/coverage density floors, default `max_inherent_impl_files`, vendored crate exemptions) and crate-local downward-ratcheted debt ledgers (`[doc_verification.min_src_doctests]`, `[[verify_suite.opt_outs]]`, `[verification_debt]` cap tables, `[missing_docs.files]`, `[cohesion.impl_shard_caps]`, `[cohesion.unguarded_path_caps]`, and `[[index_guard.exemptions]]`).

Because routine cleanups in any crate require lowering downward ratchets, `verification_whitelist.toml` became the highest-churn file in the repository, causing merge conflicts across parallel pull requests, escalating staged hooks to `FullWorkspace` when cohesion/missing_docs/opt-out entries changed, and triggering `compile-papers` in CI (`PAPERS_EXACT_PATHS`).

## Decision
1. **Per-crate sidecar manifests (`<crate_dir>/verification_debt.toml`)**:
   - Store crate-owned ledgers in `<crate_dir>/verification_debt.toml` rather than `<crate_dir>/Cargo.toml` so routine ratchet updates never invalidate Cargo build graphs.
   - Supported per-crate sections (all validated with `#[serde(deny_unknown_fields)]`):
     - `[doc_verification.min_src_doctests]` and optional `[doc_verification.approved_ignore_fences]`
     - `[[verify_suite.opt_outs]]`
     - `[verification_debt.opt_out_reasons]`, `[verification_debt.crate_opt_out_caps]`, `[verification_debt.file_opt_out_caps]`, `[verification_debt.alloc_ok_reasons]`, `[verification_debt.crate_alloc_ok_caps]`
     - `[missing_docs.files]`
     - `[cohesion.impl_shard_caps]` and `[cohesion.unguarded_path_caps]`
     - `[[index_guard.exemptions]]`
2. **Workspace-global policy stays in root `verification_whitelist.toml`**:
   - Root `verification_whitelist.toml` retains `[security]`, `[entropy_guard]`, `[workflow_linter]`, `[adr_verification]`, global density/coverage floors, default `max_inherent_impl_files`, `gui_tool_scopes`, and vendored crate exemptions.
   - Root `verification_whitelist.toml` remains in `is_root_escalation_path` and `PAPERS_EXACT_PATHS` so global policy edits continue to fail closed to full-workspace verification and `compile-papers`.
3. **Strict discovery, ownership, and merging**:
   - `unified_verification::whitelist::load_whitelist_strict` discovers and merges all `<crate_dir>/verification_debt.toml` files with root `verification_whitelist.toml`, failing closed on malformed TOML, unknown fields, cross-crate keys/paths, or duplicate keys across root and per-crate files.
   - Workspace-wide `opt_out_reasons` and `alloc_ok_reasons` totals are derived by summing per-crate reason caps so crate cleanups never require root edits.
   - `oxidize_traceability` also discovers `[[verify_suite.opt_outs]]` rules from `<crate_dir>/verification_debt.toml`.
4. **Crate-local scoping in staged hooks and CI**:
   - `xtask` (`staged/graph.rs`) and `unified_verification` (`batch/whitelist_diff.rs`) classify `<crate_dir>/verification_debt.toml` edits as crate-local changes expanding only to that crate and its reverse dependents.
   - `xtask` (`ci_matrix.rs`) keeps `papers_changed = false` for per-crate `verification_debt.toml` edits.

## Consequences
- Parallel PRs cleaning up debt in different crates no longer collide in root `verification_whitelist.toml`.
- Routine crate debt updates stay scoped to the affected crate and its reverse dependents and skip unnecessary `compile-papers` builds.
- `entropy_guard` continues to scan all `<crate_dir>/verification_debt.toml` files automatically because `crates` and `apps` are in `scan_paths` and `toml` is in `target_extensions`.
