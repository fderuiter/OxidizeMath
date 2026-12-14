# ADR 20261213: Derive CI WASM Filters from Workspace Manifests and Extend Whitelist Diff Classification

## Status
Accepted

## Context
Although GUI installer routing (`INSTALLER_PREFIXES`) was previously derived from `workspace_manifest::discover_gui_crates_std`, WebAssembly CI routing in `apps/xtask/src/ci_matrix.rs` still relied on static `WASM_EXCLUDED_PREFIXES` and omitted host-only workspace members (`apps/unified_verification`, `apps/xtask`, `apps/benchmarks`, `crates/04_bindings/markdown_tests`, `oxidize_ffi`, `oxidize_py`). Because `.github/workflows/ci-wasm.yml` executes workspace-wide `wasm32-unknown-unknown` Clippy (`cargo clippy --workspace --lib --bins --tests --target wasm32-unknown-unknown --all-features -- -D warnings`), PRs modifying omitted members skipped `build-wasm` and could break `main`.

At the same time:
- `PAPERS_PREFIXES` in `apps/xtask/src/ci_matrix.rs` matched all of `apps/unified_verification/`, triggering TeXLive installation and paper compilation on edits to unrelated modules such as `workflow_linter` or `policy_audit`.
- Any PR touching `verification_whitelist.toml` unconditionally triggered `compile-papers`, even when the diff only adjusted crate-scoped ratchets.
- `workspace_manifest::classify_whitelist_diff` escalated `[verification_debt.crate_alloc_ok_caps]`, `[missing_docs.files]`, `[cohesion.impl_shard_caps]`, `[cohesion.unguarded_path_caps]`, `[doc_verification.approved_ignore_fences]`, and `[[index_guard.exemptions]]` to `ConfigDiffScope::FullWorkspace`.

## Decision
1. **Workspace-manifest WASM routing (`apps/xtask/src/ci_matrix/filters.rs`)**:
   - Remove `WASM_EXCLUDED_PREFIXES` and derive WASM member directory prefixes from `workspace_manifest::load_workspace_crates`, failing closed to `ScopedChangeFlags::all_enabled()` if workspace discovery returns empty.
   - All workspace members trigger `wasm_changed=true` on pull requests so PRs match workspace-wide `wasm32` Clippy in `.github/workflows/ci-wasm.yml`.
2. **Narrowed `compile-papers` triggers and whitelist diff reuse (`apps/xtask/src/ci_matrix.rs`, `apps/xtask/src/ci_matrix/filters.rs`)**:
   - Replace the broad `"apps/unified_verification/"` prefix in `PAPERS_PREFIXES` with the certificate-generating modules (`Cargo.toml`, `src/lib.rs`, `src/main.rs`, `src/bin/unified_verification_scientific.rs`, `src/report.rs`, `src/report/`, `src/pyramid_cli.rs`, `src/suite_cli.rs`, `src/whitelist.rs`, `src/whitelist/`, `src/manifest_cache.rs`, `src/opt_out_scope.rs`, `src/wasm_coverage.rs`, `src/utils.rs`).
   - When a pull request modifies `verification_whitelist.toml`, read base and head blobs via `git show` and classify the diff with `workspace_manifest::classify_whitelist_diff`, setting `papers_changed=true` only when classification returns `ConfigDiffScope::FullWorkspace` or when blob/manifest loading fails.
3. **Extended crate-scoped whitelist diffing (`crates/00_foundation/workspace_manifest/src/config_diff.rs`, `src/config_diff/parse.rs`)**:
   - Extend `classify_debt_section_changes` to resolve `[verification_debt.crate_alloc_ok_caps]` keys and fail closed on unknown keys or complex sections.
   - Extend `classify_whitelist_diff` to resolve `[missing_docs.files]`, `[cohesion.impl_shard_caps]`, `[cohesion.unguarded_path_caps]`, `[doc_verification.approved_ignore_fences]`, and `[[index_guard.exemptions]]` entries to exact workspace package names using `crate:...` prefixes and `WorkspaceCrate::dir` path matching, remaining strictly fail-closed on unknown packages, non-workspace paths, malformed entries, or global policy sections.

## Consequences
- Every pull request touching any workspace member runs `build-wasm` (including workspace-wide `wasm32` Clippy), preventing unguarded `wasm32` regressions from landing on `main`.
- Edits to non-certificate `unified_verification` modules and crate-scoped ratchets in `verification_whitelist.toml` skip TeXLive installation and paper compilation while global policy edits remain fail-closed.
- `workspace_manifest` retains its pure-`std` implementation and public API baseline with zero new dependencies.
