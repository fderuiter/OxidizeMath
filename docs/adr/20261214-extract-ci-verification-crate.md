# Extract Zero-AST CI Verification Crate and Consolidate Workflow Contracts

## Status
Accepted

## Context
`apps/unified_verification` previously bundled both AST-heavy verification gates (`syn`, `quote`, `proc-macro2`, `oxidize_traceability`) and lightweight zero-AST CI gates (`workflow_linter`, `release_tag`, `security_gate`, `vulnerabilities`). Meanwhile, modular GitHub Actions workflow contract assertions were split between `apps/unified_verification` and `apps/xtask/src/ci_filter_tests.rs`, where `xtask` relied on raw text slicing (`slice_job_block`) instead of structured YAML parsing. In addition, `PAPERS_PREFIXES` in `apps/xtask/src/ci_matrix/filters.rs` matched the broad `apps/xtask/` prefix, causing unrelated tooling edits to trigger the LaTeX paper build job.

## Decision
1. Extract the zero-AST CI verification subsystems (`workflow_linter`, `release_tag`, `security_gate`, `vulnerabilities`, and their `verification_whitelist.toml` config schemas) into a dedicated internal workspace tooling crate at `apps/ci_verification` with zero AST/macro dependencies (`syn`, `quote`, `proc-macro2`, `oxidize_traceability`).
2. Keep `apps/unified_verification` as the unified CLI entrypoint preserving all 26 subcommands and all 3 binary targets (`unified_verification`, `unified_verification_advisories`, `unified_verification_scientific`), delegating zero-AST CI gates and `batch-static` Static Gate 4 to `ci_verification`.
3. Consolidate all modular CI workflow contract assertions into structural `serde-saphyr` parsed YAML job-map tests inside `apps/ci_verification`, removing `slice_job_block` and workflow YAML text assertions from `apps/xtask/src/ci_filter_tests.rs` without adding YAML dependencies to `apps/xtask`.
4. Narrow `PAPERS_PREFIXES` in `apps/xtask/src/ci_matrix/filters.rs` so `apps/ci_verification/` and non-report `apps/unified_verification/` or `apps/xtask/` tooling edits do not trigger `papers_changed=true`, while preserving `apps/xtask/src/papers`, `apps/unified_verification/src/report/`, and `papers/` triggers as well as dynamic `workspace_manifest` WASM discovery.
5. Register `ci_verification` as a tooling crate in `DagRole::Tooling`, `doc_audit::manifest_dag_checks::is_tooling_pkg`, and `apps/xtask/src/overview.rs`, and regenerate `docs/architecture/system_overview.md`.

## Consequences
- Zero-AST CI gates and workflow contract tests compile and run independently in `apps/ci_verification` without pulling in `syn` or `oxidize_traceability`.
- Workflow contract tests validate parsed YAML job maps via `serde-saphyr`, eliminating fragile text-slicing assertions in `apps/xtask`.
- `apps/unified_verification` retains full CLI and binary backwards compatibility while shedding direct `serde-saphyr` and `ureq` dependencies.
- Tooling edits in `apps/ci_verification/` or non-paper `apps/xtask/` modules no longer trigger unnecessary LaTeX paper rebuilds in CI.
