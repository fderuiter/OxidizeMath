# ADR: Exclude Application Tier Crates from Public API Baselines

## Status

Accepted

## Context

Following the extraction of `gui_framework`, the six `gui_workbench_*` crates, and `math_explorer_gui` under `apps/` (see [ADR 20261209](20261209-remediate-ci-gates-and-gui-contracts.md)), `apps/unified_verification/src/api_drift.rs` swept every non-vendored library crate in the workspace—only excluding `unified_verification` by name. As a result, eight internal GUI application crates were locked into `apps/unified_verification/api_baseline/` (16,833 lines across 5,241 signatures). Routine UI refactors in `apps/gui_*` and `apps/math_explorer_gui/` triggered public API drift failures, false `Certified` SemVer lock violations when GUI tab directories shared module names (such as `clinical_trials`, `quantum`, or `epidemiology`), and mandatory ADR regeneration churn.

## Decision

1. Split crate root discovery in `apps/unified_verification/src/api_drift.rs` into `collect_api_baseline_crate_roots` (which excludes any package with `pkg.effective_tier == Some(TierKind::Apps)`, superseding the hardcoded `unified_verification` name check) and `collect_crate_roots` (retained for shared static audits).
2. Route `extract_apis_in_dir_with_cache` through `collect_api_baseline_crate_roots`, while keeping `apps/unified_verification/src/error_contracts.rs` and `apps/unified_verification/src/alloc_audit.rs` on `collect_crate_roots` so GUI error-contract and allocation audits remain fully enforced.
3. Update `collect_certified_breaking_removals` in `apps/unified_verification/src/api_drift/semver_lock.rs` to skip baseline entries owned by `TierKind::Apps` crates when validating `regenerate-baseline` removals.
4. Prune the eight GUI baseline shards (`gui_framework.json`, `math_explorer_gui.json`, `gui_workbench_ai.json`, `gui_workbench_applied.json`, `gui_workbench_biology.json`, `gui_workbench_climate.json`, `gui_workbench_physics.json`, and `gui_workbench_pure_math.json`) under `apps/unified_verification/api_baseline/` via `regenerate-baseline` while keeping all 41 library crates under `crates/` strictly tracked.
5. Preserve `release_role = "release"` on all eight GUI crates for workspace version inheritance (`version_sync.rs`) and keep `MaturityRegistry::path_owned_modules` / `tier_for_repo_path` unchanged so `qualification.rs` continues validating GUI tab maturity declarations.

## Consequences

- Routine GUI refactors under `apps/gui_*` and `apps/math_explorer_gui/` no longer trigger public API drift, false `Certified` SemVer lock blocks, or `api_baseline/` merge conflicts.
- `storage::load_baseline_shards_strict` continues to fail closed on missing or orphan shards (including if a GUI shard is manually re-added).
- All 41 non-GUI library crates under `crates/`, GUI error contracts, allocation audits, workspace version sync, and maturity qualification gates remain strictly enforced.
