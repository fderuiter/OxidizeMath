# ADR: Ratcheted Per-Crate 6-Tier Scientific Verification Pyramid Coverage Gate

## Status

Accepted (2026-12-21)

## Context

`verify-pyramid` in `apps/unified_verification/src/pyramid_cli.rs` previously checked only global non-zero tier counts across the 6 tiers of `scientific_verification::pyramid` and skipped `check_domain_coverage_in_dir`. Only Tier 1 (`verify-tier1`) checked per-crate coverage for Tier 3 domain crates, leaving `crates/01_pure`, `crates/02_engines`, and Tiers 2 through 6 unguarded against silent per-crate regressions when crates are added or verification harnesses are modified.

`VerificationTrustManifest` (`apps/unified_verification/src/report/trust.rs`) enforces `#[serde(deny_unknown_fields)]` for low-churn cryptographic trust inputs (`interval_bounds`, `lean4_proof_bindings`, `lean4_proof_digests`, `release_public_key`), and `Verification_Certificate.json` uses a strict 21-key Ed25519-signed v2 schema shared with `oxidize-cli` and `oxidize_traceability`.

## Decision

1. **Per-crate check attribution in `scientific_verification::pyramid`**:
   - Extended `TierReport` with `crate_checks: BTreeMap<String, usize>` and `PyramidSummary` with `tier_crate_counts: BTreeMap<String, BTreeMap<String, usize>>` across all six tiers (`Tier1_Convergence` through `Tier6_Formal`).
   - Kept existing scalar public functions intact and added `pub(crate)` per-crate attribution helpers across all six harness modules (`solvers`, `proptest_sweeps`, `golden`, `stochastic`, `intervals`, `lean_proofs`).
2. **Unified math crate roster**:
   - Added `WorkspaceManifestModel::math_pkgs()` returning all math crates across `crates/01_pure`, `crates/02_engines`, and `crates/03_domains` in deterministic alphabetical order while excluding internal `01_pure` infrastructure crates.
3. **Ratcheted `[pyramid_coverage]` baseline in `verification_whitelist.toml`**:
   - Added `[pyramid_coverage]` (`min_covered_cells` and `[pyramid_coverage.crates]`) initialized from the live verified baseline across all 25 math crates (35/150 cells = 23.33%), leaving `VerificationTrustManifest` and the 21-key v2 certificate schema unchanged.
4. **Fail-closed ratchet gate wired into `verify-pyramid`**:
   - Added `domain_coverage::pyramid_ratchet` (`audit_pyramid_coverage`, `format_pyramid_coverage_matrix`, `check_pyramid_coverage_in_dir`) and wired both `check_domain_coverage_in_dir` and `check_pyramid_coverage_in_dir` into `verify-pyramid`.
   - Fails closed on missing/unlisted math crates, unknown crates in the floor table, unlinked covered crates, dropped required tiers, or stale aggregate floors, while printing the deterministic per-crate 6-tier coverage matrix and aggregate cell percentage in CI logs.

## Consequences

- Any PR that drops an existing covered tier for any math crate or adds an unlisted math crate fails `preflight-scientific` (`verify-pyramid`) immediately with actionable remediation diagnostics.
- Contributors can incrementally backfill Tier 2 through 6 harnesses and monotonically raise `[pyramid_coverage]` floors without blocking unrelated PRs.
- Existing `VerificationTrustManifest` (`verification_trust.json`) and signed v2 `Verification_Certificate.json` contracts remain 100% compatible.
