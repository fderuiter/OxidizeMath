# ADR 20261204: Eliminate Parallel PR Merge Conflicts on ADR Indexes and Verification Certificates

## Status

Accepted

## Context

Parallel pull requests routinely conflicted on shared tracked metadata files (`docs/adr/README.md`, `docs/README.md`, and root `Verification_Certificate.json`):

1. Every pull request adding an Architectural Decision Record appended to `docs/adr/README.md`, while GitHub's server-side merge engine ignores `.gitattributes` custom merge drivers (`merge=union` and `merge=verification-cert`).
2. Every pull request adding or refactoring Rust functions or assertions shifted workspace-wide AST assertion densities beyond the `1e-6` parity check against root-tracked `Verification_Certificate.json`, requiring manual certificate refreshes, dirtying parallel branches, and triggering `Compile Academic Papers` (`papers_changed=true`) on unrelated Rust edits.

## Decision

1. **Static ADR Guide & Direct Directory Discovery**:
   - Keep `docs/adr/README.md` and `docs/README.md` static in git with zero post-merge auto-commits to `main`.
   - Update `unified_verification` (`records/adr_validation.rs`) to discover and validate `docs/adr/YYYYMMDD-<slug>.md` files directly from `docs/adr/` (enforcing valid calendar dates, unique kebab-case slugs, frozen 4-digit legacy prefixes, optional closed frontmatter, and required non-empty `# <Title>` and `## Status` sections) without requiring per-ADR entries in `docs/adr/README.md`.
   - Render a static HTML ADR catalog (`adr/index.html`) exclusively inside the `deploy-pages` CI build artifact.

2. **Split Declarative Trust Inputs from Dynamic CI Telemetry**:
   - Remove volatile root `Verification_Certificate.json` from tracked git files and emit the 15-key `Verification_Certificate.json` dynamically to `target/verification/Verification_Certificate.json`.
   - Track only low-churn declarative trust inputs in git: `verification_trust.json` (`interval_bounds`, `lean4_proof_bindings`, `lean4_proof_digests`) and `[verify_suite]` / `[verification_debt]` quality floor thresholds in `verification_whitelist.toml`.
   - Retire `cert_merge.rs`, `check_readme_badge`, and `.gitattributes` / `xtask setup` custom merge driver plumbing.
   - Update `unified_verification` (`batch-static`, `check-certificate`, `verify-pyramid`, `verify-suite`), `xtask` (`lint-staged`, `lint-push`, `papers/bundle.rs`), `math_explorer_gui` (`build_stage.rs`, `build_snapshot.rs`, `web_snapshot.rs`), and `.github/workflows/ci.yml` (`detect-changes`, `pre-flight`, `build-and-test`, `compile-papers`, `deploy-pages`) to validate live telemetry against quality floors and `verification_trust.json` while generating `target/verification/Verification_Certificate.json` on demand.

## Consequences

- Concurrent pull requests adding distinct `docs/adr/YYYYMMDD-<slug>.md` files and modifying Rust functions/assertions merge cleanly with zero git conflicts (`git merge-tree` / `git merge`) without rebasing or bot commits.
- Routine Rust and ADR pull requests no longer trigger unnecessary TeXLive paper compilation in CI (`papers_changed=false` unless `papers/*`, `apps/xtask/*`, `traceability.toml`, `verification_trust.json`, `verification_whitelist.toml`, `proofs/*`, or build/toolchain manifests change).
- CI continues to block quality floor regressions, invalid ADR filenames/frontmatter/sections, interval enclosure drift, and Lean 4 proof binding or SHA-256 digest drift.
