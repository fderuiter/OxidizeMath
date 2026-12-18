# ADR 20261218: Automate Release Cutting and Draft-First Asset Verification

## Status

Accepted

## Context

Published GitHub Releases `v0.5.0` and `v0.5.1` shipped zero downloadable assets (`assets: []`) because manual release creation and version drift between `[workspace.package].version` (`0.5.0`) and tag `v0.5.1` caused `Check Release Tag Parity` to fail before `.github/workflows/ci-release.yml` could run. Additionally, `scripts/ci/publish_github_release.sh` promoted draft releases to published (`--draft=false`) immediately after `gh release create` / `gh release upload` without verifying via the GitHub Releases API that every staged file in `release-assets/` was present and non-empty remotely.

## Decision

1. **Atomic Release Preparation (`xtask prepare-release`)**: Add `cargo run -p xtask -- prepare-release --version <X.Y.Z> [--check]` in `apps/xtask/src/release.rs` to validate SemVer and WiX numeric bounds and atomically synchronize `[workspace.package].version` in `Cargo.toml`, internal release-crate path dependency versions across workspace manifests, polyglot manifests (`crates/04_bindings/oxidize_wasm/package.json`, `crates/04_bindings/oxidize_py/pyproject.toml`, `bindings/julia/OxidizeMath.jl/Project.toml`, `bindings/r/oxidizemath/DESCRIPTION`), and version pins in `README.md` and `crates/04_bindings/oxidizemath/README.md`.
2. **Automated `workflow_dispatch` Release-Cut Workflow**: Add `.github/workflows/release-cut.yml` backed by `scripts/ci/release_cut.sh` with root `permissions: {}` and least-privilege job-level exceptions in `verification_whitelist.toml`:
   - `prepare-pr` mode runs `xtask prepare-release`, refreshes `Cargo.lock`, enforces `prepare-release --check`, `unified_verification check-profiles`, and `unified_verification check-release-tag`, and opens/updates a version-bump PR.
   - `tag-release` mode runs under the `release` environment on `refs/heads/main`, re-verifies all version and tag parity gates, refuses to overwrite or delete existing tags, and pushes an annotated `v<X.Y.Z>` tag so `.github/workflows/ci.yml` executes all existing quality gates before `publish-release`.
3. **Fail-Loud Asset Class Completeness**: Extend `scripts/ci/prepare_release_assets.sh` with explicit post-staging asset-class completeness assertions verifying every required installer, CLI archive, Python wheel, C FFI archive, WASM SDK, academic papers bundle, `Verification_Certificate.json`, and component `SHA256SUMS-*` manifest is staged and non-empty.
4. **Draft-First Remote Post-Upload Verification**: Update `scripts/ci/publish_github_release.sh` to upload into a draft release first, query `gh release view --json assets -- "$RELEASE_TAG"` to verify every staged file exists remotely with `size > 0`, and call `gh release edit --draft=false` only after verification succeeds (leaving the release in draft state and exiting nonzero on any missing or empty remote asset). Add `scripts/ci/test_publish_github_release.sh` and execute it in `.github/workflows/ci-preflight.yml`.

## Consequences

- Maintainers cut releases through a single automated `workflow_dispatch` workflow without manual manifest editing or version/tag drift.
- All existing CI quality gates in `.github/workflows/ci.yml` remain intact and registry publication (crates.io, npm, PyPI) remains deferred.
- Historical tags `v0.5.0` and `v0.5.1` are preserved untouched, and no future GitHub Release can transition out of draft state with missing or zero-byte assets.
