# ADR 20261222: Mint Short-Lived GitHub App Tokens in Release Cut Workflow

## Status

Accepted

## Context

In [ADR 20261218](20261218-automate-release-cut-and-asset-verification.md), `.github/workflows/release-cut.yml` was introduced to automate release version-bump pull requests (`prepare-pr`) and annotated `v*` release tags (`tag-release`) via `scripts/ci/release_cut.sh`. Both jobs previously passed `secrets.GITHUB_TOKEN` as `GH_TOKEN` and `GITHUB_TOKEN`.

GitHub Actions intentionally suppresses downstream `pull_request` and `push` workflow triggers for events created using the default `GITHUB_TOKEN` to prevent recursive workflow loops. As a result:

- Automated release PRs opened by `prepare-release-pr` never started `Rust CI`, `CI Gate`, `CodeQL`, `Dependency Review`, or `README Maintenance`, leaving them blocked on the required `CI Gate` check in the `main: safe automerge` repository ruleset.
- Annotated `v*` tags pushed by `tag-release` never triggered `.github/workflows/ci.yml` or `.github/workflows/ci-release.yml` (`Publish Release`).

## Decision

1. **Per-Job Short-Lived GitHub App Tokens**: Add a 40-character SHA-pinned `actions/create-github-app-token` step to both `prepare-release-pr` and `tag-release` in `.github/workflows/release-cut.yml`, scoped explicitly to the current repository (`owner: ${{ github.repository_owner }}`, `repositories: ${{ github.event.repository.name }}`) with least-privilege permissions (`permission-contents: write` and `permission-pull-requests: write` for `prepare-release-pr`; `permission-contents: write` for `tag-release`). Pass the minted token output (`${{ steps.release-app-token.outputs.token }}`) as `GH_TOKEN` and `GITHUB_TOKEN` to `scripts/ci/release_cut.sh` while keeping `persist-credentials: false`, root `permissions: {}`, and `concurrency.cancel-in-progress: false`.
2. **Fail-Closed Credential Validation**: Validate `vars.RELEASE_CUT_APP_ID` and `secrets.RELEASE_CUT_APP_PRIVATE_KEY` via step `env:` before minting in both jobs and exit non-zero with an actionable diagnostic message if either is missing. Never fall back to `secrets.GITHUB_TOKEN`.
3. **Read-Only `GITHUB_TOKEN` & Declarative Policy Enforcement**: Tighten job-level `GITHUB_TOKEN` permissions on both jobs in `.github/workflows/release-cut.yml` to `{ contents: read }`, remove the obsolete `[[workflow_linter.exceptions]]` write exemptions for `release-cut.yml` from `verification_whitelist.toml`, and add `[[workflow_linter.required_release_policies]]` entries requiring `actions/create-github-app-token@` on both jobs and `require_environment = true` on `tag-release`.
4. **Contract Test Coverage**: Add unit contract tests in `apps/ci_verification/src/workflow_linter/release_cut_contract_tests.rs` asserting that `release-cut.yml` never binds `secrets.GITHUB_TOKEN`, enforces fail-closed credential checks and least-privilege scoped token minting, preserves `persist-credentials: false`, and keeps `cancel-in-progress: false`.

## Consequences

- Automated release PRs and `v*` tags trigger all downstream CI, security, and release publication workflows without manual intervention or long-lived personal access tokens, and minted tokens are automatically revoked at job completion.
- Maintainers must provision the repository/environment variable `RELEASE_CUT_APP_ID` and secret `RELEASE_CUT_APP_PRIVATE_KEY` for a GitHub App installed on the repository with `Contents: Read and write` and `Pull requests: Read and write` permissions; missing configuration fails closed before mutating git refs.
- `cargo run -p xtask -- lint-workflows` and `cargo test -p ci_verification` enforce the hardened `release-cut.yml` contract in CI.
