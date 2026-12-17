# ADR 20261217: Enforce Ref-Scoped Push Concurrency with Deploy-Aware Linter Rules

## Status

Accepted

## Context

The workflow linter in `apps/ci_verification/src/workflow_linter/concurrency.rs` previously required `github.run_id` or `github.sha` in concurrency group keys for workflows triggering on `on.push.branches`, and unconditionally banned `cancel-in-progress: true` on branch pushes. As a result, `.github/workflows/ci.yml`, `.github/workflows/codeql.yml`, `.github/workflows/readme-maintenance.yml`, and five reusable `workflow_call` files (`bindings.yml`, `ci-artifacts.yml`, `ci-native.yml`, `ci-preflight.yml`, `ci-wasm.yml`) fell back to `|| github.run_id` for non-PR events. During rapid `main` merge bursts, GitHub Actions could not collapse intermediate queued runs or cancel superseded read-only validation runs, causing multi-hour runner queues and delaying active pull request checks.

## Decision

1. **Stable Ref-Scoped Push Concurrency**: Update `apps/ci_verification/src/workflow_linter/concurrency.rs` and `apps/ci_verification/src/workflow_linter/concurrency_eval.rs` to reject `github.run_id` and `github.sha` on `on.push.branches` by simulating two pushes to the same branch (requiring identical groups) and a push to a distinct branch (requiring distinct groups).
2. **Cross-Event Isolation**: Extend `PushSimContext` with `SimEvent` (`PushBranch`, `PushTag`, `MergeGroup`, `Schedule`, `WorkflowDispatch`) and verify that `push` on branches, `push` on `v*` tags, `merge_group`, and `schedule` evaluate to distinct concurrency groups.
3. **Deploy-Aware Cancellation**: Inspect the workflow YAML AST for `environment:` blocks, `pages: write`, `contents: write`, or `id-token: write` permissions, or `uses:` calls to `./.github/workflows/ci-pages.yml` or `./.github/workflows/ci-release.yml`. Enforce `cancel-in-progress: false` on branch pushes for deploy-capable workflows while allowing push cancellation on pure validation workflows and keeping `schedule` and `workflow_dispatch` runs non-cancelling.
4. **Workflow Migration**: Replace `|| github.run_id` with `format('{0}-{1}', github.event_name, github.ref)` in `ci.yml`, `codeql.yml`, `readme-maintenance.yml`, `bindings.yml`, `ci-artifacts.yml` (preserving `${{ inputs.mode }}`), `ci-native.yml`, `ci-preflight.yml`, and `ci-wasm.yml`; enable push cancellation on `codeql.yml` and `readme-maintenance.yml`; preserve non-cancelling deploy locks in `ci-pages.yml` and `ci-release.yml`.

## Consequences

- Rapid `main` push bursts keep at most one running and one pending `Rust CI` run per branch ref through GitHub Actions' two-slot concurrency queue while protecting GitHub Pages and release publication locks.
- Superseded `CodeQL` and `README Maintenance` runs on `main` cancel automatically when newer pushes arrive, while scheduled and manually dispatched runs remain non-cancelling.
- Release tags (`v*`), `merge_group`, `schedule`, and `ci-artifacts.yml` modes (`compile-papers` vs `package`) remain isolated in distinct concurrency groups.
