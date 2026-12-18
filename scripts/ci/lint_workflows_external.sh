#!/usr/bin/env bash
set -euo pipefail

# Run actionlint and zizmor across all GitHub Actions workflows and composite actions.
# Note: *-cancel.yml workflows intentionally use `if: false` for zero-runner closed-PR
# cancellation (enforced by apps/ci_verification/src/workflow_linter/closed_pr_cancel_tests.rs).
actionlint -ignore 'constant expression "false" in condition'
zizmor --offline --config .github/zizmor.yml .github/workflows .github/actions
