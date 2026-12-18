#!/usr/bin/env bash
set -euo pipefail

RELEASE_MODE="${RELEASE_MODE:-}"
RELEASE_VERSION="${RELEASE_VERSION:-}"

if [ -z "$RELEASE_VERSION" ]; then
  echo "Error: RELEASE_VERSION must not be empty" >&2
  exit 1
fi

if [[ "$RELEASE_VERSION" == *"+"* ]]; then
  echo "Error: SemVer +build metadata is not allowed in RELEASE_VERSION: $RELEASE_VERSION" >&2
  exit 1
fi

SEMVER_RE='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-(alpha|beta|rc)\.(0|[1-9][0-9]*)|-(0|[1-9][0-9]*))?$'
if [[ ! "$RELEASE_VERSION" =~ $SEMVER_RE ]]; then
  echo "Error: Invalid semantic version (omit leading 'v'): $RELEASE_VERSION" >&2
  exit 1
fi

RELEASE_TAG="v${RELEASE_VERSION}"

configure_git_identity() {
  git config user.name "github-actions[bot]"
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
  gh auth setup-git
}

run_parity_gates() {
  cargo run -p xtask -- prepare-release --version "$RELEASE_VERSION" --check
  cargo run -p unified_verification -- check-profiles
  cargo run -p unified_verification -- check-release-tag --tag "$RELEASE_TAG"
}

case "$RELEASE_MODE" in
  prepare-pr)
    cargo run -p xtask -- prepare-release --version "$RELEASE_VERSION"
    cargo update --workspace
    run_parity_gates

    if git diff --quiet; then
      echo "Workspace already matches ${RELEASE_VERSION}; no version-bump PR needed."
      exit 0
    fi

    branch="release/${RELEASE_TAG}"
    configure_git_identity
    git checkout -B "$branch"
    git add -A
    git commit -m "chore(release): prepare ${RELEASE_TAG}"
    git push --force-with-lease origin "HEAD:refs/heads/${branch}"

    pr_title="chore(release): prepare ${RELEASE_TAG}"
    pr_body="$(cat <<EOF
Automated release preparation PR for \`${RELEASE_TAG}\`.

- Synchronized \`[workspace.package].version\`, internal release-crate path dependencies, polyglot manifests (\`package.json\`, \`pyproject.toml\`, \`Project.toml\`, \`DESCRIPTION\`), \`README.md\`, \`crates/04_bindings/oxidizemath/README.md\`, and \`Cargo.lock\`.
- Verified \`xtask prepare-release --version ${RELEASE_VERSION} --check\`, \`unified_verification check-profiles\`, and \`unified_verification check-release-tag --tag ${RELEASE_TAG}\`.

After CI is green and this PR merges to \`main\`, run the \`Release Cut\` workflow in \`tag-release\` mode with version \`${RELEASE_VERSION}\` to push tag \`${RELEASE_TAG}\`.
EOF
)"

    existing_pr="$(gh pr list --head "$branch" --base main --state open --json number --jq '.[0].number // empty')"
    if [ -n "$existing_pr" ]; then
      gh pr edit "$existing_pr" --title "$pr_title" --body "$pr_body"
    else
      gh pr create --base main --head "$branch" --title "$pr_title" --body "$pr_body"
    fi
    ;;

  tag-release)
    if [ "${GIT_REF:-}" != "refs/heads/main" ]; then
      echo "Error: tag-release mode must be dispatched from refs/heads/main (got '${GIT_REF:-unset}')" >&2
      exit 1
    fi

    run_parity_gates

    if git rev-parse -q --verify "refs/tags/${RELEASE_TAG}" >/dev/null 2>&1; then
      echo "Error: Tag ${RELEASE_TAG} already exists locally; refusing to overwrite or delete tags" >&2
      exit 1
    fi

    if [ -n "$(git ls-remote --tags origin "refs/tags/${RELEASE_TAG}")" ]; then
      echo "Error: Tag ${RELEASE_TAG} already exists on origin; refusing to overwrite or delete tags" >&2
      exit 1
    fi

    configure_git_identity
    git tag -a "$RELEASE_TAG" -m "Release ${RELEASE_TAG}"
    git push origin "refs/tags/${RELEASE_TAG}"
    echo "Successfully created and pushed verified release tag ${RELEASE_TAG}."
    ;;

  *)
    echo "Error: Invalid RELEASE_MODE '${RELEASE_MODE}' (expected 'prepare-pr' or 'tag-release')" >&2
    exit 1
    ;;
esac
