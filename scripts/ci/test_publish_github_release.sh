#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PUBLISH_SCRIPT="${SCRIPT_DIR}/publish_github_release.sh"

WORK_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

create_stub_gh() {
  local bin_dir="$1"
  mkdir -p "$bin_dir"
  cat > "${bin_dir}/gh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

printf '%s\n' "$*" >> "${GH_LOG_FILE}"

if [ "${1:-}" != "release" ]; then
  echo "Unexpected gh command: $*" >&2
  exit 1
fi
subcmd="${2:-}"

case "$subcmd" in
  view)
    if [[ " $* " == *" --json "* ]]; then
      printf '%s\n' "${GH_STUB_ASSETS_JSON}"
      exit 0
    fi
    if [ "${GH_STUB_EXISTS:-false}" = "true" ]; then
      exit 0
    fi
    exit 1
    ;;
  create|upload|edit)
    exit 0
    ;;
  *)
    echo "Unexpected gh release subcommand: $subcmd" >&2
    exit 1
    ;;
esac
EOF
  chmod +x "${bin_dir}/gh"
}

seed_staged_assets() {
  local root="$1"
  mkdir -p "${root}/release-assets"
  printf 'deb-binary\n' > "${root}/release-assets/math-explorer_0.5.2_amd64.deb"
  printf 'sha-manifest\n' > "${root}/release-assets/SHA256SUMS"
}

BIN_DIR="${WORK_DIR}/bin"
create_stub_gh "$BIN_DIR"

# Case 1: New release creates draft, verifies all remote assets, then promotes --draft=false
case_dir="${WORK_DIR}/new-release-ok"
mkdir -p "$case_dir"
seed_staged_assets "$case_dir"
log_file="${case_dir}/gh.log"
: > "$log_file"
(
  cd "$case_dir" || exit 1
  PATH="${BIN_DIR}:${PATH}" \
    GH_LOG_FILE="$log_file" \
    GH_STUB_EXISTS="false" \
    GH_STUB_ASSETS_JSON='{"assets":[{"name":"math-explorer_0.5.2_amd64.deb","size":11},{"name":"SHA256SUMS","size":13}]}' \
    RELEASE_TAG="v0.5.2" \
    IS_PRERELEASE="false" \
    bash "$PUBLISH_SCRIPT"
)
grep -q '^release create --draft --verify-tag --title v0.5.2 --generate-notes -- v0.5.2 ' "$log_file"
grep -q '^release view --json assets -- v0.5.2$' "$log_file"
grep -q '^release edit --draft=false --verify-tag --prerelease=false -- v0.5.2$' "$log_file"
echo "PASS: new release creates draft, verifies remote assets, and un-drafts"

# Case 2: Existing draft release uploads with --clobber, verifies remote assets, then un-drafts
case_dir="${WORK_DIR}/existing-release-ok"
mkdir -p "$case_dir"
seed_staged_assets "$case_dir"
log_file="${case_dir}/gh.log"
: > "$log_file"
(
  cd "$case_dir" || exit 1
  PATH="${BIN_DIR}:${PATH}" \
    GH_LOG_FILE="$log_file" \
    GH_STUB_EXISTS="true" \
    GH_STUB_ASSETS_JSON='{"assets":[{"name":"math-explorer_0.5.2_amd64.deb","size":11},{"name":"SHA256SUMS","size":13}]}' \
    RELEASE_TAG="v0.5.2" \
    IS_PRERELEASE="false" \
    bash "$PUBLISH_SCRIPT"
)
grep -q '^release upload --clobber -- v0.5.2 ' "$log_file"
grep -q '^release view --json assets -- v0.5.2$' "$log_file"
grep -q '^release edit --draft=false --verify-tag --prerelease=false -- v0.5.2$' "$log_file"
echo "PASS: existing release uploads with --clobber, verifies remote assets, and un-drafts"

# Case 3: Missing remote asset exits nonzero and keeps release in draft state
case_dir="${WORK_DIR}/missing-remote-asset"
mkdir -p "$case_dir"
seed_staged_assets "$case_dir"
log_file="${case_dir}/gh.log"
: > "$log_file"
output=""
if output="$(
  cd "$case_dir" && \
    PATH="${BIN_DIR}:${PATH}" \
    GH_LOG_FILE="$log_file" \
    GH_STUB_EXISTS="false" \
    GH_STUB_ASSETS_JSON='{"assets":[{"name":"SHA256SUMS","size":13}]}' \
    RELEASE_TAG="v0.5.2" \
    bash "$PUBLISH_SCRIPT" 2>&1
)"; then
  echo "FAIL [missing-remote-asset]: expected publish_github_release.sh to fail" >&2
  exit 1
fi
if [[ "$output" != *"missing 1 staged asset(s): math-explorer_0.5.2_amd64.deb"* ]]; then
  echo "FAIL [missing-remote-asset]: unexpected output: $output" >&2
  exit 1
fi
if grep -q '^release edit ' "$log_file"; then
  echo "FAIL [missing-remote-asset]: gh release edit must not be called when assets are missing" >&2
  exit 1
fi
echo "PASS: missing remote asset fails loud and preserves draft state"

# Case 4: Empty remote assets list exits nonzero and keeps release in draft state
case_dir="${WORK_DIR}/empty-remote-assets"
mkdir -p "$case_dir"
seed_staged_assets "$case_dir"
log_file="${case_dir}/gh.log"
: > "$log_file"
output=""
if output="$(
  cd "$case_dir" && \
    PATH="${BIN_DIR}:${PATH}" \
    GH_LOG_FILE="$log_file" \
    GH_STUB_EXISTS="false" \
    GH_STUB_ASSETS_JSON='{"assets":[]}' \
    RELEASE_TAG="v0.5.2" \
    bash "$PUBLISH_SCRIPT" 2>&1
)"; then
  echo "FAIL [empty-remote-assets]: expected publish_github_release.sh to fail" >&2
  exit 1
fi
if [[ "$output" != *"zero uploaded assets"* ]]; then
  echo "FAIL [empty-remote-assets]: unexpected output: $output" >&2
  exit 1
fi
if grep -q '^release edit ' "$log_file"; then
  echo "FAIL [empty-remote-assets]: gh release edit must not be called on zero remote assets" >&2
  exit 1
fi
echo "PASS: empty remote assets list fails loud and preserves draft state"

# Case 5: Zero-byte remote asset exits nonzero and keeps release in draft state
case_dir="${WORK_DIR}/zero-byte-remote-asset"
mkdir -p "$case_dir"
seed_staged_assets "$case_dir"
log_file="${case_dir}/gh.log"
: > "$log_file"
output=""
if output="$(
  cd "$case_dir" && \
    PATH="${BIN_DIR}:${PATH}" \
    GH_LOG_FILE="$log_file" \
    GH_STUB_EXISTS="false" \
    GH_STUB_ASSETS_JSON='{"assets":[{"name":"math-explorer_0.5.2_amd64.deb","size":0},{"name":"SHA256SUMS","size":13}]}' \
    RELEASE_TAG="v0.5.2" \
    bash "$PUBLISH_SCRIPT" 2>&1
)"; then
  echo "FAIL [zero-byte-remote-asset]: expected publish_github_release.sh to fail" >&2
  exit 1
fi
if [[ "$output" != *"empty/zero-byte asset(s): math-explorer_0.5.2_amd64.deb"* ]]; then
  echo "FAIL [zero-byte-remote-asset]: unexpected output: $output" >&2
  exit 1
fi
if grep -q '^release edit ' "$log_file"; then
  echo "FAIL [zero-byte-remote-asset]: gh release edit must not be called on zero-byte remote assets" >&2
  exit 1
fi
echo "PASS: zero-byte remote asset fails loud and preserves draft state"

# Case 6: Pre-release tag propagates --prerelease flag
case_dir="${WORK_DIR}/prerelease-ok"
mkdir -p "$case_dir"
seed_staged_assets "$case_dir"
log_file="${case_dir}/gh.log"
: > "$log_file"
(
  cd "$case_dir" || exit 1
  PATH="${BIN_DIR}:${PATH}" \
    GH_LOG_FILE="$log_file" \
    GH_STUB_EXISTS="false" \
    GH_STUB_ASSETS_JSON='{"assets":[{"name":"math-explorer_0.5.2_amd64.deb","size":11},{"name":"SHA256SUMS","size":13}]}' \
    RELEASE_TAG="v0.5.2-rc.1" \
    IS_PRERELEASE="true" \
    bash "$PUBLISH_SCRIPT"
)
grep -q '^release create --draft --verify-tag --title v0.5.2-rc.1 --generate-notes --prerelease -- v0.5.2-rc.1 ' "$log_file"
grep -q '^release edit --draft=false --verify-tag --prerelease -- v0.5.2-rc.1$' "$log_file"
echo "PASS: pre-release tag propagates --prerelease flag"

echo "All publish_github_release.sh tests passed."
