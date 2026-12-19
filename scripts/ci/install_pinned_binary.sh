#!/usr/bin/env bash
set -euo pipefail

# Download, SHA-256 verify (fail-closed), and install a pinned CI binary.
# Required environment variables:
#   TOOL_NAME      - biome | actionlint | zizmor | shellcheck
#   TOOL_VERSION   - explicit semantic version matching checksums.sha256
#   BIN_DIR        - destination directory for extracted executable
# Optional environment variables:
#   CHECKSUM_MANIFEST - path to SHA-256 manifest (default: .github/actions/ci-binary-cache/checksums.sha256)
#   DOWNLOAD_URL_OVERRIDE - optional file:// or https:// URL for testing

MANIFEST="${CHECKSUM_MANIFEST:-.github/actions/ci-binary-cache/checksums.sha256}"

if [ -z "${TOOL_NAME:-}" ] || [ -z "${TOOL_VERSION:-}" ] || [ -z "${BIN_DIR:-}" ]; then
  echo "Error: TOOL_NAME, TOOL_VERSION, and BIN_DIR are required." >&2
  exit 1
fi

if [ ! -f "$MANIFEST" ]; then
  echo "Error: Checksum manifest not found: $MANIFEST" >&2
  exit 1
fi

case "$TOOL_NAME" in
  biome)
    ASSET_NAME="biome-linux-x64"
    URL="https://github.com/biomejs/biome/releases/download/%40biomejs%2Fbiome%40${TOOL_VERSION}/${ASSET_NAME}"
    EXTRACT_MODE="raw"
    BIN_NAME="biome"
    ;;
  actionlint)
    ASSET_NAME="actionlint_${TOOL_VERSION}_linux_amd64.tar.gz"
    URL="https://github.com/rhysd/actionlint/releases/download/v${TOOL_VERSION}/${ASSET_NAME}"
    EXTRACT_MODE="tar_root"
    BIN_NAME="actionlint"
    ;;
  zizmor)
    ASSET_NAME="zizmor-x86_64-unknown-linux-gnu.tar.gz"
    URL="https://github.com/zizmorcore/zizmor/releases/download/v${TOOL_VERSION}/${ASSET_NAME}"
    EXTRACT_MODE="tar_root"
    BIN_NAME="zizmor"
    ;;
  shellcheck)
    ASSET_NAME="shellcheck-v${TOOL_VERSION}.linux.x86_64.tar.gz"
    URL="https://github.com/koalaman/shellcheck/releases/download/v${TOOL_VERSION}/${ASSET_NAME}"
    EXTRACT_MODE="tar_strip1"
    BIN_NAME="shellcheck"
    ;;
  *)
    echo "Error: Unsupported pinned binary tool '${TOOL_NAME}'." >&2
    exit 1
    ;;
esac

if [ -n "${DOWNLOAD_URL_OVERRIDE:-}" ]; then
  URL="$DOWNLOAD_URL_OVERRIDE"
fi

expected_sha="$(awk -v asset="$ASSET_NAME" '
  /^[0-9a-fA-F]{64}[[:space:]]+/ {
    if ($2 == asset) {
      print tolower($1)
      exit
    }
  }
' "$MANIFEST")"

if [ -z "$expected_sha" ]; then
  echo "Error: No SHA-256 entry for '${ASSET_NAME}' in '${MANIFEST}' (failing closed)." >&2
  exit 1
fi

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
archive_path="${tmp_dir}/${ASSET_NAME}"

curl -fsSL --retry 3 --retry-delay 2 --retry-connrefused "$URL" -o "$archive_path"

if command -v sha256sum >/dev/null 2>&1; then
  actual_sha="$(sha256sum "$archive_path" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  actual_sha="$(shasum -a 256 "$archive_path" | awk '{print tolower($1)}')"
else
  echo "Error: Neither sha256sum nor shasum is available for checksum verification." >&2
  exit 1
fi

if [ "$actual_sha" != "$expected_sha" ]; then
  echo "Error: SHA-256 mismatch for '${ASSET_NAME}': expected ${expected_sha}, got ${actual_sha}." >&2
  exit 1
fi

mkdir -p "$BIN_DIR"
case "$EXTRACT_MODE" in
  raw)
    install -m 0755 "$archive_path" "${BIN_DIR}/${BIN_NAME}"
    ;;
  tar_root)
    tar -xzf "$archive_path" -C "$BIN_DIR" "$BIN_NAME"
    chmod 0755 "${BIN_DIR}/${BIN_NAME}"
    ;;
  tar_strip1)
    tar -xzf "$archive_path" --strip-components=1 -C "$BIN_DIR" "shellcheck-v${TOOL_VERSION}/${BIN_NAME}"
    chmod 0755 "${BIN_DIR}/${BIN_NAME}"
    ;;
  *)
    echo "Error: Unknown extraction mode '${EXTRACT_MODE}'." >&2
    exit 1
    ;;
esac

if [ "$BIN_NAME" = "actionlint" ]; then
  "${BIN_DIR}/${BIN_NAME}" -version
else
  "${BIN_DIR}/${BIN_NAME}" --version
fi
