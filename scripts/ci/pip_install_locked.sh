#!/usr/bin/env bash
set -euo pipefail

# Install hash-verified Python wheels from a committed lockfile using --require-hashes --only-binary=:all:.
# Usage: bash scripts/ci/pip_install_locked.sh <requirements-file> [python-bin]

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: $0 <requirements-file> [python-bin]" >&2
  exit 1
fi

REQ_FILE="$1"
PY_BIN="${2:-python3}"

if [ ! -f "$REQ_FILE" ]; then
  echo "Error: Requirements lockfile not found: $REQ_FILE" >&2
  exit 1
fi

PIP_ARGS=(install --quiet --require-hashes --only-binary=:all: -r "$REQ_FILE")

if [ -n "${VIRTUAL_ENV:-}" ]; then
  "$PY_BIN" -m pip "${PIP_ARGS[@]}"
else
  "$PY_BIN" -m pip "${PIP_ARGS[@]}" --user \
    || "$PY_BIN" -m pip "${PIP_ARGS[@]}" --break-system-packages
  if [ -n "${GITHUB_PATH:-}" ] && [ -d "${HOME}/.local/bin" ]; then
    printf '%s\n' "${HOME}/.local/bin" >> "$GITHUB_PATH"
  fi
fi
