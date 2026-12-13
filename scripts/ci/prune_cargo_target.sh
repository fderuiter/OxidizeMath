#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

# Prune stale Cargo build artifacts across debug, release, and wasm-release
# profiles older than the build start marker before actions/cache saves the
# post-job target cache.
MARKER="${1:-target/.cache-start-marker}"

if [ ! -f "$MARKER" ]; then
  exit 0
fi

prune_profile_dir() {
  local profile_dir="$1"
  [ -d "$profile_dir" ] || return 0
  for sub in deps build .fingerprint; do
    if [ -d "${profile_dir}/${sub}" ]; then
      find "${profile_dir}/${sub}" -type f ! -newer "$MARKER" -delete
      find "${profile_dir}/${sub}" -depth -type d -empty -delete
    fi
  done
}

for profile in debug release wasm-release; do
  prune_profile_dir "target/${profile}"
  for target_dir in target/*/; do
    prune_profile_dir "${target_dir}${profile}"
  done
done

rm -f "$MARKER"
