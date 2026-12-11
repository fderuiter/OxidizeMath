#!/usr/bin/env bash
set -euo pipefail

# Prune stale target/debug build artifacts older than the build start marker
# before actions/cache saves the post-job target cache.
MARKER="${1:-target/.cache-start-marker}"

if [ ! -f "$MARKER" ]; then
  exit 0
fi

prune_debug_dir() {
  local debug_dir="$1"
  [ -d "$debug_dir" ] || return 0
  for sub in deps build .fingerprint; do
    if [ -d "${debug_dir}/${sub}" ]; then
      find "${debug_dir}/${sub}" -type f ! -newer "$MARKER" -delete
      find "${debug_dir}/${sub}" -depth -type d -empty -delete
    fi
  done
}

prune_debug_dir "target/debug"
for target_dir in target/*; do
  if [ -d "${target_dir}/debug" ]; then
    prune_debug_dir "${target_dir}/debug"
  fi
done

rm -f "$MARKER"
