#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

# Prune orphaned Cargo build artifacts across debug, release, and wasm-release
# profiles using the active `cargo metadata` dependency graph rather than file
# mtimes, so reused dependency artifacts from fallback caches are preserved.
TARGET_DIR="${1:-${CARGO_TARGET_DIR:-target}}"
TARGET_DIR="$(printf '%s' "$TARGET_DIR" | tr "\\\\" "/")"
while [ "${TARGET_DIR%/}" != "$TARGET_DIR" ]; do
  TARGET_DIR="${TARGET_DIR%/}"
done
if [ -z "$TARGET_DIR" ]; then
  TARGET_DIR="target"
fi

if [ ! -d "$TARGET_DIR" ]; then
  exit 0
fi

extract_allowlist() {
  if command -v jq >/dev/null 2>&1; then
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' jq -r '
      (.workspace_members // [] | map({(.): true}) | add // {}) as $ws |
      .packages[] |
      .name,
      (if $ws[.id] then (.targets[]? | .name)
       else (.targets[]? | select((.kind // []) | any(
         . == "lib" or . == "rlib" or . == "dylib" or . == "cdylib" or
         . == "staticlib" or . == "proc-macro" or . == "bin"
       )) | .name)
       end)
    '
  elif command -v python3 >/dev/null 2>&1 && MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' python3 -c "import json" >/dev/null 2>&1; then
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' python3 -c '
import json, sys
meta = json.load(sys.stdin)
ws = set(meta.get("workspace_members", []))
keep_kinds = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro", "bin"}
for pkg in meta.get("packages", []):
    print(pkg["name"])
    is_ws = pkg.get("id") in ws
    for target in pkg.get("targets", []):
        if is_ws or any(k in keep_kinds for k in target.get("kind", [])):
            print(target["name"])
'
  elif command -v python >/dev/null 2>&1 && MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' python -c "import json" >/dev/null 2>&1; then
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' python -c '
import json, sys
meta = json.load(sys.stdin)
ws = set(meta.get("workspace_members", []))
keep_kinds = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro", "bin"}
for pkg in meta.get("packages", []):
    print(pkg["name"])
    is_ws = pkg.get("id") in ws
    for target in pkg.get("targets", []):
        if is_ws or any(k in keep_kinds for k in target.get("kind", [])):
            print(target["name"])
'
  else
    echo "Error: Neither jq, python3, nor python is available to parse cargo metadata" >&2
    return 1
  fi
}

ALLOWLIST_FILE="$(mktemp)"
cleanup() {
  rm -f "$ALLOWLIST_FILE"
}
trap cleanup EXIT

# Not `--offline`: when Cargo.lock changes, crates this job never compiled are absent
# from the restored registry cache and metadata must fetch their manifests.
cargo metadata --format-version 1 --locked \
  | extract_allowlist \
  | tr -d '\r' \
  | tr '-' '_' \
  | sort -u > "$ALLOWLIST_FILE"

if [ ! -s "$ALLOWLIST_FILE" ]; then
  echo "Error: cargo metadata produced an empty active crate allowlist" >&2
  exit 1
fi

prune_subdir() {
  local sub_dir="$1"
  local allow_lib_prefix="$2"
  local cr=$'\r'
  [ -d "$sub_dir" ] || return 0

  while IFS= read -r orphan; do
    orphan="${orphan%"$cr"}"
    if [ -n "$orphan" ]; then
      rm -rf -- "$orphan"
    fi
  done < <(
    find "$sub_dir" -mindepth 1 -maxdepth 1 | awk -v allow_lib="$allow_lib_prefix" '
      BEGIN {
        h = "[0-9a-f]"
        h4 = h h h h
        h16 = h4 h4 h4 h4
        hash_pat = "-" h16 "(\\.|$)"
      }
      NR == FNR {
        sub(/\r$/, "")
        if ($0 != "") allowed[$0] = 1
        next
      }
      {
        sub(/\r$/, "")
        path = $0
        name = path
        gsub(/\\/, "/", name)
        sub(/^.*\//, "", name)
        if (!match(name, hash_pat)) {
          next
        }
        stem = substr(name, 1, RSTART - 1)
        gsub(/-/, "_", stem)
        if (stem in allowed) {
          next
        }
        if (allow_lib == "1" && substr(stem, 1, 3) == "lib" && (substr(stem, 4) in allowed)) {
          next
        }
        print path
      }
    ' "$ALLOWLIST_FILE" -
  )

  find "$sub_dir" -mindepth 1 -depth -type d -empty -delete
}

prune_profile_dir() {
  local profile_dir="$1"
  [ -d "$profile_dir" ] || return 0
  prune_subdir "${profile_dir}/deps" "1"
  prune_subdir "${profile_dir}/build" "0"
  prune_subdir "${profile_dir}/.fingerprint" "0"
}

for profile in debug release wasm-release; do
  prune_profile_dir "${TARGET_DIR}/${profile}"
  for target_dir in "${TARGET_DIR}"/*/; do
    [ -d "$target_dir" ] || continue
    base_dir="$(basename "$target_dir")"
    case "$base_dir" in
      debug|release|wasm-release|incremental|doc|llvm-cov-target|package|tmp|verification)
        continue
        ;;
    esac
    prune_profile_dir "${target_dir}${profile}"
  done
done

rm -f "${TARGET_DIR}/.cache-start-marker"
