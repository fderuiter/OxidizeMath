#!/usr/bin/env bash
set -euo pipefail

if [ -z "${RELEASE_TAG:-}" ]; then
  echo "Error: RELEASE_TAG must not be empty" >&2
  exit 1
fi

if [[ "$RELEASE_TAG" == *"+"* ]]; then
  echo "Error: SemVer +build metadata is not allowed in RELEASE_TAG: $RELEASE_TAG" >&2
  exit 1
fi

SEMVER_RE='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-(alpha|beta|rc)\.(0|[1-9][0-9]*)|-(0|[1-9][0-9]*))?$'
if [[ ! "$RELEASE_TAG" =~ $SEMVER_RE ]]; then
  echo "Error: Invalid semantic version release tag: $RELEASE_TAG" >&2
  exit 1
fi

shopt -s nullglob
assets=()
for candidate in release-assets/*; do
  if [ -f "$candidate" ]; then
    if [ ! -s "$candidate" ]; then
      echo "Error: Staged release asset is empty: $candidate" >&2
      exit 1
    fi
    assets+=("$candidate")
  fi
done

if [ "${#assets[@]}" -eq 0 ]; then
  echo "Error: No staged assets found in release-assets/" >&2
  exit 1
fi

verify_remote_release_assets() {
  local tag="$1"
  shift
  local remote_json
  if ! remote_json="$(gh release view --json assets -- "$tag")"; then
    echo "Error: Failed to query remote GitHub Release assets for $tag; leaving release in draft state" >&2
    exit 1
  fi

  if ! REMOTE_ASSETS_JSON="$remote_json" python3 - "$tag" "$@" <<'PY'
import json
import os
import sys

tag = sys.argv[1]
expected_paths = sys.argv[2:]
expected_names = sorted(os.path.basename(p) for p in expected_paths)

try:
    payload = json.loads(os.environ.get("REMOTE_ASSETS_JSON", ""))
except json.JSONDecodeError as exc:
    print(f"Error: Invalid JSON from gh release view for {tag}: {exc}", file=sys.stderr)
    sys.exit(1)

remote_assets = payload.get("assets")
if not isinstance(remote_assets, list) or not remote_assets:
    print(
        f"Error: Remote GitHub Release {tag} has zero uploaded assets; leaving release in draft state",
        file=sys.stderr,
    )
    sys.exit(1)

remote_sizes = {}
for item in remote_assets:
    if isinstance(item, dict) and isinstance(item.get("name"), str):
        remote_sizes[item["name"]] = item.get("size")

missing = []
empty = []
for name in expected_names:
    if name not in remote_sizes:
        missing.append(name)
    else:
        size = remote_sizes[name]
        if not isinstance(size, int) or size <= 0:
            empty.append(name)

if missing or empty:
    if missing:
        print(
            f"Error: Remote GitHub Release {tag} is missing {len(missing)} staged asset(s): {', '.join(missing)}; leaving release in draft state",
            file=sys.stderr,
        )
    if empty:
        print(
            f"Error: Remote GitHub Release {tag} has empty/zero-byte asset(s): {', '.join(empty)}; leaving release in draft state",
            file=sys.stderr,
        )
    sys.exit(1)

print(f"Verified all {len(expected_names)} staged asset(s) are present and non-empty on GitHub Release {tag}.")
PY
  then
    exit 1
  fi
}

edit_flags=(--draft=false --verify-tag)
if [ "${IS_PRERELEASE:-false}" = "true" ]; then
  edit_flags+=(--prerelease)
else
  edit_flags+=(--prerelease=false)
fi

if gh release view -- "$RELEASE_TAG" >/dev/null 2>&1; then
  echo "Existing release detected for $RELEASE_TAG; uploading assets with --clobber..."
  gh release upload --clobber -- "$RELEASE_TAG" "${assets[@]}"
else
  create_flags=(
    --draft
    --verify-tag
    --title "$RELEASE_TAG"
    --generate-notes
  )
  if [ "${IS_PRERELEASE:-false}" = "true" ]; then
    create_flags+=(--prerelease)
  fi
  gh release create "${create_flags[@]}" -- "$RELEASE_TAG" "${assets[@]}"
fi

verify_remote_release_assets "$RELEASE_TAG" "${assets[@]}"
gh release edit "${edit_flags[@]}" -- "$RELEASE_TAG"
