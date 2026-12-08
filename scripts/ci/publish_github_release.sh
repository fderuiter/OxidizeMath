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
assets=(release-assets/*)
if [ "${#assets[@]}" -eq 0 ]; then
  echo "Error: No staged assets found in release-assets/" >&2
  exit 1
fi

edit_flags=(--draft=false --verify-tag)
if [ "${IS_PRERELEASE:-false}" = "true" ]; then
  edit_flags+=(--prerelease)
else
  edit_flags+=(--prerelease=false)
fi

if gh release view -- "$RELEASE_TAG" >/dev/null 2>&1; then
  echo "Existing release detected for $RELEASE_TAG; uploading assets with --clobber..."
  gh release upload --clobber -- "$RELEASE_TAG" "${assets[@]}"
  gh release edit "${edit_flags[@]}" -- "$RELEASE_TAG"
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
  gh release edit "${edit_flags[@]}" -- "$RELEASE_TAG"
fi
