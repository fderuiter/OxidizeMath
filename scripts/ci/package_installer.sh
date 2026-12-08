#!/usr/bin/env bash
set -euo pipefail

restore_gui_manifest() {
  git checkout -- apps/math_explorer_gui/Cargo.toml
}

if [ "$MATRIX_TARGET" = "wix" ] && [ "${IS_PRERELEASE:-false}" = "true" ]; then
  WIX_VER_RE='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)-(0|[1-9][0-9]{0,4})$'
  if [[ ! "${WIX_VERSION:-}" =~ $WIX_VER_RE ]]; then
    echo "Error: Invalid mapped WiX pre-release version: ${WIX_VERSION:-<empty>}" >&2
    exit 1
  fi
  trap restore_gui_manifest EXIT
  awk -v ver="$WIX_VERSION" '
    { sub(/\r$/, "") }
    $0 == "[package.metadata.packager]" && !inserted {
      print
      printf "version = \"%s\"\n", ver
      inserted = 1
      next
    }
    { print }
    END { if (!inserted) exit 1 }
  ' apps/math_explorer_gui/Cargo.toml > apps/math_explorer_gui/Cargo.toml.wix-tmp
  mv apps/math_explorer_gui/Cargo.toml.wix-tmp apps/math_explorer_gui/Cargo.toml
fi

cargo packager --release -p math_explorer_gui -f "$MATRIX_TARGET"
