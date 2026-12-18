#!/usr/bin/env bash
set -euo pipefail

# Lightweight Biome validation of wasm-bindgen generated JS/TS SDK artifacts.
PKG_DIR="${1:-target/wasm-sdk-pkg}"
JS_FILE="${PKG_DIR}/oxidize_wasm.js"
DTS_FILE="${PKG_DIR}/oxidize_wasm.d.ts"

for artifact in "$JS_FILE" "$DTS_FILE"; do
  if [ ! -f "$artifact" ]; then
    echo "Error: Expected generated WASM SDK artifact not found: $artifact" >&2
    exit 1
  fi
done

biome check --error-on-warnings "$JS_FILE" "$DTS_FILE"
