#!/usr/bin/env bash
set -euo pipefail

cargo build --target wasm32-unknown-unknown --profile wasm-release -p oxidize_wasm
rm -rf target/wasm-sdk-pkg target/wasm-sdk-release
mkdir -p target/wasm-sdk-pkg target/wasm-sdk-release
wasm-bindgen --target web --typescript \
  --out-dir target/wasm-sdk-pkg \
  --out-name oxidize_wasm \
  target/wasm32-unknown-unknown/wasm-release/oxidize_wasm.wasm

WASM_OPT_BIN=""
if [ -x "$HOME/.cache/trunk/wasm-opt-version_123/bin/wasm-opt" ]; then
  WASM_OPT_BIN="$HOME/.cache/trunk/wasm-opt-version_123/bin/wasm-opt"
elif [ -d "$HOME/.cache/trunk" ]; then
  WASM_OPT_BIN="$(find "$HOME/.cache/trunk" -type f -name wasm-opt -perm -111 | head -n 1 || true)"
fi
if [ -z "$WASM_OPT_BIN" ] && command -v wasm-opt >/dev/null 2>&1; then
  WASM_OPT_BIN="$(command -v wasm-opt)"
fi
if [ -z "$WASM_OPT_BIN" ]; then
  echo "Error: pinned Binaryen wasm-opt (version_123) not found in ~/.cache/trunk or PATH" >&2
  exit 1
fi

"$WASM_OPT_BIN" -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals \
  -o target/wasm-sdk-pkg/oxidize_wasm_bg.wasm.opt \
  target/wasm-sdk-pkg/oxidize_wasm_bg.wasm
mv target/wasm-sdk-pkg/oxidize_wasm_bg.wasm.opt target/wasm-sdk-pkg/oxidize_wasm_bg.wasm
cp crates/04_bindings/oxidize_wasm/package.json target/wasm-sdk-pkg/package.json
cp crates/04_bindings/oxidize_wasm/README.md target/wasm-sdk-pkg/README.md
cp LICENSE target/wasm-sdk-pkg/LICENSE
bash scripts/verify_wasm_budget.sh --sdk target/wasm-sdk-pkg 256000
PACKED_TGZ="$(cd target/wasm-sdk-pkg && npm pack --silent | tail -n 1)"
mv "target/wasm-sdk-pkg/${PACKED_TGZ}" target/wasm-sdk-release/oxidize-wasm-npm-sdk.tar.gz
tar -tzf target/wasm-sdk-release/oxidize-wasm-npm-sdk.tar.gz | grep -qx "package/package.json"
tar -tzf target/wasm-sdk-release/oxidize-wasm-npm-sdk.tar.gz | grep -qx "package/LICENSE"
tar -tzf target/wasm-sdk-release/oxidize-wasm-npm-sdk.tar.gz | grep -qx "package/oxidize_wasm_bg.wasm"
