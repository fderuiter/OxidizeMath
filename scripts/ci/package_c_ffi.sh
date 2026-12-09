#!/usr/bin/env bash
set -euo pipefail

TARGET_LABEL="${MATRIX_TARGET:-linux-x86_64}"
cargo build --release -p oxidize_ffi

STAGE_DIR="target/ffi-pkg"
OUT_DIR="target/ffi-release"
rm -rf "$STAGE_DIR" "$OUT_DIR"
mkdir -p "$STAGE_DIR/include" "$STAGE_DIR/lib" "$STAGE_DIR/bindings" "$OUT_DIR"

cp crates/04_bindings/oxidize_ffi/include/oxidizemath.h "$STAGE_DIR/include/oxidizemath.h"
cp crates/04_bindings/oxidize_ffi/README.md "$STAGE_DIR/README.md"
cp LICENSE "$STAGE_DIR/LICENSE"
cp -R bindings/julia "$STAGE_DIR/bindings/julia"
cp -R bindings/r "$STAGE_DIR/bindings/r"

for lib in target/release/liboxidize_ffi.a target/release/liboxidize_ffi.so target/release/liboxidize_ffi.dylib target/release/oxidize_ffi.dll target/release/oxidize_ffi.dll.lib target/release/oxidize_ffi.lib; do
  if [ -f "$lib" ]; then
    cp "$lib" "$STAGE_DIR/lib/"
  fi
done

if [ -f target/release/liboxidize_ffi.a ] && command -v cc >/dev/null 2>&1; then
  cc -std=c99 -Wall -Wextra -Werror \
    -I"$STAGE_DIR/include" \
    crates/04_bindings/oxidize_ffi/tests/c_abi_test.c \
    target/release/liboxidize_ffi.a \
    -lpthread -ldl -lm \
    -o target/ffi-pkg/c_abi_test
  ./target/ffi-pkg/c_abi_test
  rm -f target/ffi-pkg/c_abi_test
fi

tar -C "$STAGE_DIR" -czf "$OUT_DIR/oxidize-ffi-${TARGET_LABEL}.tar.gz" .
