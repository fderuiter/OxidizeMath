#!/usr/bin/env bash
set -euo pipefail

TARGET_LABEL="${MATRIX_TARGET:-linux-x86_64}"
REQUIRE_JULIA_TEST="${REQUIRE_JULIA_TEST:-0}"
REQUIRE_R_TEST="${REQUIRE_R_TEST:-0}"

if [ "${RUN_ABI_CHECK:-0}" = "1" ] || command -v cbindgen >/dev/null 2>&1; then
  cargo run -p xtask -- check-bindings-abi
fi

cargo build --release -p oxidize_ffi

STAGE_DIR="target/ffi-pkg"
VERIFY_DIR="target/ffi-pkg-verify"
R_LIB_DIR="target/ffi-r-lib"
OUT_DIR="target/ffi-release"
rm -rf "$STAGE_DIR" "$VERIFY_DIR" "$R_LIB_DIR" "$OUT_DIR"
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

IS_WINDOWS=0
case "${TARGET_LABEL}:$(uname -s)" in
  windows-*|*:MINGW*|*:MSYS*|*:CYGWIN*)
    IS_WINDOWS=1
    ;;
esac

if [ "$IS_WINDOWS" = "1" ]; then
  if [ ! -f target/release/oxidize_ffi.dll.lib ] || [ ! -f target/release/oxidize_ffi.dll ]; then
    echo "Error: expected target/release/oxidize_ffi.dll and oxidize_ffi.dll.lib on Windows" >&2
    exit 1
  fi
  cp target/release/oxidize_ffi.dll target/oxidize_ffi.dll
  if command -v cl.exe >/dev/null 2>&1; then
    MSYS_NO_PATHCONV=1 cl.exe /nologo /std:c11 /W4 /WX \
      /I"$STAGE_DIR/include" \
      crates/04_bindings/oxidize_ffi/tests/c_abi_test.c \
      /Fe:target/c_abi_test.exe \
      /Fo:target/c_abi_test.obj \
      /link target/release/oxidize_ffi.dll.lib
  else
    VSWHERE="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
    if [ ! -x "$VSWHERE" ]; then
      echo "Error: MSVC cl.exe and vswhere.exe not found on Windows" >&2
      exit 1
    fi
    VS_INSTALL="$("$VSWHERE" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | tr -d '\r')"
    if [ -z "$VS_INSTALL" ]; then
      echo "Error: Visual Studio C++ build tools installation not found" >&2
      exit 1
    fi
    VCVARS="${VS_INSTALL}\\VC\\Auxiliary\\Build\\vcvars64.bat"
    STAGE_INCLUDE_WIN="${STAGE_DIR//\//\\}\\include"
    BUILD_BAT="target/build_c_abi_test.bat"
    printf '@echo off\r\ncall "%s" >nul || exit /b 1\r\ncl.exe /nologo /std:c11 /W4 /WX /I"%s" crates\\04_bindings\\oxidize_ffi\\tests\\c_abi_test.c /Fe:target\\c_abi_test.exe /Fo:target\\c_abi_test.obj /link target\\release\\oxidize_ffi.dll.lib || exit /b 1\r\n' \
      "$VCVARS" "$STAGE_INCLUDE_WIN" > "$BUILD_BAT"
    MSYS_NO_PATHCONV=1 cmd.exe /c 'target\build_c_abi_test.bat'
    rm -f "$BUILD_BAT"
  fi
  ./target/c_abi_test.exe
  rm -f target/c_abi_test.exe target/c_abi_test.obj target/oxidize_ffi.dll target/build_c_abi_test.bat
elif [ -f target/release/liboxidize_ffi.a ] && command -v cc >/dev/null 2>&1; then
  cc -std=c99 -Wall -Wextra -Werror \
    -I"$STAGE_DIR/include" \
    crates/04_bindings/oxidize_ffi/tests/c_abi_test.c \
    target/release/liboxidize_ffi.a \
    -lpthread -ldl -lm \
    -o target/c_abi_test
  ./target/c_abi_test
  rm -f target/c_abi_test
else
  echo "Error: unable to compile c_abi_test.c (missing cc or liboxidize_ffi.a)" >&2
  exit 1
fi

ARCHIVE="$OUT_DIR/oxidize-ffi-${TARGET_LABEL}.tar.gz"
tar -C "$STAGE_DIR" -czf "$ARCHIVE" .

mkdir -p "$VERIFY_DIR"
tar -C "$VERIFY_DIR" -xzf "$ARCHIVE"

if command -v julia >/dev/null 2>&1; then
  env -u OXIDIZE_FFI_LIB julia --project="$VERIFY_DIR/bindings/julia/OxidizeMath.jl" \
    -e 'using Pkg; Pkg.test()'
elif [ "$REQUIRE_JULIA_TEST" = "1" ]; then
  echo "Error: julia is required for staged tarball verification" >&2
  exit 1
fi

if [ "$IS_WINDOWS" = "1" ] && [ "$REQUIRE_R_TEST" != "1" ]; then
  echo "Skipping R verification on Windows (REQUIRE_R_TEST=$REQUIRE_R_TEST)."
elif command -v R >/dev/null 2>&1 && command -v Rscript >/dev/null 2>&1; then
  mkdir -p "$R_LIB_DIR"
  R CMD INSTALL --no-multiarch -l "$R_LIB_DIR" "$VERIFY_DIR/bindings/r/oxidizemath"
  R_LIBS_USER="$(cd "$R_LIB_DIR" && pwd)" \
    Rscript "$VERIFY_DIR/bindings/r/oxidizemath/tests/test_oxidizemath.R"
elif [ "$REQUIRE_R_TEST" = "1" ]; then
  echo "Error: R and Rscript are required for staged tarball verification" >&2
  exit 1
fi

rm -rf "$VERIFY_DIR" "$R_LIB_DIR"
