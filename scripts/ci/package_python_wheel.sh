#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="target/python-wheels"
VENV_DIR="target/python-wheels-venv"
rm -rf "$OUT_DIR" "$VENV_DIR"
mkdir -p "$OUT_DIR"

if [ -z "${PYTHON_BIN:-}" ]; then
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
      if command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
      else
        PYTHON_BIN="python3"
      fi
      ;;
    *)
      if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
      else
        PYTHON_BIN="python"
      fi
      ;;
  esac
fi

"$PYTHON_BIN" -m venv "$VENV_DIR"
if [ -x "$VENV_DIR/Scripts/python.exe" ]; then
  VENV_PY="$VENV_DIR/Scripts/python.exe"
  VENV_BIN="$VENV_DIR/Scripts"
else
  VENV_PY="$VENV_DIR/bin/python"
  VENV_BIN="$VENV_DIR/bin"
fi
export PATH="$VENV_BIN:$PATH"

"$VENV_PY" -m pip install --upgrade pip >/dev/null
"$VENV_PY" -m pip install --quiet \
  "maturin>=1.7,<2.0" "mypy>=1.11" "numpy>=1.26" "pytest>=8.0" "twine>=5.0"

maturin build --release \
  --manifest-path crates/04_bindings/oxidize_py/Cargo.toml \
  --out "$OUT_DIR"

shopt -s nullglob
wheels=("$OUT_DIR"/*.whl)
shopt -u nullglob
if [ "${#wheels[@]}" -eq 0 ]; then
  echo "Error: maturin produced no wheel files in $OUT_DIR" >&2
  exit 1
fi

"$VENV_PY" -m pip install --force-reinstall "${wheels[0]}"
"$VENV_PY" -m pytest -v crates/04_bindings/oxidize_py/tests/test_oxidize_py.py
"$VENV_PY" -m mypy --strict crates/04_bindings/oxidize_py/python/oxidize_py/__init__.pyi
"$VENV_PY" -m mypy.stubtest oxidize_py
