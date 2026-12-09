#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="target/python-wheels"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

python3 -m pip install --upgrade pip >/dev/null
python3 -m pip install --quiet "maturin>=1.7,<2.0" "numpy>=1.26" "pytest>=8.0"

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

python3 -m pip install --force-reinstall "${wheels[0]}"
pytest -v crates/04_bindings/oxidize_py/tests/test_oxidize_py.py
