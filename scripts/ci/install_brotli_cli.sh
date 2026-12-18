#!/usr/bin/env bash
set -euo pipefail

# Install a hash-verified Python Brotli wheel and expose a compatible `brotli` CLI on PATH.
VENV_DIR="${HOME}/.cache/ci-tools/brotli-venv"
BIN_DIR="${VENV_DIR}/bin"
WRAPPER="${BIN_DIR}/brotli"

if [ ! -x "${BIN_DIR}/python" ]; then
  python3 -m venv "$VENV_DIR"
fi

if ! "${BIN_DIR}/python" -c "import brotli" >/dev/null 2>&1; then
  "${BIN_DIR}/python" -m pip install --quiet \
    --require-hashes --only-binary=:all: \
    -r scripts/ci/requirements-brotli.txt
fi

install -m 0755 scripts/ci/brotli_cli.py "${VENV_DIR}/brotli_cli.py"
cat > "$WRAPPER" <<EOF
#!/usr/bin/env bash
exec "${BIN_DIR}/python" "${VENV_DIR}/brotli_cli.py" "\$@"
EOF
chmod 0755 "$WRAPPER"

if [ -n "${GITHUB_PATH:-}" ]; then
  printf '%s\n' "$BIN_DIR" >> "$GITHUB_PATH"
fi

"$WRAPPER" --version
