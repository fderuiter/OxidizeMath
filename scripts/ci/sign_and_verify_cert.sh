#!/usr/bin/env bash
set -euo pipefail

# Non-release native CI always uses explicit local-dev signing and never consumes
# a release signing credential (release signing happens only in authorized publishing jobs).
unset OXIDIZE_SIGNING_KEY_HEX

mkdir -p artifacts

run_uv() {
  if [ -n "${UNIFIED_VERIFICATION_BIN:-}" ]; then
    "$UNIFIED_VERIFICATION_BIN" "$@"
  else
    cargo run -p unified_verification -- "$@"
  fi
}

if [ "${RUNNER_OS:-Linux}" = "Linux" ]; then
  run_uv sign-certificate \
    --cert target/verification/Verification_Certificate.json \
    --out artifacts/Verification_Certificate.json \
    --allow-local-dev
  run_uv verify-certificate \
    --cert artifacts/Verification_Certificate.json \
    --allow-local-dev
else
  if [ -n "${UNIFIED_VERIFICATION_BIN:-}" ]; then
    "$UNIFIED_VERIFICATION_BIN" check-certificate \
      --output-cert artifacts/Verification_Certificate.json \
      --allow-local-dev
  else
    cargo run -p unified_verification --features scientific --bin unified_verification_scientific -- check-certificate \
      --output-cert artifacts/Verification_Certificate.json \
      --allow-local-dev
  fi
  run_uv verify-certificate \
    --cert artifacts/Verification_Certificate.json \
    --allow-local-dev
fi
