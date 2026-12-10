#!/usr/bin/env bash
set -euo pipefail

mkdir -p artifacts

extra_flags=()
if [ "${IS_RELEASE_TAG:-false}" != "true" ] && [ -z "${OXIDIZE_SIGNING_KEY_HEX:-}" ]; then
  extra_flags+=(--allow-local-dev)
fi

if [ "${RUNNER_OS:-Linux}" = "Linux" ]; then
  cargo run -p unified_verification -- sign-certificate \
    --cert target/verification/Verification_Certificate.json \
    --out artifacts/Verification_Certificate.json \
    "${extra_flags[@]}"
  cargo run -p unified_verification -- verify-certificate \
    --cert artifacts/Verification_Certificate.json \
    "${extra_flags[@]}"
else
  cargo run -p unified_verification -- check-certificate \
    --output-cert artifacts/Verification_Certificate.json \
    "${extra_flags[@]}"
  cargo run -p unified_verification -- verify-certificate \
    --cert artifacts/Verification_Certificate.json \
    "${extra_flags[@]}"
fi
