#!/usr/bin/env bash
set -euo pipefail

# Lint all browser JS scripts and Node ESM contract scripts with Biome.
biome lint --error-on-warnings \
  apps/math_explorer_gui/*.js \
  docs/papers/paper-embed.js \
  scripts/test_web_shell_contract.mjs \
  scripts/test_web_shell_sw_contract.mjs
