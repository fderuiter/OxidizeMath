# OxidizeMath Agent & Developer Verification Guide

This guide documents repository conventions, local Cargo build and test commands, domain feature matrix checks, WebAssembly bundle verification, workflow linting, release packaging checks, and academic paper compilation checks for contributors and automated coding agents working in the OxidizeMath workspace. See [README.md](README.md) for an architectural overview, [CONTRIBUTING.md](CONTRIBUTING.md) for engineering and NASA Power of 10 safety standards (consolidated in `CONTRIBUTING.md` per [ADR 0005](docs/adr/0005-active-documentation-standard.md)), and [docs/README.md](docs/README.md) for the documentation index.

## 1. Architecture, Policy & Documentation Rules

Markdown files in the repository containing compiled Rust doctest fences (outside excluded build directories such as `target`, `dist`, and `artifacts`, and skipping library crate `README.md` files already included via `#![doc = include_str!("../README.md")]`) are staged by `crates/04_bindings/markdown_tests/build.rs` and compiled via `rustdoc`.

- Always tag non-Rust code blocks with `bash`, `yaml`, or `text` fences so `cargo test --doc` does not attempt to compile shell commands, workflow YAML, or plain text snippets as Rust doctests.
- Keep core engineering safety rules (such as the NASA Power of 10 standards) in [CONTRIBUTING.md](CONTRIBUTING.md) rather than duplicating them here.
- Ensure all relative Markdown links in active guides, `.rs` docstrings, and edited ADRs resolve to existing files in the repository (unchanged historical `docs/adr/*.md` records validate only sibling `docs/adr/` and `papers/references.bib` targets).
- Keep every Rust source file at or below **500 lines** (`check-file-lengths`; `lint-staged` emits a non-blocking warning at **450 lines**), place unit tests in out-of-line `#[cfg(test)] mod tests;` sibling `tests.rs` files whenever a module approaches the ceiling (giving tests a dedicated 500-line budget without requiring `opt_out = "tests"` attributes), keep functions within the **60-line** Clippy ceiling configured in `.clippy.toml`, and declare `[lints] workspace = true` in every first-party `Cargo.toml` manifest (`check-profiles` / `test-policy-audit`).
- Do not introduce unwhitelisted `dead_code`, `unused`, or `warnings` lint suppressions (`allow`, `expect`, or `cfg_attr`), Clippy lint-group suppressions (`clippy::all`, `pedantic`, `nursery`, `restriction`, `complexity`, `correctness`, `suspicious`, `style`, `perf`, or `cargo`), crate/module/`impl`/`trait` complexity bypasses (`too_many_lines` or `cognitive_complexity`), `macro_rules!` Clippy suppressions, or stale `too_many_lines` attributes on functions of **60 lines or fewer** per [ADR 0019](docs/adr/0019-purge-dead-code-bypasses.md), [ADR 0027](docs/adr/0027-enforce-workspace-clippy-lints.md), and [ADR 0036](docs/adr/0036-harden-ast-and-doctest-policy-audits.md). Every dependency across `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`, and `[target.*]` tables must be referenced in Rust AST/attributes, derive macros, or compiled `rustdoc` code blocks, or carry an explicit `[[unused_dependencies]]` entry (`crate`, `dependency`, `reason`) in [verification_whitelist.toml](verification_whitelist.toml). Gate test-only helpers with `#[cfg(test)]` or decompose large functions instead.
- Adding `> 5` non-comment, non-blank production Rust lines in `src/*.rs` across core workspace crates (`crates/` excluding `unified_verification`, `markdown_tests`, and vendored `egui_plot`, `math_explorer/`, or `apps/math_explorer_gui/`, excluding `#[cfg(test)]` items, `tests/`, `benches/`, `*_tests.rs`, and prose/READMEs) or modifying `api_baseline*`, `traceability.toml`, or runtime `Cargo.toml` tables requires creating a dated Architectural Decision Record at `docs/adr/YYYYMMDD-slug.md` with a unique `<slug>` (or updating an existing ADR under `docs/adr/`; legacy 4-digit `NNNN-slug.md` prefixes are frozen). `unified_verification` discovers ADRs directly from `docs/adr/` without editing [docs/adr/README.md](docs/adr/README.md) or [docs/README.md](docs/README.md), preventing parallel PR merge conflicts (`deploy-pages` generates `pages_dist/adr/index.html` at deploy time without committing to `main`).

```text
Markdown verification gates:
- cargo run -p unified_verification --release -- check-docs
- RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
- cargo test --doc --workspace --all-features
- cargo run -p xtask -- check-markdown-links
```

## 2. Local Cargo Builds & CI Quality Gates

Rust jobs in [.github/workflows/ci.yml](.github/workflows/ci.yml) set `CARGO_INCREMENTAL: "0"` (leaving [.cargo/config.toml](.cargo/config.toml) untouched so local developer builds remain incremental), restore Cargo registry sources and filtered profile-scoped `target/` caches (excluding `incremental/`, `doc/`, `llvm-cov-target/`, `package/`, `tmp/`, and `verification/`, while persisting `target/.cache-compiler-hash`) via [.github/actions/cargo-cache/action.yml](.github/actions/cargo-cache/action.yml) (`./.github/actions/cargo-cache`), and cache pinned CLI binaries (`cargo-machete`, `cargo-audit`, `cargo-llvm-cov`, `trunk`, `wasm-bindgen-cli`, and `cargo-packager`) under `~/.cache/ci-tools/` outside `~/.cargo/bin` via [.github/actions/ci-tool-cache/action.yml](.github/actions/ci-tool-cache/action.yml) (`./.github/actions/ci-tool-cache`). For writable caches, [.github/actions/cargo-cache/action.yml](.github/actions/cargo-cache/action.yml) records the active `compiler-hash` in `target/.cache-compiler-hash` and clears stale profile directories (`debug`, `release`, `wasm-release`, and matching `<target>/<profile>` paths) before compilation starts whenever a fallback restore is missing or disagrees with the active `compiler-hash`. Before `actions/cache` saves the post-job target archive, writable jobs run [scripts/ci/prune_cargo_target.sh](scripts/ci/prune_cargo_target.sh), which queries `cargo metadata --format-version 1 --locked` to keep reused dependency `.rlib`, `.rmeta`, `.d`, proc-macro library, `build`, and `.fingerprint` artifacts for crates in the active dependency graph while deleting only orphaned crates and empty subdirectories. Verify workflow rules and target pruning locally with `cargo run -p unified_verification --release -- lint-workflows` and `cargo test -p ci_verification workflow_linter`.

Run workspace builds, fast staged-scoped pre-commit checks (`lint-staged`), offline pre-push reverse-dependent checks (`lint-push`), and the full PR verification suite (`lint-all`) aligned with [CONTRIBUTING.md](CONTRIBUTING.md) and [apps/unified_verification/README.md](apps/unified_verification/README.md) via `xtask` (`xtask` builds `unified_verification` with Cargo's default `dev` profile locally to skip release fat LTO):

```bash
# Type-check and build all workspace members
cargo check --workspace
cargo build --workspace --all-features

# Run fast offline snapshot-backed pre-commit checks scoped to staged files and directly touched crates
# (executed automatically by .githooks/pre-commit; fails closed on Git index errors, syncs
# <target_dir>/lint-staged-snapshot, runs rustfmt, ruff on staged scripts/**/*.py, shellcheck on
# staged *.sh and .githooks/*, biome on staged CI JS/MJS targets, scoped batch-staged checks on
# touched crates/staged guides/staged .rs citations, internal + external .github/ workflow lint
# [actionlint & zizmor], .md or deletion/rename link scans, and direct-crate host Clippy +
# conditional GUI/wasm32 Clippy)
cargo run -p xtask -- lint-staged

# Run offline pre-push checks across commits being pushed (executed automatically by .githooks/pre-push;
# fails closed on Git diff errors, runs scripts/ci/lint_js.sh [biome] on JS changes,
# scripts/ci/lint_workflows_external.sh [actionlint & zizmor] on .github/ changes, reverse-dependent
# host & web-reachable wasm32 Clippy, verify-records, traceability, and check-certificate)
cargo run -p xtask -- lint-push

# Run the full PR verification suite before opening or updating a pull request (formatting, batched static
# & single-parse AST checks across profiles, ADRs, file lengths, workflows, crate docs, AST clones, API drift,
# in-process traceability, entropy, policy audit, and declarative verification_trust.json & [verify_suite] floors,
# plus check-scripts [ruff & shellcheck including .githooks/*], check-machete, scripts/ci/lint_js.sh [biome],
# scripts/ci/lint_workflows_external.sh [actionlint & zizmor], host & WASM clippy, rustdoc, doctests, no_std,
# links, overview freshness, security, check-package-dry-run --allow-dirty, and verify-pyramid)
cargo run -p xtask -- lint-all

# Run the shared pre-flight external lint and packaging dry-run subcommands individually
cargo run -p xtask -- check-scripts
cargo run -p xtask -- check-machete
cargo run -p xtask -- check-package-dry-run --allow-dirty
```

Install the local CLI prerequisites required by `check-scripts` (`ruff`, `shellcheck`), `check-machete` (`cargo-machete`), `lint-staged`, `lint-push`, `lint-workflows`, `lint-all`, and `test-wasm` (`biome` `2.6.11`, `actionlint` `1.7.12`, `zizmor` `1.33.1`):

```bash
# Python, shell, and unused-dependency linters (Ubuntu / Debian; macOS can use `brew install shellcheck`)
python3 -m pip install --user ruff==0.17.6
sudo apt-get update && sudo apt-get install -y shellcheck
cargo binstall --no-confirm cargo-machete@0.9.1

# JavaScript and GitHub Actions external linters (cross-platform; macOS can also use `brew install biome actionlint zizmor`)
npm install -g @biomejs/biome@2.6.11
go install github.com/rhysd/actionlint/cmd/actionlint@v1.7.12
cargo binstall --no-confirm zizmor@1.33.1

# On Linux x86_64, you can alternatively install SHA-256 verified CI binaries via scripts/ci/install_pinned_binary.sh:
# TOOL_NAME=biome TOOL_VERSION=2.6.11 BIN_DIR=~/.local/bin bash scripts/ci/install_pinned_binary.sh
# TOOL_NAME=actionlint TOOL_VERSION=1.7.12 BIN_DIR=~/.local/bin bash scripts/ci/install_pinned_binary.sh
# TOOL_NAME=zizmor TOOL_VERSION=1.33.1 BIN_DIR=~/.local/bin bash scripts/ci/install_pinned_binary.sh
```

Before opening or updating a pull request, individual or batched quality gates defined in [.github/workflows/ci.yml](.github/workflows/ci.yml) can also be run directly:

```bash
# Run all five syn AST passes (duplicates, API drift, traceability, entropy, policy audit) in one parse per .rs file
cargo run -p unified_verification -- batch-ast

# Format and lint host and WebAssembly targets with Clippy (warnings denied)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo clippy --workspace --lib --bins --tests --target wasm32-unknown-unknown --all-features -- -D warnings

# Check Cargo release profile invariants (overflow-checks = true, [profile.wasm-release] inheritance, zero member profile overrides, [lints] workspace = true, [workspace.package].version inheritance, zero [package.metadata.packager].version overrides, and README.md version parity)
cargo run -p unified_verification --release -- check-profiles
cargo run -p xtask -- check-profiles

# Verify release tag SemVer/WiX bounds and refs/tags/v* parity against [workspace.package].version
cargo run -p unified_verification --release -- check-release-tag
cargo run -p xtask -- check-release-tag

# Run AST-level code clone detection across first-party crates
cargo run -p unified_verification --release -- check-duplicates
cargo run -p xtask -- check-duplicates

# Validate reachable public API signatures against apps/unified_verification/api_baseline.json and per-crate apps/unified_verification/api_baseline/<crate>.json shards
cargo run -p unified_verification --release -- check-api-drift
cargo run -p xtask -- check-api-drift

# When intentionally changing public APIs, regenerate the sharded baseline and record an ADR under docs/adr/
cargo run -p unified_verification --release -- regenerate-baseline
cargo run -p xtask -- regenerate-baseline

# Lint GitHub Actions workflows (permissions, event-scoped concurrency, timeouts, no continue-on-error, 40-char SHA or ./ local action pins, and safe run expressions)
cargo run -p unified_verification --release -- lint-workflows

# Run workflow linter unit tests directly
cargo test -p ci_verification workflow_linter

# Audit member [lints] inheritance, AST/macro Clippy & dead_code bypasses, and Cargo/doctest dependency usage
cargo run -p xtask -- test-policy-audit
cargo run -p unified_verification --release -- test-policy-audit

# Verify crate documentation and workspace rustdoc builds
cargo run -p unified_verification --release -- check-docs
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
cargo test --doc --workspace --all-features

# Validate relative Markdown links, file lengths (500-line ceiling), entropy/secrets, and traceability
cargo run -p xtask -- check-markdown-links
cargo run -p unified_verification --release -- check-file-lengths
cargo run -p unified_verification --release -- check-entropy
cargo run -p unified_verification --release -- traceability

# Verify architectural decision records (discovered directly from docs/adr/: YYYYMMDD-slug.md with unique slugs, frozen legacy NNNN-slug.md prefixes, # and ## Status headings, and ACMR updates) across staged edits or commit ranges
cargo run -p unified_verification --release -- verify-records --staged
BASE_SHA="$(git merge-base HEAD origin/main)" HEAD_SHA="HEAD" cargo run -p unified_verification --release -- verify-records

# Verify declarative verification_trust.json and ratcheted [verify_suite] AST/WASM floors (strictly read-only; use verify-suite --output-cert to emit a certificate)
cargo run -p unified_verification --release -- check-certificate --check
cargo run -p xtask -- check-certificate --check

# Run the 6-tier scientific verification pyramid
cargo run -p unified_verification --features scientific --bin unified_verification_scientific -- verify-pyramid
cargo run -p xtask -- verify-pyramid

# Run the full high-integrity verified suite in read-only --check mode and emit target/verification/Verification_Certificate.json
cargo run -p unified_verification --release --features scientific,advisories --bin unified_verification_scientific -- verify-suite --check --output-cert target/verification/Verification_Certificate.json
cargo run -p xtask -- verify-suite --check --output-cert target/verification/Verification_Certificate.json

# Run the coverage-only verified suite variant (matching ci-native.yml; requires --features scientific only) and sign/verify the certificate
cargo run -p unified_verification --features scientific --bin unified_verification_scientific -- verify-suite --coverage-only --check --allow-local-dev --output-cert target/verification/Verification_Certificate.json
cargo run -p xtask -- verify-suite --coverage-only --check --allow-local-dev --output-cert target/verification/Verification_Certificate.json
RUNNER_OS=Linux UNIFIED_VERIFICATION_BIN=target/debug/unified_verification_scientific bash scripts/ci/sign_and_verify_cert.sh

# Explicitly refresh tracked verification_trust.json only when Lean 4 proofs or Tier 5 interval enclosures intentionally change
cargo run -p unified_verification --release --features scientific --bin unified_verification_scientific -- check-certificate --write-trust
cargo run -p xtask -- check-certificate --write-trust

# Pre-flight dependency, security, packaging dry-run, overview freshness, script/hook, JS, workflow, and no_std checks (.github/workflows/ci-preflight.yml)
cargo run -p xtask -- check-machete
cargo run -p xtask -- check-security
cargo run -p xtask -- check-package-dry-run --allow-dirty
cargo run -p xtask -- generate-overview --check
cargo run -p xtask -- check-scripts
bash scripts/ci/lint_js.sh
bash scripts/ci/lint_workflows_external.sh
cargo run -p xtask -- lint-workflows
cargo run -p xtask -- check-no-std --skip-std-default-docs

# Native unit/integration tests, benchmark targets, CLI fixtures, example smoke suite, and WebAssembly target checks (.github/workflows/ci-native.yml)
cargo test --workspace --lib --tests --all-features
cargo run -p xtask -- check-benches
cargo bench -p benchmarks --bench solvers_callgrind --no-run
cargo run -p oxidize-cli --all-features -- check-fixtures
cargo run -p xtask -- smoke-examples
cargo check --workspace --target wasm32-unknown-unknown --all-features
cargo check --tests --workspace --target wasm32-unknown-unknown --all-features

# Polyglot C FFI / Julia / R / Python binding ABI & packaging checks (.github/workflows/bindings.yml)
cargo run -p xtask -- check-bindings-abi
bash scripts/ci/package_c_ffi.sh
bash scripts/ci/package_python_wheel.sh
target/python-wheels-venv/bin/twine check target/python-wheels/*.whl

# README humanization, anchor/domain parity, and quickstart example checks (.github/workflows/readme-maintenance.yml)
python3 scripts/check_readme_humanization.py
cargo run --package oxidize-cli --features quantum --example hello_world
```

### Workflow Concurrency, `run` Script Expression & Reusable Caller Policy

`lint-workflows` audits `.github/workflows` (including full permission, concurrency, timeout, pinning, and `run` expression checks on local reusable workflows) and `.github/actions` manifests. For workflows with `on.push.branches`, root and branch-active job `concurrency` blocks must not group runs by `github.ref` or `github.ref_name` without a run-unique `github.run_id` or `github.sha` fallback, and `cancel-in-progress` must never cancel configured push branches such as `main` or `master` (scope cancellation to `pull_request` events and isolate serialized deployments like `deploy-pages` under job-level `group: pages` with `cancel-in-progress: false`). It also rejects `${{ github.* }}`, `${{ inputs.* }}`, and non-static or unmapped `${{ env.* }}` expressions interpolated directly inside workflow `jobs.<id>.steps[*].run` and composite action `runs.steps[*].run` shell scripts (such as `${{ github.ref_name }}`, `${{ github.head_ref }}`, `${{ github.event.* }}`, or `${{ inputs.target }}`) to prevent script and argument injection. Reusable workflow caller jobs (`jobs.<id>.uses`) are exempt from `timeout-minutes` and must omit `timeout-minutes` at the caller level (configure `timeout-minutes` on concrete jobs inside the called workflow instead). Always bind `github` and `inputs` context values through a step `env:` block and validate untrusted inputs in `bash` before passing them to CLI tools:

```text
env:
  RELEASE_TAG: ${{ github.ref_name }}
  INPUT_TARGET: ${{ inputs.target }}
run: |
  # Reference "$RELEASE_TAG" and "$INPUT_TARGET" safely as shell variables after validation
```

## 3. Isolated Domain Feature Matrix (`test-features`)

Both `deploy-pages` and `publish-release` in [.github/workflows/ci.yml](.github/workflows/ci.yml) wait for `feature-matrix`, because [apps/math_explorer_gui/Cargo.toml](apps/math_explorer_gui/Cargo.toml) enables all eight scientific domains by default. Verify isolated domain feature compilation and tests locally via `xtask`:

```bash
# Run core-only (--no-default-features), all eight isolated domains, and --all-features sequentially
cargo run -p xtask -- test-features

# Run a single isolated domain suite (pure_math, applied, ai, biology, climate, engineering, epidemiology, or physics)
cargo run -p xtask -- test-features physics

# Run core-only (--no-default-features) without optional domain crates
cargo run -p xtask -- test-features core-only
```

In CI, a dedicated `feature-matrix-seed` job warms and saves the shared `features-shared` Linux `dev` cache when `target-cache-hit != 'true'` (building `xtask`, `oxidizemath`, `math_explorer`, and `math_explorer_gui` with `--all-features`), and all `feature-matrix` legs wait on `feature-matrix-seed` and pass `restore-only: "true"` (`actions/cache/restore`) to [.github/actions/cargo-cache/action.yml](.github/actions/cargo-cache/action.yml).

## 4. Local WebAssembly (`Web/WASM`) & Pages Bundle Checks

In [.github/workflows/ci.yml](.github/workflows/ci.yml), the `Web/WASM` leg of `build-and-test` invokes [.github/actions/setup-wasm-web/action.yml](.github/actions/setup-wasm-web/action.yml) to restore pinned `trunk` (`0.22.2`) and `wasm-bindgen-cli` (`0.2.130`) binaries via [.github/actions/ci-tool-cache/action.yml](.github/actions/ci-tool-cache/action.yml), cache `~/.cache/trunk` (keyed by runner OS, `Cargo.lock`, and [apps/math_explorer_gui/Trunk.toml](apps/math_explorer_gui/Trunk.toml) for `wasm-opt` `version_123`), and delegate Playwright `1.65.2` plus `~/.cache/ms-playwright` and `~/.cache/pip` caching to [.github/actions/setup-playwright/action.yml](.github/actions/setup-playwright/action.yml), compiles the web application once with `trunk build --release` (which runs [scripts/finalize_web_dist.sh](scripts/finalize_web_dist.sh) during `post_build` to stage precomputed `traceability_manifest.json`, local paper artifacts when present, and `favicon.ico` without standalone `Verification_Certificate.json` or duplicate `papers/*.pdf`, while running [scripts/compress_dist.sh](scripts/compress_dist.sh) to stamp `WASM_SOURCE_SIZE`, `WASM_BROTLI_SIZE`, and `WASM_GZIP_SIZE` into `bootstrap.js` and generate local `.gz`/`.br` assets for self-hosted servers and Playwright wire-progress smoke checks), enforces the 5.5 MB compressed GUI bundle budget via temporary `brotli -9` and `gzip -9` streams in [scripts/verify_wasm_budget.sh](scripts/verify_wasm_budget.sh), builds and optimizes the standalone `oxidize_wasm` SDK with pinned Binaryen `wasm-opt -Oz --enable-bulk-memory` (`version_123`) while enforcing its `256,000`-byte (`250 KB`) `--sdk` budget under both `brotli -9` and `gzip -9`, executes browser `wasm32` unit tests and Playwright headless Chromium CSP/fault-injection smoke checks via `cargo run -p xtask -- test-wasm --skip-build`, and uploads `wasm_web_dist` (excluding `.gz`/`.br` sidecars) on `refs/heads/main`. Subsequently, `deploy-pages` downloads `wasm_web_dist`, `compiled_papers`, and `verification-certificate-linux_artifact`, validates and injects the live `Verification_Certificate.json` object into `pages_dist/traceability_manifest.json`, strips any residual `.gz`/`.br` or standalone `Verification_Certificate.json` files, stages all 32 root PDFs at `pages_dist/{stem}.pdf` alongside `pages_dist/papers/index.html` and the deploy-time `pages_dist/adr/index.html` catalog rendered from `docs/adr/`, generates and verifies `pages_dist/SHA256SUMS` once across all served files, and publishes the GitHub Pages artifact.

```bash
# 1. Install the WebAssembly Rust target, Trunk, wasm-bindgen-cli, compression/Binaryen utilities, and Playwright Chromium (Ubuntu / Debian)
rustup target add wasm32-unknown-unknown
sudo apt-get update
sudo apt-get install -y brotli binaryen
cargo binstall --no-confirm trunk@0.22.2 wasm-bindgen-cli@0.2.130
python3 -m pip install --user playwright
python3 -m playwright install --with-deps chromium

# 2. Type-check and lint workspace crates and tests for WebAssembly
cargo check --workspace --target wasm32-unknown-unknown --all-features --verbose
cargo check --tests --workspace --target wasm32-unknown-unknown --all-features --verbose
cargo clippy --workspace --lib --bins --tests --target wasm32-unknown-unknown --all-features -- -D warnings

# 3. Run wasm32 browser unit tests, build apps/math_explorer_gui/dist (5.5 MB budget), package & wasm-opt oxidize_wasm (250 KB Brotli/Gzip --sdk budget), validate generated SDK JS/TS via Biome (scripts/ci/lint_wasm_sdk_js.sh), and run Playwright Chromium CSP & fault-injection smoke checks
cargo run -p xtask -- test-wasm

# 3b. Run Biome validation directly on generated oxidize_wasm JS/TS SDK artifacts (matching .github/workflows/ci-wasm.yml)
bash scripts/ci/lint_wasm_sdk_js.sh

# 4. Generate and verify a SHA256SUMS manifest across served web dist files (excluding local .gz/.br sidecars)
(
  cd apps/math_explorer_gui/dist
  files=()
  while IFS= read -r f; do
    [ -n "$f" ] && files+=("$f")
  done < <(find . -mindepth 1 -not -path '*/.*' -type f ! -name 'SHA256SUMS' ! -name '*.gz' ! -name '*.br' | sed 's|^\./||' | LC_ALL=C sort)
  test "${#files[@]}" -gt 0
  sha256sum -- "${files[@]}" > SHA256SUMS
  sha256sum -c SHA256SUMS
)
```

## 5. Local Release Packaging Checks

The `package` job in [.github/workflows/ci.yml](.github/workflows/ci.yml) defines a static three-OS matrix (`ubuntu-latest`/`deb`, `macos-latest`/`dmg`, and `windows-latest`/`wix`) so every workflow event posts deterministic `Package Installers` check runs across all three operating systems:

- **Linux (`deb`)**: Runs on every `pull_request`, `merge_group`, `push`, and `workflow_dispatch` event.
- **macOS (`dmg`) & Windows (`wix`)**: Because `pull_request` runs gate direct merges to `main` (without relying solely on `merge_group`), these legs run natively on `merge_group`, `main` pushes, `v*` tag pushes, `workflow_dispatch`, and any `pull_request` where `detect-changes` sets `installer_changed=true` — matching `crates/*` and `apps/*` (after ignoring non-linked `crates/04_bindings/markdown_tests/*`, `apps/unified_verification/*`, and `apps/xtask/*`), `proofs/*`, [LICENSE](LICENSE), `papers/*`, [Cargo.toml](Cargo.toml), `Cargo.lock`, [rust-toolchain.toml](rust-toolchain.toml), `.cargo/*`, `.github/actions/cargo-cache/*` (see [.github/actions/cargo-cache/action.yml](.github/actions/cargo-cache/action.yml)), `.github/actions/ci-tool-cache/*` (see [.github/actions/ci-tool-cache/action.yml](.github/actions/ci-tool-cache/action.yml)), and [.github/workflows/ci.yml](.github/workflows/ci.yml), or when `pull_request` git diff falls back because `BASE_SHA` or `HEAD_SHA` is missing or unreachable. When a `pull_request` touches only paths outside those globs (such as `docs/*`, `AGENTS.md`, [CONTRIBUTING.md](CONTRIBUTING.md), `crates/04_bindings/markdown_tests/*`, `apps/unified_verification/*`, or `apps/xtask/*`), `installer_changed` is `false` and the `macos-latest` and `windows-latest` legs route to `ubuntu-latest` to post passing check runs while skipping build, manifest, and upload steps via `if:`.

### Workspace Version Synchronization, Pre-Release Tags & WiX Mapping

Release versioning is centralized in `[workspace.package].version` in root [Cargo.toml](Cargo.toml) per [ADR 20261123](docs/adr/20261123-workspace-release-version-guards-and-wix-mapping.md):

- **24 Release Crates (`version.workspace = true`)**: [crates/04_bindings/oxidizemath/Cargo.toml](crates/04_bindings/oxidizemath/Cargo.toml), [crates/04_bindings/oxidize_wasm/Cargo.toml](crates/04_bindings/oxidize_wasm/Cargo.toml), [crates/04_bindings/math_explorer/Cargo.toml](crates/04_bindings/math_explorer/Cargo.toml), [apps/oxidize-cli/Cargo.toml](apps/oxidize-cli/Cargo.toml), [apps/math_explorer_gui/Cargo.toml](apps/math_explorer_gui/Cargo.toml), and the nineteen `crates/*` library/engine/domain crates (`math_memory`, `math_rng`, `math_scalars`, `scientific_metadata`, `engine_linalg`, `engine_opt`, `math_commons`, `engine_diffeq`, `engine_pde`, `engine_spectral`, `engine_symbolic`, `pure_math`, `domain_ai`, `domain_physics`, `domain_biology`, `domain_applied`, `domain_climate`, `domain_engineering`, and `domain_epidemiology`) inherit `[workspace.package].version`. [apps/math_explorer_gui/Cargo.toml](apps/math_explorer_gui/Cargo.toml) omits `version` under `[package.metadata.packager]` so `cargo-packager` inherits `[package].version` alongside `WorkspaceEnvelope` (`CARGO_PKG_VERSION`). Vendored [crates/04_bindings/egui_plot/Cargo.toml](crates/04_bindings/egui_plot/Cargo.toml) preserves `version = "0.34.1"` for `[patch.crates-io]`, and the ten internal foundation/tooling crates retain `version = "0.1.0"`.
- **`README.md` & Manifest Guard (`check-profiles`)**: Updating `[workspace.package].version` requires updating the shields.io version badge and `oxidizemath` dependency snippet in [README.md](README.md). `check-profiles` enforces SemVer and WiX numeric bounds (`major <= 255`, `minor <= 255`, `patch <= 65535`, `revision <= 65535`), rejects `+build` metadata, enforces `version.workspace = true`, and rejects duplicate `[package.metadata.packager].version` keys.
- **Tag Parity, Named Pre-Releases & Ephemeral Windows WiX Mapping (`check-release-tag`)**: Both `pre-flight` and `publish-release` run `check-release-tag` (binding `github.ref` and `github.ref_name` through step `env:` blocks) to reject any `v*` tag that diverges from `[workspace.package].version` or carries `+build` metadata, while `detect-changes` emits matching `is_prerelease` and `wix_version` outputs so `package` runs in parallel with `pre-flight`. Named SemVer pre-releases map `alpha.N` to `1000 + N`, `beta.N` to `10000 + N`, and `rc.N` to `20000 + N` (`<= 65535`), emitting `is_prerelease=true` and `wix_version=MAJOR.MINOR.PATCH-<revision>` (for example `0.5.0-rc.1` -> `0.5.0-20001` -> WiX `0.5.0.20001`). Linux `.deb` and macOS `.dmg` retain `0.5.0-rc.1`, while only the ephemeral Windows `wix` job transiently sets `[package.metadata.packager].version` during `cargo packager`.
- **Staged & Idempotent GitHub Releases (`publish-release`)**: New releases stage assets with `gh release create --draft --verify-tag` (plus `--prerelease` when `is_prerelease=true`) before promoting with `gh release edit --draft=false --verify-tag`; re-runs detect existing draft or published releases with `gh release view` and overwrite assets safely via `gh release upload --clobber`.
- **Release Cut GitHub App Credentials ([.github/workflows/release-cut.yml](.github/workflows/release-cut.yml))**: Because GitHub Actions suppresses downstream `pull_request` and `push` workflows for events created with `secrets.GITHUB_TOKEN`, both `prepare-release-pr` and `tag-release` keep job-level `GITHUB_TOKEN` permissions at `{ contents: read }` and mint short-lived, single-repository GitHub App installation tokens via a 40-character SHA-pinned `actions/create-github-app-token` step (`permission-contents: write` + `permission-pull-requests: write` for `prepare-release-pr`; `permission-contents: write` for `tag-release`). Create and install a dedicated GitHub App on `fderuiter/OxidizeMath` with **Repository permissions -> Contents: Read and write** and **Pull requests: Read and write**, then configure:
  - Repository or `release` environment variable: `RELEASE_CUT_APP_ID` (bound via `vars.RELEASE_CUT_APP_ID`)
  - Repository or `release` environment secret: `RELEASE_CUT_APP_PRIVATE_KEY` (PEM private key bound via `secrets.RELEASE_CUT_APP_PRIVATE_KEY`)
  - Both jobs validate `vars.RELEASE_CUT_APP_ID` and `secrets.RELEASE_CUT_APP_PRIVATE_KEY` via step `env:` before minting and fail closed with a diagnostic error if either is missing (never falling back to `secrets.GITHUB_TOKEN`), so opened release PRs automatically trigger `Rust CI` (`CI Gate`), `CodeQL`, `Dependency Review`, and `README Maintenance`, and pushed `v*` tags automatically trigger `.github/workflows/ci.yml` and `.github/workflows/ci-release.yml`.

Verify version synchronization, tag parity, and Release Cut workflow policies locally before cutting a release tag:

```bash
# Atomically synchronize [workspace.package].version, member release path dependencies, polyglot bindings, and README.md pins (or dry-run verify with --check)
cargo run -p xtask -- prepare-release --version 0.5.0 --check
cargo run -p xtask -- prepare-release --version 0.6.0

# Verify [workspace.package].version bounds, member version.workspace = true inheritance, packager config, and README.md parity
cargo run -p unified_verification --release -- check-profiles
cargo run -p xtask -- check-profiles

# Verify workspace version bounds without an active tag (local branch check)
cargo run -p unified_verification --release -- check-release-tag
cargo run -p xtask -- check-release-tag

# Simulate release tag parity against [workspace.package].version (currently 0.5.0; exits non-zero on mismatch such as RELEASE_TAG=v0.6.0)
RELEASE_TAG=v0.5.0 cargo run -p unified_verification --release -- check-release-tag
RELEASE_TAG=v0.5.0 cargo run -p xtask -- check-release-tag

# Verify Release Cut GitHub App token policy, SHA pinning, and workflow contract tests
cargo run -p xtask -- lint-workflows
cargo test -p ci_verification workflow_linter

# Run fail-closed release asset staging and upstream SHA256SUMS verification tests
bash scripts/ci/test_prepare_release_assets.sh
```

### Prerequisites (Ubuntu / Debian)

Install a C toolchain (if not already present) along with `cargo-packager` `0.11.8` using `cargo-binstall` without falling back to source compilation (`rfd` uses `xdg-portal` in [Cargo.toml](Cargo.toml), so `libgtk-3-dev` and `libxdo-dev` are not required):

```bash
sudo apt-get update
sudo apt-get install -y build-essential

# Install pinned cargo-packager prebuilt binary (fails fast if unavailable)
cargo binstall --no-confirm --disable-strategies compile cargo-packager@0.11.8
```

### Build Linux `.deb` Installer & SHA-256 Manifest

[apps/math_explorer_gui/Cargo.toml](apps/math_explorer_gui/Cargo.toml) configures `before-packaging-command = "cargo build --release -p math_explorer_gui"` and `out-dir = "dist"` under `[package.metadata.packager]`, so `cargo packager` compiles the `--release` binary automatically and writes installers to `apps/math_explorer_gui/dist` alongside a hidden `.cargo-packager` metadata directory. Because `product-name = "Math Explorer"` introduces a space in macOS `.dmg` filenames, normalize spaces to underscores on `*.dmg` files before generating `SHA256SUMS` so `gh release create` does not rewrite spaces to dots and invalidate `SHA256SUMS-dmg`:

```bash
# 1. Build release GUI binary (via before-packaging-command) and package Debian installer
cargo packager --release -p math_explorer_gui -f deb

# 2. Inspect .deb control metadata and simulate installation
dpkg-deb -I apps/math_explorer_gui/dist/*.deb
sudo dpkg --simulate -i apps/math_explorer_gui/dist/*.deb

# 3. Normalize space-containing .dmg filenames and verify SHA256SUMS (skipping .cargo-packager)
(
  cd apps/math_explorer_gui/dist
  shopt -s nullglob
  shopt -u dotglob
  for dmg in *.dmg; do
    if [ -f "$dmg" ] && [[ "$dmg" == *" "* ]]; then
      normalized="${dmg// /_}"
      test ! -e "$normalized"
      mv -- "$dmg" "$normalized"
    fi
  done
  files=()
  for f in *.deb *.dmg *.msi *.exe *.wix; do
    if [ -f "$f" ] && [ "$f" != "SHA256SUMS" ]; then
      files+=("$f")
    fi
  done
  test "${#files[@]}" -gt 0
  sha256sum "${files[@]}" > SHA256SUMS
  sha256sum -c SHA256SUMS
)
```

Clean up local `apps/math_explorer_gui/dist` build outputs before committing so untracked web or installer binaries are not left in the workspace:

```bash
rm -rf apps/math_explorer_gui/dist
```

## 6. Local Academic Paper Compilation Checks

Because `traceability` only checks `.tex` filename presence in `papers/` and `.githooks/pre-commit` omits LaTeX builds so contributors do not need TeXLive for unrelated Rust commits — and because `pull_request` runs gate direct merges to `main` — [.github/workflows/ci.yml](.github/workflows/ci.yml) enforces full paper compilation in the `compile-papers` (`Compile Academic Papers`) job whenever `detect-changes` sets `papers_changed=true` on `pull_request` (diffs touching `papers/*`, `apps/xtask/*`, certificate-generating modules under `apps/unified_verification/*` such as `apps/unified_verification/src/report/*`, `crates/01_pure/oxidize_traceability/*`, [traceability.toml](traceability.toml), [verification_trust.json](verification_trust.json), global policy sections of [verification_whitelist.toml](verification_whitelist.toml), `proofs/*`, [Cargo.toml](Cargo.toml), `Cargo.lock`, [rust-toolchain.toml](rust-toolchain.toml), `.cargo/*`, `.github/actions/cargo-cache/*`, or [.github/workflows/ci.yml](.github/workflows/ci.yml), or when `pull_request` git diff falls back) and unconditionally on `merge_group`, `push`, and `workflow_dispatch`. Pull requests limited to paths outside those globs (such as routine Rust edits in `crates/*`, `docs/*`, crate-scoped ratchets in [verification_whitelist.toml](verification_whitelist.toml), or `crates/04_bindings/markdown_tests/*`) set `papers_changed=false` and skip `compile-papers`.

### Prerequisites (Ubuntu / Debian)

Install the TeXLive packages used by `compile-papers` in [.github/workflows/ci.yml](.github/workflows/ci.yml):

```bash
sudo apt-get update
sudo apt-get install -y texlive-latex-base texlive-latex-recommended texlive-fonts-recommended texlive-latex-extra texlive-science texlive-binaries
```

### Compile All 32 Academic Papers via `xtask`

Run the paper compiler defined in [apps/xtask/src/papers.rs](apps/xtask/src/papers.rs) to execute multi-pass `pdflatex` (`-no-shell-escape -interaction=nonstopmode -halt-on-error`) and `bibtex`, verify `.blg` and `.log` outputs for unresolved citations or undefined references across all 32 `.tex` manuscripts, generate `papers/output/index.html` (archive catalog) and `papers/output/pages-index.html` (GitHub Pages catalog), and package `papers/output/papers-bundle.tar.gz` alongside `papers/output/SHA256SUMS`:

```bash
cargo run -p xtask -- compile-papers
```

Clean up local `papers/output` build artifacts after verification so generated PDFs, auxiliary TeX logs, HTML index files, and release tarballs are not left in the workspace:

```bash
rm -rf papers/output
```
