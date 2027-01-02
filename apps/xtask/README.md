# Automation Runner (xtask)

Workspace automation runner orchestrating pre-commit hooks, batched verification gates, feature-matrix testing, WebAssembly smoke suites, and paper builds.

## 1. Overview & Architecture

The `xtask` binary (`apps/xtask`) implements the cargo-xtask automation pattern for the OxidizeMath monorepo. It provides a single cross-platform developer CLI that coordinates formatting, `unified_verification` static/AST checks, host and `wasm32` Clippy gates, markdown link checking, and Playwright browser smoke tests.

### Active Quality Gates

| Command | Operational Role | Status |
|---|---|---|
| `check-api-drift` | Validates public API surface against per-crate `api_baseline/<crate>.json` shards discovered dynamically for workspace library crates. | Active |
| `check-benches` | Builds and runs all workspace benchmark targets in test mode (`cargo test --workspace --benches --all-features`). | Active |
| `check-cargo-docs` | Verifies workspace documentation builds with `--all-features` and zero warnings. | Active |
| `check-certificate` | Verifies declarative `verification_trust.json` (`interval_bounds`, `lean4_proof_bindings`, `lean4_proof_digests`) and ratcheted `[verify_suite]` quality floors in strictly read-only mode (`--check` and `--write-trust` supported; use `verify-suite --output-cert <path>` to emit a signed certificate). | Active |
| `check-dag` | Enforces the strict downward five-tier dependency DAG (`04_bindings -> 03_domains -> 02_engines -> 01_pure -> 00_foundation`), zero peer `domain_*` edges, and single-domain Cargo feature closures. | Active |
| `check-docs` | Runs crate documentation audit across all workspace crates. | Active |
| `check-duplicates` | Runs AST-level code clone detector across first-party crates. | Active |
| `check-entropy` | Scans codebase for high entropy strings and unseeded RNG usage. | Active |
| `check-file-lengths` | Verifies the 500-line source file limit across first-party crates. | Active |
| `check-machete` | Detects unused Cargo dependencies across the workspace via `cargo machete` (failing closed with install remediation if missing). | Active |
| `check-markdown-links` | Checks internal relative links in active guides, `.rs` docstrings, and edited ADRs while restricting unchanged historical `docs/adr/*.md` records to sibling `docs/adr/` and `papers/references.bib` targets. | Active |
| `check-maturity` | Verifies workspace compile health plus `Experimental`, `Validated`, and `Certified` (`Tier6_Formal` Lean 4 theorem binding) qualification gates against `traceability.toml`. | Active |
| `check-no-std` | Dynamically discovers all `#![no_std]` workspace library crates, audits every non-`std` feature leg in parallel via `cargo tree -e normal`, runs unification-safe batched `thumbv7em-none-eabihf` bare-metal `--lib` checks with an allocator-free `rustc` binary metadata probe, `-D warnings` rustdoc, and host tests/doctests (`-p`/`--package` supported; `--skip-std-default-docs` / `--minimal-docs` scopes rustdoc and doctests to the strict `no-default-features` boundary leg while still running `--lib --tests` across all feature legs). | Active |
| `check-package-dry-run` | Runs `scripts/ci/check_cargo_package_dry_run.sh` (`cargo package --no-verify`) across all publishable workspace crates (`--allow-dirty` supported for local uncommitted runs). | Active |
| `check-profiles` | Verifies Cargo `[profile.release]` (`opt-level = 3`, `overflow-checks = true`) and `[profile.wasm-release]` (`inherits = "release"`, `opt-level = "z"`), `[workspace.package].version` inheritance/bounds, absence of `[package.metadata.packager].version`, `README.md` parity, and member `[lints]` inheritance. | Active |
| `check-release-tag` | Verifies `refs/tags/v*` / `RELEASE_TAG` parity against `[workspace.package].version` and emits WiX pre-release version mappings. | Active |
| `check-scripts` | Runs `ruff check scripts` and `shellcheck` across `scripts/*.sh`, `scripts/ci/*.sh`, `.githooks/pre-commit`, and `.githooks/pre-push` as the single target list for local and CI runs. | Active |
| `check-security` | Verifies `Cargo.lock` registry sources, SHA-256 checksums, duplicate crate family ceilings, external SPDX licenses, audited OSV advisories, and Tier 5 `tests/security_*.rs` suites across all eight math crates. | Active |
| `check-staged-duplicates` | Checks for duplicated patterns in git staging (non-blocking helper). | Active |
| `check-targeted-docs` | Dynamically discovers all workspace crates embedding `docs/` files via `#[doc = include_str!(...)]` and runs `-D warnings` rustdoc plus doctests for those crates and `markdown_tests`. | Active |
| `check-vulnerabilities` | Scans workspace dependencies for known OSV vulnerabilities. | Active |
| `ci-detect-changes` | Emits JSON domain feature matrix, cache-seed feature, WiX pre-release metadata, and scoped CI change flags (`--github-output` supported). | Active |
| `compile-papers` | Compiles all 32 academic papers with multi-pass TeXLive `pdflatex` and `bibtex`, emits archive and GitHub Pages HTML catalogs (`index.html` and `pages-index.html`), and packages `papers-bundle.tar.gz` (staging `--cert-path <path>` or an existing `verify-suite` certificate, or omitting the certificate with `--no-cert`) with `SHA256SUMS`. | Active |
| `lint-all` | Runs the full PR verification suite (formatting, single-pass batched static & AST checks across profiles, ADRs, file lengths, workflows, crate docs, AST clones, API drift, traceability, entropy, policy audit, and `verification_trust.json` / `[verify_suite]` floors, plus `check-scripts`, `check-machete`, host & WASM clippy, rustdoc, doctests, `check-no-std`, markdown links, overview freshness, security, `check-package-dry-run --allow-dirty`, and `verify-pyramid`). | Active |
| `lint-push` | Runs offline pre-push gates (`.githooks/pre-push`) across pushed commits (failing closed on Git errors): reverse-dependent host Clippy, web-reachable `wasm32-unknown-unknown` Clippy, `verify-records`, `traceability`, and `check-certificate` (escalating root config edits to `--workspace`). | Active |
| `lint-staged` | Syncs the staged Git index into `<target_dir>/lint-staged-snapshot` (failing closed on Git index errors) and runs offline pre-commit gates (`.githooks/pre-commit`) scoped to staged files and directly touched crates: staged `rustfmt`, `ruff check` on staged `scripts/**/*.py`, `shellcheck` on staged `*.sh` and `.githooks/*`, scoped `batch-staged` (staged ADRs, touched-crate profiles/docs, staged `.rs` clones/citations/entropy, staged `.md` fences, touched-crate policy audit), single `.github/` workflow linting, `.md` or deletion/rename link scans, and `direct_crates` host Clippy (plus `wasm32` Clippy when `math_explorer_gui` or `wasm32` sources change) with root config escalation. | Active |
| `lint-workflows` | Validates GitHub Actions workflow definitions and permissions. | Active |
| `prepare-release` | Atomically synchronizes `[workspace.package].version`, release-crate internal path deps, polyglot manifests (`package.json`, `pyproject.toml`, `Project.toml`, `DESCRIPTION`), and `README.md` version pins (`--version <X.Y.Z>`, `--check` dry-run supported). | Active |
| `smoke-examples` | Discovers every `[[example]]` target in `math_explorer/Cargo.toml` via `unified_verification list-examples`, builds all examples once, and runs each binary in an isolated temporary directory with `MATH_EXPLORER_SMOKE=1` and bounded timeout enforcement. | Active |
| `test-features` | Exercises isolated Cargo domain feature flags (`pure_math`, `physics`, `core-only`, etc.), running `math_explorer` unit/integration tests, doctests, and `--benches` plus `math_explorer_gui` `--bins --tests` type-checks and `-D warnings` Clippy per feature leg. | Active |
| `test-policy-audit` | Audits workspace crates for unauthorized lint/dead-code/`missing_docs` bypasses and unused dependencies. | Active |
| `test-wasm` | Discovers and executes `wasm32-unknown-unknown` unit and browser tests across all compatible workspace crates (anchored to the workspace root), builds `apps/math_explorer_gui/dist` (unless `--skip-build` is passed), verifies the 5.5 MB bundle budget, and runs headless Chromium CSP & fault-injection smoke checks (`--screenshot-dir <dir>` supported). | Active |
| `traceability` | Verifies academic paper citation bindings and `#[verified]` coverage. | Active |
| `verify-records` | Discovers and verifies architectural decision records directly in `docs/adr/` (`--staged` supported) without requiring `docs/adr/README.md` edits, enforcing `YYYYMMDD-slug.md` naming with valid dates and unique slugs for new ADRs, freezing legacy `NNNN-slug.md` prefixes, requiring `# ` and `## Status` headings, and requiring active ACMR ADR updates when diffs add `> 5` production Rust lines or modify `api_baseline*`, `traceability.toml`, or runtime `Cargo.toml` tables. | Active |
| `verify-suite` | Runs the full coverage-instrumented high-integrity verification suite. | Active |
| `verify-tier1`..`verify-tier6` | Runs an individual tier of the 6-tier scientific verification pyramid (MMS convergence, property sweeps, golden fixtures, stochastic moments, interval enclosures, or Lean 4 proof certificates). | Active |
| `verify-pyramid` | Executes all 6 tiers of the scientific verification pyramid across all 55 numerical solvers, interval enclosures, and Lean 4 proof digests. | Active |

### Maintenance & Onboarding Tasks

| Command | Operational Role | Status |
|---|---|---|
| `regenerate-baseline` | Regenerates per-crate `apps/unified_verification/api_baseline/<crate>.json` shards for all discovered library crates. | Maintenance |
| `setup` | Configures `.githooks/pre-commit` and `.githooks/pre-push` (`0755` executable permissions) first, then (unless `--hooks-only`) probes pinned Lean 4 (`elan`, `lean`, `lake` `4.14.0`, enforceable with `--lean`), adds `wasm32-unknown-unknown`, checks `wasm-bindgen` `0.2.130`, `trunk`, `brotli`, and Playwright Chromium prerequisites (warning by default or enforcing with `--web`), and runs `cargo check --workspace` (unless `--check-only`). | Maintenance |

---

## 2. Developer Instructions

### Common Developer Workflows

Run `xtask` commands from the workspace root using `cargo run -p xtask -- <command>`:

```bash
# Configure local .githooks (.githooks/pre-commit and .githooks/pre-push) first, probe optional browser tools, and run cargo check --workspace
cargo run -p xtask -- setup

# Configure .githooks/pre-commit and .githooks/pre-push only (instant, skips rustup/browser probes and cargo check)
cargo run -p xtask -- setup --hooks-only

# Configure .githooks and probe toolchains without running cargo check --workspace
cargo run -p xtask -- setup --check-only

# Enforce WebAssembly & Playwright browser prerequisites (exits 1 with install fixes if missing)
cargo run -p xtask -- setup --web

# Run fast scoped pre-commit checks on staged changes
cargo run -p xtask -- lint-staged

# Run offline pre-push reverse-dependent Clippy and full traceability checks
cargo run -p xtask -- lint-push

# Run the complete pre-PR verification suite
cargo run -p xtask -- lint-all
```

### WebAssembly & Browser Smoke Prerequisites (`test-wasm`)

Running `cargo run -p xtask -- test-wasm` locally requires the `wasm32-unknown-unknown` Rust target, `trunk`, `wasm-bindgen-cli` (matching the workspace `wasm-bindgen` version), `brotli`, and Python `playwright` with headless Chromium installed:

```bash
rustup target add wasm32-unknown-unknown
sudo apt-get install -y brotli
cargo binstall --no-confirm trunk wasm-bindgen-cli@0.2.130
python3 -m pip install --user playwright
python3 -m playwright install --with-deps chromium
cargo run -p xtask -- test-wasm
```

---

## 3. Ecosystem Integration

`xtask` delegates AST and repository policy analysis to `unified_verification` while coordinating Cargo subcommands, `.githooks/pre-commit`, `.githooks/pre-push`, and `.github/workflows/ci.yml` jobs across Linux, macOS, Windows, and WebAssembly targets.
