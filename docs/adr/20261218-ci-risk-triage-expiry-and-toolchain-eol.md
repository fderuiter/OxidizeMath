# ADR 20261218: Native Risk Triage, Advisory Expiry, and Static Toolchain EOL Enforcement

## Status

Accepted

## Context

The `check-vulnerabilities` gate in `apps/ci_verification` previously merged `normal`, `build`, and `dev` dependency edges into a flat package set and reported raw OSV vulnerability IDs without severity, CISA KEV, or FIRST EPSS prioritization. Additionally, `[[security.ignored_advisories]]` entries in `verification_whitelist.toml` had no expiration dates, `check-security` performed no offline runtime/toolchain end-of-life (EOL) validation, `crates/04_bindings/oxidize_py/pyproject.toml` and `Cargo.toml` still targeted EOL Python 3.10 (`abi3-py310`), `crates/04_bindings/oxidize_wasm/package.json` omitted `engines.node`, and `.github/workflows/ci-preflight.yml` and `.github/workflows/ci-wasm.yml` relied on unpinned runner Python/Node runtimes.

## Decision

1. **Scoped Dependency Collection & Risk Triage**: Split `collect_active_crates_io_packages` in `apps/ci_verification/src/vulnerabilities/lockfile.rs` across `normal`, `normal,build`, and `normal,build,dev` edges to tag every active `crates.io` dependency as `runtime`, `build`, or `dev`. Add `apps/ci_verification/src/vulnerabilities/triage.rs` to query OSV `/v1/vulns/{id}`, CISA KEV, and FIRST EPSS via `ureq` with bounded timeouts only when `/v1/querybatch` returns unignored advisories, emitting deterministic priority labels (`P0-CRITICAL` through `P4-INFO`).
2. **Bounded Advisory Exemptions**: Extend `IgnoredAdvisoryEntry` in `apps/ci_verification/src/config.rs` with required `expires_on` (`YYYY-MM-DD`) and optional `review_by` fields validated via a zero-dependency UTC date parser in `apps/ci_verification/src/date.rs`, failing closed when expired and populating bounded review/expiry dates on all 9 entries in `verification_whitelist.toml`.
3. **Offline Static EOL Policy**: Add `[security.toolchain_eol]` to `verification_whitelist.toml` and enforce it offline in `apps/ci_verification/src/security_gate/toolchain_eol.rs` (including under `check-security --skip-network`) against `rust-toolchain.toml`, `proofs/lean-toolchain`, `crates/04_bindings/oxidize_py/pyproject.toml`, `crates/04_bindings/oxidize_wasm/package.json`, and `.github/workflows/*.yml`.
4. **Supported Python & Node Pins**: Upgrade `crates/04_bindings/oxidize_py/pyproject.toml` to `requires-python = ">=3.11"` (removing Python 3.10), update `Cargo.toml` `pyo3` to `abi3-py311`, add `"engines": { "node": ">=22.0.0" }` to `crates/04_bindings/oxidize_wasm/package.json`, and pin Python `3.12` and Node `22` via 40-character SHA-pinned `actions/setup-python` and `actions/setup-node` steps in `.github/workflows/ci-preflight.yml` and `.github/workflows/ci-wasm.yml`.

## Consequences

- No new external Cargo dependencies are added to `ci_verification`, preserving `max_duplicate_crate_families` in `verification_whitelist.toml`.
- Clean OSV batch runs incur zero additional enrichment HTTP requests, while unignored findings surface reachable runtime KEV/EPSS blockers first.
- Expired advisory exemptions and EOL Rust, Lean, Python, or Node configurations fail closed offline in `check-security --skip-network` and in preflight CI.
