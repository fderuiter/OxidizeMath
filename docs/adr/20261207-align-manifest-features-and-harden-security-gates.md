# ADR 20261207: Align Manifest Features and Harden Native Security Gates

## Status

Accepted

## Context

Workspace manifest audits identified four structural hygiene and build-efficiency gaps:

1. **Inline External Dependencies & GUI Version Drift**: `crates/04_bindings/egui_plot/Cargo.toml` and `apps/math_explorer_gui/Cargo.toml` declared nine inline external dependency edges (`ahash`, `document-features`, `egui` `0.33.0`, `emath` `0.33.0`, `serde`, `image`, `egui_plot`, and `flate2`) outside root `[workspace.dependencies]`, diverging from `eframe` `0.33.3` despite [Contributor Guidelines](../../CONTRIBUTING.md).
2. **Unlicensed Member Manifests & Redundant Feature Skew**: Thirty-one workspace member manifests omitted `[package].license`, `check_metadata_licenses_json` skipped workspace members (`source == null`), and member manifests re-declared features already enabled in root `[workspace.dependencies]` (such as `syn`, `proc-macro2`, `serde`, `serde_json`, `dashu`, and `ureq`).
3. **Per-Crate Security Test Rebuilds & Duplicate CI Steps**: `run_security_test_suites` in `apps/unified_verification/src/security_gate.rs` invoked `cargo test` once per required security crate instead of batching into a single multi-package command, while `.github/workflows/ci.yml` duplicated advisory scanning (`cargo audit` alongside native `check-security`) and ran Linux disk-purge steps (`Free Disk Space`).
4. **Unpruned Lockfile Duplicates & Raw Lockfile OSV Queries**: `ureq` `2.9.6` pinned legacy `base64` `0.22.1` and `webpki-roots` `0.26.11` alongside `base64` `0.23.1` and `webpki-roots` `1.0.12`, and OSV vulnerability queries scanned raw `Cargo.lock` entries including unactivated optional dependencies such as `glam`.

## Decision

1. **Centralize Workspace Licenses and External Dependencies (`Cargo.toml` & Member Manifests)**:
   - Set `[workspace.package].license = "AGPL-3.0-or-later"` in root `Cargo.toml`, populate `license.workspace = true` across all AGPL workspace members, and preserve explicit `license = "MIT OR Apache-2.0"` on `math_memory`, `engine_linalg`, `engine_opt`, `engine_spectral`, `engine_symbolic`, and `egui_plot`.
   - Centralize all nine inline external dependencies from `egui_plot` and `math_explorer_gui` into root `[workspace.dependencies]` with `egui`, `eframe`, and `emath` synchronized at `0.33.3`.
   - Align shared feature floors in root `[workspace.dependencies]` (`serde_json` `float_roundtrip`) and remove redundant member feature declarations while preserving `default-features = false` on all `#![no_std]` crates.

2. **Enforce Manifest Policy and Member SPDX Licenses (`unified_verification`)**:
   - Add `apps/unified_verification/src/profile/manifest_policy.rs` wired into `check-profiles` / `batch-static` to fail closed on missing `[package].license`, inline external versions lacking `{ workspace = true }`, and redundant features already enabled in root `[workspace.dependencies]`.
   - Update `check_metadata_licenses_json` in `apps/unified_verification/src/vulnerabilities/lockfile.rs` to validate SPDX license expressions across all workspace members as well as external crates.

3. **Upgrade `ureq`, Ratchet Duplicate Ceilings, Batch Security Suites, and Filter OSV Scans**:
   - Upgrade `ureq` to `3.6.0` in root `Cargo.toml` and update `apps/unified_verification/src/vulnerabilities.rs` to the `ureq` 3.x API, eliminating `base64` `0.22.1` and `webpki-roots` `0.26.11` from `Cargo.lock`.
   - Ratchet `max_duplicate_crate_families` from `38` to `36` and add `max_host_duplicate_crate_families = 12` in `verification_whitelist.toml` enforced via `cargo tree` in `check-security`.
   - Batch `run_security_test_suites` in `apps/unified_verification/src/security_gate.rs` into a single `cargo test -p ... --test security_*` invocation.
   - Filter workspace OSV scans to active `cargo tree` / `cargo metadata` packages, ignoring unactivated `Cargo.lock` entries such as `glam`.
   - Remove the duplicate `Install cargo-audit` / `Security Audit` steps and Linux `Free Disk Space` disk-purge steps from `.github/workflows/ci.yml`.

## Consequences

- **Positive**: All workspace manifests inherit synchronized dependency versions and valid SPDX licenses enforced statically in `batch-static` and `check-security`. Tier 5 security suites execute in one Cargo invocation, `Cargo.lock` eliminates avoidable `base64` and `webpki-roots` duplicates, compiled-host duplicate growth is bounded natively, and OSV scans ignore unactivated lockfile entries.
- **Trade-offs**: Adding new external dependencies now requires declaring them in root `[workspace.dependencies]` and inheriting via `{ workspace = true }`, and `ureq` `3.6.0` introduces `aws-lc-rs` / `http` transitive crates under approved permissive licenses.
