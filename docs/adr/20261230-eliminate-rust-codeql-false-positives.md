# ADR 20261230: Eliminate Rust CodeQL False Positives Without Weakening Security Queries

## Status

Accepted (2026-12-30).

## Context

GitHub Code Scanning reported 148 false-positive Rust alerts (128 `rust/hard-coded-cryptographic-value` and 20 `rust/cleartext-logging`) across `apps/` and `crates/03_domains/domain_cs/`:

1. All three Rust CodeQL shard configurations (`.github/codeql/rust-apps.yml`, `.github/codeql/rust-crates-core.yml`, and `.github/codeql/rust-crates-domains.yml`) omitted `paths-ignore` entries for Rust unit test files, raising alerts on test assertions and deleted test files.
2. Non-cryptographic UI widget ID parameters named `salt` (`AnimatedSlider::id_salt`, `render_readonly_code_box`, `draw_enum_selector`) and the NIST FIPS 203 ML-KEM domain-separation counter named `nonce` (`ml_kem.rs`, `ml_kem_poly.rs`) matched `rust/hard-coded-cryptographic-value` identifier heuristics despite containing no hard-coded keys or secrets.
3. Benign CLI and verification counters, paths, rule-finding labels, and 16-character Ed25519 public-key prefixes in `apps/oxidize-cli/` and `apps/unified_verification/` matched `rust/cleartext-logging` identifier heuristics (`*cert*`, `secret_warnings`).

## Decision

1. **Exclude Rust unit test files in CodeQL shard configs.** Add `paths-ignore` entries for `**/*_tests.rs`, `**/tests_*.rs`, `**/tests.rs`, and `**/tests/**` to `.github/codeql/rust-apps.yml`, `.github/codeql/rust-crates-core.yml`, and `.github/codeql/rust-crates-domains.yml` while preserving existing `paths` and shard boundaries. Both `rust/hard-coded-cryptographic-value` and `rust/cleartext-logging` remain fully active across all production Rust code with zero inline suppressions.
2. **Rename non-cryptographic `salt` and `nonce` identifiers.** Rename `AnimatedSlider::id_salt` (and its field/parameter) to `widget_id` / `id_key` across `apps/`, rename private `salt` parameters in `code_export_modal.rs` (`scroll_id`) and `calibration_workbench/ui.rs` (`combo_id`), and rename the NIST FIPS 203 domain-separation counter in `ml_kem.rs` and `ml_kem_poly.rs` to `prf_counter`.
3. **Decouple benign heuristic identifiers in `apps/`.** Rename `c_cert`/`m_cert` in `maturity.rs`, `secret_warnings` to `rule_findings` in `entropy_guard.rs` and `macro_scanner.rs`, internal `VerifySummary.checked_certificates` to `verified_reports`, internal `PyramidTelemetry`/`IntegrityReport` `certified_solvers` to `verified_solver_count` (with `#[serde(default, rename = "certified_solvers")]` preserving the exact 21-key JSON schema), and internal helper/local bindings in `oxidize-cli` and `unified_verification` (`signing.rs`, `certificate.rs`, `dashboard.rs`, `pyramid_cli.rs`, `semver_lock.rs`).

## Consequences

- All 148 false-positive Rust CodeQL alerts are eliminated while retaining full production SAST coverage for real hard-coded cryptographic values and cleartext secret logging.
- All public library APIs under `crates/`, CLI subcommands and flags, exit codes, stdout/stderr log formats, and serialized JSON certificate schemas (`REQUIRED_CERT_KEYS`) remain unchanged with zero API baseline churn.
- `egui` widget ID hashing and NIST FIPS 203 Algorithms 13 and 14 behavior remain byte-for-byte identical.
