# ADR 20261210: Repair CI Signing Flags and Pin Ed25519 Release Verification

## Status

Accepted (2026-12-10)

## Context

Native CI builds failed across Linux, Windows, and macOS because `.github/workflows/ci.yml` invoked `unified_verification sign-certificate` and `verify-certificate` with `--cert` and `--out` flags that `parse_cert_cli_args` rejected. In addition:

1. `VerificationCertificate::verify_signature` and `is_cryptographically_verified` verified signatures with `expected_public_key_hex = None`, trusting any self-asserted public key embedded in a certificate.
2. `resolve_signing_seed` silently fell back to a public commit-SHA-derived key when `OXIDIZE_SIGNING_KEY_HEX` was unset, and `collect_artifact_digests` omitted release installer, wheel, and archive extensions.
3. `oxidize-cli verify-certificate` skipped Ed25519 signature and `artifact_digests` verification, and `scripts/ci/assemble_pages_site.sh` validated certificates only via `jq` shape checks.

## Decision

1. **Pinned Release Public Key (`verification_trust.json` & `oxidize_traceability`)**:
   - Added `release_public_key` to `verification_trust.json` and embedded it at compile time via `oxidize_traceability/build.rs` as `oxidize_traceability::traceability::PINNED_RELEASE_PUBLIC_KEY_HEX`.
   - Updated `VerificationCertificate::verify_signature(&self)` and `is_cryptographically_verified(&self)` to verify against `Some(PINNED_RELEASE_PUBLIC_KEY_HEX)` by default, while adding `verify_signature_with_key(&self, Option<&str>)` for explicit-key and local-dev inspection.
2. **Fail-Closed Signing & CLI Flags (`apps/unified_verification`)**:
   - Accepted `--cert`, `--out`, and explicit `--allow-local-dev` in `parse_cert_cli_args`; failed closed in `resolve_signing_seed` when `OXIDIZE_SIGNING_KEY_HEX` is unset unless `--allow-local-dev` is explicitly passed.
   - Expanded `collect_artifact_digests` to hash `.deb`, `.dmg`, `.msi`, `.exe`, `.wix`, `.zip`, `.whl`, `.gz`, `.wasm`, `.js`, `.pdf`, `.html`, and `.json` while excluding self-referential manifests (`Verification_Certificate.json`, `traceability_manifest.json`).
3. **Air-Gapped CLI, GUI & CI Hardening**:
   - Updated `oxidize-cli verify-certificate` with `--public-key` override, pinned Ed25519 verification, and `--base-dir` `artifact_digests` verification.
   - Updated `gui_framework` (`proof_panel.rs`, `build_snapshot.rs`) to grant `"Ed25519 Verified"` and `[Kernel Verified]` only when certificates match `PINNED_RELEASE_PUBLIC_KEY_HEX`, labeling local-dev certificates as `"Unpinned Local Build (Not Release-Verified)"`.
   - Updated `.github/workflows/ci.yml`, `scripts/ci/sign_and_verify_cert.sh`, and `scripts/ci/assemble_pages_site.sh` to sign and verify certificates before upload on Linux, sign over staged `pages_dist` and `release-assets` with `OXIDIZE_SIGNING_KEY_HEX`, and verify cryptographically against the pinned key.

## Consequences

- Cross-platform native CI builds (`build-native`), `deploy-pages`, and `publish-release` use consistent CLI flags and fail-closed Ed25519 verification.
- Self-signed or commit-derived certificates can no longer forge release-verified status in CI, `oxidize-cli`, or the GUI.
- Additive public API items in `oxidize_traceability` are recorded in `apps/unified_verification/api_baseline/oxidize_traceability.json`.
