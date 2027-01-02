# ADR: Harden Offline Verifier Path Resolution and Digest Checks

## Status

Accepted (2027-01-01)

## Context

Offline verification across `crates/01_pure/oxidize_traceability/src/traceability/certificate_crypto.rs` and `apps/oxidize-cli/src/verify.rs` had four security and integrity gaps:

1. `verify_sha256sums_file` in `apps/oxidize-cli/src/verify.rs` joined untrusted `SHA256SUMS` paths onto `base_dir` via `Path::join` without rejecting absolute paths, parent-directory traversal (`..`), backslash separators, NUL bytes, or symlinks.
2. `verify_certificate_artifact_digests` in `crates/01_pure/oxidize_traceability/src/traceability/certificate_crypto.rs` checked lexical `/`, `..`, and `\` but followed file and directory symlinks through `std::fs::read`.
3. `run_offline_verification` and `validate_report_invariants` in `apps/oxidize-cli/src/verify.rs` passed `base_dir: Option<&Path>` as `None` when `--base-dir` was omitted for `--cert` and `--manifest`, silently skipping `verify_certificate_artifact_digests` even when referenced artifacts were missing or tampered.
4. `apps/oxidize-cli/src/verify.rs` accepted uppercase hex digests in `SHA256SUMS` and `lean4_proof_digests`, and `validate_pyramid_fields` omitted reverse checks for orphan `lean4_proof_bindings`, `kernel_verified == true`, and non-empty `rust_modules` and `theorems`.

## Decision

1. **Add shared safe relative path resolution in `oxidize_traceability`**:
   - Add and re-export `ArtifactPathError` and `resolve_safe_relative_artifact_path(base_dir: &Path, rel_path: &str) -> Result<PathBuf, ArtifactPathError>` in `crates/01_pure/oxidize_traceability/src/traceability/certificate_crypto/artifact_path.rs`, `certificate_crypto.rs`, and `traceability.rs`.
   - Reject empty paths, NUL bytes, backslashes, leading/trailing slashes, and any non-`Component::Normal` segment.
   - Canonicalize `base_dir`, walk each normal component with `std::fs::symlink_metadata` to reject file and directory symlinks, require a regular file, and verify canonical containment under `base_dir`.
   - Use `resolve_safe_relative_artifact_path` in both `verify_certificate_artifact_digests` and `verify_sha256sums_file`.
2. **Enforce default base-directory resolution and strict digest/Lean 4 checks in `oxidize-cli`**:
   - Resolve omitted `--base-dir` for `--cert`, `--manifest`, and `--sums` to the input file's parent directory (or `.` when empty) and always run `verify_certificate_artifact_digests` in `validate_report_invariants`.
   - Enforce lowercase 64-character hex via `is_lowercase_hex_len` and exact digest equality in `verify_sha256sums_file` and `validate_lean4_proofs`.
   - Verify every `lean4_proof_bindings` entry has a matching `lean4_proof_digests` key, `kernel_verified == true`, and non-empty `rust_modules` and `theorems`.
3. **Add regression coverage**:
   - Move `certificate_crypto` unit tests out-of-line to `certificate_crypto/tests.rs` and add traversal, non-regular file, and `#[cfg(unix)]` file/directory symlink tests.
   - Add `apps/oxidize-cli/src/verify_tests.rs` covering `SHA256SUMS` traversal/symlinks, omitted `--base-dir` enforcement, uppercase hex rejection, and invalid Lean 4 bindings.

## Consequences

- Both `oxidize-cli verify-certificate` and `unified_verification verify-certificate` fail closed on path traversal, symlink escapes, and non-regular files.
- Omitting `--base-dir` in `oxidize-cli verify-certificate` no longer bypasses `artifact_digests` verification.
- Public API addition `oxidize_traceability::traceability::resolve_safe_relative_artifact_path` is additive and recorded in the sharded API baseline.
