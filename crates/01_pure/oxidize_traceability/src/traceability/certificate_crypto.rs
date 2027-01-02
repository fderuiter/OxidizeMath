//! Cryptographic Ed25519 signing and verification for [`super::VerificationCertificate`].

use super::ed25519::{
    decode_hex_fixed, ed25519_public_key, ed25519_sign, ed25519_verify, encode_hex_lower,
};
use super::manifest::VerificationCertificate;
use super::proof_digest::sha256_hex;
use std::fmt::Write as _;

/// Current signed verification certificate schema version.
pub const CERTIFICATE_SCHEMA_VERSION: u32 = 2;

/// Pinned trusted Ed25519 release public key (64 lowercase hex characters),
/// sourced at compile time from `verification_trust.json`.
pub const PINNED_RELEASE_PUBLIC_KEY_HEX: &str = env!("OXIDIZE_PINNED_RELEASE_PUBLIC_KEY_HEX");

/// Domain separation prefix for canonical Ed25519 certificate signatures.
const SIGNING_DOMAIN_PREFIX: &str = "oxidizemath-verification-certificate-v2\n";

/// Failure reasons returned when cryptographic verification of a [`VerificationCertificate`] fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertificateVerificationError {
    /// `schema_version` is missing or unsupported.
    UnsupportedSchemaVersion(u32),
    /// `git_commit_sha` is not a 40-character lowercase hexadecimal SHA-1 commit hash.
    InvalidGitCommitSha,
    /// `commit_timestamp` is empty.
    MissingCommitTimestamp,
    /// An entry in `artifact_digests` is not a 64-character lowercase hexadecimal SHA-256 digest.
    InvalidArtifactDigest(String),
    /// `public_key` is missing or not a 64-character lowercase hexadecimal Ed25519 key.
    InvalidPublicKey,
    /// `signature` is missing or not a 128-character lowercase hexadecimal Ed25519 signature.
    InvalidSignatureEncoding,
    /// Ed25519 signature verification failed (certificate was tampered with or key mismatches).
    SignatureMismatch,
    /// Certificate `public_key` does not match the caller's pinned expected public key.
    PublicKeyMismatch,
}

impl std::fmt::Display for CertificateVerificationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion(v) => {
                write!(
                    f,
                    "unsupported certificate schema_version {v} (expected {CERTIFICATE_SCHEMA_VERSION})"
                )
            }
            Self::InvalidGitCommitSha => {
                write!(
                    f,
                    "invalid git_commit_sha (expected 40 lowercase hex characters)"
                )
            }
            Self::MissingCommitTimestamp => write!(f, "missing commit_timestamp"),
            Self::InvalidArtifactDigest(path) => {
                write!(f, "invalid SHA-256 digest for artifact `{path}`")
            }
            Self::InvalidPublicKey => {
                write!(
                    f,
                    "invalid or missing Ed25519 public_key (expected 64 lowercase hex characters)"
                )
            }
            Self::InvalidSignatureEncoding => {
                write!(
                    f,
                    "invalid or missing Ed25519 signature (expected 128 lowercase hex characters)"
                )
            }
            Self::SignatureMismatch => {
                write!(
                    f,
                    "Ed25519 signature verification failed (certificate payload or signature tampered)"
                )
            }
            Self::PublicKeyMismatch => {
                write!(
                    f,
                    "certificate public_key does not match expected trusted public key"
                )
            }
        }
    }
}

impl std::error::Error for CertificateVerificationError {}

/// Returns `true` iff `value` is exact-length lowercase ASCII hexadecimal.
#[must_use]
pub fn is_lowercase_hex_len(value: &str, expected_len: usize) -> bool {
    value.len() == expected_len
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn canonical_f64_bits(val: f64) -> u64 {
    if val == 0.0 { 0 } else { val.to_bits() }
}

/// Builds the deterministic canonical signing payload for `cert` (covering all fields except `signature`).
#[must_use]
pub fn canonical_signing_payload(cert: &VerificationCertificate) -> Vec<u8> {
    let mut out = String::with_capacity(1024);
    out.push_str(SIGNING_DOMAIN_PREFIX);
    let _ = writeln!(out, "schema_version={}", cert.schema_version);
    let _ = writeln!(out, "git_commit_sha={}", cert.git_commit_sha);
    let _ = writeln!(out, "commit_timestamp={}", cert.commit_timestamp);
    let _ = writeln!(out, "public_key={}", cert.public_key);
    let _ = writeln!(out, "passed={}", cert.passed);
    let _ = writeln!(
        out,
        "native_cov={:016x}",
        canonical_f64_bits(cert.native_execution_coverage_pct)
    );
    let _ = writeln!(
        out,
        "wasm_cov={:016x}",
        canonical_f64_bits(cert.wasm_path_coverage_pct)
    );
    let _ = writeln!(
        out,
        "total_density={:016x}",
        canonical_f64_bits(cert.total_assertion_density)
    );
    let _ = writeln!(
        out,
        "verified_density={:016x}",
        canonical_f64_bits(cert.verified_modules_density)
    );
    let _ = writeln!(
        out,
        "unverified_density={:016x}",
        canonical_f64_bits(cert.unverified_modules_density)
    );
    let _ = writeln!(
        out,
        "total_prod_density={:016x}",
        canonical_f64_bits(cert.total_production_assertion_density)
    );
    let _ = writeln!(
        out,
        "verified_prod_density={:016x}",
        canonical_f64_bits(cert.verified_production_assertion_density)
    );
    let _ = writeln!(
        out,
        "test_density={:016x}",
        canonical_f64_bits(cert.test_assertion_density)
    );
    let _ = writeln!(out, "certified_solvers={}", cert.certified_solvers);
    let _ = writeln!(
        out,
        "max_interval_width={:016x}",
        canonical_f64_bits(cert.max_interval_width)
    );
    append_canonical_maps(&mut out, cert);
    out.into_bytes()
}

fn append_canonical_maps(out: &mut String, cert: &VerificationCertificate) {
    for (k, v) in &cert.tier_counts {
        let _ = writeln!(out, "tier:{k}={v}");
    }
    for (k, [lo, hi]) in &cert.interval_bounds {
        let _ = writeln!(
            out,
            "interval:{k}={:016x},{:016x}",
            canonical_f64_bits(*lo),
            canonical_f64_bits(*hi)
        );
    }
    for (k, v) in &cert.lean4_proof_digests {
        let _ = writeln!(out, "lean4_digest:{k}={v}");
    }
    for (k, binding) in &cert.lean4_proof_bindings {
        let _ = writeln!(
            out,
            "lean4_binding:{k}={},mods={},thms={}",
            binding.kernel_verified,
            binding.rust_modules.join(","),
            binding.theorems.join(",")
        );
    }
    for (k, v) in &cert.artifact_digests {
        let _ = writeln!(out, "artifact:{k}={v}");
    }
}

/// Derives a deterministic 32-byte Ed25519 seed from a git commit SHA for local/ephemeral signing.
#[must_use]
pub fn derive_deterministic_signing_seed(git_commit_sha: &str) -> [u8; 32] {
    let material = format!("oxidizemath:ed25519:local-seed:v2:{git_commit_sha}");
    let digest_hex = sha256_hex(material.as_bytes());
    decode_hex_fixed::<32>(&digest_hex).unwrap_or([0u8; 32])
}

/// Signs `cert` in-place using a 32-byte Ed25519 `seed`, setting `schema_version`, `public_key`, and `signature`.
pub fn sign_certificate_with_seed(cert: &mut VerificationCertificate, seed: &[u8; 32]) {
    if cert.schema_version == 0 {
        cert.schema_version = CERTIFICATE_SCHEMA_VERSION;
    }
    let pk = ed25519_public_key(seed);
    cert.public_key = encode_hex_lower(&pk);
    let payload = canonical_signing_payload(cert);
    let sig = ed25519_sign(seed, &payload);
    cert.signature = encode_hex_lower(&sig);
}

/// Validates provenance fields and verifies the Ed25519 signature of `cert` (fail-closed).
pub fn verify_certificate_signature(
    cert: &VerificationCertificate,
    expected_public_key_hex: Option<&str>,
) -> Result<(), CertificateVerificationError> {
    if cert.schema_version != CERTIFICATE_SCHEMA_VERSION {
        return Err(CertificateVerificationError::UnsupportedSchemaVersion(
            cert.schema_version,
        ));
    }
    if !is_lowercase_hex_len(&cert.git_commit_sha, 40) {
        return Err(CertificateVerificationError::InvalidGitCommitSha);
    }
    if cert.commit_timestamp.trim().is_empty() {
        return Err(CertificateVerificationError::MissingCommitTimestamp);
    }
    for (path, digest) in &cert.artifact_digests {
        if !is_lowercase_hex_len(digest, 64) {
            return Err(CertificateVerificationError::InvalidArtifactDigest(
                path.clone(),
            ));
        }
    }
    if !is_lowercase_hex_len(&cert.public_key, 64) {
        return Err(CertificateVerificationError::InvalidPublicKey);
    }
    if let Some(expected) = expected_public_key_hex
        && cert.public_key != expected
    {
        return Err(CertificateVerificationError::PublicKeyMismatch);
    }
    if !is_lowercase_hex_len(&cert.signature, 128) {
        return Err(CertificateVerificationError::InvalidSignatureEncoding);
    }
    let pk = decode_hex_fixed::<32>(&cert.public_key)
        .ok_or(CertificateVerificationError::InvalidPublicKey)?;
    let sig = decode_hex_fixed::<64>(&cert.signature)
        .ok_or(CertificateVerificationError::InvalidSignatureEncoding)?;
    let payload = canonical_signing_payload(cert);
    if !ed25519_verify(&pk, &payload, &sig) {
        return Err(CertificateVerificationError::SignatureMismatch);
    }
    Ok(())
}

fn validate_relative_artifact_path(rel_path: &str) -> Result<&std::path::Path, String> {
    if rel_path.is_empty()
        || rel_path.contains('\0')
        || rel_path.contains('\\')
        || rel_path.starts_with('/')
        || rel_path.ends_with('/')
    {
        return Err(format!("Refusing unsafe artifact path `{rel_path}`"));
    }
    let rel = std::path::Path::new(rel_path);
    let mut saw_component = false;
    for component in rel.components() {
        if !matches!(component, std::path::Component::Normal(_)) {
            return Err(format!("Refusing unsafe artifact path `{rel_path}`"));
        }
        saw_component = true;
    }
    if !saw_component {
        return Err(format!("Refusing unsafe artifact path `{rel_path}`"));
    }
    Ok(rel)
}

/// Resolves `rel_path` strictly inside `base_dir`, rejecting traversal segments, symlinks, and non-regular files.
pub fn resolve_safe_relative_artifact_path(
    base_dir: &std::path::Path,
    rel_path: &str,
) -> Result<std::path::PathBuf, String> {
    let rel = validate_relative_artifact_path(rel_path)?;
    let canonical_base = std::fs::canonicalize(base_dir).map_err(|err| {
        format!(
            "Failed to resolve base directory `{}`: {err}",
            base_dir.display()
        )
    })?;
    let mut current = canonical_base.clone();
    let mut final_meta = None;
    for component in rel.components() {
        let std::path::Component::Normal(segment) = component else {
            return Err(format!("Refusing unsafe artifact path `{rel_path}`"));
        };
        current.push(segment);
        let meta = std::fs::symlink_metadata(&current).map_err(|err| {
            format!(
                "Missing or unreadable artifact `{rel_path}` at {}: {err}",
                current.display()
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "Refusing symlink in artifact path `{rel_path}` at {}",
                current.display()
            ));
        }
        final_meta = Some(meta);
    }
    let Some(meta) = final_meta else {
        return Err(format!("Refusing unsafe artifact path `{rel_path}`"));
    };
    if !meta.file_type().is_file() {
        return Err(format!(
            "Refusing non-regular file for artifact path `{rel_path}` at {}",
            current.display()
        ));
    }
    let canonical_target = std::fs::canonicalize(&current).map_err(|err| {
        format!(
            "Failed to canonicalize artifact `{rel_path}` at {}: {err}",
            current.display()
        )
    })?;
    if !canonical_target.starts_with(&canonical_base) {
        return Err(format!(
            "Refusing artifact path `{rel_path}` escaping base directory `{}`",
            base_dir.display()
        ));
    }
    Ok(canonical_target)
}

/// Verifies every SHA-256 entry in `cert.artifact_digests` against files rooted at `base_dir`.
pub fn verify_certificate_artifact_digests(
    cert: &VerificationCertificate,
    base_dir: &std::path::Path,
) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    for (rel_path, expected_hex) in &cert.artifact_digests {
        let full = match resolve_safe_relative_artifact_path(base_dir, rel_path) {
            Ok(path) => path,
            Err(err) => {
                errors.push(err);
                continue;
            }
        };
        match std::fs::read(&full) {
            Ok(bytes) => {
                let actual = sha256_hex(&bytes);
                if actual != *expected_hex {
                    errors.push(format!(
                        "SHA-256 digest mismatch for `{rel_path}`: expected {expected_hex}, got {actual}"
                    ));
                }
            }
            Err(err) => {
                errors.push(format!(
                    "Missing or unreadable artifact `{rel_path}` at {}: {err}",
                    full.display()
                ));
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

#[cfg(test)]
mod tests;
