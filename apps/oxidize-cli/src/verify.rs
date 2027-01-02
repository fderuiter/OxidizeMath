//! Air-gapped offline verification of `Verification_Certificate.json`, `traceability_manifest.json`, and `SHA256SUMS`.

use oxidize_traceability::traceability::{
    PINNED_RELEASE_PUBLIC_KEY_HEX, TraceabilityManifestPayload, VerificationCertificate,
    is_lowercase_hex_len, resolve_safe_relative_artifact_path, sha256_hex,
    verify_certificate_artifact_digests, verify_certificate_signature,
};
use std::fs;
use std::path::{Path, PathBuf};

const REQUIRED_CERT_KEYS: [&str; 21] = [
    "artifact_digests",
    "certified_solvers",
    "commit_timestamp",
    "git_commit_sha",
    "interval_bounds",
    "lean4_proof_bindings",
    "lean4_proof_digests",
    "max_interval_width",
    "native_execution_coverage_pct",
    "passed",
    "public_key",
    "schema_version",
    "signature",
    "test_assertion_density",
    "tier_counts",
    "total_assertion_density",
    "total_production_assertion_density",
    "unverified_modules_density",
    "verified_modules_density",
    "verified_production_assertion_density",
    "wasm_path_coverage_pct",
];

/// Summary emitted after offline verification succeeds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VerifySummary {
    pub(crate) verified_reports: usize,
    pub(crate) checked_manifest_files: usize,
    pub(crate) verified_checksum_files: usize,
}

pub(crate) fn resolve_base_dir(input_path: &Path, explicit_base_dir: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit_base_dir {
        return dir.to_path_buf();
    }
    match input_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// Runs air-gapped verification on any combination of certificate, manifest, and `SHA256SUMS`.
pub(crate) fn run_offline_verification(
    report_path: Option<&Path>,
    manifest_path: Option<&Path>,
    sums_path: Option<&Path>,
    base_dir: Option<&Path>,
    expected_pk_override: Option<&str>,
) -> Result<VerifySummary, String> {
    let expected_pk = expected_pk_override.unwrap_or(PINNED_RELEASE_PUBLIC_KEY_HEX);
    if !is_lowercase_hex_len(expected_pk, 64) {
        return Err(
            "Invalid `--public-key`: expected 64 lowercase hexadecimal Ed25519 key characters"
                .to_string(),
        );
    }
    let mut summary = VerifySummary {
        verified_reports: 0,
        checked_manifest_files: 0,
        verified_checksum_files: 0,
    };
    let mut errors = Vec::new();

    if let Some(path) = report_path {
        let root = resolve_base_dir(path, base_dir);
        match verify_standalone_report(path, expected_pk, &root) {
            Ok(digests) => {
                summary.verified_reports += 1;
                summary.verified_checksum_files += digests;
            }
            Err(errs) => errors.extend(errs),
        }
    }
    if let Some(path) = manifest_path {
        let root = resolve_base_dir(path, base_dir);
        match verify_manifest_report(path, expected_pk, &root) {
            Ok(digests) => {
                summary.checked_manifest_files += 1;
                summary.verified_reports += 1;
                summary.verified_checksum_files += digests;
            }
            Err(errs) => errors.extend(errs),
        }
    }
    if let Some(path) = sums_path {
        let root = resolve_base_dir(path, base_dir);
        match verify_sha256sums_file(path, &root) {
            Ok(count) => summary.verified_checksum_files += count,
            Err(errs) => errors.extend(errs),
        }
    }

    if errors.is_empty() {
        Ok(summary)
    } else {
        Err(errors.join("\n"))
    }
}

fn verify_standalone_report(
    path: &Path,
    expected_pk: &str,
    base_dir: &Path,
) -> Result<usize, Vec<String>> {
    let raw = fs::read_to_string(path)
        .map_err(|e| vec![format!("Failed to read `{}`: {e}", path.display())])?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| vec![format!("Invalid JSON in `{}`: {e}", path.display())])?;
    validate_cert_json_keys(&val, path)?;
    let report: VerificationCertificate = serde_json::from_value(val).map_err(|e| {
        vec![format!(
            "Certificate schema mismatch in `{}`: {e}",
            path.display()
        )]
    })?;
    validate_report_invariants(&report, path, expected_pk, base_dir)
}

fn verify_manifest_report(
    path: &Path,
    expected_pk: &str,
    base_dir: &Path,
) -> Result<usize, Vec<String>> {
    let raw = fs::read_to_string(path)
        .map_err(|e| vec![format!("Failed to read `{}`: {e}", path.display())])?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| vec![format!("Invalid JSON in `{}`: {e}", path.display())])?;
    let report_val = val.get("certificate").ok_or_else(|| {
        vec![format!(
            "Manifest `{}` does not contain an embedded `certificate` object",
            path.display()
        )]
    })?;
    validate_cert_json_keys(report_val, path)?;
    let payload: TraceabilityManifestPayload = serde_json::from_value(val).map_err(|e| {
        vec![format!(
            "Manifest schema mismatch in `{}`: {e}",
            path.display()
        )]
    })?;
    let report = payload.certificate.ok_or_else(|| {
        vec![format!(
            "Manifest `{}` decoded without an embedded certificate",
            path.display()
        )]
    })?;
    validate_report_invariants(&report, path, expected_pk, base_dir)
}

fn validate_cert_json_keys(val: &serde_json::Value, path: &Path) -> Result<(), Vec<String>> {
    let Some(obj) = val.as_object() else {
        return Err(vec![format!(
            "Expected JSON object for certificate in `{}`",
            path.display()
        )]);
    };
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    if keys != REQUIRED_CERT_KEYS {
        return Err(vec![format!(
            "Invalid 21-key certificate schema in `{}`: expected {:?}, found {:?}",
            path.display(),
            REQUIRED_CERT_KEYS,
            keys
        )]);
    }
    Ok(())
}

fn validate_report_invariants(
    report: &VerificationCertificate,
    path: &Path,
    expected_pk: &str,
    base_dir: &Path,
) -> Result<usize, Vec<String>> {
    let mut errors = Vec::new();
    if !report.passed {
        errors.push(format!("`{}` records passed=false", path.display()));
    }
    validate_numeric_floors(report, &mut errors);
    validate_pyramid_fields(report, &mut errors);
    if let Err(err) = verify_certificate_signature(report, Some(expected_pk)) {
        errors.push(format!(
            "Ed25519 signature verification failed for `{}`: {err}",
            path.display()
        ));
    }
    let verified_digests = match verify_certificate_artifact_digests(report, base_dir) {
        Ok(()) => report.artifact_digests.len(),
        Err(digest_errs) => {
            errors.extend(digest_errs);
            0
        }
    };
    if errors.is_empty() {
        Ok(verified_digests)
    } else {
        Err(errors)
    }
}

fn validate_numeric_floors(cert: &VerificationCertificate, errors: &mut Vec<String>) {
    for (field, val) in [
        (
            "native_execution_coverage_pct",
            cert.native_execution_coverage_pct,
        ),
        ("wasm_path_coverage_pct", cert.wasm_path_coverage_pct),
    ] {
        if !val.is_finite() || !(0.0..=100.0).contains(&val) {
            errors.push(format!(
                "Certificate `{field}` must be finite within 0.0..=100.0 (got {val})"
            ));
        }
    }
    for (field, val) in [
        ("total_assertion_density", cert.total_assertion_density),
        ("verified_modules_density", cert.verified_modules_density),
        (
            "unverified_modules_density",
            cert.unverified_modules_density,
        ),
        (
            "total_production_assertion_density",
            cert.total_production_assertion_density,
        ),
        (
            "verified_production_assertion_density",
            cert.verified_production_assertion_density,
        ),
        ("test_assertion_density", cert.test_assertion_density),
    ] {
        if !val.is_finite() || val < 0.0 {
            errors.push(format!(
                "Certificate `{field}` must be finite and >= 0.0 (got {val})"
            ));
        }
    }
}

fn validate_pyramid_fields(cert: &VerificationCertificate, errors: &mut Vec<String>) {
    if cert.certified_solvers == 0 {
        errors.push("Certificate `certified_solvers` must be > 0".to_string());
    }
    if !cert.max_interval_width.is_finite() || cert.max_interval_width < 0.0 {
        errors.push(format!(
            "Certificate `max_interval_width` must be finite and >= 0.0 (got {})",
            cert.max_interval_width
        ));
    }
    if cert.tier_counts.len() != 6 || cert.tier_counts.values().any(|&c| c == 0) {
        errors.push(format!(
            "Certificate `tier_counts` must contain 6 positive verification tiers (found {})",
            cert.tier_counts.len()
        ));
    }
    for (name, [lo, hi]) in &cert.interval_bounds {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            errors.push(format!("Invalid interval enclosure `{name}`: [{lo}, {hi}]"));
        }
    }
    validate_lean4_proofs(cert, errors);
}

fn validate_lean4_proofs(cert: &VerificationCertificate, errors: &mut Vec<String>) {
    for (proof, digest) in &cert.lean4_proof_digests {
        if !is_lowercase_hex_len(digest, 64) {
            errors.push(format!(
                "Invalid lowercase SHA-256 digest for Lean 4 proof `{proof}`: `{digest}`"
            ));
        }
        if !cert.lean4_proof_bindings.contains_key(proof) {
            errors.push(format!(
                "Missing `lean4_proof_bindings` entry for Lean 4 proof `{proof}`"
            ));
        }
    }
    for (proof, binding) in &cert.lean4_proof_bindings {
        if !cert.lean4_proof_digests.contains_key(proof) {
            errors.push(format!(
                "Orphan `lean4_proof_bindings` entry without matching `lean4_proof_digests` key: `{proof}`"
            ));
        }
        if !binding.kernel_verified {
            errors.push(format!(
                "Lean 4 proof binding `{proof}` must have `kernel_verified == true`"
            ));
        }
        if binding.rust_modules.is_empty() {
            errors.push(format!(
                "Lean 4 proof binding `{proof}` must declare non-empty `rust_modules`"
            ));
        }
        if binding.theorems.is_empty() {
            errors.push(format!(
                "Lean 4 proof binding `{proof}` must declare non-empty `theorems`"
            ));
        }
    }
}

fn verify_sha256sums_entry(
    sums_path: &Path,
    base_dir: &Path,
    line_no: usize,
    trimmed: &str,
) -> Result<(), String> {
    let Some((expected, rel_path)) = parse_sha256sums_line(trimmed) else {
        return Err(format!(
            "{}:{}: Malformed SHA256SUMS line",
            sums_path.display(),
            line_no
        ));
    };
    if !is_lowercase_hex_len(expected, 64) {
        return Err(format!(
            "{}:{}: Invalid 64-lowercase-hex SHA-256 digest `{expected}`",
            sums_path.display(),
            line_no
        ));
    }
    let target = resolve_safe_relative_artifact_path(base_dir, rel_path)
        .map_err(|err| format!("{}:{}: {err}", sums_path.display(), line_no))?;
    let bytes = fs::read(&target).map_err(|e| {
        format!(
            "Missing checksum target `{}` referenced by `{}`: {e}",
            target.display(),
            sums_path.display()
        )
    })?;
    let actual = sha256_hex(&bytes);
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "SHA-256 mismatch for `{rel_path}`: expected {expected}, got {actual}"
        ))
    }
}

fn verify_sha256sums_file(sums_path: &Path, base_dir: &Path) -> Result<usize, Vec<String>> {
    let raw = fs::read_to_string(sums_path)
        .map_err(|e| vec![format!("Failed to read `{}`: {e}", sums_path.display())])?;
    let mut errors = Vec::new();
    let mut verified = 0;
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        match verify_sha256sums_entry(sums_path, base_dir, idx + 1, trimmed) {
            Ok(()) => verified += 1,
            Err(err) => errors.push(err),
        }
    }
    if verified == 0 && errors.is_empty() {
        errors.push(format!(
            "`{}` contains zero checksum entries",
            sums_path.display()
        ));
    }
    if errors.is_empty() {
        Ok(verified)
    } else {
        Err(errors)
    }
}

fn parse_sha256sums_line(line: &str) -> Option<(&str, &str)> {
    let mut parts = line.splitn(2, |c: char| c.is_ascii_whitespace());
    let digest = parts.next()?.trim();
    let rest = parts.next()?.trim_start();
    let rel = rest.strip_prefix('*').unwrap_or(rest).trim();
    if digest.is_empty() || rel.is_empty() {
        None
    } else {
        Some((digest, rel))
    }
}
