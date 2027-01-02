//! Regression tests for hardened offline certificate, manifest, and `SHA256SUMS` verification.

use crate::verify::{resolve_base_dir, run_offline_verification};
use oxidize_traceability::traceability::{
    LeanProofBinding, TraceabilityManifestPayload, TraceabilityReport, VerificationCertificate,
    sha256_hex,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static VERIFY_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_verify_temp_dir(label: &str) -> PathBuf {
    let seq = VERIFY_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "oxidize_cli_verify_test_{}_{}_{}",
        std::process::id(),
        seq,
        label
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp verify test dir");
    dir
}

fn base_signed_certificate() -> VerificationCertificate {
    let mut tier_counts = BTreeMap::new();
    for tier in [
        "Tier1_Convergence",
        "Tier2_Properties",
        "Tier3_Fixtures",
        "Tier4_Stochastic",
        "Tier5_Intervals",
        "Tier6_Formal",
    ] {
        tier_counts.insert(tier.to_string(), 5);
    }
    let mut interval_bounds = BTreeMap::new();
    interval_bounds.insert("unit".to_string(), [0.9999999, 1.0000001]);
    let mut digests = BTreeMap::new();
    digests.insert("Proof.lean".to_string(), "a".repeat(64));
    let mut bindings = BTreeMap::new();
    bindings.insert(
        "Proof.lean".to_string(),
        LeanProofBinding {
            kernel_verified: true,
            rust_modules: vec!["pure_math".to_string()],
            theorems: vec!["unit_ok".to_string()],
        },
    );
    let mut cert = VerificationCertificate {
        native_execution_coverage_pct: 84.5,
        wasm_path_coverage_pct: 78.0,
        total_assertion_density: 0.72,
        verified_modules_density: 0.61,
        unverified_modules_density: 0.45,
        total_production_assertion_density: 0.05,
        verified_production_assertion_density: 0.14,
        test_assertion_density: 3.4,
        passed: true,
        certified_solvers: 55,
        max_interval_width: 1e-7,
        tier_counts,
        interval_bounds,
        lean4_proof_digests: digests,
        lean4_proof_bindings: bindings,
        schema_version: 2,
        git_commit_sha: "0".repeat(40),
        commit_timestamp: "1970-01-01T00:00:00Z".to_string(),
        artifact_digests: BTreeMap::new(),
        public_key: String::new(),
        signature: String::new(),
    };
    cert.sign_with_seed(&[7u8; 32]);
    cert
}

#[test]
fn test_resolve_base_dir_handles_explicit_parent_and_bare_filename() {
    assert_eq!(
        resolve_base_dir(Path::new("/a/b/cert.json"), Some(Path::new("/custom"))),
        PathBuf::from("/custom")
    );
    assert_eq!(
        resolve_base_dir(Path::new("/a/b/cert.json"), None),
        PathBuf::from("/a/b")
    );
    assert_eq!(
        resolve_base_dir(Path::new("Verification_Certificate.json"), None),
        PathBuf::from(".")
    );
}

#[test]
fn test_omitted_base_dir_verifies_and_fails_on_missing_or_tampered_artifacts() {
    let dir = fresh_verify_temp_dir("default_base_dir");
    let asset = dir.join("bundle.tar.gz");
    fs::write(&asset, b"good-bytes").unwrap();

    let mut cert = base_signed_certificate();
    cert.artifact_digests
        .insert("bundle.tar.gz".to_string(), sha256_hex(b"good-bytes"));
    cert.sign_with_seed(&[7u8; 32]);
    let pk = cert.public_key.clone();

    let cert_path = dir.join("Verification_Certificate.json");
    fs::write(&cert_path, serde_json::to_string_pretty(&cert).unwrap()).unwrap();
    let manifest = TraceabilityManifestPayload {
        report: TraceabilityReport::default(),
        certificate: Some(cert),
    };
    let manifest_path = dir.join("traceability_manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let ok = run_offline_verification(
        Some(&cert_path),
        Some(&manifest_path),
        None,
        None,
        Some(&pk),
    )
    .expect("omitted --base-dir must verify sibling artifacts");
    assert_eq!(ok.verified_checksum_files, 2);

    // Tampered artifact must fail even when --base-dir is omitted
    fs::write(&asset, b"tampered-bytes").unwrap();
    assert!(run_offline_verification(Some(&cert_path), None, None, None, Some(&pk)).is_err());
    assert!(run_offline_verification(None, Some(&manifest_path), None, None, Some(&pk)).is_err());

    // Missing artifact must fail even when --base-dir is omitted
    fs::remove_file(&asset).unwrap();
    assert!(run_offline_verification(Some(&cert_path), None, None, None, Some(&pk)).is_err());
    assert!(run_offline_verification(None, Some(&manifest_path), None, None, Some(&pk)).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_sha256sums_rejects_traversal_and_uppercase_hex() {
    let root = fresh_verify_temp_dir("sums_traversal");
    let base = root.join("bundle");
    fs::create_dir_all(&base).unwrap();
    fs::write(root.join("outside.txt"), b"outside").unwrap();
    fs::write(base.join("good.txt"), b"good").unwrap();

    let outside_digest = sha256_hex(b"outside");
    let good_digest = sha256_hex(b"good");
    let good_upper = good_digest.to_ascii_uppercase();

    for (label, line) in [
        (
            "parent_traversal",
            format!("{outside_digest}  ../outside.txt\n"),
        ),
        ("absolute_path", format!("{good_digest}  /etc/hosts\n")),
        ("backslash", format!("{good_digest}  sub\\good.txt\n")),
        ("curdir", format!("{good_digest}  ./good.txt\n")),
        ("uppercase_hex", format!("{good_upper}  good.txt\n")),
    ] {
        let sums = base.join(format!("SHA256SUMS_{label}"));
        fs::write(&sums, line).unwrap();
        let err = run_offline_verification(None, None, Some(&sums), Some(&base), None)
            .expect_err(&format!("SHA256SUMS case `{label}` must be rejected"));
        assert!(!err.is_empty());
    }

    let _ = fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn test_sha256sums_rejects_file_and_directory_symlinks() {
    use std::os::unix::fs::symlink;

    let root = fresh_verify_temp_dir("sums_symlinks");
    let base = root.join("bundle");
    let outside = root.join("outside");
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let secret = outside.join("secret.txt");
    fs::write(&secret, b"secret").unwrap();
    symlink(&secret, base.join("link.txt")).unwrap();
    symlink(&outside, base.join("linked_dir")).unwrap();

    let digest = sha256_hex(b"secret");
    for (label, rel) in [
        ("file_link", "link.txt"),
        ("dir_link", "linked_dir/secret.txt"),
    ] {
        let sums = base.join(format!("SHA256SUMS_{label}"));
        fs::write(&sums, format!("{digest}  {rel}\n")).unwrap();
        let err = run_offline_verification(None, None, Some(&sums), Some(&base), None)
            .expect_err(&format!("SHA256SUMS symlink `{label}` must be rejected"));
        assert!(
            err.contains("symlink"),
            "expected symlink rejection for `{label}`, got: {err}"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_certificate_rejects_uppercase_lean4_digest_and_invalid_bindings() {
    let dir = fresh_verify_temp_dir("lean4_bindings");
    let check_rejected = |label: &str, mut cert: VerificationCertificate| {
        cert.sign_with_seed(&[7u8; 32]);
        let pk = cert.public_key.clone();
        let path = dir.join(format!("{label}.json"));
        fs::write(&path, serde_json::to_string_pretty(&cert).unwrap()).unwrap();
        let err = run_offline_verification(Some(&path), None, None, Some(&dir), Some(&pk))
            .expect_err(&format!("certificate case `{label}` must be rejected"));
        assert!(!err.is_empty());
    };

    let mut upper_digest = base_signed_certificate();
    upper_digest
        .lean4_proof_digests
        .insert("Proof.lean".to_string(), "A".repeat(64));
    check_rejected("uppercase_lean4_digest", upper_digest);

    let mut orphan_binding = base_signed_certificate();
    orphan_binding.lean4_proof_bindings.insert(
        "Orphan.lean".to_string(),
        LeanProofBinding {
            kernel_verified: true,
            rust_modules: vec!["pure_math".to_string()],
            theorems: vec!["orphan_ok".to_string()],
        },
    );
    check_rejected("orphan_binding", orphan_binding);

    let mut unverified = base_signed_certificate();
    unverified
        .lean4_proof_bindings
        .get_mut("Proof.lean")
        .unwrap()
        .kernel_verified = false;
    check_rejected("kernel_unverified", unverified);

    let mut empty_mods = base_signed_certificate();
    empty_mods
        .lean4_proof_bindings
        .get_mut("Proof.lean")
        .unwrap()
        .rust_modules
        .clear();
    check_rejected("empty_rust_modules", empty_mods);

    let mut empty_thms = base_signed_certificate();
    empty_thms
        .lean4_proof_bindings
        .get_mut("Proof.lean")
        .unwrap()
        .theorems
        .clear();
    check_rejected("empty_theorems", empty_thms);

    let _ = fs::remove_dir_all(&dir);
}
