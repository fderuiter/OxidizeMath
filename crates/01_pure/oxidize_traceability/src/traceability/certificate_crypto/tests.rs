use super::*;
use std::collections::BTreeMap;

fn sample_signed_cert() -> VerificationCertificate {
    let mut artifact_digests = BTreeMap::new();
    artifact_digests.insert(
        "verification_trust.json".to_string(),
        sha256_hex(b"{\"trust\":true}"),
    );
    let mut cert = VerificationCertificate {
        native_execution_coverage_pct: 82.5,
        wasm_path_coverage_pct: 75.0,
        total_assertion_density: 0.72,
        verified_modules_density: 0.65,
        unverified_modules_density: 0.80,
        total_production_assertion_density: 0.05,
        verified_production_assertion_density: 0.14,
        test_assertion_density: 3.10,
        passed: true,
        certified_solvers: 55,
        max_interval_width: 1e-14,
        tier_counts: BTreeMap::new(),
        interval_bounds: BTreeMap::new(),
        lean4_proof_digests: BTreeMap::new(),
        lean4_proof_bindings: BTreeMap::new(),
        schema_version: CERTIFICATE_SCHEMA_VERSION,
        git_commit_sha: "0123456789abcdef0123456789abcdef01234567".to_string(),
        commit_timestamp: "2026-12-09T12:00:00Z".to_string(),
        artifact_digests,
        public_key: String::new(),
        signature: String::new(),
    };
    let seed = derive_deterministic_signing_seed(&cert.git_commit_sha);
    sign_certificate_with_seed(&mut cert, &seed);
    cert
}

#[test]
fn signed_certificate_verifies_and_rejects_tampering() {
    let cert = sample_signed_cert();
    assert!(is_lowercase_hex_len(PINNED_RELEASE_PUBLIC_KEY_HEX, 64));
    assert!(verify_certificate_signature(&cert, None).is_ok());
    assert!(
        cert.verify_signature_with_key(Some(&cert.public_key))
            .is_ok()
    );

    // Commit-derived local signing key must NEVER pass pinned release verification
    assert_eq!(
        cert.verify_signature(),
        Err(CertificateVerificationError::PublicKeyMismatch)
    );
    assert!(!cert.is_cryptographically_verified());

    // Tamper with metric
    let mut tampered_metric = cert.clone();
    tampered_metric.native_execution_coverage_pct = 99.9;
    assert_eq!(
        verify_certificate_signature(&tampered_metric, None),
        Err(CertificateVerificationError::SignatureMismatch)
    );
    assert!(!tampered_metric.is_cryptographically_verified());

    // Tamper with artifact digest
    let mut tampered_digest = cert.clone();
    tampered_digest.artifact_digests.insert(
        "verification_trust.json".to_string(),
        sha256_hex(b"altered"),
    );
    assert_eq!(
        verify_certificate_signature(&tampered_digest, None),
        Err(CertificateVerificationError::SignatureMismatch)
    );

    // Unsigned certificate fails closed
    let mut unsigned = cert.clone();
    unsigned.signature.clear();
    assert_eq!(
        verify_certificate_signature(&unsigned, None),
        Err(CertificateVerificationError::InvalidSignatureEncoding)
    );

    // Wrong pinned public key fails closed
    let other_pk = "f".repeat(64);
    assert_eq!(
        verify_certificate_signature(&cert, Some(&other_pk)),
        Err(CertificateVerificationError::PublicKeyMismatch)
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn fresh_temp_dir(label: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "oxidize_traceability_cert_test_{}_{}_{}",
        std::process::id(),
        seq,
        label
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn verify_artifact_digests_accepts_nested_files_and_empty_map() {
    let dir = fresh_temp_dir("nested");
    let nested_dir = dir.join("nested").join("sub");
    std::fs::create_dir_all(&nested_dir).unwrap();
    let payload = b"nested-artifact-bytes";
    std::fs::write(nested_dir.join("bundle.bin"), payload).unwrap();

    let mut cert = sample_signed_cert();
    cert.artifact_digests.clear();
    assert!(verify_certificate_artifact_digests(&cert, &dir).is_ok());

    cert.artifact_digests
        .insert("nested/sub/bundle.bin".to_string(), sha256_hex(payload));
    assert!(verify_certificate_artifact_digests(&cert, &dir).is_ok());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn verify_artifact_digests_rejects_traversal_and_unsafe_paths() {
    let dir = fresh_temp_dir("traversal");
    std::fs::create_dir_all(dir.join("subdir")).unwrap();
    std::fs::write(dir.join("subdir").join("ok.txt"), b"ok").unwrap();

    for bad_path in [
        "",
        "/etc/hosts",
        "../outside.txt",
        "subdir/../ok.txt",
        "./subdir/ok.txt",
        "subdir\\ok.txt",
        "subdir/bad\0name",
        "subdir/",
        "subdir",
    ] {
        let mut cert = sample_signed_cert();
        cert.artifact_digests.clear();
        cert.artifact_digests
            .insert(bad_path.to_string(), sha256_hex(b"ok"));
        let err = verify_certificate_artifact_digests(&cert, &dir)
            .expect_err(&format!("unsafe path `{bad_path}` must be rejected"));
        assert!(!err.is_empty());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn verify_artifact_digests_rejects_file_and_directory_symlinks() {
    use std::os::unix::fs::symlink;

    let root = fresh_temp_dir("symlinks");
    let base = root.join("base");
    let outside = root.join("outside");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    let outside_file = outside.join("secret.txt");
    let inside_file = base.join("real.txt");
    std::fs::write(&outside_file, b"secret").unwrap();
    std::fs::write(&inside_file, b"real").unwrap();

    symlink(&outside_file, base.join("escape_file.txt")).unwrap();
    symlink(&inside_file, base.join("local_link.txt")).unwrap();
    symlink(&outside, base.join("linked_dir")).unwrap();

    for (rel, bytes) in [
        ("escape_file.txt", b"secret".as_slice()),
        ("local_link.txt", b"real".as_slice()),
        ("linked_dir/secret.txt", b"secret".as_slice()),
    ] {
        let mut cert = sample_signed_cert();
        cert.artifact_digests.clear();
        cert.artifact_digests
            .insert(rel.to_string(), sha256_hex(bytes));
        let errs = verify_certificate_artifact_digests(&cert, &base)
            .expect_err(&format!("symlink path `{rel}` must be rejected"));
        assert!(
            errs.iter().any(|e| e.contains("symlink")),
            "expected symlink error for `{rel}`, got {errs:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}
