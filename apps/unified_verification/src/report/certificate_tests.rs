#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
use super::certificate::{
    validate_certificate_file_against_trust, validate_certificate_file_against_trust_with_mode,
};
use super::certificate::{write_certificate_only, write_certificate_only_with_mode};
#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
use super::tests::baseline_metrics;
#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
use super::trust::{VerificationTrustManifest, verify_pyramid_against_trust, write_trust_manifest};
use super::trust::{load_trust_manifest, verify_static_workspace_against_trust};
use super::*;
use crate::utils::test_utils::TempTestDir;
#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
use crate::whitelist::VerifySuiteConfig;
use std::fs;
use std::path::Path;
#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
use std::path::PathBuf;

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
fn live_trust_manifest() -> VerificationTrustManifest {
    let pyramid = crate::pyramid_cli::cached_pyramid_telemetry().expect("live pyramid");
    VerificationTrustManifest::from_pyramid(&pyramid)
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
fn assert_tampered_trust_rejected(cert_path: &Path, loaded_trust: &VerificationTrustManifest) {
    let mut tampered_digest = loaded_trust.clone();
    tampered_digest
        .lean4_proof_digests
        .insert("IntervalSoundness.lean".to_string(), "0".repeat(64));
    assert!(
        validate_certificate_file_against_trust_with_mode(cert_path, &tampered_digest, true)
            .is_err(),
        "Lean 4 proof digest drift must fail closed"
    );

    let mut tampered_binding = loaded_trust.clone();
    if let Some(b) = tampered_binding
        .lean4_proof_bindings
        .get_mut("IntervalSoundness.lean")
    {
        b.theorems.push("tampered_theorem".to_string());
    }
    assert!(
        validate_certificate_file_against_trust_with_mode(cert_path, &tampered_binding, true)
            .is_err(),
        "Lean 4 proof binding drift must fail closed"
    );

    let mut tampered_interval = loaded_trust.clone();
    if let Some(bounds) = tampered_interval.interval_bounds.values_mut().next() {
        bounds[1] += 1e-6;
    }
    let pyramid = crate::pyramid_cli::cached_pyramid_telemetry().unwrap();
    assert!(
        verify_pyramid_against_trust(&pyramid, &tampered_interval).is_err(),
        "Interval enclosure drift must fail closed"
    );
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
#[test]
fn test_declarative_trust_allows_volatile_density_changes_above_floors_and_blocks_trust_drift() {
    let dir = TempTestDir::new("declarative_trust_parity");
    let cert_path = dir.join("target/verification/Verification_Certificate.json");
    let trust_path = dir.join("verification_trust.json");
    let trust = live_trust_manifest();
    write_trust_manifest(&trust, &trust_path).unwrap();
    let loaded_trust = load_trust_manifest(&trust_path).expect("valid trust manifest");
    assert_eq!(loaded_trust.lean4_proof_digests, trust.lean4_proof_digests);
    assert_eq!(
        loaded_trust.lean4_proof_bindings,
        trust.lean4_proof_bindings
    );
    let live_pyramid = crate::pyramid_cli::cached_pyramid_telemetry().unwrap();
    assert!(verify_pyramid_against_trust(&live_pyramid, &loaded_trust).is_ok());

    let empty_debt = DebtSources {
        unverified_crates: &[],
        file_length_debt: &[],
        entropy_debt: &[],
        extra_debt: &[],
    };
    let cfg = VerifySuiteConfig::default();
    let base_eval = evaluate_integrity_gates(84.5, 75.0, &baseline_metrics(), &empty_debt, &cfg);
    assert!(base_eval.report.passed);

    let mut shifted = baseline_metrics();
    shifted.total_funcs += 4.0;
    shifted.total_asserts += 9.0;
    shifted.verified_funcs += 4.0;
    shifted.verified_asserts += 9.0;
    shifted.prod_funcs += 4.0;
    shifted.prod_asserts += 9.0;
    shifted.verified_prod_funcs += 4.0;
    shifted.verified_prod_asserts += 9.0;
    let shifted_eval = evaluate_integrity_gates(91.2, 80.0, &shifted, &empty_debt, &cfg);
    assert!(shifted_eval.report.passed);
    write_certificate_only_with_mode(&shifted_eval.report, &cert_path, true).unwrap();
    assert!(
        validate_certificate_file_against_trust(&cert_path, &loaded_trust).is_err(),
        "local-dev certificate must fail pinned release trust check"
    );
    assert!(
        validate_certificate_file_against_trust_with_mode(&cert_path, &loaded_trust, true).is_ok()
    );
    assert_tampered_trust_rejected(&cert_path, &loaded_trust);
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
#[test]
fn test_trust_manifest_rejects_volatile_fields_and_certificate_schema_errors() {
    let dir = TempTestDir::new("cert_and_trust_schema_rejections");
    let cert_path = dir.join("Verification_Certificate.json");
    let trust_path = dir.join("verification_trust.json");
    let trust = live_trust_manifest();

    // Missing trust manifest fails closed
    assert!(load_trust_manifest(&trust_path).is_err());

    // Injecting volatile telemetry into verification_trust.json is rejected by deny_unknown_fields
    let mut trust_json: serde_json::Value = serde_json::to_value(&trust).unwrap();
    trust_json.as_object_mut().unwrap().insert(
        "total_assertion_density".to_string(),
        serde_json::json!(1.25),
    );
    fs::write(
        &trust_path,
        serde_json::to_string_pretty(&trust_json).unwrap(),
    )
    .unwrap();
    assert!(
        load_trust_manifest(&trust_path).is_err(),
        "verification_trust.json must reject volatile density/coverage fields"
    );

    write_trust_manifest(&trust, &trust_path).unwrap();
    assert!(validate_certificate_file_against_trust(&cert_path, &trust).is_err());

    for invalid_payload in [
        "not-json",
        "[84.5, 75.0, 1.0, 1.0, 1.0, 0.5, 0.5, 1.75, true]",
        r#"{"native_execution_coverage_pct":84.5,"passed":true}"#,
        r#"{"native_execution_coverage_pct":84.5,"wasm_path_coverage_pct":75.0,"total_assertion_density":1.0,"verified_modules_density":1.0,"unverified_modules_density":1.0,"total_production_assertion_density":0.5,"verified_production_assertion_density":0.5,"test_assertion_density":1.75,"passed":false}"#,
        r#"{"native_execution_coverage_pct":105.0,"wasm_path_coverage_pct":75.0,"total_assertion_density":1.0,"verified_modules_density":1.0,"unverified_modules_density":1.0,"total_production_assertion_density":0.5,"verified_production_assertion_density":0.5,"test_assertion_density":1.75,"passed":true}"#,
        r#"{"native_execution_coverage_pct":84.5,"wasm_path_coverage_pct":75.0,"total_assertion_density":-0.1,"verified_modules_density":1.0,"unverified_modules_density":1.0,"total_production_assertion_density":0.5,"verified_production_assertion_density":0.5,"test_assertion_density":1.75,"passed":true}"#,
        r#"{"native_execution_coverage_pct":84.5,"wasm_path_coverage_pct":75.0,"total_assertion_density":1.0,"verified_modules_density":1.0,"unverified_modules_density":1.0,"total_production_assertion_density":0.5,"verified_production_assertion_density":0.5,"test_assertion_density":1.75,"passed":true,"extra":1}"#,
    ] {
        fs::write(&cert_path, invalid_payload).unwrap();
        assert!(
            validate_certificate_file_against_trust(&cert_path, &trust).is_err(),
            "Payload must fail 15-key schema validation: {invalid_payload}"
        );
    }

    let eval = evaluate_integrity_gates(
        84.5,
        75.0,
        &baseline_metrics(),
        &DebtSources {
            unverified_crates: &[],
            file_length_debt: &[],
            entropy_debt: &[],
            extra_debt: &[],
        },
        &VerifySuiteConfig::default(),
    );
    let mut unverified_binding = eval.report;
    if let Some(b) = unverified_binding
        .lean4_proof_bindings
        .get_mut("IntervalSoundness.lean")
    {
        b.kernel_verified = false;
    }
    write_certificate_only_with_mode(&unverified_binding, &cert_path, true).unwrap();
    assert!(
        validate_certificate_file_against_trust_with_mode(&cert_path, &trust, true).is_err(),
        "Certificate with kernel_verified=false must fail bounds validation"
    );
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
#[test]
fn test_write_certificate_only_emits_15_key_schema_without_touching_tracked_files() {
    let tmp = TempTestDir::new("report_output_cert_only");
    let readme_path = tmp.join("README.md");
    let orig_readme = "# Demo\n![CI](https://img.shields.io/badge/CI-verified-brightgreen)\n";
    fs::write(&readme_path, orig_readme).unwrap();

    let eval = evaluate_integrity_gates(
        92.4,
        81.0,
        &baseline_metrics(),
        &DebtSources {
            unverified_crates: &[],
            file_length_debt: &[],
            entropy_debt: &[],
            extra_debt: &[],
        },
        &VerifySuiteConfig::default(),
    );
    assert_eq!(
        eval.report.verified_solver_count,
        oxidize_traceability::traceability::CERTIFIED_SOLVER_COUNT
    );
    assert_eq!(eval.report.tier_counts.len(), 6);
    assert_eq!(eval.report.lean4_proof_bindings.len(), 6);
    let artifact_abs = tmp.join(PathBuf::from(
        "target/verification/Verification_Certificate.json",
    ));
    write_certificate_only_with_mode(&eval.report, &artifact_abs, true).unwrap();

    assert!(artifact_abs.is_file() && !tmp.join("Verification_Certificate.json").exists());
    assert_eq!(fs::read_to_string(&readme_path).unwrap(), orig_readme);

    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&artifact_abs).unwrap()).unwrap();
    let mut keys: Vec<&str> = parsed
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    let mut expected: Vec<&str> = super::certificate::REQUIRED_CERT_KEYS.to_vec();
    expected.sort_unstable();
    assert_eq!(keys, expected);
}

fn sample_cli_report() -> IntegrityReport {
    let mut tier_counts = BTreeMap::new();
    for tier in oxidize_traceability::traceability::CANONICAL_PYRAMID_TIERS {
        tier_counts.insert(tier.to_string(), 6);
    }
    let mut interval_bounds = BTreeMap::new();
    interval_bounds.insert("demo".to_string(), [1.0, 1.0 + 1e-14]);
    let mut lean4_proof_digests = BTreeMap::new();
    let mut lean4_proof_bindings = BTreeMap::new();
    for idx in 0..6 {
        let name = format!("Proof{idx}.lean");
        lean4_proof_digests.insert(name.clone(), format!("{:064x}", idx + 1));
        lean4_proof_bindings.insert(
            name,
            oxidize_traceability::traceability::LeanProofBinding {
                kernel_verified: true,
                rust_modules: vec!["pure_math".to_string()],
                theorems: vec!["thm_ok".to_string()],
            },
        );
    }
    IntegrityReport {
        native_execution_coverage_pct: 84.0,
        wasm_path_coverage_pct: 78.0,
        total_assertion_density: 0.70,
        verified_modules_density: 0.65,
        unverified_modules_density: 0.72,
        total_production_assertion_density: 0.05,
        verified_production_assertion_density: 0.14,
        test_assertion_density: 3.1,
        passed: true,
        verified_solver_count: oxidize_traceability::traceability::CERTIFIED_SOLVER_COUNT,
        max_interval_width: 1e-14,
        tier_counts,
        interval_bounds,
        lean4_proof_digests,
        lean4_proof_bindings,
        schema_version: oxidize_traceability::traceability::CERTIFICATE_SCHEMA_VERSION,
        git_commit_sha: String::new(),
        commit_timestamp: String::new(),
        artifact_digests: BTreeMap::new(),
        public_key: String::new(),
        signature: String::new(),
    }
}

fn seed_release_artifacts_dir(artifacts_dir: &Path) {
    fs::create_dir_all(artifacts_dir).unwrap();
    for (name, body) in [
        ("sample.html", b"<!DOCTYPE html><p>ok</p>".as_slice()),
        ("oxidize.deb", b"deb-pkg"),
        ("oxidize.dmg", b"dmg-pkg"),
        ("oxidize.msi", b"msi-pkg"),
        ("oxidize-cli.zip", b"zip-pkg"),
        ("oxidizemath.whl", b"whl-pkg"),
        ("papers-bundle.tar.gz", b"gz-pkg"),
        ("oxidize.wasm", b"wasm-bin"),
        ("traceability_manifest.json", b"{\"self\":true}"),
    ] {
        fs::write(artifacts_dir.join(name), body).unwrap();
    }
}

fn assert_expected_release_digests(signed_report: &IntegrityReport) {
    for expected_file in [
        "sample.html",
        "oxidize.deb",
        "oxidize.dmg",
        "oxidize.msi",
        "oxidize-cli.zip",
        "oxidizemath.whl",
        "papers-bundle.tar.gz",
        "oxidize.wasm",
    ] {
        assert!(
            signed_report.artifact_digests.contains_key(expected_file),
            "missing artifact digest for {expected_file}"
        );
    }
    assert!(
        !signed_report
            .artifact_digests
            .contains_key("traceability_manifest.json")
    );
}

#[test]
fn test_sign_and_verify_certificate_cli_roundtrip_and_tamper_rejection() {
    let dir = TempTestDir::new("ed25519_cert_cli");
    let artifacts_dir = dir.join("artifacts");
    seed_release_artifacts_dir(&artifacts_dir);

    let in_cert = dir.join("in_cert.json");
    let out_cert = dir.join("out_cert.json");
    assert!(write_certificate_only(&sample_cli_report(), &in_cert).is_err());
    write_certificate_only_with_mode(&sample_cli_report(), &in_cert, true).unwrap();

    let strict_sign = vec![
        "--cert".to_string(),
        in_cert.to_string_lossy().to_string(),
        "--out".to_string(),
        out_cert.to_string_lossy().to_string(),
        "--artifacts-dir".to_string(),
        artifacts_dir.to_string_lossy().to_string(),
    ];
    assert!(!signing::sign_certificate_cli(&strict_sign));

    let mut local_sign = strict_sign.clone();
    local_sign.push("--allow-local-dev".to_string());
    assert!(signing::sign_certificate_cli(&local_sign));

    let signed_report: IntegrityReport =
        serde_json::from_str(&fs::read_to_string(&out_cert).unwrap()).unwrap();
    assert_expected_release_digests(&signed_report);

    let pinned_verify = vec![
        "--cert".to_string(),
        out_cert.to_string_lossy().to_string(),
        "--artifacts-dir".to_string(),
        artifacts_dir.to_string_lossy().to_string(),
    ];
    assert!(!signing::verify_certificate_cli(&pinned_verify));

    let mut key_verify = pinned_verify.clone();
    key_verify.extend(["--public-key".to_string(), signed_report.public_key.clone()]);
    assert!(signing::verify_certificate_cli(&key_verify));

    let mut wrong_key_verify = pinned_verify.clone();
    wrong_key_verify.extend(["--public-key".to_string(), "f".repeat(64)]);
    assert!(!signing::verify_certificate_cli(&wrong_key_verify));

    fs::write(artifacts_dir.join("sample.html"), b"TAMPERED").unwrap();
    assert!(!signing::verify_certificate_cli(&key_verify));
    fs::write(
        artifacts_dir.join("sample.html"),
        b"<!DOCTYPE html><p>ok</p>",
    )
    .unwrap();
    let tampered = fs::read_to_string(&out_cert)
        .unwrap()
        .replace("84.0", "99.9");
    fs::write(&out_cert, tampered).unwrap();
    assert!(!signing::verify_certificate_cli(&key_verify));
}

#[test]
fn test_static_workspace_trust_check_detects_proof_digest_and_binding_drift() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let trust = load_trust_manifest(&ws_root.join("verification_trust.json")).unwrap();
    let (ok_clean, err_digest, err_binding) = crate::with_workspace_ast_cache(move |cache| {
        let ok = verify_static_workspace_against_trust(&ws_root, &trust, cache).is_ok();

        let mut drifted_digest = trust.clone();
        drifted_digest
            .lean4_proof_digests
            .insert("IntervalSoundness.lean".to_string(), "f".repeat(64));
        let bad_digest =
            verify_static_workspace_against_trust(&ws_root, &drifted_digest, cache).is_err();

        let mut drifted_binding = trust;
        drifted_binding
            .lean4_proof_bindings
            .get_mut("IntervalSoundness.lean")
            .unwrap()
            .rust_modules
            .push("nonexistent_module".to_string());
        let bad_binding =
            verify_static_workspace_against_trust(&ws_root, &drifted_binding, cache).is_err();
        (ok, bad_digest, bad_binding)
    });
    assert!(ok_clean);
    assert!(err_digest);
    assert!(err_binding);
}

#[test]
fn test_check_certificate_rejects_emission_flags_and_writes_no_file() {
    let ctx = crate::WorkspaceContext::from_root(crate::manifest_cache::workspace_root_dir());
    let tmp = TempTestDir::new("check_cert_readonly");
    let cert_out = tmp.join("no_cert.json");
    let out_str = cert_out.to_string_lossy().into_owned();
    for args in [
        vec!["uv", "check-certificate", "--output-cert", &out_str],
        vec!["uv", "check-certificate", "--write"],
        vec!["uv", "verify-pyramid", "--write-certificate"],
    ] {
        let argv: Vec<String> = args.into_iter().map(String::from).collect();
        assert!(
            !crate::dispatch_cli_in_workspace(&ctx, &argv),
            "CLI must reject {argv:?}"
        );
    }
    assert!(!cert_out.exists(), "check-certificate must write no file");
}
