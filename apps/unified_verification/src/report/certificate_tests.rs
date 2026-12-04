use super::certificate::{
    format_coverage_badge, merge_certificate_driver_files, resolve_static_cert_coverage,
    verify_certificate_against_report, verify_certificate_strict_parity,
    write_certificate_and_readme, write_certificate_only,
};
use super::tests::baseline_metrics;
use super::*;
use crate::utils::test_utils::TempTestDir;
use crate::whitelist::VerifySuiteConfig;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn assert_deterministic_and_pyramid_drift_rejected(
    base: &IntegrityReport,
    cert_path: &Path,
    readme_path: &Path,
) {
    let mut density_drifted = base.clone();
    density_drifted.total_assertion_density += 0.25;
    assert!(
        verify_certificate_against_report(&density_drifted, cert_path, readme_path).is_err(),
        "Default --check must reject deterministic AST density drift"
    );

    let mut pyramid_drifted = base.clone();
    pyramid_drifted.certified_solvers += 1;
    assert!(
        verify_certificate_against_report(&pyramid_drifted, cert_path, readme_path).is_err(),
        "Default --check must reject pyramid certified_solvers drift"
    );

    let mut digest_drifted = base.clone();
    digest_drifted
        .lean4_proof_digests
        .insert("IntervalSoundness.lean".to_string(), "0".repeat(64));
    assert!(
        verify_certificate_against_report(&digest_drifted, cert_path, readme_path).is_err(),
        "Default --check must reject tampered lean4_proof_digests"
    );

    let mut binding_drifted = base.clone();
    if let Some(binding) = binding_drifted
        .lean4_proof_bindings
        .get_mut("IntervalSoundness.lean")
    {
        binding.theorems.push("tampered_theorem".to_string());
    }
    assert!(
        verify_certificate_against_report(&binding_drifted, cert_path, readme_path).is_err(),
        "Default --check must reject tampered lean4_proof_bindings"
    );
}

#[test]
fn test_certificate_check_mode_enforces_deterministic_and_pyramid_parity() {
    let dir = TempTestDir::new("cert_parity");
    let cert_path = dir.join("Verification_Certificate.json");
    let readme_path = dir.join("README.md");
    fs::write(
        &readme_path,
        "# Demo\n![Coverage](https://img.shields.io/badge/coverage-10.0%25-yellow)\n",
    )
    .unwrap();

    let empty_debt = DebtSources {
        unverified_crates: &[],
        file_length_debt: &[],
        entropy_debt: &[],
        extra_debt: &[],
    };
    let eval = evaluate_integrity_gates(
        84.5,
        50.0,
        &baseline_metrics(),
        &empty_debt,
        &VerifySuiteConfig::default(),
    );
    write_certificate_and_readme(&eval.report, &cert_path, &readme_path).unwrap();

    let cert_before = fs::read_to_string(&cert_path).unwrap();
    let readme_before = fs::read_to_string(&readme_path).unwrap();
    assert!(readme_before.contains(&format_coverage_badge(84.5)));

    let mut cov_shifted = eval.report.clone();
    cov_shifted.native_execution_coverage_pct = 93.2;
    assert!(verify_certificate_against_report(&cov_shifted, &cert_path, &readme_path).is_ok());
    assert!(
        verify_certificate_strict_parity(&eval.report, Some(85.2), 1.5, &cert_path, &readme_path)
            .is_ok()
    );
    assert!(
        verify_certificate_strict_parity(&eval.report, Some(87.0), 1.5, &cert_path, &readme_path)
            .is_err()
    );

    assert_deterministic_and_pyramid_drift_rejected(&eval.report, &cert_path, &readme_path);
    assert_eq!(fs::read_to_string(&cert_path).unwrap(), cert_before);
    assert_eq!(fs::read_to_string(&readme_path).unwrap(), readme_before);
}

#[test]
fn test_certificate_check_rejects_missing_malformed_failed_and_bad_badge() {
    let dir = TempTestDir::new("cert_schema_rejections");
    let cert_path = dir.join("Verification_Certificate.json");
    let readme_path = dir.join("README.md");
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

    assert!(verify_certificate_against_report(&eval.report, &cert_path, &readme_path).is_err());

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
            verify_certificate_against_report(&eval.report, &cert_path, &readme_path).is_err(),
            "Payload must fail schema validation: {invalid_payload}"
        );
    }

    let mut unverified_binding = eval.report.clone();
    if let Some(b) = unverified_binding
        .lean4_proof_bindings
        .get_mut("IntervalSoundness.lean")
    {
        b.kernel_verified = false;
    }
    write_certificate_and_readme(&unverified_binding, &cert_path, &readme_path).unwrap();
    assert!(
        verify_certificate_against_report(&eval.report, &cert_path, &readme_path).is_err(),
        "Certificate with kernel_verified=false must fail bounds validation"
    );

    write_certificate_and_readme(&eval.report, &cert_path, &readme_path).unwrap();
    fs::write(&readme_path, "# Demo\n![Coverage](broken_unclosed\n").unwrap();
    assert!(verify_certificate_against_report(&eval.report, &cert_path, &readme_path).is_err());
    fs::write(
        &readme_path,
        "# Demo\n![Coverage](https://img.shields.io/badge/coverage-10.0%25-yellow)\n",
    )
    .unwrap();
    assert!(verify_certificate_against_report(&eval.report, &cert_path, &readme_path).is_err());
}

#[test]
fn test_write_certificate_only_emits_15_key_schema_without_touching_tracked_files() {
    let tmp = TempTestDir::new("report_output_cert_only");
    let readme_path = tmp.join("README.md");
    let orig_readme = "# Demo\n![Coverage](https://img.shields.io/badge/coverage-10.0%25-yellow)\n";
    fs::write(&readme_path, orig_readme).unwrap();

    let metrics = baseline_metrics();
    let cfg = VerifySuiteConfig::default();
    let debt = DebtSources {
        unverified_crates: &[],
        file_length_debt: &[],
        entropy_debt: &[],
        extra_debt: &[],
    };
    let eval = evaluate_integrity_gates(92.4, 81.0, &metrics, &debt, &cfg);
    assert_eq!(eval.report.certified_solvers, 55);
    assert_eq!(eval.report.tier_counts.len(), 6);
    assert_eq!(eval.report.lean4_proof_bindings.len(), 6);
    let artifact_abs = tmp.join(PathBuf::from(
        "target/verification/Verification_Certificate.json",
    ));
    write_certificate_only(&eval.report, &artifact_abs).unwrap();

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
    assert_eq!(
        keys,
        [
            "certified_solvers",
            "interval_bounds",
            "lean4_proof_bindings",
            "lean4_proof_digests",
            "max_interval_width",
            "native_execution_coverage_pct",
            "passed",
            "test_assertion_density",
            "tier_counts",
            "total_assertion_density",
            "total_production_assertion_density",
            "unverified_modules_density",
            "verified_modules_density",
            "verified_production_assertion_density",
            "wasm_path_coverage_pct",
        ]
    );
}

#[test]
fn test_resolve_static_cert_coverage_preserves_coverage_across_git_conflict_markers() {
    let dir = TempTestDir::new("cert_conflict_coverage_recovery");
    let cert_path = dir.join("Verification_Certificate.json");
    let readme_path = dir.join("README.md");
    fs::write(
        &readme_path,
        "# Demo\n![Coverage](https://img.shields.io/badge/coverage-10.0%25-yellow)\n",
    )
    .unwrap();
    let eval = evaluate_integrity_gates(
        84.44307966417406,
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
    write_certificate_and_readme(&eval.report, &cert_path, &readme_path).unwrap();
    let ours_json = fs::read_to_string(&cert_path).unwrap();
    let theirs_json = ours_json.replace(
        "\"total_assertion_density\": 1.0,",
        "\"total_assertion_density\": 1.125,",
    );
    let conflicted = format!(
        "{{\n  \"native_execution_coverage_pct\": 84.44307966417406,\n<<<<<<< HEAD\n{}\n=======\n{}\n>>>>>>> origin/main\n",
        ours_json.lines().skip(2).collect::<Vec<_>>().join("\n"),
        theirs_json.lines().skip(2).collect::<Vec<_>>().join("\n"),
    );
    fs::write(&cert_path, &conflicted).unwrap();

    assert!(
        verify_certificate_against_report(&eval.report, &cert_path, &readme_path).is_err(),
        "--check mode must continue to fail closed on conflict-marked certificates"
    );
    let recovered = resolve_static_cert_coverage(&cert_path, &readme_path);
    assert!(
        (recovered - 84.44307966417406).abs() <= 1e-12,
        "Conflict-marked certificate must preserve recorded coverage instead of falling back to 100.0 (got {recovered})"
    );

    let diff3_cov_conflict = format!(
        "<<<<<<< HEAD\n{{\n  \"native_execution_coverage_pct\": 81.2,\n||||||| base\n{{\n  \"native_execution_coverage_pct\": 80.5,\n=======\n{{\n  \"native_execution_coverage_pct\": 84.44307966417406,\n>>>>>>> main\n{}",
        ours_json.lines().skip(2).collect::<Vec<_>>().join("\n"),
    );
    fs::write(&cert_path, diff3_cov_conflict).unwrap();
    let matched = resolve_static_cert_coverage(&cert_path, &readme_path);
    assert!(
        (matched - 84.44307966417406).abs() <= 1e-12,
        "When conflict sides carry distinct coverages, recovery must prefer the README badge side (got {matched})"
    );
    let fallback_ours = resolve_static_cert_coverage(&cert_path, &dir.join("missing_readme.md"));
    assert!((fallback_ours - 81.2).abs() <= 1e-12);
}

#[test]
fn test_gitattributes_union_merge_eliminates_docs_readme_adr_conflicts() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gitattributes = fs::read_to_string(ws_root.join(".gitattributes")).unwrap();
    assert!(
        gitattributes
            .lines()
            .any(|line| line.trim() == "docs/README.md merge=union"),
        ".gitattributes must configure `docs/README.md merge=union`"
    );

    let repo = TempTestDir::new("docs_readme_union_merge");
    let run_git = |args: &[&str]| -> bool {
        Command::new("git")
            .current_dir(&*repo)
            .args(args)
            .status()
            .is_ok_and(|s| s.success())
    };
    assert!(run_git(&["init", "-b", "main"]));
    assert!(run_git(&["config", "user.email", "test@example.com"]));
    assert!(run_git(&["config", "user.name", "Test"]));
    fs::create_dir_all(repo.join("docs")).unwrap();
    fs::write(repo.join(".gitattributes"), &gitattributes).unwrap();
    let base_doc = "## ADRs\n\n- [ADR 20261201: Base](adr/20261201-base.md)\n\n## Contributing\n";
    fs::write(repo.join("docs/README.md"), base_doc).unwrap();
    assert!(run_git(&["add", "."]) && run_git(&["commit", "-m", "base"]));

    assert!(run_git(&["checkout", "-b", "branch-a"]));
    let doc_a = base_doc.replace(
        "\n## Contributing",
        "- [ADR 20261202: Alpha](adr/20261202-alpha.md)\n\n## Contributing",
    );
    fs::write(repo.join("docs/README.md"), doc_a).unwrap();
    assert!(run_git(&["commit", "-am", "add alpha"]));

    assert!(run_git(&["checkout", "main"]));
    let doc_b = base_doc.replace(
        "\n## Contributing",
        "- [ADR 20261202: Beta](adr/20261202-beta.md)\n\n## Contributing",
    );
    fs::write(repo.join("docs/README.md"), doc_b).unwrap();
    assert!(run_git(&["commit", "-am", "add beta"]));

    assert!(
        run_git(&["merge", "--no-edit", "branch-a"]),
        "docs/README.md merge=union must auto-merge concurrent ADR index additions cleanly"
    );
    let merged = fs::read_to_string(repo.join("docs/README.md")).unwrap();
    assert!(!merged.contains("<<<<<<<"));
    assert!(merged.contains("adr/20261202-alpha.md"));
    assert!(merged.contains("adr/20261202-beta.md"));
}

#[test]
fn test_certificate_three_way_merge_driver_and_gitattribute_binding() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gitattributes = fs::read_to_string(ws_root.join(".gitattributes")).unwrap();
    assert!(
        gitattributes
            .lines()
            .any(|line| line.trim() == "Verification_Certificate.json merge=verification-cert"),
        ".gitattributes must bind Verification_Certificate.json to merge=verification-cert"
    );
    let attr_out = Command::new("git")
        .current_dir(&ws_root)
        .args(["check-attr", "merge", "Verification_Certificate.json"])
        .output()
        .expect("git check-attr must succeed");
    assert!(attr_out.status.success());
    assert!(
        String::from_utf8_lossy(&attr_out.stdout).contains("merge: verification-cert"),
        "Expected verification-cert driver attribute, got: {}",
        String::from_utf8_lossy(&attr_out.stdout)
    );

    let dir = TempTestDir::new("cert_three_way_merge_driver");
    let base_path = dir.join("base.json");
    let ours_path = dir.join("ours.json");
    let theirs_path = dir.join("theirs.json");
    let readme_path = dir.join("README.md");
    let debt = DebtSources {
        unverified_crates: &[],
        file_length_debt: &[],
        entropy_debt: &[],
        extra_debt: &[],
    };
    let base_eval = evaluate_integrity_gates(
        82.0,
        75.0,
        &baseline_metrics(),
        &debt,
        &VerifySuiteConfig::default(),
    );
    let mut ours_report = base_eval.report.clone();
    ours_report.total_assertion_density = 1.15;
    let mut theirs_report = base_eval.report.clone();
    theirs_report.native_execution_coverage_pct = 84.5;
    theirs_report.total_assertion_density = 1.25;

    write_certificate_only(&base_eval.report, &base_path).unwrap();
    write_certificate_only(&ours_report, &ours_path).unwrap();
    write_certificate_and_readme(&theirs_report, &theirs_path, &readme_path).unwrap();

    merge_certificate_driver_files(&base_path, &ours_path, &theirs_path, &readme_path).unwrap();
    let merged: IntegrityReport =
        serde_json::from_str(&fs::read_to_string(&ours_path).unwrap()).unwrap();
    assert!((merged.native_execution_coverage_pct - 84.5).abs() <= 1e-12);
    assert!(merged.passed);

    // Malformed side must fail closed instead of silently writing corrupt JSON.
    fs::write(&theirs_path, "{broken-json").unwrap();
    assert!(
        merge_certificate_driver_files(&base_path, &ours_path, &theirs_path, &readme_path).is_err()
    );
}
