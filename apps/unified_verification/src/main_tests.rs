use super::*;
use crate::report::ReportMode;
use crate::report::certificate::CheckCertificateOptions;
#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
use crate::report::trust::{VerificationTrustManifest, write_trust_manifest};
#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
use crate::utils::test_utils::TempTestDir;
#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
use std::fs;
#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
use std::path::Path;
use std::path::PathBuf;

fn parse(args: &[&str]) -> Result<VerifySuiteOptions, String> {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    parse_verify_suite_args(&owned)
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
fn sample_cov_json(count: u64, covered: u64) -> serde_json::Value {
    serde_json::json!({
        "data": [{
            "files": [{
                "summary": {
                    "lines": {
                        "count": count,
                        "covered": covered
                    }
                }
            }]
        }]
    })
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
fn seed_temp_verify_suite_workspace(dir: &TempTestDir) {
    fs::create_dir_all(dir.join("crates/demo/src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/demo\"]\n",
    )
    .unwrap();
    fs::write(
        dir.join("crates/demo/Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        dir.join("crates/demo/src/lib.rs"),
        concat!(
            "#[verified_engine::verified]\n",
            "pub fn step(x: f64) -> f64 { assert!(x.is_finite()); x }\n",
            "theory_verification! { module = \"demo\", test = { assert_eq!(step(1.0), 1.0); } }\n",
        ),
    )
    .unwrap();
    fs::write(
        dir.join("verification_whitelist.toml"),
        concat!(
            "[verify_suite]\n",
            "min_verified_assertion_density = 0.40\n",
            "min_total_production_density = 0.20\n",
            "min_verified_production_density = 0.20\n",
        ),
    )
    .unwrap();
    fs::write(dir.join("README.md"), "# Demo\n").unwrap();
    let pyramid = crate::pyramid_cli::cached_pyramid_telemetry().expect("cached pyramid");
    let trust = VerificationTrustManifest::from_pyramid(&pyramid);
    write_trust_manifest(&trust, &dir.join("verification_trust.json")).unwrap();
}

#[test]
fn verify_suite_defaults_to_read_only_check_and_validates_flags() {
    assert_eq!(
        parse(&[]).unwrap(),
        VerifySuiteOptions {
            mode: ReportMode::Check,
            auto_fix: false,
            coverage_only: false,
            output_cert: None,
            update_trust: false,
            allow_local_dev: false,
        }
    );
    assert_eq!(
        parse(&["--check", "--coverage-only"]).unwrap(),
        VerifySuiteOptions {
            mode: ReportMode::Check,
            auto_fix: false,
            coverage_only: true,
            output_cert: None,
            update_trust: false,
            allow_local_dev: false,
        }
    );
    assert_eq!(
        parse(&[
            "--coverage-only",
            "--output-cert",
            "target/verification/Verification_Certificate.json",
        ])
        .unwrap(),
        VerifySuiteOptions {
            mode: ReportMode::Check,
            auto_fix: false,
            coverage_only: true,
            output_cert: Some(PathBuf::from(
                "target/verification/Verification_Certificate.json"
            )),
            update_trust: false,
            allow_local_dev: false,
        }
    );
    assert_eq!(
        parse(&[
            "--write",
            "--auto-fix",
            "--coverage-only",
            "--update-trust",
            "--allow-local-dev",
            "--output-cert=target/cert.json",
        ])
        .unwrap(),
        VerifySuiteOptions {
            mode: ReportMode::Write,
            auto_fix: true,
            coverage_only: true,
            output_cert: Some(PathBuf::from("target/cert.json")),
            update_trust: true,
            allow_local_dev: true,
        }
    );
}

#[test]
fn verify_suite_and_check_certificate_reject_invalid_flag_combinations() {
    assert!(parse(&["--check", "--write"]).is_err());
    assert!(parse(&["--auto-fix"]).is_err());
    assert!(parse(&["--check", "--auto-fix"]).is_err());
    assert!(parse(&["--coverage-only", "--auto-fix"]).is_err());
    assert!(parse(&["--output-cert"]).is_err());
    assert!(parse(&["--output-cert="]).is_err());
    assert!(parse(&["--invalid-flag"]).is_err());
    assert_eq!(
        parse_check_certificate_opts(&[]),
        Ok(CheckCertificateOptions::default())
    );
    assert_eq!(
        parse_check_certificate_opts(&[
            "--check".to_string(),
            "--output-cert=target/verification/Verification_Certificate.json".to_string()
        ]),
        Ok(CheckCertificateOptions {
            mode: ReportMode::Check,
            output_cert: Some(PathBuf::from(
                "target/verification/Verification_Certificate.json"
            )),
            update_trust: false,
            ..CheckCertificateOptions::default()
        })
    );
    assert_eq!(
        parse_check_certificate_opts(&["--write".to_string(), "--update-trust".to_string()]),
        Ok(CheckCertificateOptions {
            mode: ReportMode::Write,
            output_cert: None,
            update_trust: true,
            ..CheckCertificateOptions::default()
        })
    );
    assert_eq!(
        parse_check_certificate_opts(&["--write-trust".to_string()]),
        Ok(CheckCertificateOptions {
            mode: ReportMode::Check,
            output_cert: None,
            update_trust: true,
            ..CheckCertificateOptions::default()
        })
    );
    assert!(parse(&["--write-trust"]).unwrap().update_trust);
    assert!(parse_check_certificate_opts(&["--write".to_string(), "--check".to_string()]).is_err());
    assert!(parse_check_certificate_opts(&["--bad".to_string()]).is_err());
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
#[test]
fn test_verify_suite_coverage_only_skips_static_gates_and_enforces_thresholds() {
    let temp = TempTestDir::new("verify_suite_cov_only");
    seed_temp_verify_suite_workspace(&temp);

    let members = vec!["crates/demo".to_string()];
    let mut static_calls = 0usize;

    let write_cov = parse(&["--write", "--coverage-only", "--allow-local-dev"]).unwrap();
    let mut write_cache = oxidize_traceability::traceability::AstCache::new();
    let seeded = run_verify_suite_in_dir_with(
        &temp,
        write_cov,
        &members,
        &mut write_cache,
        |_, _, _| {
            static_calls += 1;
            Vec::new()
        },
        |mode| {
            assert_eq!(mode, ReportMode::Write);
            Ok(sample_cov_json(1000, 500))
        },
    )
    .expect("coverage JSON should evaluate cleanly");
    assert!(seeded && static_calls == 0);
    assert_eq!(write_cache.parse_calls(), 1);
    assert!(
        temp.join("target/verification/Verification_Certificate.json")
            .is_file()
            && !temp.join("Verification_Certificate.json").exists(),
        "--write must emit target/verification/Verification_Certificate.json without creating root Verification_Certificate.json"
    );

    assert!(
        !run_cov_only_suite(&temp, &["--coverage-only"], &members, 499),
        "49.9% coverage must fail 50.0%"
    );

    let out_artifact = "target/verification/custom_cert.json";
    assert!(run_cov_only_suite(
        &temp,
        &[
            "--coverage-only",
            "--check",
            "--allow-local-dev",
            "--output-cert",
            out_artifact
        ],
        &members,
        920
    ));
    assert!(temp.join(out_artifact).is_file());
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
fn run_cov_only_suite(ws_root: &Path, args: &[&str], members: &[String], covered: u64) -> bool {
    run_verify_suite_in_dir_with(
        ws_root,
        parse(args).unwrap(),
        members,
        &mut oxidize_traceability::traceability::AstCache::new(),
        |_, _, _| Vec::new(),
        |_| Ok(sample_cov_json(1000, covered)),
    )
    .unwrap()
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
#[test]
fn test_verify_suite_allows_density_increases_without_refresh_and_blocks_floor_or_trust_failures() {
    let temp = TempTestDir::new("verify_suite_ratchet_check");
    seed_temp_verify_suite_workspace(&temp);

    let members = vec!["crates/demo".to_string()];
    let trust_before = fs::read_to_string(temp.join("verification_trust.json")).unwrap();
    let readme_before = fs::read_to_string(temp.join("README.md")).unwrap();

    let wl = "[verify_suite]\nmin_native_execution_coverage_pct = 80.0\nmin_total_assertion_density = 0.80\nmin_verified_assertion_density = 0.40\nmin_total_production_density = 0.20\nmin_verified_production_density = 0.20\nmin_test_assertion_density = 0.80\n";
    fs::write(temp.join("verification_whitelist.toml"), wl).unwrap();

    let out_cert = "target/verification/Verification_Certificate.json";
    let check_out = [
        "--coverage-only",
        "--check",
        "--allow-local-dev",
        "--output-cert",
        out_cert,
    ];
    assert!(run_cov_only_suite(&temp, &check_out, &members, 910));
    assert_eq!(
        fs::read_to_string(temp.join("verification_trust.json")).unwrap(),
        trust_before
    );
    assert_eq!(
        fs::read_to_string(temp.join("README.md")).unwrap(),
        readme_before
    );
    assert!(!temp.join("Verification_Certificate.json").exists());
    let live_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(temp.join(out_cert)).unwrap()).unwrap();
    assert_eq!(live_val.as_object().unwrap().len(), 21);
    assert_eq!(live_val["native_execution_coverage_pct"], 91.0);

    // Adding Rust assertions/functions increases AST assertion density -> MUST PASS --check without refreshing any tracked file!
    let richer_rs = "#[verified_engine::verified]\npub fn step(x: f64) -> f64 { assert!(x.is_finite()); assert!(x >= 0.0); x }\ntheory_verification! { module = \"demo\", test = { assert_eq!(step(1.0), 1.0); assert_eq!(step(2.0), 2.0); } }\n";
    fs::write(temp.join("crates/demo/src/lib.rs"), richer_rs).unwrap();
    assert!(
        run_cov_only_suite(&temp, &["--coverage-only", "--check"], &members, 910),
        "Increasing AST assertion density above floors must not require refreshing tracked files"
    );

    // Violating coverage or assertion density floor MUST fail closed
    let check_only = ["--coverage-only", "--check"];
    assert!(!run_cov_only_suite(&temp, &check_only, &members, 790));
    fs::write(
        temp.join("verification_whitelist.toml"),
        "[verify_suite]\nmin_native_execution_coverage_pct = 80.0\nmin_total_assertion_density = 5.00\n",
    )
    .unwrap();
    assert!(!run_cov_only_suite(&temp, &check_only, &members, 910));

    // Corrupting or deleting verification_trust.json MUST fail closed
    fs::write(temp.join("verification_whitelist.toml"), wl).unwrap();
    fs::write(temp.join("verification_trust.json"), "{malformed-json").unwrap();
    assert!(!run_cov_only_suite(&temp, &check_only, &members, 910));
    fs::remove_file(temp.join("verification_trust.json")).unwrap();
    assert!(!run_cov_only_suite(&temp, &check_only, &members, 910));
}

#[cfg(any(target_arch = "wasm32", feature = "scientific"))]
#[test]
fn test_verify_suite_shares_ast_cache_and_propagates_coverage_errors() {
    let temp = TempTestDir::new("verify_suite_shared_ast");
    seed_temp_verify_suite_workspace(&temp);

    let members = vec!["crates/demo".to_string()];
    let mut static_calls = 0usize;
    let mut shared_cache = oxidize_traceability::traceability::AstCache::new();
    let lib_rs = temp.join("crates/demo/src/lib.rs");
    let full = run_verify_suite_in_dir_with(
        &temp,
        parse(&[]).unwrap(),
        &members,
        &mut shared_cache,
        |_, _, cache| {
            static_calls += 1;
            let _ = cache.get_or_load_fs(&lib_rs);
            Vec::new()
        },
        |_| Ok(sample_cov_json(1000, 510)),
    )
    .expect("default verify-suite should evaluate cleanly");
    assert!(full && static_calls == 1);
    assert_eq!(shared_cache.parse_calls(), 1);
    assert!(
        run_verify_suite_in_dir_with(
            &temp,
            parse(&["--coverage-only"]).unwrap(),
            &members,
            &mut shared_cache,
            |_, _, _| Vec::new(),
            |_| Err("llvm-cov failed".to_string()),
        )
        .is_err()
    );
}

#[test]
fn test_verify_suite_security_checks_parse_each_member_manifest_once() {
    let (root, members) = manifest_cache::discover_workspace();
    let members_for_job = members.clone();
    let (passed, entropy_debt, manifests) = crate::with_workspace_ast_cache(move |ast_cache| {
        let member_refs: Vec<&str> = members_for_job.iter().map(String::as_str).collect();
        let mut mc = manifest_cache::ManifestCache::new();
        let (ok, debt) = run_security_checks_with_hooks(
            &member_refs,
            false,
            ast_cache,
            &mut mc,
            || true,
            || true,
        );
        (ok, debt, mc)
    });
    assert!(passed);
    assert!(entropy_debt.is_empty());
    assert_eq!(manifests.lint_check_calls(), members.len());
    assert_eq!(manifests.parse_calls(), members.len() + 1);
    for member in &members {
        let manifest =
            manifest_cache::resolve_workspace_path_from(&root, member).join("Cargo.toml");
        assert_eq!(manifests.parse_count_for(&manifest), 1);
    }
}

fn assert_scoped_gui_tool_cap_behavior(
    base_debt: &whitelist::debt::VerificationDebtConfig,
    m: &report::FileMetrics,
) {
    let mut bumped = m.opted_out_prod_funcs.clone();
    bumped.push((
        "apps/math_explorer_gui/src/app/mod.rs".into(),
        "gui_tool".into(),
        42,
    ));
    assert!(whitelist::debt::evaluate_opt_out_caps(base_debt, &m.opt_outs, &bumped).is_empty());

    let sci = "crates/01_pure/pure_math/src/synthetic_gui_leak.rs";
    let (mut bad_oo, mut bad_pf) = (m.opt_outs.clone(), m.opted_out_prod_funcs.clone());
    bad_oo.push((sci.into(), "gui_tool".into()));
    bad_pf.push((sci.into(), "gui_tool".into(), 1));
    assert!(!whitelist::debt::evaluate_opt_out_caps(base_debt, &bad_oo, &bad_pf).is_empty());
}

#[test]
fn test_workspace_opt_out_caps_enforce_reason_crate_and_file_ceilings() {
    let root = manifest_cache::workspace_root_dir();
    let rs_files = report::collect_rs_files_in_dir(&root);
    let suite_metrics = crate::with_workspace_ast_cache(move |cache| {
        report::analyze_files_with_cache(&rs_files, cache)
    });
    let pure_dir =
        oxidize_traceability::workspace::find_package_member_path_std(&root, "pure_math")
            .expect("pure_math member path");
    let expected_evol = format!("{pure_dir}/src/pure_math/analysis/evolution.rs");
    assert!(
        suite_metrics
            .opt_outs
            .iter()
            .any(|(f, r)| f.ends_with(&expected_evol) && r == "infrastructure"),
        "expected cfg_attr opt_out in evolution.rs to be detected"
    );

    let loaded = whitelist::load_whitelist_strict(None, whitelist::WORKSPACE_WHITELIST_CANDIDATES)
        .expect("load workspace whitelist");
    let base_debt = loaded
        .verification_debt
        .expect("[verification_debt] present");
    let eval = |cfg: &whitelist::debt::VerificationDebtConfig| {
        let mut v = whitelist::debt::evaluate_opt_out_caps(
            cfg,
            &suite_metrics.opt_outs,
            &suite_metrics.opted_out_prod_funcs,
        );
        v.extend(whitelist::debt::evaluate_alloc_ok_caps(
            cfg,
            &suite_metrics.alloc_ok_prod_funcs,
        ));
        v
    };
    let violations = eval(&base_debt);
    assert!(
        violations.is_empty(),
        "calibrated workspace opt_out caps must pass cleanly: {violations:#?}"
    );

    let mut tighter_reason = base_debt.clone();
    *tighter_reason
        .opt_out_reasons
        .get_mut("no_std_engine")
        .unwrap() = 1;
    assert!(!eval(&tighter_reason).is_empty());

    let mut tighter_crate = base_debt.clone();
    *tighter_crate
        .crate_opt_out_caps
        .get_mut("math_memory")
        .unwrap() = 1;
    assert!(!eval(&tighter_crate).is_empty());

    let mut tighter_file = base_debt.clone();
    *tighter_file
        .file_opt_out_caps
        .get_mut("gui_workbench_applied:src/tabs/paradox_lab/mod.rs")
        .unwrap() = 2;
    assert!(!eval(&tighter_file).is_empty());

    assert_scoped_gui_tool_cap_behavior(&base_debt, &suite_metrics);
}

#[cfg(all(not(target_arch = "wasm32"), not(feature = "scientific")))]
#[test]
fn test_static_only_build_fails_closed_on_scientific_cli_verbs() {
    let ctx = WorkspaceContext::from_root(manifest_cache::workspace_root_dir());
    for argv in [
        vec!["unified_verification", "verify-pyramid"],
        vec!["unified_verification", "verify-tier1"],
        vec!["unified_verification", "verify-tier6"],
        vec!["unified_verification", "verify-suite"],
        vec![
            "unified_verification",
            "check-certificate",
            "--output-cert",
            "target/verification/test.json",
        ],
        vec!["unified_verification", "check-certificate", "--write"],
        vec![
            "unified_verification",
            "check-certificate",
            "--update-trust",
        ],
    ] {
        let args: Vec<String> = argv.into_iter().map(String::from).collect();
        assert!(
            !dispatch_cli_in_workspace(&ctx, &args),
            "static-only build must fail closed for {args:?}"
        );
    }
}
