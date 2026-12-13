use super::*;
use crate::utils::test_utils::TempTestDir;
use std::fs;

#[test]
fn test_parse_check_security_args_flags_and_errors() {
    assert_eq!(
        parse_check_security_args(&[]).unwrap(),
        SecurityGateOptions::default()
    );
    let parsed = parse_check_security_args(&[
        "--skip-network".to_string(),
        "--skip-tests".to_string(),
        "--whitelist".to_string(),
        "custom_whitelist.toml".to_string(),
    ])
    .unwrap();
    assert!(parsed.skip_network);
    assert!(parsed.skip_tests);
    assert_eq!(
        parsed.whitelist_path,
        Some(PathBuf::from("custom_whitelist.toml"))
    );

    assert!(parse_check_security_args(&["--whitelist".to_string()]).is_err());
    assert!(parse_check_security_args(&["--whitelist".to_string(), "  ".to_string()]).is_err());
    assert!(parse_check_security_args(&["--unknown".to_string()]).is_err());
}

#[test]
fn test_workspace_security_policy_lockfile_licenses_and_suite_discovery() {
    let ws_root = crate::manifest_cache::workspace_root_dir();
    let opts = SecurityGateOptions {
        skip_network: true,
        skip_tests: true,
        whitelist_path: None,
    };
    assert!(
        run_check_security_in_workspace(&ws_root, &opts),
        "Workspace Cargo.lock, SPDX licenses, and 8 math crate security_* suites must pass"
    );

    let cfg = load_security_policy(&ws_root, None).expect("workspace [security] policy");
    let suites =
        discover_crate_security_suites(&ws_root, &cfg.required_security_crates).expect("suites");
    assert_eq!(suites.len(), cfg.required_security_crates.len());
    assert!(suites.len() >= 17);
    for (krate, stems) in &suites {
        assert!(
            !stems.is_empty(),
            "Expected non-empty security_* stems for {krate}"
        );
    }
}

#[test]
fn test_discover_crate_security_suites_rejects_missing_suite_or_unknown_crate() {
    let temp = TempTestDir::new("security_suite_discovery");
    fs::create_dir_all(temp.join("crates/alpha/src")).unwrap();
    fs::create_dir_all(temp.join("crates/alpha/tests")).unwrap();
    fs::create_dir_all(temp.join("crates/beta/src")).unwrap();
    fs::write(
        temp.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/alpha\", \"crates/beta\"]\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/alpha/Cargo.toml"),
        "[package]\nname = \"alpha\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(temp.join("crates/alpha/src/lib.rs"), "").unwrap();
    fs::write(
        temp.join("crates/alpha/tests/security_bounds.rs"),
        "#[test]\nfn ok() {}\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/beta/Cargo.toml"),
        "[package]\nname = \"beta\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(temp.join("crates/beta/src/lib.rs"), "").unwrap();

    assert!(discover_crate_security_suites(&temp, &["alpha".to_string()]).is_ok());

    let missing_beta =
        discover_crate_security_suites(&temp, &["alpha".to_string(), "beta".to_string()])
            .unwrap_err();
    assert_eq!(missing_beta.len(), 1);
    assert!(missing_beta[0].contains("beta"));

    let unknown = discover_crate_security_suites(&temp, &["gamma".to_string()]).unwrap_err();
    assert_eq!(unknown.len(), 1);
    assert!(unknown[0].contains("gamma"));
}

#[test]
fn test_build_batched_security_test_args_uses_single_command() {
    let suites = vec![
        ("domain_ai".to_string(), vec!["security_bounds".to_string()]),
        ("pure_math".to_string(), vec!["security_arith".to_string()]),
    ];
    let args = build_batched_security_test_args(&suites);
    assert_eq!(
        args,
        vec![
            "test",
            "--all-features",
            "-p",
            "domain_ai",
            "-p",
            "pure_math",
            "--test",
            "security_*"
        ]
    );
}

#[cfg(all(not(target_arch = "wasm32"), not(feature = "advisories")))]
#[test]
fn test_static_only_check_security_fails_closed_without_skip_network() {
    let ws_root = crate::manifest_cache::workspace_root_dir();
    let opts = SecurityGateOptions {
        skip_network: false,
        skip_tests: true,
        whitelist_path: None,
    };
    assert!(
        !run_check_security_in_workspace(&ws_root, &opts),
        "static-only build must fail closed when network advisory checks are requested"
    );
}
