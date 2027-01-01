use super::*;
use crate::test_utils::TempTestDir;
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
    let ws_root = crate::workspace_root_dir();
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
    assert!(suites.len() >= 29);
    for (krate, stems) in &suites {
        assert!(
            !stems.is_empty(),
            "Expected non-empty security_* stems for {krate}"
        );
    }
}

#[test]
fn test_load_security_policy_rejects_mandatory_self_exemption() {
    let temp = TempTestDir::new("security_policy_self_exemption");
    fs::create_dir_all(temp.join("crates/02_engines/engine_demo/src")).unwrap();
    fs::create_dir_all(temp.join("crates/02_engines/engine_exp/src")).unwrap();
    fs::write(
        temp.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/02_engines/engine_demo\", \"crates/02_engines/engine_exp\"]\n",
    )
    .unwrap();
    fs::write(
        temp.join("verification_whitelist.toml"),
        "[security]\nallowed_sources = [\"registry+https://github.com/rust-lang/crates.io-index\"]\nallowed_licenses = [\"MIT\"]\nmax_duplicate_crate_families = 5\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/02_engines/engine_demo/Cargo.toml"),
        "[package]\nname = \"engine_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[package.metadata.oxidize]\ntier = \"02_engines\"\nfacade_role = \"engine\"\nmaturity = \"Validated\"\nsecurity_required = false\n",
    )
    .unwrap();
    fs::write(temp.join("crates/02_engines/engine_demo/src/lib.rs"), "").unwrap();
    fs::write(
        temp.join("crates/02_engines/engine_exp/Cargo.toml"),
        "[package]\nname = \"engine_exp\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[package.metadata.oxidize]\ntier = \"02_engines\"\nfacade_role = \"engine\"\nmaturity = \"Experimental\"\nsecurity_required = false\n",
    )
    .unwrap();
    fs::write(temp.join("crates/02_engines/engine_exp/src/lib.rs"), "").unwrap();

    let err = load_security_policy(&temp, None).unwrap_err();
    assert!(
        err.contains("engine_demo") && err.contains("security_required = false"),
        "Expected self-exemption rejection for engine_demo, got: {err}"
    );
    assert!(
        !err.contains("engine_exp"),
        "Experimental crate should be allowed to opt out: {err}"
    );
}

#[test]
fn test_detect_orphaned_security_suites_rejects_non_required_crate_with_security_tests() {
    let temp = TempTestDir::new("security_orphaned_suites");
    fs::create_dir_all(temp.join("crates/03_domains/domain_ok/tests")).unwrap();
    fs::create_dir_all(temp.join("crates/00_foundation/orphan_crate/tests")).unwrap();
    fs::write(
        temp.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/03_domains/domain_ok\", \"crates/00_foundation/orphan_crate\"]\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/03_domains/domain_ok/Cargo.toml"),
        "[package]\nname = \"domain_ok\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[package.metadata.oxidize]\ntier = \"03_domains\"\nfacade_role = \"domain\"\nmaturity = \"Validated\"\nsecurity_required = true\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/03_domains/domain_ok/tests/security_boundaries.rs"),
        "#[test]\nfn ok() {}\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/00_foundation/orphan_crate/Cargo.toml"),
        "[package]\nname = \"orphan_crate\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[package.metadata.oxidize]\ntier = \"00_foundation\"\nfacade_role = \"none\"\nmaturity = \"Validated\"\nsecurity_required = false\n",
    )
    .unwrap();
    fs::write(
        temp.join("crates/00_foundation/orphan_crate/tests/security_hidden.rs"),
        "#[test]\nfn orphan() {}\n",
    )
    .unwrap();

    let errs = detect_orphaned_security_suites(&temp, &["domain_ok".to_string()]).unwrap_err();
    assert_eq!(errs.len(), 1);
    assert!(errs[0].contains("orphan_crate"));
    assert!(errs[0].contains("security_hidden"));

    assert!(
        detect_orphaned_security_suites(
            &temp,
            &["domain_ok".to_string(), "orphan_crate".to_string()]
        )
        .is_ok()
    );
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

#[test]
fn test_ffi_boundary_invariant_gate_passes_workspace_and_rejects_unguarded_entrypoints() {
    let ws_root = crate::workspace_root_dir();
    let count = ffi_boundary::check_ffi_boundary_invariants(&ws_root)
        .expect("workspace oxidize_ffi entrypoints must satisfy FFI boundary invariants");
    assert!(
        count >= 17,
        "Expected at least 17 guarded extern \"C\" OxidizeStatus entrypoints, got {count}"
    );

    let temp = TempTestDir::new("ffi_boundary_gate_reject");
    let ffi_src = temp.join("crates/04_bindings/oxidize_ffi/src");
    fs::create_dir_all(&ffi_src).unwrap();
    fs::write(
        ffi_src.join("bad.rs"),
        r#"
pub unsafe extern "C" fn oxidize_unguarded(
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let _ = diag_out;
    OxidizeStatus::Ok
}
"#,
    )
    .unwrap();
    let errs = ffi_boundary::check_ffi_boundary_invariants(&temp).unwrap_err();
    assert!(errs.iter().any(|e| e.contains("catch_ffi_panic")));
    assert!(errs.iter().any(|e| e.contains("check_spans_disjoint")));

    fs::write(
        ffi_src.join("bad.rs"),
        r#"
pub(crate) unsafe fn validate_const_slice() {}
"#,
    )
    .unwrap();
    let legacy_errs = ffi_boundary::check_ffi_boundary_invariants(&temp).unwrap_err();
    assert!(
        legacy_errs
            .iter()
            .any(|e| e.contains("validate_const_slice"))
    );
}

#[test]
fn test_ffi_boundary_gate_rejects_infallible_arena_constructors_in_ffi_and_py() {
    let temp = TempTestDir::new("ffi_boundary_gate_arena_constructors");
    let ffi_src = temp.join("crates/04_bindings/oxidize_ffi/src");
    let py_src = temp.join("crates/04_bindings/oxidize_py/src");
    fs::create_dir_all(&ffi_src).unwrap();
    fs::create_dir_all(&py_src).unwrap();

    fs::write(
        ffi_src.join("bad_arena.rs"),
        "pub fn f() { let _ = OwnedByteArena::with_capacity(64); }\n",
    )
    .unwrap();
    fs::write(
        py_src.join("bad_arena.rs"),
        "pub fn g() { let _ = OwnedByteArena::from_layout(&layout); }\n",
    )
    .unwrap();
    let errs = ffi_boundary::check_ffi_boundary_invariants(&temp).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.contains("OwnedByteArena::with_capacity(") && e.contains("oxidize_ffi")),
        "expected FFI with_capacity violation, got: {errs:?}"
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("OwnedByteArena::from_layout(") && e.contains("oxidize_py")),
        "expected Py from_layout violation, got: {errs:?}"
    );

    fs::write(
        ffi_src.join("bad_arena.rs"),
        "pub fn f() { let _ = OwnedByteArena::from_layout(&layout); }\n",
    )
    .unwrap();
    fs::write(
        py_src.join("bad_arena.rs"),
        "pub fn g() { let _ = OwnedByteArena::with_capacity(64); }\n",
    )
    .unwrap();
    let errs_swapped = ffi_boundary::check_ffi_boundary_invariants(&temp).unwrap_err();
    assert!(
        errs_swapped
            .iter()
            .any(|e| e.contains("OwnedByteArena::from_layout(") && e.contains("oxidize_ffi")),
        "expected FFI from_layout violation, got: {errs_swapped:?}"
    );
    assert!(
        errs_swapped
            .iter()
            .any(|e| e.contains("OwnedByteArena::with_capacity(") && e.contains("oxidize_py")),
        "expected Py with_capacity violation, got: {errs_swapped:?}"
    );
}

#[cfg(all(not(target_arch = "wasm32"), not(feature = "advisories")))]
#[test]
fn test_static_only_check_security_fails_closed_without_skip_network() {
    let ws_root = crate::workspace_root_dir();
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
