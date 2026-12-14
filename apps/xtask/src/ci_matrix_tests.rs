use super::*;

#[test]
fn test_wix_release_metadata_mapping() {
    assert_eq!(
        map_wix_release_metadata("0.2.0"),
        (false, "0.2.0".to_string())
    );
    assert_eq!(
        map_wix_release_metadata("0.2.0-alpha.3"),
        (true, "0.2.0-1003".to_string())
    );
    assert_eq!(
        map_wix_release_metadata("0.2.0-beta.5"),
        (true, "0.2.0-10005".to_string())
    );
    assert_eq!(
        map_wix_release_metadata("0.2.0-rc.1"),
        (true, "0.2.0-20001".to_string())
    );
    assert_eq!(
        map_wix_release_metadata("0.2.0-42"),
        (true, "0.2.0-42".to_string())
    );
    assert_eq!(
        map_wix_release_metadata("0.2.0+build.1"),
        (false, String::new())
    );
}

#[test]
fn test_compute_ci_detect_output_non_pr_events_default_all_true() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for event in ["push", "merge_group", "schedule", "workflow_dispatch"] {
        let out = compute_ci_detect_output(&ws_root, Some(event), None, None)
            .expect("must compute CI detect output");
        assert!(!out.docs_only, "{event} must not set docs_only");
        assert!(out.rust_changed, "{event} must set rust_changed");
        assert!(out.wasm_changed, "{event} must set wasm_changed");
        assert!(out.bindings_changed, "{event} must set bindings_changed");
        assert!(out.installer_changed, "{event} must set installer_changed");
        assert!(out.papers_changed, "{event} must set papers_changed");
        assert!(
            out.feature_matrix.len() >= 9,
            "expected discovered domain features plus core-only empty string"
        );
        assert_eq!(out.feature_matrix.last().map(String::as_str), Some(""));
        let json = out.to_json();
        for key in [
            "\"feature_matrix\":[",
            "\"docs_only\":false",
            "\"rust_changed\":true",
            "\"wasm_changed\":true",
            "\"bindings_changed\":true",
            "\"installer_changed\":true",
            "\"papers_changed\":true",
        ] {
            assert!(json.contains(key), "JSON missing {key}: {json}");
        }
        let gh = out.to_github_output();
        for line in [
            "docs_only=false\n",
            "rust_changed=true\n",
            "wasm_changed=true\n",
            "bindings_changed=true\n",
            "installer_changed=true\n",
            "papers_changed=true\n",
        ] {
            assert!(gh.contains(line), "GITHUB_OUTPUT missing {line}: {gh}");
        }
    }
}

#[test]
fn test_evaluate_changed_paths_docs_only() {
    let flags = evaluate_changed_paths(&[
        "README.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "AGENTS.md",
        "docs/README.md",
        "docs/adr/20261210-sample.md",
        ".github/CODEOWNERS",
        ".github/pull_request_template.md",
    ]);
    assert_eq!(
        flags,
        ScopedChangeFlags {
            docs_only: true,
            rust_changed: false,
            wasm_changed: false,
            bindings_changed: false,
            installer_changed: false,
            papers_changed: false,
        }
    );
}

#[test]
fn test_evaluate_changed_paths_rust_library_skips_installer_and_bindings() {
    let flags = evaluate_changed_paths(&[
        "crates/03_domains/domain_physics/src/lib.rs",
        "docs/README.md",
    ]);
    assert_eq!(
        flags,
        ScopedChangeFlags {
            docs_only: false,
            rust_changed: true,
            wasm_changed: true,
            bindings_changed: false,
            installer_changed: false,
            papers_changed: false,
        }
    );
}

#[test]
fn test_evaluate_changed_paths_bindings_only() {
    for path in [
        "crates/04_bindings/oxidize_py/src/lib.rs",
        "crates/04_bindings/oxidize_ffi/src/lib.rs",
        "bindings/python/tests/test_basic.py",
        ".github/workflows/bindings.yml",
    ] {
        let flags = evaluate_changed_paths(&[path]);
        assert!(!flags.docs_only, "{path}");
        assert!(flags.rust_changed, "{path}");
        assert!(!flags.wasm_changed, "{path}");
        assert!(flags.bindings_changed, "{path}");
        assert!(!flags.installer_changed, "{path}");
        assert!(!flags.papers_changed, "{path}");
    }
}

#[test]
fn test_evaluate_changed_paths_installer_and_papers() {
    let gui_flags = evaluate_changed_paths(&["apps/math_explorer_gui/src/main.rs"]);
    assert!(!gui_flags.docs_only);
    assert!(gui_flags.rust_changed);
    assert!(gui_flags.wasm_changed);
    assert!(!gui_flags.bindings_changed);
    assert!(gui_flags.installer_changed);
    assert!(!gui_flags.papers_changed);

    let papers_flags = evaluate_changed_paths(&["papers/cera_framework.tex"]);
    assert_eq!(
        papers_flags,
        ScopedChangeFlags {
            docs_only: false,
            rust_changed: false,
            wasm_changed: false,
            bindings_changed: false,
            installer_changed: false,
            papers_changed: true,
        }
    );

    let root_manifest = evaluate_changed_paths(&["Cargo.toml"]);
    assert_eq!(root_manifest, ScopedChangeFlags::all_enabled());
}

#[test]
fn test_evaluate_changed_paths_certificate_generators_trigger_papers() {
    let uv_flags = evaluate_changed_paths(&["apps/unified_verification/src/main.rs"]);
    assert!(!uv_flags.docs_only);
    assert!(uv_flags.rust_changed);
    assert!(uv_flags.papers_changed);

    let trace_flags = evaluate_changed_paths(&["crates/01_pure/oxidize_traceability/src/lib.rs"]);
    assert!(!trace_flags.docs_only);
    assert!(trace_flags.rust_changed);
    assert!(trace_flags.wasm_changed);
    assert!(trace_flags.papers_changed);
}

#[test]
fn test_evaluate_changed_paths_fails_closed_when_gui_discovery_fails() {
    let missing_root = std::env::temp_dir().join("oxidize_missing_ws_root_for_ci_matrix_test");
    let flags = evaluate_changed_paths_for_workspace(&missing_root, &["README.md"]);
    assert_eq!(flags, ScopedChangeFlags::all_enabled());
}

#[test]
fn test_per_crate_verification_debt_keeps_papers_changed_false() {
    let crate_debt =
        evaluate_changed_paths(&["crates/03_domains/domain_physics/verification_debt.toml"]);
    assert!(!crate_debt.papers_changed);
    assert!(!crate_debt.docs_only);
    assert!(crate_debt.rust_changed);

    let root_wl = evaluate_changed_paths(&["verification_whitelist.toml"]);
    assert!(root_wl.papers_changed);
}
