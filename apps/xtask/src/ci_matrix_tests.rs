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
    for (path, expect_wasm) in [
        ("crates/04_bindings/oxidize_py/src/lib.rs", true),
        ("crates/04_bindings/oxidize_ffi/src/lib.rs", true),
        ("bindings/python/tests/test_basic.py", false),
        (".github/workflows/bindings.yml", false),
    ] {
        let flags = evaluate_changed_paths(&[path]);
        assert!(!flags.docs_only, "{path}");
        assert!(flags.rust_changed, "{path}");
        assert_eq!(flags.wasm_changed, expect_wasm, "{path}");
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
    for path in [
        "apps/unified_verification/src/main.rs",
        "apps/unified_verification/src/report/certificate.rs",
        "apps/xtask/src/papers.rs",
        "crates/01_pure/oxidize_traceability/src/lib.rs",
    ] {
        let flags = evaluate_changed_paths(&[path]);
        assert!(!flags.docs_only, "{path}");
        assert!(flags.rust_changed, "{path}");
        assert!(flags.wasm_changed, "{path}");
        assert!(flags.papers_changed, "{path}");
    }
    for non_cert in [
        "apps/ci_verification/src/workflow_linter/size_tests.rs",
        "apps/unified_verification/src/doc_audit/static_gates.rs",
        "apps/unified_verification/src/policy_audit/cohesion.rs",
        "apps/unified_verification/verification_debt.toml",
        "apps/xtask/src/overview.rs",
    ] {
        let flags = evaluate_changed_paths(&[non_cert]);
        assert!(!flags.docs_only, "{non_cert}");
        assert!(flags.rust_changed, "{non_cert}");
        assert!(flags.wasm_changed, "{non_cert}");
        assert!(!flags.papers_changed, "{non_cert}");
    }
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

#[test]
fn test_evaluate_changed_paths_wasm_test_scripts_trigger_wasm() {
    for path in [
        "scripts/wasm_test_runner.py",
        "scripts/wasm_runner/cli.py",
        "scripts/playwright_smoke.py",
        "scripts/test_web_shell_sw_contract.mjs",
    ] {
        let flags = evaluate_changed_paths(&[path]);
        assert_eq!(
            flags,
            ScopedChangeFlags {
                docs_only: false,
                rust_changed: true,
                wasm_changed: true,
                bindings_changed: false,
                installer_changed: false,
                papers_changed: false,
            },
            "{path}"
        );
    }
}

#[test]
fn test_evaluate_changed_paths_bindings_abi_and_tool_cache_trigger_bindings() {
    for (path, expect_installer) in [
        ("apps/xtask/src/bindings_abi.rs", false),
        ("apps/xtask/src/bindings_abi/tests.rs", false),
        (".github/actions/ci-tool-cache/action.yml", true),
    ] {
        let flags = evaluate_changed_paths(&[path]);
        assert_eq!(
            flags,
            ScopedChangeFlags {
                docs_only: false,
                rust_changed: true,
                wasm_changed: true,
                bindings_changed: true,
                installer_changed: expect_installer,
                papers_changed: false,
            },
            "{path}"
        );
    }

    let sibling = evaluate_changed_paths(&["apps/xtask/src/bindings_abi_other.rs"]);
    assert!(
        !sibling.bindings_changed,
        "unrelated sibling path must not trigger bindings_changed"
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn run_git_checked(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .expect("git should execute");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[cfg(not(target_arch = "wasm32"))]
fn seed_pr_diff_workspace(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("apps/math_explorer_gui/src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"apps/math_explorer_gui\"]\n[workspace.package]\nversion = \"0.5.0\"\n",
    )
    .unwrap();
    fs::write(
        dir.join("apps/math_explorer_gui/Cargo.toml"),
        "[package]\nname = \"math_explorer_gui\"\nversion = \"0.5.0\"\n[package.metadata.oxidize]\ngui_role = \"shell\"\n",
    )
    .unwrap();
    fs::write(
        dir.join("apps/math_explorer_gui/src/main.rs"),
        "fn main() {}\n",
    )
    .unwrap();
    fs::write(
        dir.join("verification_whitelist.toml"),
        "[cohesion.impl_shard_caps]\n\"math_explorer_gui:App\" = 5\n\n[verify_suite]\nmin_total_assertion_density = 0.65\n",
    )
    .unwrap();
    run_git_checked(&dir, &["init"]);
    run_git_checked(&dir, &["config", "user.email", "test@oxidizemath.local"]);
    run_git_checked(&dir, &["config", "user.name", "Test"]);
    run_git_checked(&dir, &["add", "."]);
    run_git_checked(&dir, &["commit", "-m", "base"]);
    dir
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_pr_whitelist_diff_scopes_papers_changed() {
    let dir = seed_pr_diff_workspace("xtask_ci_matrix_wl_diff");
    let base_sha = run_git_checked(&dir, &["rev-parse", "HEAD"]);

    fs::write(
        dir.join("verification_whitelist.toml"),
        "[cohesion.impl_shard_caps]\n\"math_explorer_gui:App\" = 4\n\n[verify_suite]\nmin_total_assertion_density = 0.65\n",
    )
    .unwrap();
    run_git_checked(&dir, &["add", "verification_whitelist.toml"]);
    run_git_checked(&dir, &["commit", "-m", "ratchet"]);
    let scoped_sha = run_git_checked(&dir, &["rev-parse", "HEAD"]);

    let scoped = detect_pr_scoped_changes(
        &dir,
        Some("pull_request"),
        Some(&base_sha),
        Some(&scoped_sha),
    );
    assert!(
        !scoped.papers_changed,
        "crate-scoped ratchet must skip papers"
    );
    assert!(scoped.rust_changed);
    assert!(!scoped.docs_only);

    fs::write(
        dir.join("verification_whitelist.toml"),
        "[cohesion.impl_shard_caps]\n\"math_explorer_gui:App\" = 4\n\n[verify_suite]\nmin_total_assertion_density = 0.70\n",
    )
    .unwrap();
    run_git_checked(&dir, &["add", "verification_whitelist.toml"]);
    run_git_checked(&dir, &["commit", "-m", "global policy"]);
    let global_sha = run_git_checked(&dir, &["rev-parse", "HEAD"]);

    let global = detect_pr_scoped_changes(
        &dir,
        Some("pull_request"),
        Some(&scoped_sha),
        Some(&global_sha),
    );
    assert!(
        global.papers_changed,
        "global policy edit must trigger papers"
    );

    let _ = fs::remove_dir_all(&dir);
}
