use super::*;
use crate::gates::{
    CARGO_DOC_ARGS, HOST_CLIPPY_ARGS, WASM_CLIPPY_ARGS, unified_verification_bin, workspace_wasm,
};
use crate::markdown_links::{collect_md_files, extract_md_links, find_broken_links_in_dir};
use crate::smoke::CHECK_BENCHES_ARGS;
use std::path::PathBuf;
use std::process::Command;

fn local_hooks_path(dir: &Path) -> Option<String> {
    let out = Command::new("git")
        .current_dir(dir)
        .args(["config", "--local", "--get", "core.hooksPath"])
        .output()
        .expect("failed to execute git config");
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn init_hook_test_repo(temp_dir: &Path) -> (PathBuf, PathBuf) {
    let _ = fs::remove_dir_all(temp_dir);
    fs::create_dir_all(temp_dir.join(".githooks")).expect("failed to create temp .githooks");
    let pre_commit = temp_dir.join(".githooks/pre-commit");
    let pre_push = temp_dir.join(".githooks/pre-push");
    fs::write(&pre_commit, "#!/bin/sh\nexit 0\n").expect("failed to write pre-commit");
    fs::write(&pre_push, "#!/bin/sh\nexit 0\n").expect("failed to write pre-push");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for hook in [&pre_commit, &pre_push] {
            let mut perms = fs::metadata(hook).unwrap().permissions();
            perms.set_mode(0o644);
            fs::set_permissions(hook, perms).unwrap();
        }
    }
    assert!(
        Command::new("git")
            .current_dir(temp_dir)
            .arg("init")
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("git")
            .current_dir(temp_dir)
            .args([
                "config",
                "--local",
                "merge.verification-cert.driver",
                "legacy-driver"
            ])
            .status()
            .unwrap()
            .success()
    );
    (pre_commit, pre_push)
}

#[test]
fn test_git_hooks_path_configuration() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let before = local_hooks_path(&ws_root);
    let temp_dir = env::temp_dir().join(format!("xtask_hook_test_{}", std::process::id()));
    let (pre_commit, pre_push) = init_hook_test_repo(&temp_dir);

    configure_git_hooks_in_dir(&temp_dir);

    assert_eq!(local_hooks_path(&temp_dir).as_deref(), Some(".githooks"));
    let cert_driver = Command::new("git")
        .current_dir(&temp_dir)
        .args([
            "config",
            "--local",
            "--get",
            "merge.verification-cert.driver",
        ])
        .output()
        .expect("failed to query merge.verification-cert.driver");
    assert!(
        !cert_driver.status.success(),
        "Retired merge.verification-cert.driver must be unset by setup"
    );
    assert!(pre_commit.is_file() && pre_push.is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for hook in [&pre_commit, &pre_push] {
            let mode = fs::metadata(hook).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o755, "Hook {} should be set to 0755", hook.display());
        }
    }

    let _ = fs::remove_dir_all(&temp_dir);
    assert_eq!(local_hooks_path(&ws_root), before);
}

#[test]
fn test_unified_verification_uses_dev_profile() {
    let bin = unified_verification_bin();
    let components: Vec<String> = bin
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect();
    assert!(
        components.iter().any(|c| c == "debug"),
        "Expected debug profile path, got {}",
        bin.display()
    );
    assert!(
        !components.iter().any(|c| c == "release"),
        "Did not expect release profile path, got {}",
        bin.display()
    );
}

#[test]
#[cfg(unix)]
fn test_git_hooks_executable() {
    use std::os::unix::fs::PermissionsExt;
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for rel in [".githooks/pre-commit", ".githooks/pre-push"] {
        let hook_path = ws_root.join(rel);
        assert!(hook_path.exists(), "Expected hook file {rel} to exist");
        let metadata = fs::metadata(&hook_path).expect("failed to read metadata");
        assert_ne!(
            metadata.permissions().mode() & 0o111,
            0,
            "{rel} should be executable"
        );
    }
}

#[test]
fn test_xtask_helpers() {
    print_help();
    assert_eq!(extract_md_links("[d](README.md)"), vec!["README.md"]);
    assert!(extract_md_links("`$f[i](x)$` and $$g[j](y)$$").is_empty());
    let mut md = Vec::new();
    collect_md_files(Path::new("."), &mut md);
    assert!(!md.is_empty());
    check_markdown_links();
}

#[test]
fn test_markdown_and_docstring_link_validation() {
    let dir = env::temp_dir().join(format!("xtask_md_links_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("docs/math_specs")).unwrap();
    fs::create_dir_all(dir.join("papers")).unwrap();
    fs::create_dir_all(dir.join("crates/demo/src")).unwrap();

    fs::write(
        dir.join("papers/references.bib"),
        "@article{robbins1951stochastic,\n  title = {A Stochastic Approximation Method}\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("docs/math_specs/pure_math.md"),
        "# Spec\nSee [Robbins](../../papers/references.bib#robbins1951stochastic).\n",
    )
    .unwrap();
    fs::write(
        dir.join("crates/demo/src/lib.rs"),
        "/// Valid [spec](../../../docs/math_specs/pure_math.md) and [`local`](local_mod).\npub fn ok() {}\n",
    )
    .unwrap();

    let ok_files = vec![
        PathBuf::from("docs/math_specs/pure_math.md"),
        PathBuf::from("crates/demo/src/lib.rs"),
    ];
    assert!(find_broken_links_in_dir(&dir, &ok_files).is_empty());

    fs::write(
        dir.join("crates/demo/src/bad.rs"),
        "#[doc = include_str!(\"missing_snippet.md\")]\n/// Broken [bib](../../../papers/references.bib#nonexistent_key) and [spec](../../../docs/math_specs/missing.md).\npub fn bad() {}\n",
    )
    .unwrap();
    let broken = find_broken_links_in_dir(&dir, &[PathBuf::from("crates/demo/src/bad.rs")]);
    assert_eq!(broken.len(), 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_historical_and_edited_adr_link_scoping() {
    let dir = env::temp_dir().join(format!("xtask_adr_links_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("docs/adr")).unwrap();
    fs::create_dir_all(dir.join("papers")).unwrap();
    let bib = "@article{robbins1951stochastic,\n  title = {A Stochastic Approximation Method}\n}\n";
    fs::write(dir.join("papers/references.bib"), bib).unwrap();
    fs::write(
        dir.join("docs/adr/README.md"),
        "# ADRs\nSee [missing](../math_specs/missing.md).\n",
    )
    .unwrap();
    fs::write(
        dir.join("docs/adr/0001-historical.md"),
        "# ADR 0001\nMoved [code](../../crates/moved/src/lib.rs), valid [bib](../../papers/references.bib#robbins1951stochastic), broken [sibling](0002-missing.md), broken [bib](../../papers/references.bib#bad_key).\n",
    )
    .unwrap();

    let hist_files = [
        PathBuf::from("docs/adr/README.md"),
        PathBuf::from("docs/adr/0001-historical.md"),
    ];
    let hist_broken = find_broken_links_in_dir(&dir, &hist_files);
    assert_eq!(hist_broken.len(), 3);
    assert!(
        !hist_broken
            .iter()
            .any(|(_, t)| t.contains("crates/moved/src/lib.rs")),
        "Unchanged historical ADR must ignore moved code links: {hist_broken:?}"
    );

    assert!(
        Command::new("git")
            .current_dir(&dir)
            .args(["init", "-q"])
            .status()
            .unwrap()
            .success()
    );
    let edited = PathBuf::from("docs/adr/20261205-edited.md");
    fs::write(
        dir.join(&edited),
        "# ADR 20261205\nBroken [code](../../crates/moved/src/lib.rs).\n",
    )
    .unwrap();
    let edited_broken = find_broken_links_in_dir(&dir, &[edited]);
    assert_eq!(edited_broken.len(), 1);
    assert_eq!(edited_broken[0].1, "../../crates/moved/src/lib.rs");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_verification_gates() {
    let output = Command::new("cargo")
        .args(["run", "-p", "xtask", "--", "--help"])
        .output()
        .expect("failed to execute xtask --help");
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    for cmd in [
        "check-api-drift",
        "check-benches",
        "check-certificate",
        "check-dag",
        "check-duplicates",
        "check-maturity",
        "check-no-std",
        "check-profiles",
        "check-release-tag",
        "check-security",
        "ci-detect-changes",
        "lint-workflows",
        "check-docs",
        "check-cargo-docs",
        "smoke-examples",
        "traceability",
        "lint-all",
        "lint-push",
        "lint-staged",
        "check-entropy",
        "check-vulnerabilities",
        "compile-papers",
        "test-policy-audit",
        "test-wasm",
        "verify-records",
        "verify-suite",
        "verify-tier1",
        "verify-tier2",
        "verify-tier3",
        "verify-tier4",
        "verify-tier5",
        "verify-tier6",
        "verify-pyramid",
        "regenerate-baseline",
        "--hooks-only",
        "--check-only",
        "--web",
    ] {
        assert!(help.contains(cmd), "Missing help entry for {cmd}");
    }
    assert!(!help.contains("Tectonic"));
}

#[test]
fn test_wasm_clippy_args_and_ci_parity() {
    assert_eq!(
        HOST_CLIPPY_ARGS,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--all-features",
            "--",
            "-D",
            "warnings",
        ]
    );
    assert_eq!(
        WASM_CLIPPY_ARGS,
        &[
            "clippy",
            "--workspace",
            "--lib",
            "--bins",
            "--tests",
            "--target",
            "wasm32-unknown-unknown",
            "--all-features",
            "--",
            "-D",
            "warnings",
        ]
    );
    assert!(!WASM_CLIPPY_ARGS.contains(&"--all-targets"));
    assert!(!WASM_CLIPPY_ARGS.contains(&"--benches"));

    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let combined_ci = crate::ci_filter_tests::read_modular_ci_workflows(&ws_root);
    let expected_host_cmd = format!("cargo {}", HOST_CLIPPY_ARGS.join(" "));
    assert!(combined_ci.contains("name: Run Clippy (Native)"));
    assert!(combined_ci.contains(&expected_host_cmd));
    let expected_wasm_cmd = format!("cargo {}", WASM_CLIPPY_ARGS.join(" "));
    assert!(combined_ci.contains("name: Run Clippy (WASM)"));
    assert!(combined_ci.contains(&expected_wasm_cmd));
    let expected_doc_cmd = format!("cargo {}", CARGO_DOC_ARGS.join(" "));
    assert!(combined_ci.contains("name: Check Workspace Documentation"));
    assert!(combined_ci.contains(&expected_doc_cmd));
    assert!(combined_ci.contains(
        "- name: Run Workspace Tests (Native)\n        if: runner.os != 'Linux'\n        run: cargo test --workspace --lib --tests --all-features"
    ));
    assert!(combined_ci.contains("run: cargo run -p xtask -- check-security"));
    crate::ci_filter_tests::assert_ci_static_and_dedup_parity(&combined_ci);
}

#[test]
fn test_native_bench_and_smoke_ci_parity() {
    assert_eq!(
        CHECK_BENCHES_ARGS,
        &["test", "--workspace", "--benches", "--all-features"]
    );
    let ci_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows/ci-native.yml");
    let ci_yaml = fs::read_to_string(&ci_path)
        .expect("failed to read ci-native.yml")
        .replace("\r\n", "\n");
    assert!(ci_yaml.contains(
        "- name: Check Workspace Benchmarks (Native)\n        run: cargo run -p xtask -- check-benches"
    ));
    assert!(ci_yaml.contains(
        "- name: Smoke Test Registered Examples (Native)\n        run: cargo run -p xtask -- smoke-examples"
    ));
    let (lint_bench, _) = ci_yaml.split_once("native-coverage:").unwrap();
    let lean = lint_bench.find("uses: ./.github/actions/setup-lean");
    let bench = lint_bench.find("run: cargo run -p xtask -- check-benches");
    assert!(lean.is_some() && lean < bench);
}

#[test]
fn test_wasm_test_and_smoke_ci_parity() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let discovered = workspace_wasm::discover_wasm_crates(&ws_root)
        .expect("must discover wasm32 workspace crates");
    let invocations = workspace_wasm::build_wasm_cargo_test_invocations(&discovered);
    assert_eq!(invocations.len(), 1);
    assert!(invocations[0].contains(&"oxidize_core".to_string()));
    assert!(invocations[0].contains(&"egui_plot".to_string()));
    assert!(invocations[0].contains(&"math_explorer_gui".to_string()));
    assert!(invocations[0].contains(&"--lib".to_string()));
    let ci_yaml = fs::read_to_string(ws_root.join(".github/workflows/ci-wasm.yml"))
        .expect("failed to read ci-wasm.yml")
        .replace("\r\n", "\n");
    let build_pos = ci_yaml.find("trunk build --release").expect("trunk build");
    let sdk_step_pos = ci_yaml
        .find("bash scripts/ci/package_wasm_sdk.sh")
        .expect("package_wasm_sdk.sh invocation");
    let sdk_script = fs::read_to_string(ws_root.join("scripts/ci/package_wasm_sdk.sh"))
        .expect("read package_wasm_sdk.sh");
    let sdk_opt_pos = sdk_script
        .find("-Oz --enable-bulk-memory")
        .expect("wasm-opt");
    let sdk_budget_pos = sdk_script
        .find("scripts/verify_wasm_budget.sh --sdk target/wasm-sdk-pkg 256000")
        .expect("256000-byte --sdk budget");
    let smoke_pos = ci_yaml
        .find("cargo run -p xtask -- test-wasm --skip-build")
        .expect("xtask test-wasm gate");
    let upload_pos = ci_yaml
        .find("name: Upload Web Dist Artifact")
        .expect("wasm_web_dist artifact");
    assert!(sdk_budget_pos > sdk_opt_pos);
    assert!(sdk_step_pos > build_pos && smoke_pos > sdk_step_pos && smoke_pos < upload_pos);
}

#[test]
fn test_xtask_check_maturity_rejects_unproven_certified_claims() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let base_toml = fs::read_to_string(ws_root.join("traceability.toml"))
        .expect("read workspace traceability.toml");

    let temp_dir = env::temp_dir().join(format!("xtask_maturity_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let cera_bad = format!("{base_toml}\n[crates]\ncera_framework = \"Certified\"\n");
    let cera_path = temp_dir.join("cera_certified.toml");
    fs::write(&cera_path, cera_bad).unwrap();

    let out_cera = Command::new("cargo")
        .current_dir(&ws_root)
        .args([
            "run",
            "-p",
            "xtask",
            "--",
            "check-maturity",
            "--ast-only",
            "--registry",
            cera_path.to_str().unwrap(),
        ])
        .output()
        .expect("run xtask check-maturity for cera");
    assert!(
        !out_cera.status.success(),
        "xtask check-maturity must fail when cera claims Certified"
    );

    let fav_bad = format!("{base_toml}\n[crates]\nfavoritism = \"Certified\"\n");
    let fav_path = temp_dir.join("favoritism_certified.toml");
    fs::write(&fav_path, fav_bad).unwrap();

    let out_fav = Command::new("cargo")
        .current_dir(&ws_root)
        .args([
            "run",
            "-p",
            "xtask",
            "--",
            "check-maturity",
            "--ast-only",
            "--registry",
            fav_path.to_str().unwrap(),
        ])
        .output()
        .expect("run xtask check-maturity for favoritism");
    assert!(
        !out_fav.status.success(),
        "xtask check-maturity must fail when favoritism claims Certified"
    );

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_setup_browser_prerequisite_checks_and_remediation() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root_toml = fs::read_to_string(ws_root.join("Cargo.toml")).unwrap();
    let expected = setup::parse_expected_wasm_bindgen_version(&root_toml).unwrap();
    assert_eq!(expected, "0.2.130");

    let ok_wb = setup::check_wasm_bindgen_version(Ok("wasm-bindgen 0.2.130".into()), &expected);
    assert!(ok_wb.failure.is_none());

    let mismatch_wb =
        setup::check_wasm_bindgen_version(Ok("wasm-bindgen 0.2.100".into()), &expected);
    let (ok, report) = setup::format_probe_report(&[
        mismatch_wb,
        setup::check_presence_probe("trunk", Err("not found".into()), "cargo binstall trunk"),
    ]);
    assert!(!ok);
    assert!(report.contains("0.2.130"));
    assert!(report.contains("Fix:"));
}

#[test]
fn test_ci_scoped_change_path_filters() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let ci_yaml = fs::read_to_string(ws_root.join(".github/workflows/ci.yml"))
        .expect("failed to read ci.yml")
        .replace("\r\n", "\n");
    let artifacts_yaml = fs::read_to_string(ws_root.join(".github/workflows/ci-artifacts.yml"))
        .expect("failed to read ci-artifacts.yml")
        .replace("\r\n", "\n");
    let root_toml =
        fs::read_to_string(ws_root.join("Cargo.toml")).expect("failed to read Cargo.toml");
    crate::ci_filter_tests::assert_detect_changes_invariants(&ci_yaml, &artifacts_yaml);
    crate::ci_filter_tests::assert_workspace_members_parity(&root_toml);
    crate::ci_filter_tests::assert_scoped_triggers_and_skips();
}
