use super::*;
use std::fs;
use std::path::Path;
use std::process::Command;

#[test]
fn test_collect_shellcheck_targets_includes_scripts_and_githooks() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let targets = collect_shellcheck_targets(&ws_root)
        .expect("workspace shellcheck targets should resolve cleanly");
    assert!(targets.contains(&"scripts/compress_dist.sh".to_string()));
    assert!(targets.contains(&"scripts/ci/check_cargo_package_dry_run.sh".to_string()));
    assert!(targets.contains(&".githooks/pre-commit".to_string()));
    assert!(targets.contains(&".githooks/pre-push".to_string()));
}

#[test]
fn test_collect_shellcheck_targets_fails_closed_when_hook_missing() {
    let dir = std::env::temp_dir().join(format!("xtask_shellcheck_missing_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("scripts/ci")).unwrap();
    fs::write(dir.join("scripts/a.sh"), "#!/bin/sh\n").unwrap();
    fs::write(dir.join("scripts/ci/b.sh"), "#!/bin/sh\n").unwrap();

    let err = collect_shellcheck_targets(&dir)
        .expect_err("missing .githooks/pre-commit must fail closed");
    assert!(err.contains(".githooks/pre-commit"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_external_lint_subcommands_in_help_and_ci_preflight_parity() {
    let output = Command::new("cargo")
        .args(["run", "-p", "xtask", "--", "--help"])
        .output()
        .expect("failed to execute xtask --help");
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    for cmd in ["check-scripts", "check-machete", "check-package-dry-run"] {
        assert!(help.contains(cmd), "Missing help entry for {cmd}");
    }

    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let ci_yaml = fs::read_to_string(ws_root.join(".github/workflows/ci-preflight.yml"))
        .expect("read ci-preflight.yml")
        .replace("\r\n", "\n");
    assert!(ci_yaml.contains("run: cargo run -p xtask -- check-machete"));
    assert!(ci_yaml.contains("run: cargo run -p xtask -- check-package-dry-run"));
    assert!(ci_yaml.contains("run: cargo run -p xtask -- check-scripts"));
}

#[test]
fn test_cargo_machete_probe_succeeds_under_cargo_env() {
    if Command::new("cargo-machete")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
    {
        let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        ensure_cargo_machete_available(&ws_root)
            .expect("ensure_cargo_machete_available must succeed even when CARGO_PKG_NAME is set");
    }
}

#[test]
fn test_external_lint_install_hints_pin_ci_versions_and_cross_platform_guidance() {
    assert!(BIOME_INSTALL_HINT.contains("2.6.11"));
    assert!(BIOME_INSTALL_HINT.contains("brew install biome"));
    assert!(ACTIONLINT_INSTALL_HINT.contains("1.7.12"));
    assert!(ACTIONLINT_INSTALL_HINT.contains("brew install actionlint"));
    assert!(ZIZMOR_INSTALL_HINT.contains("1.33.1"));
    assert!(ZIZMOR_INSTALL_HINT.contains("brew install zizmor"));
}

#[test]
fn test_is_ci_biome_js_target_matches_ci_scope_only() {
    for matching in [
        "apps/math_explorer_gui/bootstrap.js",
        "apps/math_explorer_gui/sw.js",
        "docs/papers/paper-embed.js",
        "scripts/test_web_shell_contract.mjs",
        "scripts/test_web_shell_sw_contract.mjs",
    ] {
        assert!(
            is_ci_biome_js_target(matching),
            "expected CI Biome target: {matching}"
        );
    }
    for excluded in [
        "apps/math_explorer_gui/dist/bootstrap.js",
        "apps/math_explorer_gui/src/main.rs",
        "target/wasm-sdk-pkg/oxidize_wasm.js",
        "scripts/other.js",
        "docs/other.js",
    ] {
        assert!(
            !is_ci_biome_js_target(excluded),
            "expected non-Biome path to be excluded: {excluded}"
        );
    }
}

#[test]
fn test_external_lint_command_planning_and_ci_script_parity() {
    let files = vec![
        "apps/math_explorer_gui/sw.js".to_string(),
        "scripts/test_web_shell_contract.mjs".to_string(),
    ];
    assert_eq!(
        biome_lint_args(&files),
        vec![
            "lint",
            "--error-on-warnings",
            "apps/math_explorer_gui/sw.js",
            "scripts/test_web_shell_contract.mjs",
        ]
    );
    assert_eq!(js_lint_script_args(), ["scripts/ci/lint_js.sh"]);
    assert_eq!(
        workflows_external_script_args(),
        ["scripts/ci/lint_workflows_external.sh"]
    );
    assert_eq!(
        wasm_sdk_js_script_args(),
        ["scripts/ci/lint_wasm_sdk_js.sh"]
    );

    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for script in [
        js_lint_script_args()[0],
        workflows_external_script_args()[0],
        wasm_sdk_js_script_args()[0],
    ] {
        assert!(
            ws_root.join(script).is_file(),
            "Expected CI lint script to exist: {script}"
        );
    }
}

#[test]
fn test_ensure_tool_available_fails_closed_with_install_hint() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let err = ensure_tool_available(
        &ws_root,
        "oxidizemath_nonexistent_linter_binary_test",
        &["--version"],
        BIOME_INSTALL_HINT,
    )
    .expect_err("missing tool must fail closed");
    assert!(err.contains("oxidizemath_nonexistent_linter_binary_test"));
    assert!(err.contains(BIOME_INSTALL_HINT));
}
