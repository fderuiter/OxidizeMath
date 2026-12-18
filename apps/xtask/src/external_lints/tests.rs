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
