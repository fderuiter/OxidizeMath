use crate::external_lints::collect_shellcheck_targets;
use std::fs;
use std::path::Path;
use std::process::Command;

#[test]
fn test_collect_shellcheck_targets_includes_scripts_and_githooks() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let targets = collect_shellcheck_targets(&ws_root)
        .expect("must collect shellcheck targets from workspace");
    assert!(
        targets.iter().any(|t| t == ".githooks/pre-commit"),
        "shellcheck targets must include .githooks/pre-commit: {targets:?}"
    );
    assert!(
        targets.iter().any(|t| t == ".githooks/pre-push"),
        "shellcheck targets must include .githooks/pre-push: {targets:?}"
    );
    assert!(
        targets.iter().any(|t| t == "scripts/compress_dist.sh"),
        "shellcheck targets must include scripts/*.sh: {targets:?}"
    );
    assert!(
        targets
            .iter()
            .any(|t| t == "scripts/ci/check_cargo_package_dry_run.sh"),
        "shellcheck targets must include scripts/ci/*.sh: {targets:?}"
    );
}

#[test]
fn test_xtask_help_lists_external_lint_subcommands() {
    let output = Command::new("cargo")
        .args(["run", "-p", "xtask", "--", "--help"])
        .output()
        .expect("failed to execute xtask --help");
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    for cmd in ["check-machete", "check-package-dry-run", "check-scripts"] {
        assert!(help.contains(cmd), "Missing help entry for {cmd}");
    }
}

#[test]
fn test_ci_preflight_uses_shared_xtask_external_lint_commands() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let preflight = fs::read_to_string(ws_root.join(".github/workflows/ci-preflight.yml"))
        .expect("failed to read .github/workflows/ci-preflight.yml");
    for expected in [
        "cargo run -p xtask -- check-machete",
        "cargo run -p xtask -- check-package-dry-run",
        "cargo run -p xtask -- check-scripts",
    ] {
        assert!(
            preflight.contains(expected),
            "ci-preflight.yml must invoke `{expected}`"
        );
    }
}
