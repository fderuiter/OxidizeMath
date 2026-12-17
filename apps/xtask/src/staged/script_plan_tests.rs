use super::tests::sample_crates;
use super::{build_staged_plan_with_config_scope, git_staged_paths_in};
use std::collections::BTreeSet;
use std::fs;
use std::process::Command;

#[test]
fn test_git_staged_paths_in_fails_closed_outside_git_repo() {
    let tmp_dir =
        std::env::temp_dir().join(format!("xtask_non_git_staged_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let err = git_staged_paths_in(&tmp_dir, &["--no-renames"])
        .expect_err("git_staged_paths_in must return Err outside a Git repository");
    assert!(
        err.contains("failed"),
        "Error message should describe the git failure: {err}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_git_staged_paths_in_fails_closed_on_nonzero_git_exit() {
    let tmp_dir =
        std::env::temp_dir().join(format!("xtask_bad_git_arg_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    assert!(
        Command::new("git")
            .current_dir(&tmp_dir)
            .args(["init", "-q"])
            .status()
            .unwrap()
            .success()
    );

    let err = git_staged_paths_in(&tmp_dir, &["--invalid-git-diff-flag-xyz"])
        .expect_err("git_staged_paths_in must return Err when git exits non-zero");
    assert!(
        err.contains("status") || err.contains("failed"),
        "Error message should include exit status details: {err}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_build_staged_plan_schedules_ruff_and_shellcheck_for_scripts_and_hooks() {
    let crates = sample_crates();
    let staged = vec![
        "scripts/check_readme_humanization.py".to_string(),
        "scripts/wasm_runner/cli.py".to_string(),
        "scripts/compress_dist.sh".to_string(),
        "scripts/ci/check_cargo_package_dry_run.sh".to_string(),
        ".githooks/pre-commit".to_string(),
        ".githooks/pre-push".to_string(),
        "README.md".to_string(),
        "other/not_in_scripts.py".to_string(),
    ];
    let plan = build_staged_plan_with_config_scope(
        &staged,
        &staged,
        &crates,
        None,
        false,
        &BTreeSet::new(),
    );

    assert_eq!(
        plan.ruff_files,
        vec![
            "scripts/check_readme_humanization.py".to_string(),
            "scripts/wasm_runner/cli.py".to_string(),
        ]
    );
    assert_eq!(
        plan.shellcheck_files,
        vec![
            "scripts/compress_dist.sh".to_string(),
            "scripts/ci/check_cargo_package_dry_run.sh".to_string(),
            ".githooks/pre-commit".to_string(),
            ".githooks/pre-push".to_string(),
        ]
    );
}
