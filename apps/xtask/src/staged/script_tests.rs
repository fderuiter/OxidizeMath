use super::tests::sample_crates;
use super::{build_staged_plan_with_config_scope, git_staged_paths_in, push};
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn temp_test_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("xtask_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn test_git_staged_paths_in_fails_closed_outside_git_repo() {
    let dir = temp_test_dir("not_a_git_repo");
    let err = git_staged_paths_in(&dir, &["--no-renames"])
        .expect_err("git_staged_paths_in must return Err outside a Git repository");
    assert!(
        err.contains("git --no-optional-locks"),
        "error should include failing git command: {err}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_git_staged_paths_in_fails_closed_on_nonzero_git_exit() {
    let dir = temp_test_dir("git_bad_flag");
    assert!(
        Command::new("git")
            .current_dir(&dir)
            .args(["init", "-q"])
            .status()
            .expect("git init")
            .success()
    );
    let err = git_staged_paths_in(&dir, &["--not-a-valid-git-diff-flag"])
        .expect_err("git_staged_paths_in must return Err on non-zero git exit");
    assert!(
        err.contains("status"),
        "error should include exit status details: {err}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_push_git_lines_in_fails_closed_on_git_error() {
    let dir = temp_test_dir("push_not_a_git_repo");
    let err = push::git_lines_in(&dir, &["--no-optional-locks", "diff", "--name-only"])
        .expect_err("git_lines_in must return Err outside a Git repository");
    assert!(
        err.contains("git --no-optional-locks diff --name-only"),
        "error should include failing git command: {err}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_build_staged_plan_schedules_ruff_and_shellcheck_for_scripts_and_hooks() {
    let crates = sample_crates();
    let all_staged = vec![
        "scripts/check_readme_humanization.py".to_string(),
        "scripts/ci/generate_adr_index.py".to_string(),
        "scripts/compress_dist.sh".to_string(),
        "scripts/ci/check_cargo_package_dry_run.sh".to_string(),
        ".githooks/pre-commit".to_string(),
        ".githooks/pre-push".to_string(),
        "scripts/deleted_helper.py".to_string(),
        "other/ignored.py".to_string(),
    ];
    let existing_staged = vec![
        "scripts/check_readme_humanization.py".to_string(),
        "scripts/ci/generate_adr_index.py".to_string(),
        "scripts/compress_dist.sh".to_string(),
        "scripts/ci/check_cargo_package_dry_run.sh".to_string(),
        ".githooks/pre-commit".to_string(),
        ".githooks/pre-push".to_string(),
        "other/ignored.py".to_string(),
    ];

    let plan = build_staged_plan_with_config_scope(
        &all_staged,
        &existing_staged,
        &crates,
        None,
        false,
        &BTreeSet::new(),
    );

    assert_eq!(
        plan.ruff_files,
        vec![
            "scripts/check_readme_humanization.py".to_string(),
            "scripts/ci/generate_adr_index.py".to_string(),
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
    assert!(plan.biome_files.is_empty());
    assert!(plan.host_clippy_packages.is_empty());
    assert!(plan.host_clippy_args.is_none());
    assert!(plan.wasm_clippy_args.is_none());
}

#[test]
fn test_build_staged_plan_schedules_biome_for_ci_js_and_mjs_targets() {
    let crates = sample_crates();
    let all_staged = vec![
        "apps/math_explorer_gui/bootstrap.js".to_string(),
        "apps/math_explorer_gui/dist/generated.js".to_string(),
        "docs/papers/paper-embed.js".to_string(),
        "scripts/test_web_shell_contract.mjs".to_string(),
        "scripts/test_web_shell_sw_contract.mjs".to_string(),
        "apps/math_explorer_gui/deleted.js".to_string(),
        "other/ignored.js".to_string(),
    ];
    let existing_staged = vec![
        "apps/math_explorer_gui/bootstrap.js".to_string(),
        "apps/math_explorer_gui/dist/generated.js".to_string(),
        "docs/papers/paper-embed.js".to_string(),
        "scripts/test_web_shell_contract.mjs".to_string(),
        "scripts/test_web_shell_sw_contract.mjs".to_string(),
        "other/ignored.js".to_string(),
    ];

    let plan = build_staged_plan_with_config_scope(
        &all_staged,
        &existing_staged,
        &crates,
        None,
        false,
        &BTreeSet::new(),
    );

    assert_eq!(
        plan.biome_files,
        vec![
            "apps/math_explorer_gui/bootstrap.js".to_string(),
            "docs/papers/paper-embed.js".to_string(),
            "scripts/test_web_shell_contract.mjs".to_string(),
            "scripts/test_web_shell_sw_contract.mjs".to_string(),
        ]
    );
    assert!(plan.ruff_files.is_empty());
    assert!(plan.shellcheck_files.is_empty());
    assert!(!plan.run_workflows);
}

#[test]
fn test_build_staged_plan_enables_workflows_for_github_actions_edits() {
    let crates = sample_crates();
    let staged = vec![".github/actions/ci-binary-cache/action.yml".to_string()];
    let plan = build_staged_plan_with_config_scope(
        &staged,
        &staged,
        &crates,
        None,
        false,
        &BTreeSet::new(),
    );

    assert!(plan.run_workflows);
    assert!(plan.biome_files.is_empty());
}
