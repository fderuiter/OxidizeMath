use super::push::build_push_plan;
use super::tests::sample_crates;
use crate::gates::CARGO_DOC_ARGS;

#[test]
fn test_push_plan_rustdoc_args_for_direct_leaf_crate_edit() {
    let crates = sample_crates();
    let changed = vec!["apps/xtask/src/main.rs".to_string()];
    let plan = build_push_plan(&changed, &crates);

    assert!(!plan.full_workspace);
    assert_eq!(
        plan.rustdoc_args,
        Some(vec![
            "doc".to_string(),
            "-p".to_string(),
            "xtask".to_string(),
            "--no-deps".to_string(),
            "--all-features".to_string(),
        ])
    );
}

#[test]
fn test_push_plan_rustdoc_args_expands_reverse_dependents() {
    let crates = sample_crates();
    let changed = vec!["crates/00_foundation/scientific_metadata/src/lib.rs".to_string()];
    let plan = build_push_plan(&changed, &crates);

    assert!(!plan.full_workspace);
    assert_eq!(
        plan.rustdoc_args,
        Some(vec![
            "doc".to_string(),
            "-p".to_string(),
            "scientific_metadata".to_string(),
            "-p".to_string(),
            "domain_physics".to_string(),
            "-p".to_string(),
            "math_explorer_gui".to_string(),
            "-p".to_string(),
            "markdown_tests".to_string(),
            "--no-deps".to_string(),
            "--all-features".to_string(),
        ])
    );
}

#[test]
fn test_push_plan_rustdoc_args_skips_non_rust_workspace_edits() {
    let crates = sample_crates();
    let changed = vec![
        "docs/README.md".to_string(),
        ".github/workflows/ci.yml".to_string(),
    ];
    let plan = build_push_plan(&changed, &crates);

    assert!(!plan.full_workspace);
    assert!(plan.rustdoc_args.is_none());
}

#[test]
fn test_push_plan_rustdoc_args_escalates_on_root_config_edits() {
    let crates = sample_crates();
    let expected: Vec<String> = CARGO_DOC_ARGS.iter().map(|s| (*s).to_string()).collect();

    for root_cfg in ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"] {
        let changed = vec![root_cfg.to_string()];
        let plan = build_push_plan(&changed, &crates);

        assert!(plan.full_workspace, "{root_cfg} must escalate");
        assert_eq!(
            plan.rustdoc_args.as_deref(),
            Some(expected.as_slice()),
            "{root_cfg} must escalate rustdoc_args to CARGO_DOC_ARGS"
        );
    }
}

#[test]
fn test_git_lines_in_fails_closed_on_git_error() {
    let tmp_dir =
        std::env::temp_dir().join(format!("xtask_push_git_lines_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let err = super::git::git_lines_in(&tmp_dir, &["diff", "--name-only"])
        .expect_err("git_lines_in must return Err when git fails");
    assert!(
        err.contains("failed"),
        "Error message should include failure details: {err}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
