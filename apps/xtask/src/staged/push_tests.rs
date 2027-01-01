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
        assert!(plan.run_js_lint, "{root_cfg} must enable JS lint");
        assert!(
            plan.run_workflows_external,
            "{root_cfg} must enable external workflow lint"
        );
        assert_eq!(
            plan.rustdoc_args.as_deref(),
            Some(expected.as_slice()),
            "{root_cfg} must escalate rustdoc_args to CARGO_DOC_ARGS"
        );
    }
}

#[test]
fn test_push_plan_triggers_js_and_external_workflow_lints_for_matching_paths() {
    let crates = sample_crates();

    for js_path in [
        "apps/math_explorer_gui/sw.js",
        "docs/papers/paper-embed.js",
        "scripts/test_web_shell_contract.mjs",
        "biome.json",
        "scripts/ci/lint_js.sh",
    ] {
        let plan = build_push_plan(&[js_path.to_string()], &crates);
        assert!(plan.run_js_lint, "{js_path} must trigger run_js_lint");
        assert!(
            !plan.run_workflows_external,
            "{js_path} must not trigger run_workflows_external"
        );
    }

    for wf_path in [
        ".github/workflows/ci-preflight.yml",
        ".github/actions/ci-binary-cache/action.yml",
        "scripts/ci/lint_workflows_external.sh",
    ] {
        let plan = build_push_plan(&[wf_path.to_string()], &crates);
        assert!(
            plan.run_workflows_external,
            "{wf_path} must trigger run_workflows_external"
        );
        assert!(!plan.run_js_lint, "{wf_path} must not trigger run_js_lint");
    }

    let rust_only = build_push_plan(&["apps/xtask/src/main.rs".to_string()], &crates);
    assert!(!rust_only.run_js_lint);
    assert!(!rust_only.run_workflows_external);
}
