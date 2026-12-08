use super::*;
use std::env;
use std::sync::atomic::{AtomicUsize, Ordering};

static SIZE_TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[test]
fn test_validate_workflow_line_count_boundary() {
    let at_limit = "a\n".repeat(MAX_WORKFLOW_LINES);
    assert_eq!(validate_workflow_line_count(&at_limit), Ok(()));

    let over_limit = "a\n".repeat(MAX_WORKFLOW_LINES + 1);
    let err = validate_workflow_line_count(&over_limit)
        .expect_err("workflow exceeding 500 lines must fail");
    assert!(err.contains("500-line ceiling"), "err: {err}");
    assert!(err.contains("501 lines"), "err: {err}");
}

#[test]
fn test_validate_run_script_lengths_boundary() {
    let ok_lines = (1..=MAX_RUN_SCRIPT_LINES)
        .map(|i| format!("          echo \"line {i}\""))
        .collect::<Vec<_>>()
        .join("\n");
    let ok_yaml_str = format!(
        "jobs:\n  build:\n    steps:\n      - name: Exact Limit\n        run: |\n{ok_lines}\n"
    );
    let ok_yaml: Value = serde_saphyr::from_str(&ok_yaml_str).expect("valid yaml");
    assert_eq!(validate_run_script_lengths(&ok_yaml), Ok(()));

    let bad_lines = (1..=MAX_RUN_SCRIPT_LINES + 1)
        .map(|i| format!("          echo \"line {i}\""))
        .collect::<Vec<_>>()
        .join("\n");
    let bad_yaml_str = format!(
        "jobs:\n  deploy:\n    steps:\n      - name: Too Long Script\n        run: |\n{bad_lines}\n"
    );
    let bad_yaml: Value = serde_saphyr::from_str(&bad_yaml_str).expect("valid yaml");
    let err = validate_run_script_lengths(&bad_yaml)
        .expect_err("run script exceeding 25 lines must fail");
    assert!(err.contains("deploy"), "err: {err}");
    assert!(err.contains("Too Long Script"), "err: {err}");
    assert!(err.contains("25-line ceiling"), "err: {err}");
    assert!(err.contains("26 lines"), "err: {err}");
}

#[test]
fn test_lint_workflows_in_dir_rejects_oversized_workflow_and_long_run_block() {
    let id = SIZE_TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
    let temp_root = env::temp_dir().join(format!(
        "oxidize_wf_size_test_{}_{}",
        std::process::id(),
        id
    ));
    let wf_dir = temp_root.join(".github").join("workflows");
    fs::create_dir_all(&wf_dir).unwrap();

    let long_run_body = (1..=MAX_RUN_SCRIPT_LINES + 1)
        .map(|i| format!("          echo {i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let long_run_wf = format!(
        "name: Long Run\npermissions: read-all\nconcurrency:\n  group: ci\njobs:\n  test:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n    steps:\n      - name: Oversized Inline\n        run: |\n{long_run_body}\n"
    );
    let long_run_path = wf_dir.join("long_run.yml");
    fs::write(&long_run_path, long_run_wf).unwrap();
    assert!(
        !lint_workflows_in_dir(&wf_dir, None),
        "Workflow with 26-line run block must fail lint_workflows_in_dir"
    );
    let _ = fs::remove_file(&long_run_path);

    let padding = "# comment\n".repeat(MAX_WORKFLOW_LINES);
    let big_wf = format!(
        "name: Big\npermissions: read-all\nconcurrency:\n  group: ci\njobs:\n  test:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n    steps:\n      - run: echo ok\n{padding}"
    );
    let big_path = wf_dir.join("big.yml");
    fs::write(&big_path, big_wf).unwrap();
    assert!(
        !lint_workflows_in_dir(&wf_dir, None),
        "Workflow exceeding 500 lines must fail lint_workflows_in_dir"
    );

    let _ = fs::remove_dir_all(&temp_root);
}

#[test]
fn test_setup_rust_env_action_reads_rust_toolchain_toml() {
    let root = crate::manifest_cache::workspace_root_dir();
    let raw = fs::read_to_string(root.join(".github/actions/setup-rust-env/action.yml"))
        .expect("setup-rust-env action.yml must be readable");
    let yaml: Value = serde_saphyr::from_str(&raw).expect("setup-rust-env must be valid YAML");
    let steps = yaml["runs"]["steps"]
        .as_array()
        .expect("setup-rust-env must define runs.steps");
    let rust_step = steps
        .iter()
        .find(|s| {
            s.get("uses")
                .and_then(Value::as_str)
                .is_some_and(|u| u.starts_with("dtolnay/rust-toolchain@"))
        })
        .expect("setup-rust-env must invoke dtolnay/rust-toolchain");
    assert_eq!(
        rust_step["uses"].as_str(),
        Some("dtolnay/rust-toolchain@b725eda525362e7cf34af9a7243cac1e3f01a7ec")
    );
    assert!(
        rust_step["with"].get("toolchain").is_none(),
        "setup-rust-env must read rust-toolchain.toml instead of hardcoding toolchain"
    );
}
