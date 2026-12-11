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

fn sparse_checkout_covers_local_action(sparse_paths: &[&str], uses_str: &str) -> bool {
    let rel = uses_str.trim_start_matches("./").trim_end_matches('/');
    sparse_paths.iter().any(|entry| {
        let dir = entry.trim().trim_start_matches("./").trim_end_matches('/');
        !dir.is_empty() && (rel == dir || rel.starts_with(&format!("{dir}/")))
    })
}

fn validate_local_action_checkout_order(yaml: &Value) -> Result<(), String> {
    let Some(jobs) = yaml.get("jobs").and_then(Value::as_object) else {
        return Ok(());
    };
    for (job_name, job_val) in jobs {
        let Some(steps) = job_val.get("steps").and_then(Value::as_array) else {
            continue;
        };
        let mut checked_out = false;
        let mut sparse_paths: Option<Vec<&str>> = None;
        for step in steps {
            let Some(uses) = step.get("uses").and_then(Value::as_str) else {
                continue;
            };
            if uses.starts_with("actions/checkout@") {
                checked_out = true;
                sparse_paths = step
                    .get("with")
                    .and_then(|w| w.get("sparse-checkout"))
                    .and_then(Value::as_str)
                    .map(|raw| {
                        raw.lines()
                            .map(str::trim)
                            .filter(|l| !l.is_empty())
                            .collect()
                    });
            } else if uses.starts_with("./") {
                if !checked_out {
                    return Err(format!(
                        "Job '{job_name}' invokes local action '{uses}' before 'actions/checkout'."
                    ));
                }
                if let Some(ref paths) = sparse_paths
                    && !sparse_checkout_covers_local_action(paths, uses)
                {
                    return Err(format!(
                        "Job '{job_name}' invokes local action '{uses}' outside its sparse-checkout paths."
                    ));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_validate_local_action_checkout_order_rejects_missing_checkout_and_sparse_omission() {
    let missing_checkout: Value = serde_saphyr::from_str(
        "jobs:\n  build:\n    steps:\n      - uses: ./.github/actions/setup-rust-env\n",
    )
    .expect("valid yaml");
    let err = validate_local_action_checkout_order(&missing_checkout)
        .expect_err("local action before checkout must fail");
    assert!(err.contains("before 'actions/checkout'"), "err: {err}");

    let missing_sparse: Value = serde_saphyr::from_str(
        "jobs:\n  deploy:\n    steps:\n      - uses: actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803\n        with:\n          sparse-checkout: |\n            papers\n            scripts/ci\n      - uses: ./.github/actions/verify-sha256sums\n",
    )
    .expect("valid yaml");
    let err = validate_local_action_checkout_order(&missing_sparse)
        .expect_err("local action omitted from sparse-checkout must fail");
    assert!(err.contains("sparse-checkout"), "err: {err}");
}

#[test]
fn test_ci_workflow_checks_out_before_local_actions() {
    let root = crate::manifest_cache::workspace_root_dir();
    for wf_rel in [
        ".github/workflows/ci.yml",
        ".github/workflows/ci-preflight.yml",
        ".github/workflows/ci-native.yml",
        ".github/workflows/ci-wasm.yml",
        ".github/workflows/ci-artifacts.yml",
        ".github/workflows/ci-pages.yml",
        ".github/workflows/ci-release.yml",
    ] {
        let raw = fs::read_to_string(root.join(wf_rel))
            .unwrap_or_else(|e| panic!("{wf_rel} must be readable: {e}"));
        let yaml: Value =
            serde_saphyr::from_str(&raw).unwrap_or_else(|e| panic!("{wf_rel} must be valid: {e}"));
        validate_local_action_checkout_order(&yaml).unwrap_or_else(|e| {
            panic!("all {wf_rel} jobs must run actions/checkout before invoking local actions: {e}")
        });
    }
}
