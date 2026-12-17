use super::*;
use std::env;
use std::sync::atomic::{AtomicUsize, Ordering};

static COE_TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[test]
fn test_validate_continue_on_error_allows_absent_and_explicit_false() {
    let yaml: Value = serde_saphyr::from_str(
        "jobs:\n  clean:\n    runs-on: ubuntu-latest\n    steps:\n      - name: Run tests\n        run: echo ok\n  explicit_false:\n    runs-on: ubuntu-latest\n    continue-on-error: false\n    steps:\n      - name: Strict step\n        continue-on-error: false\n        run: echo strict\n",
    )
    .expect("valid yaml");
    assert_eq!(continue_on_error::validate_continue_on_error(&yaml), Ok(()));
}

#[test]
fn test_validate_continue_on_error_rejects_job_true_and_expression() {
    let job_true: Value = serde_saphyr::from_str(
        "jobs:\n  desktop:\n    runs-on: macos-latest\n    continue-on-error: true\n    steps:\n      - run: echo ok\n",
    )
    .expect("valid yaml");
    let err = continue_on_error::validate_continue_on_error(&job_true)
        .expect_err("job continue-on-error: true must fail");
    assert!(err.contains("Job 'desktop'"), "err: {err}");
    assert!(err.contains("continue-on-error"), "err: {err}");

    let job_expr: Value = serde_saphyr::from_str(
        "jobs:\n  desktop:\n    runs-on: windows-latest\n    continue-on-error: ${{ !startsWith(github.ref, 'refs/tags/v') }}\n    steps:\n      - run: echo ok\n",
    )
    .expect("valid yaml");
    let err = continue_on_error::validate_continue_on_error(&job_expr)
        .expect_err("job continue-on-error expression must fail");
    assert!(err.contains("Job 'desktop'"), "err: {err}");
    assert!(err.contains("startsWith"), "err: {err}");
}

#[test]
fn test_validate_continue_on_error_rejects_step_true_and_expression() {
    let named_step: Value = serde_saphyr::from_str(
        "jobs:\n  lint:\n    runs-on: ubuntu-latest\n    steps:\n      - name: Flaky Clippy\n        continue-on-error: true\n        run: cargo clippy\n",
    )
    .expect("valid yaml");
    let err = continue_on_error::validate_continue_on_error(&named_step)
        .expect_err("step continue-on-error: true must fail");
    assert!(err.contains("Job 'lint'"), "err: {err}");
    assert!(err.contains("step 'Flaky Clippy'"), "err: {err}");

    let unnamed_step: Value = serde_saphyr::from_str(
        "jobs:\n  lint:\n    runs-on: ubuntu-latest\n    steps:\n      - continue-on-error: ${{ inputs.allow_failure }}\n        run: cargo test\n",
    )
    .expect("valid yaml");
    let err = continue_on_error::validate_continue_on_error(&unnamed_step)
        .expect_err("step continue-on-error expression must fail");
    assert!(err.contains("Job 'lint'"), "err: {err}");
    assert!(err.contains("step #1"), "err: {err}");
}

#[test]
fn test_lint_workflows_in_dir_rejects_continue_on_error() {
    let id = COE_TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
    let temp_root =
        env::temp_dir().join(format!("oxidize_wf_coe_test_{}_{}", std::process::id(), id));
    let wf_dir = temp_root.join(".github").join("workflows");
    fs::create_dir_all(&wf_dir).unwrap();

    let bad_wf = "name: Bad\npermissions: read-all\nconcurrency:\n  group: ci\njobs:\n  test:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n    continue-on-error: ${{ !startsWith(github.ref, 'refs/tags/v') }}\n    steps:\n      - run: echo ok\n";
    let bad_path = wf_dir.join("bad_coe.yml");
    fs::write(&bad_path, bad_wf).unwrap();
    assert!(
        !lint_workflows_in_dir(&wf_dir, None),
        "Workflow with continue-on-error expression must fail lint_workflows_in_dir"
    );

    let ok_wf = "name: Ok\npermissions: read-all\nconcurrency:\n  group: ci\njobs:\n  test:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n    steps:\n      - run: echo ok\n";
    fs::write(&bad_path, ok_wf).unwrap();
    assert!(
        lint_workflows_in_dir(&wf_dir, None),
        "Workflow without continue-on-error must pass lint_workflows_in_dir"
    );

    let _ = fs::remove_dir_all(&temp_root);
}

#[test]
#[cfg(unix)]
fn test_ci_gate_requires_build_desktop_outside_pr_and_merge_group() {
    let root = crate::workspace_root_dir();
    let ci_raw = fs::read_to_string(root.join(".github/workflows/ci.yml")).expect("read ci.yml");
    let ci_yaml: Value = serde_saphyr::from_str(&ci_raw).expect("valid ci.yml");
    let script = ci_yaml["jobs"]["ci-gate"]["steps"][0]["run"]
        .as_str()
        .expect("ci-gate script");

    for event in ["push", "schedule", "workflow_dispatch"] {
        let ok = [
            ("EVENT_NAME", event),
            ("RES_DESKTOP", "success"),
            ("RES_PAPERS", "success"),
            ("RES_BINDINGS", "success"),
        ];
        assert!(
            reusable_caller_tests::run_ci_gate_script(script, &ok),
            "ci-gate must pass on {event} when build-desktop succeeds"
        );
        for bad in ["failure", "skipped", "cancelled"] {
            let mut fail = ok;
            fail[1] = ("RES_DESKTOP", bad);
            assert!(
                !reusable_caller_tests::run_ci_gate_script(script, &fail),
                "ci-gate must fail on {event} when build-desktop is {bad}"
            );
        }
    }

    for (event, extra) in [("pull_request", "skipped"), ("merge_group", "success")] {
        let skipped = [
            ("EVENT_NAME", event),
            ("RES_DESKTOP", "skipped"),
            ("RES_PAPERS", extra),
            ("RES_BINDINGS", extra),
        ];
        assert!(
            reusable_caller_tests::run_ci_gate_script(script, &skipped),
            "ci-gate must allow skipped build-desktop on {event}"
        );
        let mut failed = skipped;
        failed[1] = ("RES_DESKTOP", "failure");
        assert!(
            !reusable_caller_tests::run_ci_gate_script(script, &failed),
            "ci-gate must still fail on {event} if build-desktop fails"
        );
    }
}
