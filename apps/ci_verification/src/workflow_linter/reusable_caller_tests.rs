use super::*;

fn temp_repo(tag: &str) -> PathBuf {
    crate::test_utils::create_temp_test_dir(&format!("oxidize_reusable_caller_{tag}"))
}

fn write_file(root: &Path, rel: &str, content: &str) {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(full, content).unwrap();
}

#[test]
fn test_ignores_single_quoted_strings_and_dotted_inputs_or_github_properties() {
    let safe_yaml = r#"
jobs:
  verify:
    steps:
      - name: Safe literals and dotted step outputs
        env:
          INPUT_TARGET: ${{ inputs.target }}
          GITHUB_REF_NAME: ${{ github.ref_name }}
        run: |
          if [ "${{ matrix.mode == 'inputs' && matrix.kind != 'github' }}" = "true" ]; then
            echo "${{ 'it''s inputs.target and github.ref_name' }}"
          fi
          echo "${{ steps.meta.inputs }} ${{ steps.meta.github }} ${{ steps.meta.outputs.inputs }}"
          echo "$INPUT_TARGET $GITHUB_REF_NAME"
"#;
    let parsed: Value = serde_saphyr::from_str(safe_yaml).unwrap();
    assert_eq!(validate_run_script_expressions(&parsed), Ok(()));

    for unsafe_expr in [
        "echo \"${{ inputs.target }}\"",
        "echo \"${{ inputs['extra-files'] }}\"",
        "echo \"${{ steps[inputs.step_id].outputs.val }}\"",
        "echo \"${{ format('}}', inputs.untrusted) }}\"",
        "echo \"${{ format('}}', github.head_ref) }}\"",
    ] {
        let wf = format!("jobs:\n  bad:\n    steps:\n      - run: {unsafe_expr}\n");
        let yaml: Value = serde_saphyr::from_str(&wf).unwrap();
        assert!(
            validate_run_script_expressions(&yaml).is_err(),
            "expected rejection for: {unsafe_expr}"
        );
    }
}

#[test]
fn test_composite_action_scans_run_scripts_for_composite_and_steps_lists() {
    let repo = temp_repo("composite_steps");
    let wf_dir = repo.join(".github/workflows");

    // 1. Composite action binding inputs/github via env passes
    write_file(
        &repo,
        ".github/actions/safe-comp/action.yml",
        "name: Safe\nruns:\n  using: composite\n  steps:\n    - shell: bash\n      env:\n        IN_VAL: ${{ inputs.target }}\n        GH_SHA: ${{ github.sha }}\n      run: |\n        printf '%s:%s\\n' \"$IN_VAL\" \"$GH_SHA\"\n        echo \"${{ steps.meta.inputs }} ${{ 'inputs' }}\"\n",
    );
    assert!(lint_workflows_in_dir(&wf_dir, None));

    // 2. Direct ${{ inputs.* }} inside composite action fails
    write_file(
        &repo,
        ".github/actions/safe-comp/action.yml",
        "name: Unsafe Inputs\nruns:\n  using: composite\n  steps:\n    - name: Run target\n      shell: bash\n      run: cargo build --target ${{ inputs.target }}\n",
    );
    assert!(!lint_workflows_in_dir(&wf_dir, None));

    // 3. Non-composite action manifest that still defines a runs.steps list is also scanned
    write_file(
        &repo,
        ".github/actions/safe-comp/action.yml",
        "name: Steps Without Composite\nruns:\n  using: node20\n  main: index.js\n  steps:\n    - run: echo \"${{ inputs.extra }}\"\n",
    );
    let caller: Value = serde_saphyr::from_str(
        "jobs:\n  b:\n    steps:\n      - uses: ./.github/actions/safe-comp\n",
    )
    .unwrap();
    let err = validate_action_pinning_in_dir(&caller, &repo).unwrap_err();
    assert!(err.contains("inputs.extra"), "unexpected error: {err}");
    assert!(!lint_workflows_in_dir(&wf_dir, None));

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn test_job_uses_caller_exempts_and_rejects_timeout_minutes() {
    let valid_caller = r#"
name: Caller
permissions: read-all
concurrency: caller-ci
on: push
jobs:
  call-ext:
    uses: example-org/repo/.github/workflows/ci.yml@11bd71901bbe5b1630ceea73d27597364c9af683
  regular-job:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
"#;
    let valid_yaml: Value = serde_saphyr::from_str(valid_caller).unwrap();
    assert_eq!(validate_job_timeouts(&valid_yaml), Ok(()));

    let caller_with_timeout = r#"
jobs:
  call-ext:
    timeout-minutes: 10
    uses: example-org/repo/.github/workflows/ci.yml@11bd71901bbe5b1630ceea73d27597364c9af683
"#;
    let bad_yaml: Value = serde_saphyr::from_str(caller_with_timeout).unwrap();
    let err = validate_job_timeouts(&bad_yaml).expect_err("uses caller with timeout must fail");
    assert!(
        err.contains("call-ext") && err.contains("timeout-minutes"),
        "err: {err}"
    );

    let repo = temp_repo("caller_e2e");
    write_file(&repo, ".github/workflows/caller.yml", valid_caller);
    assert!(lint_workflows_in_dir(&repo.join(".github/workflows"), None));

    write_file(
        &repo,
        ".github/workflows/caller.yml",
        &format!(
            "name: Bad\npermissions: read-all\nconcurrency: c\non: push\n{caller_with_timeout}"
        ),
    );
    assert!(!lint_workflows_in_dir(
        &repo.join(".github/workflows"),
        None
    ));
    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn test_local_reusable_workflow_enforces_full_policy_checks() {
    let repo = temp_repo("reusable_full_checks");
    let caller: Value =
        serde_saphyr::from_str("jobs:\n  call:\n    uses: ./.github/workflows/reusable.yml\n")
            .unwrap();

    for (label, bad_reusable, expected_substr) in [
        (
            "missing permissions",
            "concurrency: c\non: workflow_call\njobs:\n  j:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n    steps:\n      - run: echo ok\n",
            "permissions",
        ),
        (
            "missing concurrency",
            "permissions: read-all\non: workflow_call\njobs:\n  j:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n    steps:\n      - run: echo ok\n",
            "concurrency",
        ),
        (
            "missing timeout",
            "permissions: read-all\nconcurrency: c\non: workflow_call\njobs:\n  j:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo ok\n",
            "timeout-minutes",
        ),
        (
            "unpinned action",
            "permissions: read-all\nconcurrency: c\non: workflow_call\njobs:\n  j:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n    steps:\n      - uses: actions/checkout@v4\n",
            "40-character commit hash",
        ),
        (
            "unsafe github expr",
            "permissions: read-all\nconcurrency: c\non: workflow_call\njobs:\n  j:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n    steps:\n      - run: echo \"${{ github.head_ref }}\"\n",
            "github.head_ref",
        ),
    ] {
        write_file(&repo, ".github/workflows/reusable.yml", bad_reusable);
        let err = validate_action_pinning_in_dir(&caller, &repo)
            .expect_err(&format!("expected failure for {label}"));
        assert!(
            err.contains(expected_substr),
            "case '{label}' got unexpected error: {err}"
        );
    }

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn test_local_reusable_workflow_forwards_exceptions_and_detects_cycles() {
    let repo = temp_repo("reusable_exceptions_cycles");
    let reusable_deploy = "permissions: read-all\nconcurrency: deploy\non: workflow_call\njobs:\n  deploy:\n    runs-on: ubuntu-latest\n    timeout-minutes: 10\n    permissions:\n      pages: write\n      id-token: write\n    steps:\n      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683\n";
    let caller_wf = "name: Caller\npermissions: read-all\nconcurrency: caller\non: push\njobs:\n  call-a:\n    uses: ./.github/workflows/reusable_deploy.yml\n  call-b:\n    uses: ./.github/workflows/reusable_deploy.yml\n";
    write_file(
        &repo,
        ".github/workflows/reusable_deploy.yml",
        reusable_deploy,
    );
    write_file(&repo, ".github/workflows/caller.yml", caller_wf);

    let caller_yaml: Value = serde_saphyr::from_str(caller_wf).unwrap();
    assert!(validate_action_pinning_in_dir(&caller_yaml, &repo).is_err());

    let whitelist = repo.join("verification_whitelist.toml");
    fs::write(
        &whitelist,
        "[[workflow_linter.exceptions]]\nworkflow = \".github/workflows/reusable_deploy.yml\"\njob = \"deploy\"\nallow_write = [\"pages\", \"id-token\"]\nreason = \"Pages reusable deploy\"\n",
    )
    .unwrap();
    let exceptions = load_workflow_exceptions(Some(&whitelist));
    assert_eq!(
        validate_action_pinning_with_exceptions(&caller_yaml, &repo, &exceptions),
        Ok(())
    );
    assert!(lint_workflows_in_dir(
        &repo.join(".github/workflows"),
        Some(&whitelist)
    ));

    // Mutual cycle: cycle_a.yml <-> cycle_b.yml must fail cleanly via PinningState
    write_file(
        &repo,
        ".github/workflows/cycle_a.yml",
        "permissions: read-all\nconcurrency: a\non: workflow_call\njobs:\n  to-b:\n    uses: ./.github/workflows/cycle_b.yml\n",
    );
    write_file(
        &repo,
        ".github/workflows/cycle_b.yml",
        "permissions: read-all\nconcurrency: b\non: workflow_call\njobs:\n  to-a:\n    uses: ./.github/workflows/cycle_a.yml\n",
    );
    let cyc_caller: Value =
        serde_saphyr::from_str("jobs:\n  start:\n    uses: ./.github/workflows/cycle_a.yml\n")
            .unwrap();
    let cyc_err = validate_action_pinning_in_dir(&cyc_caller, &repo).unwrap_err();
    assert!(cyc_err.contains("Cyclic"), "err: {cyc_err}");

    let _ = fs::remove_dir_all(&repo);
}

fn assert_workflow_least_privilege_and_pins(root: &Path, wf_rel: &str) {
    let ci_raw =
        fs::read_to_string(root.join(wf_rel)).unwrap_or_else(|e| panic!("{wf_rel} readable: {e}"));
    for deprecated_node20_or_branch_sha in [
        "11bd71901bbe5b1630ceea73d27597364c9af683",
        "0057852bfaa89a56745cba8c7296529d2fc39830",
        "ea165f8d65b6e75b540449e92b4886f43607fa02",
        "cc203385981b70ca67e1cc392babf9cc229d5806",
        "56afc609e74202658d3ffba0e8f6dda462b719fa",
        "d6db90164ac5ed86f2b6aed7e0febac5b3c0c03e",
        "cf4ad43b2ea507679a5c66685b7225ca7510eafc",
    ] {
        assert!(
            !ci_raw.contains(deprecated_node20_or_branch_sha),
            "Deprecated Node 20 or untagged branch SHA must not appear in {wf_rel}: {deprecated_node20_or_branch_sha}"
        );
    }

    let ci_yaml: Value =
        serde_saphyr::from_str(&ci_raw).unwrap_or_else(|e| panic!("valid {wf_rel}: {e}"));
    let root_perms = ci_yaml["permissions"].as_object().unwrap_or_else(|| {
        panic!("{wf_rel} root permissions must be a least-privilege scope mapping")
    });
    assert!(
        root_perms.is_empty(),
        "{wf_rel} root permissions must be empty (`permissions: {{}}`) with per-job least-privilege grants"
    );

    for (job_name, job_val) in ci_yaml["jobs"].as_object().expect("jobs mapping") {
        if let Some(steps) = job_val.get("steps").and_then(Value::as_array) {
            for step in steps {
                if let Some(run_script) = step.get("run").and_then(Value::as_str) {
                    assert!(
                        !run_script.contains("${{"),
                        "{wf_rel} job '{job_name}' run script must bind dynamic values via env: instead of interpolating '${{{{' directly:\n{run_script}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_repo_workflows_enforce_least_privilege_node24_pins_and_env_bound_runs() {
    let root = crate::workspace_root_dir();
    for wf_rel in [
        ".github/workflows/ci.yml",
        ".github/workflows/ci-preflight.yml",
        ".github/workflows/ci-native.yml",
        ".github/workflows/ci-wasm.yml",
        ".github/workflows/ci-artifacts.yml",
        ".github/workflows/ci-pages.yml",
        ".github/workflows/ci-release.yml",
    ] {
        assert_workflow_least_privilege_and_pins(&root, wf_rel);
    }

    for action_rel in [
        ".github/actions/cargo-cache/action.yml",
        ".github/actions/ci-tool-cache/action.yml",
    ] {
        let act_raw = fs::read_to_string(root.join(action_rel)).expect("action.yml readable");
        let act_yaml: Value = serde_saphyr::from_str(&act_raw).expect("valid action.yml");
        for step in act_yaml["runs"]["steps"]
            .as_array()
            .expect("composite steps")
        {
            if let Some(run_script) = step.get("run").and_then(Value::as_str) {
                assert!(
                    !run_script.contains("${{"),
                    "{action_rel} run script must not interpolate '${{{{' directly:\n{run_script}"
                );
            }
        }
    }
}

fn perm_rank(level: Option<&str>) -> u8 {
    match level {
        Some("write") => 2,
        Some("read") => 1,
        _ => 0,
    }
}

#[test]
fn test_ci_reusable_caller_permission_ceilings_compatible() {
    let root = crate::workspace_root_dir();
    let ci_raw = fs::read_to_string(root.join(".github/workflows/ci.yml")).expect("read ci.yml");
    let ci_yaml: Value = serde_saphyr::from_str(&ci_raw).expect("valid ci.yml");
    for (caller_name, caller_job) in ci_yaml["jobs"].as_object().expect("ci jobs") {
        let Some(uses) = caller_job.get("uses").and_then(Value::as_str) else {
            continue;
        };
        let Some(rel_path) = uses.strip_prefix("./") else {
            continue;
        };
        let caller_perms = caller_job["permissions"]
            .as_object()
            .unwrap_or_else(|| panic!("caller '{caller_name}' must declare permissions"));
        let callee_raw = fs::read_to_string(root.join(rel_path)).expect("read callee");
        let callee_yaml: Value = serde_saphyr::from_str(&callee_raw).expect("valid callee");
        for (callee_name, callee_job) in callee_yaml["jobs"].as_object().expect("callee jobs") {
            let Some(callee_perms) = callee_job.get("permissions").and_then(Value::as_object)
            else {
                continue;
            };
            for (scope, req) in callee_perms {
                let granted = caller_perms.get(scope).and_then(Value::as_str);
                assert!(
                    perm_rank(granted) >= perm_rank(req.as_str()),
                    "caller '{caller_name}' grants {scope}={granted:?}, but '{rel_path}:{callee_name}' requires {req}"
                );
            }
        }
    }
}

#[cfg(unix)]
pub(super) fn run_ci_gate_script(script: &str, overrides: &[(&str, &str)]) -> bool {
    let mut cmd = std::process::Command::new("bash");
    cmd.arg("-c").arg(script);
    let defaults = [
        ("EVENT_NAME", "pull_request"),
        ("DOCS_ONLY", "false"),
        ("RUST_CHANGED", "true"),
        ("WASM_CHANGED", "true"),
        ("BINDINGS_CHANGED", "false"),
        ("INSTALLER_CHANGED", "false"),
        ("PAPERS_CHANGED", "false"),
        ("RES_DETECT", "success"),
        ("RES_PREFLIGHT", "success"),
        ("RES_NATIVE", "success"),
        ("RES_DESKTOP", "skipped"),
        ("RES_WASM", "success"),
        ("RES_PAPERS", "skipped"),
        ("RES_SEED", "success"),
        ("RES_MATRIX", "success"),
        ("RES_PACKAGE", "success"),
        ("RES_BINDINGS", "skipped"),
    ];
    for (k, v) in defaults.into_iter().chain(overrides.iter().copied()) {
        cmd.env(k, v);
    }
    cmd.output().expect("run ci-gate").status.success()
}

#[test]
#[cfg(unix)]
fn test_ci_gate_validates_scope_outputs_and_job_results() {
    let root = crate::workspace_root_dir();
    let ci_raw = fs::read_to_string(root.join(".github/workflows/ci.yml")).expect("read ci.yml");
    let ci_yaml: Value = serde_saphyr::from_str(&ci_raw).expect("valid ci.yml");
    let script = ci_yaml["jobs"]["ci-gate"]["steps"][0]["run"]
        .as_str()
        .expect("ci-gate script");

    assert!(run_ci_gate_script(script, &[]));
    assert!(run_ci_gate_script(script, &[("RES_SEED", "skipped")]));
    assert!(!run_ci_gate_script(script, &[("RES_SEED", "failure")]));
    assert!(!run_ci_gate_script(script, &[("RES_PACKAGE", "skipped")]));
    assert!(!run_ci_gate_script(script, &[("RUST_CHANGED", "")]));
    assert!(!run_ci_gate_script(script, &[("DOCS_ONLY", "maybe")]));
    assert!(!run_ci_gate_script(script, &[("DOCS_ONLY", "true")]));
    assert!(!run_ci_gate_script(script, &[("RES_NATIVE", "failure")]));
    assert!(!run_ci_gate_script(script, &[("RES_WASM", "cancelled")]));
    assert!(!run_ci_gate_script(script, &[("RES_DETECT", "skipped")]));
    assert!(!run_ci_gate_script(script, &[("RES_PREFLIGHT", "")]));

    let docs_only = [
        ("DOCS_ONLY", "true"),
        ("RUST_CHANGED", "false"),
        ("WASM_CHANGED", "false"),
        ("RES_NATIVE", "skipped"),
        ("RES_WASM", "skipped"),
        ("RES_SEED", "skipped"),
        ("RES_MATRIX", "skipped"),
        ("RES_PACKAGE", "skipped"),
    ];
    assert!(run_ci_gate_script(script, &docs_only));

    let merge_ok = [
        ("EVENT_NAME", "merge_group"),
        ("RES_PAPERS", "success"),
        ("RES_BINDINGS", "success"),
    ];
    assert!(run_ci_gate_script(script, &merge_ok));
    let merge_skip_papers = [("EVENT_NAME", "merge_group"), ("RES_PAPERS", "skipped")];
    assert!(!run_ci_gate_script(script, &merge_skip_papers));
    let mut merge_skip_seed = merge_ok.to_vec();
    merge_skip_seed.push(("RES_SEED", "skipped"));
    assert!(!run_ci_gate_script(script, &merge_skip_seed));
}

#[test]
#[cfg(unix)]
fn test_owner_approval_blocks_on_paginated_api_failure() {
    use std::os::unix::fs::PermissionsExt;

    let root = crate::workspace_root_dir();
    let wf_raw = fs::read_to_string(root.join(".github/workflows/owner-approval.yml"))
        .expect("read owner-approval.yml");
    let wf_yaml: Value = serde_saphyr::from_str(&wf_raw).expect("valid owner-approval.yml");
    let script = wf_yaml["jobs"]["owner-approval"]["steps"][0]["run"]
        .as_str()
        .expect("owner-approval script");

    let repo = temp_repo("owner_approval_pagination");
    let bin_dir = repo.join("bin");
    fs::create_dir_all(&bin_dir).unwrap();
    let gh_mock = bin_dir.join("gh");
    fs::write(
        &gh_mock,
        "#!/usr/bin/env bash\nprintf '%b' \"$MOCK_REVIEWS\"\nexit \"$MOCK_EXIT\"\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&gh_mock).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&gh_mock, perms).unwrap();
    let path_env = format!("{}:{}", bin_dir.display(), std::env::var("PATH").unwrap());

    let run_case = |reviews: &str, code: &str| {
        std::process::Command::new("bash")
            .arg("-c")
            .arg(script)
            .env("PATH", &path_env)
            .env("OWNER", "fderuiter")
            .env("REPO", "fderuiter/OxidizeMath")
            .env("PR_NUMBER", "2044")
            .env("PR_AUTHOR", "google-labs-stitch[bot]")
            .env("MOCK_REVIEWS", reviews)
            .env("MOCK_EXIT", code)
            .output()
            .expect("run owner-approval")
    };

    let partial = run_case("APPROVED\n", "1");
    assert!(!partial.status.success(), "pagination failure must block");
    let ok = run_case("CHANGES_REQUESTED\nAPPROVED\n", "0");
    assert!(ok.status.success(), "complete approval must pass");
    let superseded = run_case("APPROVED\nCHANGES_REQUESTED\n", "0");
    assert!(
        !superseded.status.success(),
        "superseded approval must fail"
    );

    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn test_owner_approval_workflow_contract() {
    let path = crate::workspace_root_dir().join(".github/workflows/owner-approval.yml");
    let wf: Value = serde_saphyr::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let (on, job) = (&wf["on"], &wf["jobs"]["owner-approval"]);
    let pr = ["opened", "reopened", "synchronize", "ready_for_review"];
    let rev = ["submitted", "edited", "dismissed"];
    assert!(on.get("pull_request_target").is_none());
    assert_eq!(on["pull_request"]["types"], serde_json::json!(pr));
    assert_eq!(on["pull_request_review"]["types"], serde_json::json!(rev));
    assert_eq!(wf["permissions"], serde_json::json!({}));
    assert_eq!(job["name"], "Owner Approval");
    let pr_read = serde_json::json!({"pull-requests": "read"});
    assert_eq!(job["permissions"], pr_read);
}
