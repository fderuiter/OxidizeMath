use super::cargo_cache_tests::MODULAR_CI_WORKFLOWS;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn load_modular_workflows(root: &Path) -> BTreeMap<&'static str, (String, Value)> {
    let mut map = BTreeMap::new();
    for &rel in MODULAR_CI_WORKFLOWS {
        let raw = fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"))
            .replace("\r\n", "\n");
        let yaml: Value = serde_saphyr::from_str(&raw)
            .unwrap_or_else(|e| panic!("failed to parse {rel} as YAML: {e}"));
        map.insert(rel, (raw, yaml));
    }
    map
}

fn job_map<'a>(
    yaml: &'a Value,
    workflow: &str,
    job_id: &str,
) -> &'a serde_json::Map<String, Value> {
    yaml.get("jobs")
        .and_then(Value::as_object)
        .and_then(|jobs| jobs.get(job_id))
        .and_then(Value::as_object)
        .unwrap_or_else(|| panic!("{workflow} missing job '{job_id}'"))
}

fn job_steps<'a>(job: &'a serde_json::Map<String, Value>, job_id: &str) -> &'a [Value] {
    job.get("steps")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_else(|| panic!("job '{job_id}' missing steps array"))
}

fn job_needs<'a>(job: &'a serde_json::Map<String, Value>, job_id: &str) -> Vec<&'a str> {
    match job.get("needs") {
        Some(Value::String(single)) => vec![single.as_str()],
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .unwrap_or_else(|| panic!("job '{job_id}' has non-string needs entry"))
            })
            .collect(),
        _ => panic!("job '{job_id}' missing 'needs' declaration"),
    }
}

fn assert_required_workflow_commands(combined: &str) {
    for required_cmd in [
        "cargo build -p unified_verification",
        "cargo run -p unified_verification -- batch-static",
        "cargo run -p unified_verification -- check-release-tag",
        "cargo run -p unified_verification --features scientific --bin unified_verification_scientific -- verify-pyramid",
        "cargo run -p unified_verification --features scientific --bin unified_verification_scientific -- check-certificate",
        "check-release-tag --require-tag --github-output \"$GITHUB_OUTPUT\"",
        "cargo run -p unified_verification --features scientific --bin unified_verification_scientific -- verify-suite --coverage-only",
        "cargo run -p xtask -- ci-detect-changes --github-output \"$GITHUB_OUTPUT\"",
        "uses: ./.github/actions/setup-lean",
        "uses: ./.github/actions/setup-rust-env",
        "uses: ./.github/actions/verify-sha256sums",
        "cargo run -p xtask -- generate-overview --check",
    ] {
        assert!(
            combined.contains(required_cmd),
            "modular CI workflows missing expected command: {required_cmd}"
        );
    }
    assert!(
        !combined.contains("unified_verification --release"),
        "modular CI workflows must not pass --release to unified_verification"
    );
}

fn assert_static_and_dedup_parity(workflows: &BTreeMap<&'static str, (String, Value)>) {
    let combined: String = workflows
        .values()
        .map(|(raw, _)| raw.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert_required_workflow_commands(&combined);

    let mut saw_native_build = false;
    for (wf_rel, (_, yaml)) in workflows {
        let Some(jobs) = yaml.get("jobs").and_then(Value::as_object) else {
            continue;
        };
        for job in jobs.values() {
            for step in job
                .get("steps")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let name = step.get("name").and_then(Value::as_str).unwrap_or("");
                assert!(
                    !matches!(
                        name,
                        "Check Workspace (WASM)" | "Check Workspace Tests (WASM)"
                    ),
                    "{wf_rel} must not retain redundant step '{name}'"
                );
                if name == "Build (Native)"
                    && step.get("if").and_then(Value::as_str) == Some("runner.os != 'Linux'")
                {
                    saw_native_build = true;
                }
            }
        }
    }
    assert!(
        saw_native_build,
        "modular CI workflows missing 'Build (Native)' step gated on runner.os != 'Linux'"
    );

    let preflight = &workflows[".github/workflows/ci-preflight.yml"].1;
    let preflight_static = job_map(
        preflight,
        ".github/workflows/ci-preflight.yml",
        "preflight-static",
    );
    for step in job_steps(preflight_static, "preflight-static") {
        let run = step.get("run").and_then(Value::as_str).unwrap_or("");
        assert!(
            !run.contains("--features scientific"),
            "preflight-static must not invoke --features scientific"
        );
    }
}

fn assert_detect_changes_job(ci_raw: &str, ci_yaml: &Value) {
    assert!(
        !ci_raw.contains("No GUI or workspace manifest changes detected"),
        "stale package skip message must be updated"
    );
    let detect = job_map(ci_yaml, ".github/workflows/ci.yml", "detect-changes");
    assert_eq!(
        detect.get("timeout-minutes").and_then(Value::as_u64),
        Some(5)
    );
    let outputs = detect
        .get("outputs")
        .and_then(Value::as_object)
        .expect("detect-changes must define outputs");
    for key in [
        "docs_only",
        "rust_changed",
        "wasm_changed",
        "bindings_changed",
        "installer_changed",
        "papers_changed",
        "feature_matrix",
    ] {
        assert!(
            outputs.contains_key(key),
            "detect-changes missing output '{key}'"
        );
    }
    let detect_step = job_steps(detect, "detect-changes")
        .iter()
        .find(|s| {
            s.get("run").and_then(Value::as_str).is_some_and(|r| {
                r.contains(
                    "cargo run -p xtask -- ci-detect-changes --github-output \"$GITHUB_OUTPUT\"",
                )
            })
        })
        .expect("detect-changes must invoke xtask ci-detect-changes");
    let step_env = detect_step
        .get("env")
        .and_then(Value::as_object)
        .expect("detect-changes run step must bind env");
    for env_key in ["EVENT_NAME", "BASE_SHA", "HEAD_SHA"] {
        assert!(
            step_env.contains_key(env_key),
            "detect-changes must bind {env_key} in env:"
        );
    }
}

fn assert_artifacts_package_job(artifacts_yaml: &Value) {
    let pkg = job_map(
        artifacts_yaml,
        ".github/workflows/ci-artifacts.yml",
        "package",
    );
    let matrix_inc = pkg
        .get("strategy")
        .and_then(|s| s.get("matrix"))
        .and_then(|m| m.get("include"))
        .and_then(Value::as_str)
        .expect("package must define strategy.matrix.include");
    assert!(matrix_inc.contains("inputs.all_targets == 'true'"));
    let build_step = job_steps(pkg, "package")
        .iter()
        .find(|s| {
            s.get("run")
                .and_then(Value::as_str)
                .is_some_and(|r| r.contains("bash scripts/ci/package_installer.sh"))
        })
        .expect("package job must invoke bash scripts/ci/package_installer.sh");
    assert_eq!(
        build_step
            .get("env")
            .and_then(|e| e.get("MATRIX_TARGET"))
            .and_then(Value::as_str),
        Some("${{ matrix.target }}")
    );
}

fn assert_feature_matrix_dynamic(ci_yaml: &Value) {
    let fm = job_map(ci_yaml, ".github/workflows/ci.yml", "feature-matrix");
    assert_eq!(
        job_needs(fm, "feature-matrix"),
        vec!["detect-changes", "feature-matrix-seed"]
    );
    let matrix_feature = fm
        .get("strategy")
        .and_then(|s| s.get("matrix"))
        .and_then(|m| m.get("feature"))
        .and_then(Value::as_str)
        .expect("feature-matrix must define strategy.matrix.feature");
    assert!(matrix_feature.contains("fromJson(needs.detect-changes.outputs.feature_matrix)"));

    let serialized = serde_json::to_string(fm).expect("serialize feature-matrix job");
    assert!(!serialized.contains("cache_seed_feature"));
    for hardcoded in [
        "pure_math",
        "applied",
        "biology",
        "climate",
        "engineering",
        "epidemiology",
        "physics",
    ] {
        assert!(
            !serialized.contains(hardcoded),
            "feature-matrix must not hardcode domain '{hardcoded}'"
        );
    }
}

fn assert_parallel_caller_jobs(ci_yaml: &Value) {
    let wf = ".github/workflows/ci.yml";
    for (job_id, expected_uses, required_if_tokens) in [
        (
            "pre-flight",
            "./.github/workflows/ci-preflight.yml",
            &[][..],
        ),
        (
            "build-native",
            "./.github/workflows/ci-native.yml",
            &["needs.detect-changes.outputs.rust_changed == 'true'"][..],
        ),
        (
            "build-wasm",
            "./.github/workflows/ci-wasm.yml",
            &["needs.detect-changes.outputs.wasm_changed == 'true'"][..],
        ),
        (
            "compile-papers",
            "./.github/workflows/ci-artifacts.yml",
            &["needs.detect-changes.outputs.papers_changed == 'true'"][..],
        ),
        (
            "package",
            "./.github/workflows/ci-artifacts.yml",
            &[
                "needs.detect-changes.outputs.rust_changed == 'true'",
                "needs.detect-changes.outputs.installer_changed == 'true'",
            ][..],
        ),
        (
            "bindings",
            "./.github/workflows/bindings.yml",
            &["needs.detect-changes.outputs.bindings_changed == 'true'"][..],
        ),
    ] {
        let job = job_map(ci_yaml, wf, job_id);
        assert_eq!(job.get("uses").and_then(Value::as_str), Some(expected_uses));
        let cond = job.get("if").and_then(Value::as_str).unwrap_or("");
        for token in required_if_tokens {
            assert!(
                cond.contains(token),
                "job '{job_id}' condition missing '{token}': {cond}"
            );
        }
    }
    let pkg = job_map(ci_yaml, wf, "package");
    assert!(
        pkg.get("with")
            .and_then(Value::as_object)
            .is_some_and(|w| w.contains_key("all_targets")),
        "package caller must pass with.all_targets"
    );
}

const DEPLOY_PAGES_NEEDS: &[&str] = &[
    "pre-flight",
    "build-native",
    "build-wasm",
    "compile-papers",
    "feature-matrix",
];

const PUBLISH_RELEASE_NEEDS: &[&str] = &[
    "pre-flight",
    "build-native",
    "build-desktop",
    "build-wasm",
    "package",
    "compile-papers",
    "feature-matrix",
    "bindings",
];

fn assert_gate_and_deployment_dag(workflows: &BTreeMap<&'static str, (String, Value)>) {
    let wf = ".github/workflows/ci.yml";
    let ci_yaml = &workflows[wf].1;
    let ci_gate = job_map(ci_yaml, wf, "ci-gate");
    assert_eq!(ci_gate.get("name").and_then(Value::as_str), Some("CI Gate"));
    assert_eq!(
        ci_gate.get("if").and_then(Value::as_str),
        Some("${{ !cancelled() }}")
    );
    assert!(
        job_needs(ci_gate, "ci-gate").contains(&"build-desktop"),
        "ci-gate must depend on build-desktop"
    );

    for (name, callee_wf, expected_needs) in [
        (
            "deploy-pages",
            ".github/workflows/ci-pages.yml",
            DEPLOY_PAGES_NEEDS,
        ),
        (
            "publish-release",
            ".github/workflows/ci-release.yml",
            PUBLISH_RELEASE_NEEDS,
        ),
    ] {
        let job = job_map(ci_yaml, wf, name);
        let expected_uses = format!("./{callee_wf}");
        assert_eq!(
            job.get("uses").and_then(Value::as_str),
            Some(expected_uses.as_str())
        );
        assert_eq!(job_needs(job, name), expected_needs);
        assert_eq!(
            job.get("secrets").and_then(Value::as_str),
            Some("inherit"),
            "{wf} job '{name}' must declare `secrets: inherit`"
        );
        let callee_secrets = workflows[callee_wf]
            .1
            .get("on")
            .and_then(|o| o.get("workflow_call"))
            .and_then(|wc| wc.get("secrets"));
        assert!(
            callee_secrets.is_none(),
            "{callee_wf} must not declare on.workflow_call.secrets"
        );
    }
}

#[test]
fn test_modular_ci_workflow_contracts_via_parsed_yaml_maps() {
    let root = crate::workspace_root_dir();
    let workflows = load_modular_workflows(&root);
    assert_static_and_dedup_parity(&workflows);
    let (ci_raw, ci_yaml) = &workflows[".github/workflows/ci.yml"];
    let (_, artifacts_yaml) = &workflows[".github/workflows/ci-artifacts.yml"];
    assert_detect_changes_job(ci_raw, ci_yaml);
    assert_artifacts_package_job(artifacts_yaml);
    assert_feature_matrix_dynamic(ci_yaml);
    assert_parallel_caller_jobs(ci_yaml);
    assert_gate_and_deployment_dag(&workflows);
    assert_pr_matrix_fail_fast_contracts(&root);
}

fn load_workflow_yaml(root: &Path, rel: &str) -> Value {
    let raw = fs::read_to_string(root.join(rel))
        .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"))
        .replace("\r\n", "\n");
    serde_saphyr::from_str(&raw).unwrap_or_else(|e| panic!("failed to parse {rel} as YAML: {e}"))
}

fn assert_pr_matrix_fail_fast_contracts(root: &Path) {
    let expected = "${{ github.event_name == 'pull_request' }}";
    for (wf_rel, job_id) in [
        (".github/workflows/ci.yml", "feature-matrix"),
        (".github/workflows/codeql.yml", "analyze"),
        (".github/workflows/bindings.yml", "build-c-ffi"),
        (".github/workflows/bindings.yml", "build-python-wheels"),
        (".github/workflows/ci-artifacts.yml", "package"),
    ] {
        let yaml = load_workflow_yaml(root, wf_rel);
        let job = job_map(&yaml, wf_rel, job_id);
        let fail_fast = job
            .get("strategy")
            .and_then(|s| s.get("fail-fast"))
            .and_then(Value::as_str);
        assert_eq!(
            fail_fast,
            Some(expected),
            "{wf_rel} job '{job_id}' must use conditional PR fail-fast"
        );
    }

    let native_yaml = load_workflow_yaml(root, ".github/workflows/ci-native.yml");
    assert!(
        native_yaml
            .get("jobs")
            .and_then(Value::as_object)
            .is_some_and(|jobs| !jobs.contains_key("build-desktop")),
        "ci-native.yml must not define build-desktop after moving it to ci.yml"
    );

    let ci_yaml = load_workflow_yaml(root, ".github/workflows/ci.yml");
    let desktop = job_map(&ci_yaml, ".github/workflows/ci.yml", "build-desktop");
    assert!(
        desktop.get("continue-on-error").is_none(),
        "ci.yml build-desktop must not set continue-on-error"
    );
    assert_eq!(
        desktop
            .get("strategy")
            .and_then(|s| s.get("fail-fast"))
            .and_then(Value::as_bool),
        Some(false),
        "ci.yml build-desktop must retain fail-fast: false on non-PR runs"
    );
    let desktop_if = desktop.get("if").and_then(Value::as_str).unwrap_or("");
    assert!(
        desktop_if.contains("github.event_name != 'pull_request'")
            && desktop_if.contains("github.event_name != 'merge_group'"),
        "ci.yml build-desktop must exclude pull_request and merge_group: {desktop_if}"
    );
}

#[test]
fn test_setup_lean_windows_installer_contract() {
    let root = crate::workspace_root_dir();
    let action_rel = ".github/actions/setup-lean/action.yml";
    let action_yaml = load_workflow_yaml(&root, action_rel);
    let steps = action_yaml
        .get("runs")
        .and_then(|r| r.get("steps"))
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{action_rel} missing runs.steps array"));
    let run_script = steps
        .iter()
        .filter_map(|step| step.get("run").and_then(Value::as_str))
        .find(|script| script.contains("command -v elan"))
        .unwrap_or_else(|| panic!("{action_rel} missing Lean toolchain setup run step"));

    for required in [
        r#"[ "${RUNNER_OS_NAME:-}" = "Windows" ]"#,
        "elan-x86_64-pc-windows-msvc.zip",
        "299606d5465efeb44be5601366c4867e668ca0bad96cf3d4e25654f8e271853c",
        "sha256sum",
        "shasum",
        "cygpath -w",
        "Expand-Archive -LiteralPath $env:ELAN_ZIP_WIN -DestinationPath $env:ELAN_DIR_WIN -Force",
        "elan-init.exe",
    ] {
        assert!(
            run_script.contains(required),
            "{action_rel} Windows installer missing required token: {required}"
        );
    }
    for forbidden in ["unzip", "tar -xf"] {
        assert!(
            !run_script.contains(forbidden),
            "{action_rel} must not invoke '{forbidden}' on Windows runners"
        );
    }
}
