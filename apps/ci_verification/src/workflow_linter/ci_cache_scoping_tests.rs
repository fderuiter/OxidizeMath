use super::{MODULAR_CI_WORKFLOWS, is_truthy_yaml_flag};
use serde_json::Value;
use std::fs;
use std::path::Path;

fn assert_rust_toolchain_pin_parity(root: &Path, workflows: &[(&str, Value)]) {
    let raw = fs::read_to_string(root.join("rust-toolchain.toml")).expect("read rust-toolchain");
    let toml: toml::Value = toml::from_str(&raw).expect("valid rust-toolchain.toml");
    let channel = toml["toolchain"]["channel"]
        .as_str()
        .expect("toolchain.channel");
    let parts: Vec<&str> = channel.split('.').collect();
    assert!(
        parts.len() == 3
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit())),
        "rust-toolchain.toml channel must be MAJOR.MINOR.PATCH, got: {channel}"
    );

    let mut setup_env_count = 0usize;
    for (wf_rel, wf_yaml) in workflows {
        for (job_name, job_val) in wf_yaml["jobs"].as_object().expect("jobs mapping") {
            let steps = job_val
                .get("steps")
                .and_then(Value::as_array)
                .into_iter()
                .flatten();
            for uses in steps.filter_map(|s| s.get("uses").and_then(Value::as_str)) {
                assert!(
                    !uses.starts_with("dtolnay/rust-toolchain@"),
                    "{wf_rel} job '{job_name}' must use ./.github/actions/setup-rust-env"
                );
                if uses == "./.github/actions/setup-rust-env" {
                    setup_env_count += 1;
                }
            }
        }
    }
    assert!(
        setup_env_count >= 12,
        "Expected >= 12 setup-rust-env steps, got {setup_env_count}"
    );
}

fn find_job_setup_rust_step<'a>(workflows: &'a [(&str, Value)], job: &str) -> &'a Value {
    workflows
        .iter()
        .filter_map(|(_, wf)| wf["jobs"][job]["steps"].as_array())
        .flatten()
        .find(|s| s.get("uses").and_then(Value::as_str) == Some("./.github/actions/setup-rust-env"))
        .unwrap_or_else(|| panic!("{job} must use ./.github/actions/setup-rust-env"))
}

fn assert_feature_matrix_cache_seeding(workflows: &[(&str, Value)], ci_yaml: &Value) {
    let seed_if = ci_yaml["jobs"]["feature-matrix-seed"]["if"]
        .as_str()
        .expect("feature-matrix-seed must define if");
    assert_eq!(seed_if.trim(), "github.event_name != 'pull_request'");
    let seed = find_job_setup_rust_step(workflows, "feature-matrix-seed");
    assert_eq!(seed["id"].as_str(), Some("rust-env"));
    assert_eq!(
        seed["with"]["cache-scope"].as_str(),
        Some("features-shared")
    );
    assert_eq!(seed["with"]["cache-profile"].as_str(), Some("dev"));
    assert_eq!(seed["with"]["cache-restore-only"].as_str(), Some("false"));

    let seed_run = ci_yaml["jobs"]["feature-matrix-seed"]["steps"]
        .as_array()
        .expect("feature-matrix-seed must define steps")
        .iter()
        .find(|s| {
            s.get("if").and_then(Value::as_str)
                == Some("steps.rust-env.outputs.target-cache-hit != 'true'")
        })
        .and_then(|s| s.get("run").and_then(Value::as_str))
        .expect("feature-matrix-seed must warm shared cache");
    for cmd in [
        "cargo build -p xtask",
        "cargo test -p oxidizemath --no-run --no-default-features --features runtime-metrics",
        "cargo test -p math_explorer --no-run --no-default-features --lib --benches",
        "cargo clippy --no-deps -p math_explorer_gui --lib --bins --tests --no-default-features -- -D warnings",
    ] {
        assert!(seed_run.contains(cmd), "missing seed cmd: {cmd}");
    }
    for bad in ["--all-features", "cargo check -p math_explorer_gui"] {
        assert!(!seed_run.contains(bad), "forbidden seed cmd: {bad}");
    }

    let fm_if = ci_yaml["jobs"]["feature-matrix"]["if"]
        .as_str()
        .expect("feature-matrix must define if");
    for tok in [
        "!cancelled()",
        "needs.detect-changes.result == 'success'",
        "needs.feature-matrix-seed.result == 'success'",
        "needs.feature-matrix-seed.result == 'skipped'",
    ] {
        assert!(fm_if.contains(tok), "feature-matrix if missing {tok}");
    }
    let fm = find_job_setup_rust_step(workflows, "feature-matrix");
    assert_eq!(fm["with"]["cache-scope"].as_str(), Some("features-shared"));
    assert_eq!(fm["with"]["cache-profile"].as_str(), Some("dev"));
    assert_eq!(fm["with"]["cache-restore-only"].as_str(), Some("true"));
    let fm_steps = ci_yaml["jobs"]["feature-matrix"]["steps"]
        .as_array()
        .expect("feature-matrix must define steps");
    assert!(
        !fm_steps
            .iter()
            .any(|s| s.get("name").and_then(Value::as_str) == Some("Seed Shared Feature Cache")),
        "feature-matrix must not contain an inline Seed Shared Feature Cache step"
    );
}

fn assert_ci_cache_scoping_and_seeding(workflows: &[(&str, Value)], ci_yaml: &Value) {
    let jobs = "preflight-static preflight-scientific preflight-docs preflight-nostd \
                native-lint-bench native-coverage build-desktop build-wasm \
                feature-matrix-seed feature-matrix package";
    for job in jobs.split_whitespace() {
        let step = find_job_setup_rust_step(workflows, job);
        assert!(step["with"].get("extra-files").is_none(), "{job}");
    }
    let papers = find_job_setup_rust_step(workflows, "compile-papers");
    assert!(papers["with"].get("extra-files").is_none());
    let manifests: Vec<&str> = papers["with"]["cache-manifest-files"]
        .as_str()
        .expect("compile-papers cache-manifest-files")
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        manifests,
        [
            "Cargo.toml",
            "apps/xtask/Cargo.toml",
            "apps/unified_verification/Cargo.toml",
            "crates/01_pure/oxidize_traceability/Cargo.toml",
        ]
    );
    assert_feature_matrix_cache_seeding(workflows, ci_yaml);
    let pf = &find_job_setup_rust_step(workflows, "preflight-static")["with"];
    assert_eq!(pf["cache-restore-only"].as_str(), Some("true"));
    let lb = &find_job_setup_rust_step(workflows, "native-lint-bench")["with"];
    assert!(!is_truthy_yaml_flag(lb.get("cache-restore-only")));
}

#[test]
fn test_ci_workflow_shares_feature_matrix_cache_and_caches_pinned_tools() {
    let root = crate::workspace_root_dir();
    let mut workflows = Vec::new();
    let mut combined = String::new();
    for &wf_rel in MODULAR_CI_WORKFLOWS {
        let content = fs::read_to_string(root.join(wf_rel)).expect("workflow readable");
        let yaml: Value = serde_saphyr::from_str(&content).expect("valid workflow YAML");
        assert_eq!(
            yaml["env"]["CARGO_INCREMENTAL"].as_str(),
            Some("0"),
            "{wf_rel}"
        );
        combined.push_str(&content);
        workflows.push((wf_rel, yaml));
    }
    assert_rust_toolchain_pin_parity(&root, &workflows);
    assert_ci_cache_scoping_and_seeding(&workflows, &workflows[0].1);
    let wasm_action = fs::read_to_string(root.join(".github/actions/setup-wasm-web/action.yml"))
        .expect("setup-wasm-web action.yml readable");
    for expected in [
        "tool: cargo-llvm-cov",
        "tool: cargo-packager",
        "uses: ./.github/actions/setup-wasm-web",
    ] {
        assert!(
            combined.contains(expected),
            "modular CI workflows missing {expected}"
        );
    }
    for expected in [
        "tool: trunk",
        "tool: wasm-bindgen-cli",
        "path: ~/.cache/trunk",
        "uses: ./.github/actions/setup-playwright",
    ] {
        assert!(
            wasm_action.contains(expected),
            "setup-wasm-web action missing {expected}"
        );
    }
}
