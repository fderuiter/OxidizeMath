use super::*;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::HashSet;

#[test]
fn test_cargo_cache_action_pins_v5_node24_and_hashes_cargo_toml() {
    let root = crate::manifest_cache::workspace_root_dir();
    let content = fs::read_to_string(root.join(".github/actions/cargo-cache/action.yml"))
        .expect("cargo-cache action.yml should be readable");
    for sha in [
        "6f8efc29b200d32929f49075959781ed54ec270c",
        "0057852bfaa89a56745cba8c7296529d2fc39830",
    ] {
        assert!(!content.contains(sha), "Deprecated cache SHA {sha}");
    }
    let yaml: Value =
        serde_saphyr::from_str(&content).expect("cargo-cache action.yml must be valid YAML");
    let steps = yaml["runs"]["steps"]
        .as_array()
        .expect("composite action must define runs.steps");
    assert_cargo_cache_inputs_and_env(&yaml, steps);
    assert_cargo_cache_uses_steps(steps);
    let hit_val = yaml["outputs"]["target-cache-hit"]["value"]
        .as_str()
        .expect("cargo-cache action.yml must expose outputs.target-cache-hit");
    assert!(
        hit_val.contains("steps.target-cache.outputs.cache-hit"),
        "target-cache-hit output must derive from target-cache step: {hit_val}"
    );
}

fn non_empty_lines(raw: &str) -> Vec<&str> {
    raw.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect()
}

fn assert_cargo_cache_inputs_and_env(yaml: &Value, steps: &[Value]) {
    let inputs = yaml.get("inputs").expect("cargo-cache must define inputs");
    assert!(
        inputs.get("restore-only").is_some(),
        "missing restore-only input"
    );
    let default_raw = inputs["manifest-files"]["default"]
        .as_str()
        .expect("manifest-files input must define a default");
    assert_eq!(
        non_empty_lines(default_raw),
        vec!["Cargo.toml", "**/Cargo.toml"]
    );

    let env_map = steps[0]
        .get("env")
        .expect("cache-meta step must define env");
    let lock_hash_expr = env_map["LOCK_AND_CONFIG_HASH"]
        .as_str()
        .expect("cache-meta step must bind LOCK_AND_CONFIG_HASH in env");
    for pattern in ["'Cargo.lock'", "'**/Cargo.lock'", "'.cargo/config.toml'"] {
        assert!(
            lock_hash_expr.contains(pattern),
            "LOCK_AND_CONFIG_HASH must hash {pattern}"
        );
    }
    assert!(
        !lock_hash_expr.contains("Trunk.toml"),
        "LOCK_AND_CONFIG_HASH must not hash Trunk.toml"
    );

    let manifest_expr = env_map["MANIFEST_FILES_HASH"]
        .as_str()
        .expect("cache-meta step must bind MANIFEST_FILES_HASH in env");
    assert!(manifest_expr.contains("hashFiles(inputs.manifest-files)"));

    let gui_dir = oxidize_traceability::workspace::find_package_member_path_std(
        &crate::manifest_cache::workspace_root_dir(),
        "math_explorer_gui",
    )
    .unwrap_or_else(|| "apps/math_explorer_gui".to_string());
    let trunk_hash = format!("hashFiles('{gui_dir}/Trunk.toml')");
    let trunk_expr = env_map["TRUNK_CONFIG_HASH"]
        .as_str()
        .expect("cache-meta step must bind TRUNK_CONFIG_HASH in env");
    assert!(
        trunk_expr.contains("inputs.target == 'wasm32-unknown-unknown'")
            && trunk_expr.contains(&trunk_hash),
        "TRUNK_CONFIG_HASH must hash {gui_dir}/Trunk.toml only for wasm32-unknown-unknown"
    );
}

fn assert_target_restore_keys_fallback(step: &Value) {
    let restore_keys = step["with"]["restore-keys"]
        .as_str()
        .expect("target cache step must define restore-keys");
    let prefixes = non_empty_lines(restore_keys);
    assert_eq!(
        prefixes.len(),
        2,
        "expected 2 restore-keys, got: {prefixes:?}"
    );
    assert!(prefixes[0].ends_with("-${{ steps.cache-meta.outputs.compiler-hash }}-"));
    assert!(
        prefixes[1].ends_with("-${{ steps.cache-meta.outputs.target }}-")
            && !prefixes[1].contains("compiler-hash")
    );
}

fn assert_cargo_cache_uses_steps(steps: &[Value]) {
    let uses_steps: Vec<&Value> = steps.iter().filter(|s| s.get("uses").is_some()).collect();
    assert_eq!(
        uses_steps.len(),
        4,
        "Expected read-write and restore-only steps for registry and target caches"
    );
    let mut target_step_count = 0usize;
    for step in uses_steps {
        let uses_str = step.get("uses").and_then(Value::as_str).unwrap_or_default();
        assert!(
            matches!(
                uses_str,
                "actions/cache@caa296126883cff596d87d8935842f9db880ef25"
                    | "actions/cache/restore@caa296126883cff596d87d8935842f9db880ef25"
            ),
            "Unexpected action pin in cargo-cache: {uses_str}"
        );
        let cache_paths = step["with"]["path"].as_str().unwrap_or_default();
        assert!(
            !cache_paths.contains(".cargo/bin"),
            "must never cache ~/.cargo/bin"
        );
        if cache_paths.contains("target/") {
            target_step_count += 1;
            let lines: Vec<&str> = cache_paths.lines().map(str::trim).collect();
            for excluded in [
                "!target/incremental/",
                "!target/doc/",
                "!target/llvm-cov-target/",
                "!target/package/",
                "!target/tmp/",
                "!target/verification/",
            ] {
                assert!(lines.contains(&excluded), "missing exclusion {excluded}");
            }
            assert_target_restore_keys_fallback(step);
        }
    }
    assert_eq!(target_step_count, 2, "Expected two target cache steps");
}

#[test]
fn test_ci_tool_cache_action_isolates_binaries_outside_cargo_bin() {
    let root = crate::manifest_cache::workspace_root_dir();
    let action_path = root.join(".github/actions/ci-tool-cache/action.yml");
    let content =
        fs::read_to_string(&action_path).expect("ci-tool-cache action.yml should be readable");
    let yaml: Value =
        serde_saphyr::from_str(&content).expect("ci-tool-cache action.yml must be valid YAML");

    let steps = yaml["runs"]["steps"]
        .as_array()
        .expect("ci-tool-cache must define runs.steps");
    let uses_steps: Vec<&Value> = steps.iter().filter(|s| s.get("uses").is_some()).collect();
    assert_eq!(uses_steps.len(), 2, "Expected cache and binstall steps");
    assert_eq!(
        uses_steps[0]["uses"].as_str(),
        Some("actions/cache@caa296126883cff596d87d8935842f9db880ef25")
    );
    let tool_cache_path = uses_steps[0]["with"]["path"].as_str().unwrap_or_default();
    assert!(
        tool_cache_path.contains(".cache/ci-tools/") && !tool_cache_path.contains(".cargo/bin"),
        "ci-tool-cache must store binaries outside ~/.cargo/bin, got: {tool_cache_path}"
    );
    assert_eq!(
        uses_steps[1]["uses"].as_str(),
        Some("cargo-bins/cargo-binstall@5885714d0a40a14b2535c6ffc051fd8e49aa9665")
    );
    assert_eq!(
        uses_steps[1]["if"].as_str(),
        Some("steps.tool-cache.outputs.cache-hit != 'true'"),
        "cargo-binstall must be skipped on tool cache hits"
    );
}

const MODULAR_CI_WORKFLOWS: &[&str] = &[
    ".github/workflows/ci.yml",
    ".github/workflows/ci-preflight.yml",
    ".github/workflows/ci-native.yml",
    ".github/workflows/ci-wasm.yml",
    ".github/workflows/ci-artifacts.yml",
    ".github/workflows/ci-pages.yml",
    ".github/workflows/ci-release.yml",
];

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
}

#[test]
fn test_ci_workflow_shares_feature_matrix_cache_and_caches_pinned_tools() {
    let root = crate::manifest_cache::workspace_root_dir();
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
    for expected in [
        "tool: cargo-llvm-cov",
        "tool: trunk",
        "tool: wasm-bindgen-cli",
        "tool: cargo-packager",
        "path: ~/.cache/trunk",
    ] {
        assert!(
            combined.contains(expected),
            "modular CI workflows missing {expected}"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn locate_build_root(exe: &Path) -> PathBuf {
    if let Some(build_dir) = exe
        .ancestors()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("build") && p.is_dir())
    {
        return build_dir.to_path_buf();
    }
    let deps_dir = exe.parent().expect("test binary must have parent dir");
    let profile_dir = if deps_dir.file_name().and_then(|n| n.to_str()) == Some("deps") {
        deps_dir
            .parent()
            .expect("deps dir must have profile parent")
    } else {
        deps_dir
    };
    profile_dir.join("build")
}

#[cfg(not(target_arch = "wasm32"))]
fn find_latest_build_output(
    build_root: &Path,
    crate_name: &str,
    artifact: &str,
) -> Option<PathBuf> {
    let mut unit_dirs = Vec::new();
    let v2_crate_dir = build_root.join(crate_name);
    if let Ok(entries) = fs::read_dir(&v2_crate_dir) {
        unit_dirs.extend(entries.flatten().map(|e| e.path()));
    }
    let v1_prefix = format!("{crate_name}-");
    if let Ok(entries) = fs::read_dir(build_root) {
        unit_dirs.extend(entries.flatten().map(|e| e.path()).filter(|dir| {
            dir.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&v1_prefix))
        }));
    }

    unit_dirs
        .into_iter()
        .filter(|dir| dir.join("out").join(artifact).is_file())
        .filter_map(|dir| {
            [dir.join("output"), dir.join("run").join("stdout")]
                .into_iter()
                .find(|p| p.is_file())
        })
        .max_by_key(|out_file| fs::metadata(out_file).and_then(|m| m.modified()).ok())
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_rerun_directives(output_path: &Path) -> HashSet<String> {
    let raw = fs::read_to_string(output_path).expect("build script output file should be readable");
    let paths: HashSet<String> = raw
        .lines()
        .filter_map(|line| line.strip_prefix("cargo:rerun-if-changed="))
        .map(ToString::to_string)
        .collect();
    assert!(
        !paths.is_empty(),
        "Expected non-empty rerun directives in {}",
        output_path.display()
    );
    for p in &paths {
        assert!(
            !p.trim().is_empty() && !p.contains('\\'),
            "Invalid rerun path: {p}"
        );
    }
    paths
}

#[cfg(not(target_arch = "wasm32"))]
fn assert_gui_build_rerun_directives(ws_root: &Path, gui_rerun: &HashSet<String>) {
    let member_dir = |pkg: &str| {
        oxidize_traceability::workspace::find_package_member_path_std(ws_root, pkg)
            .unwrap_or_else(|| pkg.to_string())
    };
    let depth = Path::new(&member_dir("math_explorer_gui"))
        .components()
        .count();
    let gp = std::iter::repeat_n("..", depth)
        .collect::<Vec<_>>()
        .join("/");
    for exp in [
        "build.rs".into(),
        "build_snapshot.rs".into(),
        "src/tabs/mod.rs".into(),
        format!("{gp}/traceability.toml"),
        format!("{gp}/papers"),
    ] {
        assert!(gui_rerun.contains(&exp), "missing rerun {exp}");
    }
    for pkg in [
        "federated_registry",
        "oxidize_core",
        "math_commons",
        "scientific_metadata",
        "diagnostics",
    ] {
        let exp = format!("{gp}/{}/src", member_dir(pkg));
        assert!(gui_rerun.contains(&exp), "missing rerun {exp}");
    }
    for pkg in [
        "unified_verification",
        "markdown_tests",
        "verified_engine",
        "verified_engine_macros",
        "xtask",
    ] {
        let excluded = format!("{gp}/{}/src", member_dir(pkg));
        assert!(
            !gui_rerun.contains(&excluded),
            "watched unrelated {excluded}"
        );
    }
    assert!(!gui_rerun.contains("Cargo.toml"));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_workspace_build_script_outputs_emit_rerun_directives() {
    let build_root = locate_build_root(&std::env::current_exe().expect("current_exe"));
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");

    if let Some(md_out) =
        find_latest_build_output(&build_root, "markdown_tests", "generated_tests.rs")
    {
        let md_rerun = parse_rerun_directives(&md_out);
        let md_dir = oxidize_traceability::workspace::find_package_member_path_std(
            &ws_root,
            "markdown_tests",
        )
        .unwrap_or_else(|| "markdown_tests".to_string());
        let md_prefix = vec![".."; Path::new(&md_dir).components().count()].join("/");
        for exp in ["build.rs".to_string(), format!("{md_prefix}/Cargo.toml")] {
            assert!(
                md_rerun.contains(&exp),
                "missing markdown_tests rerun {exp}"
            );
        }
    }
    if let Some(gui_out) = find_latest_build_output(
        &build_root,
        "math_explorer_gui",
        "traceability_manifest.json",
    ) {
        assert_gui_build_rerun_directives(&ws_root, &parse_rerun_directives(&gui_out));
    }
}
