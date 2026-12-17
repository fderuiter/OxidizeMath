use serde_json::Value;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static PRUNE_FIXTURE_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[test]
fn test_cargo_cache_action_records_compiler_hash_and_removes_mtime_marker() {
    let root = crate::workspace_root_dir();
    let content = fs::read_to_string(root.join(".github/actions/cargo-cache/action.yml"))
        .expect("cargo-cache action.yml should be readable");
    assert!(
        !content.contains(".cache-start-marker"),
        "cargo-cache action.yml must not reference legacy .cache-start-marker"
    );

    let yaml: Value =
        serde_saphyr::from_str(&content).expect("cargo-cache action.yml must be valid YAML");
    let steps = yaml["runs"]["steps"]
        .as_array()
        .expect("composite action must define runs.steps");

    let target_paths: Vec<&str> = steps
        .iter()
        .filter_map(|s| s.get("with")?.get("path")?.as_str())
        .filter(|p| p.contains("target/"))
        .collect();
    assert_eq!(target_paths.len(), 2, "expected two target cache steps");
    for paths in target_paths {
        let lines: Vec<&str> = paths.lines().map(str::trim).collect();
        assert!(
            lines.contains(&"target/.cache-compiler-hash"),
            "target cache path must include target/.cache-compiler-hash"
        );
    }

    let reset_step = steps
        .iter()
        .find(|s| {
            s.get("run")
                .and_then(Value::as_str)
                .is_some_and(|r| r.contains("target/.cache-compiler-hash"))
        })
        .expect("cargo-cache action must record target/.cache-compiler-hash");
    assert_eq!(
        reset_step.get("if").and_then(Value::as_str),
        Some(
            "inputs.restore-only != 'true' && (github.event_name != 'pull_request' || inputs.allow-pr-save == 'true')"
        )
    );
    let env_map = reset_step
        .get("env")
        .expect("compiler-hash reset step must bind outputs via env");
    assert_eq!(
        env_map["ACTIVE_COMPILER_HASH"].as_str(),
        Some("${{ steps.cache-meta.outputs.compiler-hash }}")
    );
    assert_eq!(
        env_map["ACTIVE_TARGET"].as_str(),
        Some("${{ steps.cache-meta.outputs.target }}")
    );
    let run_script = reset_step["run"].as_str().expect("run script");
    assert!(
        !run_script.contains("${{"),
        "compiler-hash reset step must not interpolate GHA expressions in run"
    );
}

#[test]
fn test_prune_cargo_target_script_uses_cargo_metadata_not_mtime() {
    let root = crate::workspace_root_dir();
    let script = fs::read_to_string(root.join("scripts/ci/prune_cargo_target.sh"))
        .expect("prune_cargo_target.sh should be readable");
    assert!(
        !script.contains("! -newer") && !script.contains("-newer "),
        "prune_cargo_target.sh must not delete artifacts based on file mtime"
    );
    assert!(
        script.contains("cargo metadata --format-version 1 --locked"),
        "prune_cargo_target.sh must query cargo metadata --format-version 1 --locked"
    );
}

fn write_fixture_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create fixture parent dir");
    }
    fs::write(path, content).expect("write fixture file");
}

fn create_fixture_workspace() -> PathBuf {
    let id = PRUNE_FIXTURE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let root = env::temp_dir().join(format!(
        "oxidize_prune_target_test_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&root);

    write_fixture_file(
        &root.join("Cargo.toml"),
        "[workspace]\nmembers = [\"app_crate\", \"active-dep\", \"libm\"]\nresolver = \"2\"\n",
    );
    write_fixture_file(
        &root.join("app_crate/Cargo.toml"),
        "[package]\nname = \"app_crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nactive-dep = { path = \"../active-dep\" }\nlibm = { path = \"../libm\" }\n",
    );
    write_fixture_file(&root.join("app_crate/src/lib.rs"), "pub fn run() {}\n");
    write_fixture_file(
        &root.join("active-dep/Cargo.toml"),
        "[package]\nname = \"active-dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_fixture_file(&root.join("active-dep/src/lib.rs"), "pub fn dep() {}\n");
    write_fixture_file(
        &root.join("libm/Cargo.toml"),
        "[package]\nname = \"libm\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_fixture_file(
        &root.join("libm/src/lib.rs"),
        "pub fn sin(x: f64) -> f64 { x }\n",
    );

    let status = Command::new("cargo")
        .args(["generate-lockfile", "--offline"])
        .current_dir(&root)
        .status()
        .expect("cargo generate-lockfile must run");
    assert!(status.success(), "cargo generate-lockfile --offline failed");
    root
}

fn populate_fixture_target(root: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let keep = vec![
        root.join("target/debug/deps/libactive_dep-0123456789abcdef.rlib"),
        root.join("target/debug/deps/libactive_dep-0123456789abcdef.rmeta"),
        root.join("target/debug/deps/libactive_dep-0123456789abcdef.d"),
        root.join("target/debug/deps/libactive_dep-0123456789abcdef.so"),
        root.join("target/debug/deps/active_dep-0123456789abcdef.dll"),
        root.join("target/debug/deps/liblibm-0123456789abcdef.rlib"),
        root.join("target/debug/deps/libm-0123456789abcdef"),
        root.join("target/debug/build/active-dep-0123456789abcdef/output"),
        root.join("target/debug/.fingerprint/active-dep-0123456789abcdef/lib-active_dep"),
        root.join(
            "target/x86_64-unknown-linux-gnu/release/deps/libapp_crate-fedcba9876543210.rlib",
        ),
    ];
    let prune = vec![
        root.join("target/debug/deps/libstale_crate-0123456789abcdef.rlib"),
        root.join("target/debug/deps/libstale_crate-0123456789abcdef.rmeta"),
        root.join("target/debug/deps/stale_crate-0123456789abcdef.dll"),
        root.join("target/debug/build/stale-crate-0123456789abcdef/output"),
        root.join("target/debug/.fingerprint/stale-crate-0123456789abcdef/lib-stale_crate"),
        root.join(
            "target/x86_64-unknown-linux-gnu/release/deps/libremoved_dep-fedcba9876543210.rlib",
        ),
    ];

    for path in keep.iter().chain(prune.iter()) {
        write_fixture_file(path, "artifact");
        let _ = Command::new("touch")
            .args(["-t", "202001010000"])
            .arg(path)
            .status();
    }
    fs::create_dir_all(root.join("target/debug/deps/empty_subdir")).expect("create empty subdir");
    (keep, prune)
}

#[test]
fn test_prune_cargo_target_preserves_reused_deps_and_deletes_orphans() {
    let fixture = create_fixture_workspace();
    let (keep, prune) = populate_fixture_target(&fixture);
    let script = crate::workspace_root_dir().join("scripts/ci/prune_cargo_target.sh");

    let output = Command::new("bash")
        .arg(&script)
        .current_dir(&fixture)
        .output()
        .expect("prune_cargo_target.sh must execute under bash");
    assert!(
        output.status.success(),
        "prune_cargo_target.sh failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    for path in &keep {
        assert!(
            path.exists(),
            "expected reused active artifact to be preserved: {}",
            path.display()
        );
    }
    for path in &prune {
        assert!(
            !path.exists(),
            "expected orphaned crate artifact to be removed: {}",
            path.display()
        );
    }
    assert!(
        !fixture.join("target/debug/deps/empty_subdir").exists(),
        "expected empty subdirectory to be removed"
    );

    let _ = fs::remove_dir_all(&fixture);
}
