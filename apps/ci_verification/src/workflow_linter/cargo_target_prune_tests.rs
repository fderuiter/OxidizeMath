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
    let keep: Vec<PathBuf> = [
        "target/debug/deps/libactive_dep-0123456789abcdef.rlib",
        "target/debug/deps/libactive_dep-0123456789abcdef.rmeta",
        "target/debug/deps/libactive_dep-0123456789abcdef.d",
        "target/debug/deps/libactive_dep-0123456789abcdef.so",
        "target/debug/deps/active_dep-0123456789abcdef.dll",
        "target/debug/deps/active_dep-0123456789abcdef.exe",
        "target/debug/deps/active_dep-0123456789abcdef.pdb",
        "target/debug/deps/active_dep-0123456789abcdef.dll.lib",
        "target/debug/deps/liblibm-0123456789abcdef.rlib",
        "target/debug/deps/libm-0123456789abcdef",
        "target/debug/build/active-dep-0123456789abcdef/output",
        "target/debug/.fingerprint/active-dep-0123456789abcdef/lib-active_dep",
        "target/x86_64-unknown-linux-gnu/release/deps/libapp_crate-fedcba9876543210.rlib",
        "target/x86_64-pc-windows-msvc/release/deps/app_crate-fedcba9876543210.exe",
    ]
    .into_iter()
    .map(|rel| root.join(rel))
    .collect();
    let prune: Vec<PathBuf> = [
        "target/debug/deps/libstale_crate-0123456789abcdef.rlib",
        "target/debug/deps/libstale_crate-0123456789abcdef.rmeta",
        "target/debug/deps/stale_crate-0123456789abcdef.dll",
        "target/debug/deps/stale_crate-0123456789abcdef.exe",
        "target/debug/deps/stale_crate-0123456789abcdef.pdb",
        "target/debug/deps/stale_crate-0123456789abcdef.dll.lib",
        "target/debug/build/stale-crate-0123456789abcdef/output",
        "target/debug/.fingerprint/stale-crate-0123456789abcdef/lib-stale_crate",
        "target/x86_64-unknown-linux-gnu/release/deps/libremoved_dep-fedcba9876543210.rlib",
        "target/x86_64-pc-windows-msvc/release/deps/removed_dep-fedcba9876543210.pdb",
    ]
    .into_iter()
    .map(|rel| root.join(rel))
    .collect();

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

fn is_windows_wsl_bash_path(path: &Path) -> bool {
    path.to_string_lossy().split(['/', '\\']).any(|seg| {
        seg.eq_ignore_ascii_case("system32")
            || seg.eq_ignore_ascii_case("syswow64")
            || seg.eq_ignore_ascii_case("sysnative")
            || seg.eq_ignore_ascii_case("windowsapps")
    })
}

fn git_bash_companion_dirs(bash_path: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(parent) = bash_path.parent() {
        if let Some(grandparent) = parent.parent() {
            let usr_bin = grandparent.join("usr").join("bin");
            if usr_bin != parent {
                dirs.push(usr_bin);
            }
        }
        dirs.push(parent.to_path_buf());
    }
    dirs
}

#[cfg(windows)]
fn resolve_windows_bash() -> PathBuf {
    let mut candidates = Vec::new();
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let bash_exe = dir.join("bash.exe");
            if bash_exe.is_file() && !is_windows_wsl_bash_path(&bash_exe) {
                return bash_exe;
            }
            if dir.join("git.exe").is_file()
                && let Some(git_root) = dir.parent()
            {
                candidates.push(git_root.join("bin").join("bash.exe"));
                candidates.push(git_root.join("usr").join("bin").join("bash.exe"));
            }
        }
    }
    for var in ["ProgramFiles", "ProgramFiles(x86)"] {
        if let Some(base) = env::var_os(var) {
            let git = PathBuf::from(base).join("Git");
            candidates.push(git.join("bin").join("bash.exe"));
            candidates.push(git.join("usr").join("bin").join("bash.exe"));
        }
    }
    if let Some(local_app_data) = env::var_os("LocalAppData") {
        let git = PathBuf::from(local_app_data).join("Programs").join("Git");
        candidates.push(git.join("bin").join("bash.exe"));
        candidates.push(git.join("usr").join("bin").join("bash.exe"));
    }
    candidates.push(PathBuf::from(r"C:\Program Files\Git\bin\bash.exe"));
    candidates.push(PathBuf::from(r"C:\Program Files\Git\usr\bin\bash.exe"));

    candidates
        .into_iter()
        .find(|path| path.is_file() && !is_windows_wsl_bash_path(path))
        .unwrap_or_else(|| PathBuf::from("bash"))
}

fn normalize_bash_path(raw: &str) -> String {
    raw.strip_prefix(r"\\?\").unwrap_or(raw).replace('\\', "/")
}

fn resolve_bash_script_path(path: &Path) -> String {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    normalize_bash_path(&abs.to_string_lossy())
}

fn bash_command() -> Command {
    #[cfg(windows)]
    let mut cmd = {
        let bash_path = resolve_windows_bash();
        let mut cmd = Command::new(&bash_path);
        let mut paths: Vec<PathBuf> = git_bash_companion_dirs(&bash_path)
            .into_iter()
            .filter(|dir| dir.is_dir())
            .collect();
        if let Some(existing) = env::var_os("PATH") {
            paths.extend(env::split_paths(&existing));
        }
        if let Ok(joined) = env::join_paths(paths) {
            cmd.env("PATH", joined);
        }
        cmd
    };
    #[cfg(not(windows))]
    let mut cmd = Command::new("bash");
    cmd.args(["--noprofile", "--norc"]);
    cmd
}

#[test]
fn test_windows_wsl_bash_filter_and_companion_dirs() {
    for wsl in [
        r"C:\Windows\System32\bash.exe",
        r"C:\Windows\Sysnative\bash.exe",
    ] {
        assert!(is_windows_wsl_bash_path(Path::new(wsl)));
    }
    assert!(!is_windows_wsl_bash_path(Path::new(
        r"C:\Program Files\Git\bin\bash.exe"
    )));
    assert_eq!(
        git_bash_companion_dirs(Path::new("/opt/git/bin/bash")),
        vec![
            PathBuf::from("/opt/git/usr/bin"),
            PathBuf::from("/opt/git/bin")
        ]
    );
    assert_eq!(
        normalize_bash_path(r"\\?\D:\a\OxidizeMath\scripts\ci\prune.sh"),
        "D:/a/OxidizeMath/scripts/ci/prune.sh"
    );
}

#[test]
fn test_prune_cargo_target_preserves_reused_deps_and_deletes_orphans() {
    let fixture = create_fixture_workspace();
    let (keep, prune) = populate_fixture_target(&fixture);
    let script = resolve_bash_script_path(
        &crate::workspace_root_dir().join("scripts/ci/prune_cargo_target.sh"),
    );

    let output = bash_command()
        .arg(&script)
        .arg(r"target\")
        .env_remove("CARGO_TARGET_DIR")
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

pub(super) fn assert_target_cache_paths(lines: &[&str]) {
    assert!(
        !lines.contains(&"target/*"),
        "cargo-cache target path must not use broad target/* catch-all"
    );
    for required in [
        "target/debug/*",
        "target/release/*",
        "target/wasm-release/*",
        "target/${{ steps.cache-meta.outputs.target }}/*",
        "target/${{ steps.cache-meta.outputs.target }}/debug/*",
        "target/${{ steps.cache-meta.outputs.target }}/release/*",
        "target/${{ steps.cache-meta.outputs.target }}/wasm-release/*",
        "target/.cache-compiler-hash",
        "target/.rustc_info.json",
    ] {
        assert!(
            lines.contains(&required),
            "missing required cargo-cache path entry {required}"
        );
    }
    for excluded in [
        "!target/debug/examples/",
        "!target/*/debug/examples/",
        "!target/incremental/",
        "!target/*/incremental/",
        "!target/*/*/incremental/",
        "!target/doc/",
        "!target/*/doc/",
        "!target/llvm-cov-target/",
        "!target/package/",
        "!target/*/package/",
        "!target/tmp/",
        "!target/*/tmp/",
        "!target/verification/",
    ] {
        assert!(lines.contains(&excluded), "missing exclusion {excluded}");
    }
}

fn glob_segment_matches(pattern: &str, text: &str) -> bool {
    let mut parts = pattern.split('*');
    let Some(first) = parts.next() else {
        return pattern == text;
    };
    let Some(mut rest) = text.strip_prefix(first) else {
        return false;
    };
    let mut last_part = None;
    for part in parts {
        if let Some(prev) = last_part.replace(part) {
            let Some(idx) = rest.find(prev) else {
                return false;
            };
            rest = &rest[idx + prev.len()..];
        }
    }
    match last_part {
        None => rest.is_empty(),
        Some(tail) => rest.ends_with(tail),
    }
}

fn cache_pattern_matches_path(pattern: &str, candidate: &str) -> bool {
    let pat = pattern.trim_end_matches('/');
    let cand = candidate.trim_end_matches('/');
    if !pat.contains('*') && (cand == pat || cand.starts_with(&format!("{pat}/"))) {
        return true;
    }
    let pat_segs: Vec<&str> = pat.split('/').collect();
    let cand_segs: Vec<&str> = cand.split('/').collect();
    if pat_segs.contains(&"**") {
        let prefix: Vec<&str> = pat_segs
            .iter()
            .take_while(|&&s| s != "**")
            .copied()
            .collect();
        return cand_segs.len() >= prefix.len()
            && prefix
                .iter()
                .zip(cand_segs.iter())
                .all(|(p, c)| glob_segment_matches(p, c));
    }
    pat_segs.len() == cand_segs.len()
        && pat_segs
            .iter()
            .zip(cand_segs.iter())
            .all(|(p, c)| glob_segment_matches(p, c))
}

#[test]
fn test_cargo_cache_paths_do_not_match_ci_packaging_or_venv_dirs() {
    let root = crate::workspace_root_dir();
    let content = fs::read_to_string(root.join(".github/actions/cargo-cache/action.yml"))
        .expect("cargo-cache action.yml should be readable");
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

    assert!(cache_pattern_matches_path(
        "target/*",
        "target/python-wheels-venv"
    ));
    assert!(cache_pattern_matches_path(
        "target/debug/*",
        "target/debug/deps"
    ));

    let ephemeral_dirs = [
        "python-wheels-venv",
        "python-wheels",
        "ffi-pkg",
        "ffi-pkg-verify",
        "ffi-r-lib",
        "ffi-release",
        "cli-stage",
        "cli-release",
        "wasm-sdk-pkg",
        "wasm-sdk-release",
    ];
    for paths in target_paths {
        let positives: Vec<&str> = paths
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('!'))
            .collect();
        for triple in ["x86_64-unknown-linux-gnu", "wasm32-unknown-unknown"] {
            for pat in &positives {
                let expanded = pat.replace("${{ steps.cache-meta.outputs.target }}", triple);
                for dir in ephemeral_dirs {
                    let top = format!("target/{dir}");
                    let nested = format!("target/{dir}/artifact");
                    assert!(
                        !cache_pattern_matches_path(&expanded, &top)
                            && !cache_pattern_matches_path(&expanded, &nested),
                        "positive cargo-cache pattern `{pat}` (expanded `{expanded}`) must not match ephemeral CI directory `{top}`"
                    );
                }
            }
        }
    }
}
