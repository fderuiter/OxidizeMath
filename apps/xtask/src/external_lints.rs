use crate::gates::workspace_root;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::process::{Command, exit};

pub(crate) const RUFF_INSTALL_HINT: &str = "python3 -m pip install --user ruff==0.17.6";
pub(crate) const SHELLCHECK_INSTALL_HINT: &str =
    "sudo apt-get update && sudo apt-get install -y --no-install-recommends shellcheck";
pub(crate) const MACHETE_INSTALL_HINT: &str = "cargo binstall --no-confirm cargo-machete@0.9.1 (or `cargo install --locked cargo-machete@0.9.1`)";
const BASH_INSTALL_HINT: &str = "Ensure GNU bash is installed and available on PATH";

const GITHOOK_TARGETS: &[&str] = &[".githooks/pre-commit", ".githooks/pre-push"];

fn collect_sh_files_in_dir(repo_root: &Path, rel_dir: &str) -> Result<Vec<String>, String> {
    let dir_path = repo_root.join(rel_dir);
    let entries = fs::read_dir(&dir_path)
        .map_err(|err| format!("failed to read directory {}: {err}", dir_path.display()))?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry
            .map_err(|err| format!("failed to read entry in {}: {err}", dir_path.display()))?;
        let path = entry.path();
        if path.is_file()
            && path.extension().and_then(|ext| ext.to_str()) == Some("sh")
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
        {
            files.push(format!("{rel_dir}/{name}"));
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("no .sh files found in {}", dir_path.display()));
    }
    Ok(files)
}

pub(crate) fn collect_shellcheck_targets(repo_root: &Path) -> Result<Vec<String>, String> {
    let mut targets = collect_sh_files_in_dir(repo_root, "scripts")?;
    targets.extend(collect_sh_files_in_dir(repo_root, "scripts/ci")?);
    for hook in GITHOOK_TARGETS {
        let full = repo_root.join(hook);
        if !full.is_file() {
            return Err(format!(
                "expected Git hook file missing: {}",
                full.display()
            ));
        }
        targets.push((*hook).to_string());
    }
    Ok(targets)
}

fn run_external_tool(cmd: &str, args: &[&str], dir: &Path, install_hint: &str) {
    println!("Running (in {}): {} {}", dir.display(), cmd, args.join(" "));
    match Command::new(cmd).current_dir(dir).args(args).status() {
        Ok(status) if status.success() => {}
        Ok(status) => {
            eprintln!(
                "Error: `{cmd} {}` failed with status {status}.",
                args.join(" ")
            );
            exit(1);
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            eprintln!("Error: required CLI tool `{cmd}` was not found on PATH.");
            eprintln!("Install hint: {install_hint}");
            exit(1);
        }
        Err(err) => {
            eprintln!("Error: failed to execute `{cmd}`: {err}");
            eprintln!("Install hint: {install_hint}");
            exit(1);
        }
    }
}

pub(crate) fn run_ruff_on_paths(repo_root: &Path, paths: &[String]) {
    if paths.is_empty() {
        return;
    }
    let mut args = vec!["check"];
    args.extend(paths.iter().map(String::as_str));
    run_external_tool("ruff", &args, repo_root, RUFF_INSTALL_HINT);
}

pub(crate) fn run_shellcheck_on_paths(repo_root: &Path, paths: &[String]) {
    if paths.is_empty() {
        return;
    }
    let args: Vec<&str> = paths.iter().map(String::as_str).collect();
    run_external_tool("shellcheck", &args, repo_root, SHELLCHECK_INSTALL_HINT);
}

pub fn check_scripts() {
    println!("=== Check Python, Shell Scripts & Git Hooks ===");
    let repo_root = workspace_root();

    println!("\n--- Lint Python Scripts (ruff) ---");
    run_external_tool("ruff", &["check", "scripts"], &repo_root, RUFF_INSTALL_HINT);

    println!("\n--- Lint Shell Scripts & Git Hooks (shellcheck) ---");
    let targets = collect_shellcheck_targets(&repo_root).unwrap_or_else(|err| {
        eprintln!("Error: failed to resolve shellcheck targets: {err}");
        exit(1);
    });
    run_shellcheck_on_paths(&repo_root, &targets);
}

fn ensure_cargo_machete_available(repo_root: &Path) {
    let output = Command::new("cargo")
        .current_dir(repo_root)
        .args(["machete", "--version"])
        .output();
    match output {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            eprintln!("Error: `cargo-machete` is unavailable or failed to run.");
            if !stderr.is_empty() {
                eprintln!("{stderr}");
            }
            eprintln!("Install hint: {MACHETE_INSTALL_HINT}");
            exit(1);
        }
        Err(err) => {
            eprintln!("Error: failed to probe `cargo machete`: {err}");
            eprintln!("Install hint: {MACHETE_INSTALL_HINT}");
            exit(1);
        }
    }
}

pub fn check_machete(args: &[String]) {
    println!("=== Check Unused Dependencies (cargo-machete) ===");
    let repo_root = workspace_root();
    ensure_cargo_machete_available(&repo_root);
    let mut cmd_args = vec!["machete"];
    cmd_args.extend(args.iter().map(String::as_str));
    run_external_tool("cargo", &cmd_args, &repo_root, MACHETE_INSTALL_HINT);
}

pub fn check_package_dry_run(args: &[String]) {
    println!("=== Verify Cargo Packaging Dry-Run ===");
    let repo_root = workspace_root();
    let mut cmd_args = vec!["scripts/ci/check_cargo_package_dry_run.sh"];
    cmd_args.extend(args.iter().map(String::as_str));
    run_external_tool("bash", &cmd_args, &repo_root, BASH_INSTALL_HINT);
}
