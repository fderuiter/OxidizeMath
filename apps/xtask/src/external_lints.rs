use crate::gates::workspace_root;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::process::{Command, exit};

pub(crate) const RUFF_INSTALL_HINT: &str =
    "python3 -m pip install --user ruff==0.17.6 (or ensure ~/.local/bin is in PATH)";
pub(crate) const SHELLCHECK_INSTALL_HINT: &str = "sudo apt-get update && sudo apt-get install -y shellcheck (or `brew install shellcheck` on macOS)";
pub(crate) const MACHETE_INSTALL_HINT: &str = "cargo binstall --no-confirm cargo-machete@0.9.1 (or `cargo install cargo-machete --version 0.9.1 --locked`)";

const HOOK_SHELLCHECK_TARGETS: &[&str] = &[".githooks/pre-commit", ".githooks/pre-push"];

fn collect_sh_files_in_dir(root: &Path, rel_dir: &str) -> Result<Vec<String>, String> {
    let dir_path = root.join(rel_dir);
    let entries = fs::read_dir(&dir_path)
        .map_err(|e| format!("Failed to read {}: {e}", dir_path.display()))?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("Error reading {}: {e}", dir_path.display()))?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("sh") {
            let name = entry.file_name().to_string_lossy().into_owned();
            files.push(format!("{rel_dir}/{name}"));
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("No *.sh scripts found under {rel_dir}"));
    }
    Ok(files)
}

pub(crate) fn collect_shellcheck_targets(root: &Path) -> Result<Vec<String>, String> {
    let mut targets = collect_sh_files_in_dir(root, "scripts")?;
    targets.extend(collect_sh_files_in_dir(root, "scripts/ci")?);
    for hook in HOOK_SHELLCHECK_TARGETS {
        if !root.join(hook).is_file() {
            return Err(format!("Expected Git hook script not found: {hook}"));
        }
        targets.push((*hook).to_string());
    }
    Ok(targets)
}

fn run_external_tool(
    dir: &Path,
    cmd: &str,
    args: &[&str],
    install_hint: &str,
) -> Result<(), String> {
    println!("Running (in {}): {} {}", dir.display(), cmd, args.join(" "));
    let status = Command::new(cmd)
        .current_dir(dir)
        .args(args)
        .status()
        .map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                format!(
                    "Required tool `{cmd}` was not found in PATH.\nInstall hint: {install_hint}"
                )
            } else {
                format!("Failed to execute `{cmd} {}`: {e}", args.join(" "))
            }
        })?;
    if !status.success() {
        return Err(format!(
            "Command `{cmd} {}` failed with status {status}",
            args.join(" ")
        ));
    }
    Ok(())
}

fn run_or_exit(res: Result<(), String>) {
    if let Err(err) = res {
        eprintln!("Error: {err}");
        exit(1);
    }
}

pub(crate) fn run_ruff_on_files(dir: &Path, files: &[String]) {
    if files.is_empty() {
        return;
    }
    let mut args = vec!["check"];
    args.extend(files.iter().map(String::as_str));
    run_or_exit(run_external_tool(dir, "ruff", &args, RUFF_INSTALL_HINT));
}

pub(crate) fn run_shellcheck_on_files(dir: &Path, files: &[String]) {
    if files.is_empty() {
        return;
    }
    let args: Vec<&str> = files.iter().map(String::as_str).collect();
    run_or_exit(run_external_tool(
        dir,
        "shellcheck",
        &args,
        SHELLCHECK_INSTALL_HINT,
    ));
}

pub fn check_scripts(args: &[String]) {
    if !args.is_empty() {
        eprintln!(
            "Error: `check-scripts` does not accept extra arguments: {}",
            args.join(" ")
        );
        exit(1);
    }
    println!("=== Check Python & Shell Scripts (ruff & shellcheck) ===");
    let root = workspace_root();
    run_or_exit(run_external_tool(
        &root,
        "ruff",
        &["check", "scripts", "crates/04_bindings/oxidize_py"],
        RUFF_INSTALL_HINT,
    ));
    let targets = collect_shellcheck_targets(&root).unwrap_or_else(|err| {
        eprintln!("Error: {err}");
        exit(1);
    });
    run_shellcheck_on_files(&root, &targets);
}

fn ensure_cargo_machete_available(root: &Path) -> Result<(), String> {
    let output = Command::new("cargo")
        .current_dir(root)
        .env_remove("CARGO_PKG_NAME")
        .args(["machete", "--version"])
        .output()
        .map_err(|e| format!("Failed to probe `cargo machete`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!(
            "`cargo machete` is not available ({stderr}).\nInstall hint: {MACHETE_INSTALL_HINT}"
        ));
    }
    Ok(())
}

pub fn check_machete(args: &[String]) {
    println!("=== Check Unused Dependencies (cargo machete) ===");
    let root = workspace_root();
    run_or_exit(ensure_cargo_machete_available(&root));
    let mut cmd_args = vec!["machete"];
    cmd_args.extend(args.iter().map(String::as_str));
    println!(
        "Running (in {}): cargo {}",
        root.display(),
        cmd_args.join(" ")
    );
    let status = Command::new("cargo")
        .current_dir(&root)
        .env_remove("CARGO_PKG_NAME")
        .args(&cmd_args)
        .status()
        .map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                format!(
                    "Required tool `cargo` was not found in PATH.\nInstall hint: {MACHETE_INSTALL_HINT}"
                )
            } else {
                format!("Failed to execute `cargo {}`: {e}", cmd_args.join(" "))
            }
        })
        .and_then(|status| {
            if status.success() {
                Ok(())
            } else {
                Err(format!(
                    "Command `cargo {}` failed with status {status}",
                    cmd_args.join(" ")
                ))
            }
        });
    run_or_exit(status);
}

pub fn check_package_dry_run(args: &[String]) {
    println!("=== Check Cargo Packaging Dry-Run ===");
    let mut allow_dirty = false;
    for arg in args {
        if arg == "--allow-dirty" {
            allow_dirty = true;
        } else {
            eprintln!(
                "Error: Unknown argument `{arg}` for `check-package-dry-run` (supported: --allow-dirty)"
            );
            exit(1);
        }
    }
    let root = workspace_root();
    let mut script_args = vec!["scripts/ci/check_cargo_package_dry_run.sh"];
    if allow_dirty {
        script_args.push("--allow-dirty");
    }
    run_or_exit(run_external_tool(
        &root,
        "bash",
        &script_args,
        "Ensure `bash`, `python3`, and `cargo` are installed and available in PATH",
    ));
}

#[cfg(test)]
mod tests;
