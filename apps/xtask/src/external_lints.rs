use crate::gates::workspace_root;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::process::{Command, exit};

pub(crate) const RUFF_INSTALL_HINT: &str =
    "python3 -m pip install --user ruff==0.17.6 (or ensure ~/.local/bin is in PATH)";
pub(crate) const SHELLCHECK_INSTALL_HINT: &str = "sudo apt-get update && sudo apt-get install -y shellcheck (or `brew install shellcheck` on macOS)";
pub(crate) const MACHETE_INSTALL_HINT: &str = "cargo binstall --no-confirm cargo-machete@0.9.1 (or `cargo install cargo-machete --version 0.9.1 --locked`)";
pub(crate) const BIOME_INSTALL_HINT: &str = "npm install -g @biomejs/biome@2.6.11 (or `brew install biome` on macOS; on Linux x86_64 you can also run `TOOL_NAME=biome TOOL_VERSION=2.6.11 BIN_DIR=~/.local/bin bash scripts/ci/install_pinned_binary.sh`)";
pub(crate) const ACTIONLINT_INSTALL_HINT: &str = "go install github.com/rhysd/actionlint/cmd/actionlint@v1.7.12 (or `brew install actionlint` on macOS; on Linux x86_64 you can also run `TOOL_NAME=actionlint TOOL_VERSION=1.7.12 BIN_DIR=~/.local/bin bash scripts/ci/install_pinned_binary.sh`)";
pub(crate) const ZIZMOR_INSTALL_HINT: &str = "cargo binstall --no-confirm zizmor@1.33.1 or `cargo install --locked zizmor@1.33.1` (or `brew install zizmor` on macOS; on Linux x86_64 you can also run `TOOL_NAME=zizmor TOOL_VERSION=1.33.1 BIN_DIR=~/.local/bin bash scripts/ci/install_pinned_binary.sh`)";

const HOOK_SHELLCHECK_TARGETS: &[&str] = &[".githooks/pre-commit", ".githooks/pre-push"];
const JS_LINT_SCRIPT: &str = "scripts/ci/lint_js.sh";
const WORKFLOWS_EXTERNAL_SCRIPT: &str = "scripts/ci/lint_workflows_external.sh";
const WASM_SDK_JS_LINT_SCRIPT: &str = "scripts/ci/lint_wasm_sdk_js.sh";
const BASH_INSTALL_HINT: &str = "Ensure `bash` is installed and available in PATH";

pub(crate) fn is_ci_biome_js_target(path: &str) -> bool {
    if let Some(file_name) = path.strip_prefix("apps/math_explorer_gui/") {
        return !file_name.contains('/') && file_name.ends_with(".js");
    }
    path == "docs/papers/paper-embed.js"
        || (path.starts_with("scripts/test_web_shell") && path.ends_with("_contract.mjs"))
}

pub(crate) fn biome_lint_args(files: &[String]) -> Vec<&str> {
    let mut args = vec!["lint", "--error-on-warnings"];
    args.extend(files.iter().map(String::as_str));
    args
}

pub(crate) fn js_lint_script_args() -> [&'static str; 1] {
    [JS_LINT_SCRIPT]
}

pub(crate) fn workflows_external_script_args() -> [&'static str; 1] {
    [WORKFLOWS_EXTERNAL_SCRIPT]
}

pub(crate) fn wasm_sdk_js_script_args() -> [&'static str; 1] {
    [WASM_SDK_JS_LINT_SCRIPT]
}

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

pub(crate) fn ensure_tool_available(
    dir: &Path,
    cmd: &str,
    version_args: &[&str],
    install_hint: &str,
) -> Result<(), String> {
    let output = Command::new(cmd)
        .current_dir(dir)
        .args(version_args)
        .output()
        .map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                format!(
                    "Required tool `{cmd}` was not found in PATH.\nInstall hint: {install_hint}"
                )
            } else {
                format!("Failed to probe `{cmd}`: {e}")
            }
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!(
            "Required tool `{cmd}` is not usable ({stderr}).\nInstall hint: {install_hint}"
        ));
    }
    Ok(())
}

pub(crate) fn run_biome_on_files(dir: &Path, files: &[String]) {
    if files.is_empty() {
        return;
    }
    let args = biome_lint_args(files);
    run_or_exit(run_external_tool(dir, "biome", &args, BIOME_INSTALL_HINT));
}

pub(crate) fn run_js_lint_in_dir(dir: &Path) {
    run_or_exit(ensure_tool_available(
        dir,
        "biome",
        &["--version"],
        BIOME_INSTALL_HINT,
    ));
    let args = js_lint_script_args();
    run_or_exit(run_external_tool(dir, "bash", &args, BASH_INSTALL_HINT));
}

pub(crate) fn run_js_lint() {
    let root = workspace_root();
    run_js_lint_in_dir(&root);
}

pub(crate) fn run_workflows_external_in_dir(dir: &Path) {
    run_or_exit(ensure_tool_available(
        dir,
        "actionlint",
        &["-version"],
        ACTIONLINT_INSTALL_HINT,
    ));
    run_or_exit(ensure_tool_available(
        dir,
        "zizmor",
        &["--version"],
        ZIZMOR_INSTALL_HINT,
    ));
    let args = workflows_external_script_args();
    run_or_exit(run_external_tool(dir, "bash", &args, BASH_INSTALL_HINT));
}

pub(crate) fn run_workflows_external() {
    let root = workspace_root();
    run_workflows_external_in_dir(&root);
}

pub(crate) fn run_wasm_sdk_js_lint_in_dir(dir: &Path) {
    run_or_exit(ensure_tool_available(
        dir,
        "biome",
        &["--version"],
        BIOME_INSTALL_HINT,
    ));
    let args = wasm_sdk_js_script_args();
    run_or_exit(run_external_tool(dir, "bash", &args, BASH_INSTALL_HINT));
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
