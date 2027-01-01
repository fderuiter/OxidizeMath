use crate::external_lints::{
    is_ci_biome_js_target, run_biome_on_files, run_ruff_on_files, run_shellcheck_on_files,
};
use crate::gates::run_cmd_in_dir_with_env;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

pub(super) struct StagedScriptTargets {
    pub ruff_files: Vec<String>,
    pub shellcheck_files: Vec<String>,
    pub biome_files: Vec<String>,
}

pub(super) fn run_git_lines(repo_root: &Path, args: &[&str]) -> Result<Vec<String>, String> {
    let cmd_desc = format!("git {}", args.join(" "));
    let output = Command::new("git")
        .current_dir(repo_root)
        .args(args)
        .output()
        .map_err(|e| {
            format!(
                "Failed to spawn `{cmd_desc}` in {}: {e}",
                repo_root.display()
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            "no stderr output".to_string()
        } else {
            stderr
        };
        return Err(format!(
            "`{cmd_desc}` failed in {} (status {}): {detail}",
            repo_root.display(),
            output.status
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|l| l.trim().replace('\\', "/"))
        .filter(|l| !l.is_empty())
        .collect())
}

pub(crate) fn git_staged_paths_in(
    repo_root: &Path,
    extra_args: &[&str],
) -> Result<Vec<String>, String> {
    let mut args = vec![
        "--no-optional-locks",
        "-c",
        "core.quotepath=false",
        "diff",
        "--cached",
        "--name-only",
    ];
    args.extend_from_slice(extra_args);
    run_git_lines(repo_root, &args)
}

pub(super) fn collect_staged_script_targets(existing_staged: &[String]) -> StagedScriptTargets {
    let ruff_files = existing_staged
        .iter()
        .filter(|p| p.starts_with("scripts/") && p.ends_with(".py"))
        .cloned()
        .collect();
    let shellcheck_files = existing_staged
        .iter()
        .filter(|p| p.ends_with(".sh") || p.starts_with(".githooks/"))
        .cloned()
        .collect();
    let biome_files = existing_staged
        .iter()
        .filter(|p| is_ci_biome_js_target(p))
        .cloned()
        .collect();
    StagedScriptTargets {
        ruff_files,
        shellcheck_files,
        biome_files,
    }
}

pub(super) fn run_staged_format_gates(
    full_workspace: bool,
    rustfmt_by_edition: &BTreeMap<String, Vec<String>>,
    snapshot_dir: &Path,
    cargo_envs: &[(&str, &str)],
) {
    if full_workspace {
        println!("\n--- Staged Workspace Format Check ---");
        run_cmd_in_dir_with_env(
            "cargo",
            &["fmt", "--all", "--", "--check"],
            snapshot_dir,
            cargo_envs,
        );
        return;
    }
    for (edition, files) in rustfmt_by_edition {
        println!("\n--- Staged Format Check (edition {edition}) ---");
        let mut args = vec!["--edition", edition.as_str(), "--check"];
        let file_refs: Vec<&str> = files.iter().map(String::as_str).collect();
        args.extend(file_refs);
        run_cmd_in_dir_with_env("rustfmt", &args, snapshot_dir, &[]);
    }
}

pub(super) fn run_staged_script_gates(
    ruff_files: &[String],
    shellcheck_files: &[String],
    biome_files: &[String],
    snapshot_dir: &Path,
) {
    if !ruff_files.is_empty() {
        println!("\n--- Staged Python Script Linting (ruff) ---");
        run_ruff_on_files(snapshot_dir, ruff_files);
    }
    if !shellcheck_files.is_empty() {
        println!("\n--- Staged Shell & Hook Linting (shellcheck) ---");
        run_shellcheck_on_files(snapshot_dir, shellcheck_files);
    }
    if !biome_files.is_empty() {
        println!("\n--- Staged JavaScript Linting (biome) ---");
        run_biome_on_files(snapshot_dir, biome_files);
    }
}
