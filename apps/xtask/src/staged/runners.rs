use super::StagedLintPlan;
use crate::external_lints::{run_ruff_on_paths, run_shellcheck_on_paths};
use crate::gates::run_cmd_in_dir_with_env;
use crate::markdown_links::{
    check_markdown_links_for_files_in_dir_with_edited_adrs,
    check_markdown_links_in_dir_with_edited_adrs, is_adr_record_path, normalize_rel_path,
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub(super) fn run_staged_format_gates(
    plan: &StagedLintPlan,
    snapshot_dir: &Path,
    cargo_envs: &[(&str, &str)],
) {
    if plan.full_workspace {
        println!("\n--- Staged Workspace Format Check ---");
        run_cmd_in_dir_with_env(
            "cargo",
            &["fmt", "--all", "--", "--check"],
            snapshot_dir,
            cargo_envs,
        );
        return;
    }
    for (edition, files) in &plan.rustfmt_by_edition {
        println!("\n--- Staged Format Check (edition {edition}) ---");
        let mut args = vec!["--edition", edition.as_str(), "--check"];
        let file_refs: Vec<&str> = files.iter().map(String::as_str).collect();
        args.extend(file_refs);
        run_cmd_in_dir_with_env("rustfmt", &args, snapshot_dir, &[]);
    }
}

pub(super) fn run_staged_script_gates(plan: &StagedLintPlan, snapshot_dir: &Path) {
    if !plan.ruff_files.is_empty() {
        println!("\n--- Staged Python Script Linting (ruff) ---");
        run_ruff_on_paths(snapshot_dir, &plan.ruff_files);
    }
    if !plan.shellcheck_files.is_empty() {
        println!("\n--- Staged Shell Script & Git Hook Linting (shellcheck) ---");
        run_shellcheck_on_paths(snapshot_dir, &plan.shellcheck_files);
    }
}

pub(super) fn run_staged_markdown_and_clippy_gates(
    plan: &StagedLintPlan,
    snapshot_dir: &Path,
    cargo_envs: &[(&str, &str)],
) {
    let staged_adrs: HashSet<String> = plan
        .markdown_files
        .iter()
        .map(|p| normalize_rel_path(&p.display().to_string()))
        .filter(|p| is_adr_record_path(p))
        .collect();
    if plan.scan_all_markdown {
        println!("\n--- Staged Full-Repository Documentation Link Check ---");
        check_markdown_links_in_dir_with_edited_adrs(snapshot_dir, &staged_adrs);
    } else {
        let mut doc_targets = plan.markdown_files.clone();
        for rs_files in plan.rustfmt_by_edition.values() {
            doc_targets.extend(rs_files.iter().map(PathBuf::from));
        }
        if !doc_targets.is_empty() {
            println!("\n--- Staged Documentation Link Check ---");
            check_markdown_links_for_files_in_dir_with_edited_adrs(
                snapshot_dir,
                &doc_targets,
                &staged_adrs,
            );
        }
    }

    if let Some(host_args) = &plan.host_clippy_args {
        println!("\n--- Targeted Clippy Lints (Host) ---");
        let host_refs: Vec<&str> = host_args.iter().map(String::as_str).collect();
        run_cmd_in_dir_with_env("cargo", &host_refs, snapshot_dir, cargo_envs);
    }

    if let Some(wasm_args) = &plan.wasm_clippy_args {
        println!("\n--- Targeted Clippy Lints (WebAssembly) ---");
        let wasm_refs: Vec<&str> = wasm_args.iter().map(String::as_str).collect();
        run_cmd_in_dir_with_env("cargo", &wasm_refs, snapshot_dir, cargo_envs);
    }
}
