use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) fn normalize_rel_path(path: &str) -> String {
    let norm = path.replace('\\', "/");
    norm.strip_prefix("./").unwrap_or(&norm).to_string()
}

pub(crate) fn is_adr_record_path(rel_path: &str) -> bool {
    let trimmed = normalize_rel_path(rel_path);
    trimmed.starts_with("docs/adr/") && trimmed.ends_with(".md") && trimmed != "docs/adr/README.md"
}

pub(crate) fn is_historical_adr_checked_target(path_part: &str) -> bool {
    let norm = path_part.replace('\\', "/");
    let trimmed = norm
        .strip_prefix("./")
        .or_else(|| norm.strip_prefix('/'))
        .unwrap_or(&norm);
    if trimmed.ends_with("papers/references.bib") || trimmed == "references.bib" {
        return true;
    }
    if trimmed.starts_with("docs/adr/") {
        return true;
    }
    !trimmed.contains('/') && trimmed != "." && trimmed != ".."
}

fn git_stdout_in(root: &Path, args: &[&str]) -> Option<String> {
    let mut full_args = Vec::with_capacity(args.len() + 3);
    full_args.extend_from_slice(&["--no-optional-locks", "-c", "core.quotepath=false"]);
    full_args.extend_from_slice(args);
    let out = Command::new("git")
        .current_dir(root)
        .args(&full_args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).to_string())
}

fn is_git_repo_root(root: &Path) -> bool {
    let Some(top) = git_stdout_in(root, &["rev-parse", "--show-toplevel"]) else {
        return false;
    };
    let top_path = PathBuf::from(top.trim());
    match (fs::canonicalize(&top_path), fs::canonicalize(root)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn collect_git_adr_paths(root: &Path, args: &[&str], out: &mut HashSet<String>) {
    let Some(stdout) = git_stdout_in(root, args) else {
        return;
    };
    for line in stdout.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let norm = normalize_rel_path(line);
        if is_adr_record_path(&norm) {
            out.insert(norm);
        }
    }
}

fn sanitize_env_sha(var: &str) -> Option<String> {
    let raw = env::var(var).ok()?;
    let trimmed = raw.trim().trim_matches('"').trim();
    (!trimmed.is_empty() && !trimmed.chars().all(|c| c == '0')).then(|| trimmed.to_string())
}

pub(crate) fn discover_edited_adr_paths(root: &Path) -> HashSet<String> {
    let mut edited = HashSet::new();
    if !is_git_repo_root(root) {
        return edited;
    }
    collect_git_adr_paths(
        root,
        &["diff", "--cached", "--name-only", "--", "docs/adr"],
        &mut edited,
    );
    collect_git_adr_paths(
        root,
        &["diff", "--name-only", "--", "docs/adr"],
        &mut edited,
    );
    collect_git_adr_paths(
        root,
        &[
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            "docs/adr",
        ],
        &mut edited,
    );

    let head = sanitize_env_sha("HEAD_SHA").unwrap_or_else(|| "HEAD".to_string());
    let base = sanitize_env_sha("BASE_SHA").or_else(|| {
        ["origin/main", "main"].into_iter().find_map(|branch| {
            let mb = git_stdout_in(root, &["merge-base", &head, branch])?;
            let trimmed = mb.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        })
    });
    if let Some(base_ref) = base {
        let range = format!("{base_ref}...{head}");
        collect_git_adr_paths(
            root,
            &["diff", "--name-only", &range, "--", "docs/adr"],
            &mut edited,
        );
    }
    edited
}
