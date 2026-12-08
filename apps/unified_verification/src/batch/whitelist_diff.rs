use std::fs;
use std::path::Path;
use std::process::Command;

fn strip_verification_debt_sections(toml_src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_debt = false;
    for raw_line in toml_src.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let header = trimmed.trim_start_matches('[').trim_end_matches(']').trim();
            in_debt = header == "verification_debt" || header.starts_with("verification_debt.");
            if !in_debt {
                out.push(trimmed.to_string());
            }
            continue;
        }
        if !in_debt {
            out.push(trimmed.to_string());
        }
    }
    out
}

/// Returns `true` when `staged_content` differs from `head_content` solely inside
/// `[verification_debt]` / `[verification_debt.*]` tables.
pub(crate) fn is_whitelist_debt_only_contents(head_content: &str, staged_content: &str) -> bool {
    strip_verification_debt_sections(head_content)
        == strip_verification_debt_sections(staged_content)
}

/// Returns `true` when the staged `verification_whitelist.toml` in `repo_dir` modifies only
/// `[verification_debt]` / `[verification_debt.*]` relative to `HEAD`. Fails closed (`false`)
/// if `HEAD` or the staged file cannot be read.
pub(crate) fn is_staged_whitelist_debt_only(repo_dir: &Path) -> bool {
    let Ok(head_out) = Command::new("git")
        .current_dir(repo_dir)
        .args(["show", "HEAD:verification_whitelist.toml"])
        .output()
    else {
        return false;
    };
    if !head_out.status.success() {
        return false;
    }
    let head_content = String::from_utf8_lossy(&head_out.stdout);
    let staged_content = match Command::new("git")
        .current_dir(repo_dir)
        .args(["show", ":verification_whitelist.toml"])
        .output()
    {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).into_owned(),
        _ => match fs::read_to_string(repo_dir.join(crate::whitelist::WHITELIST_FILE_NAME)) {
            Ok(s) => s,
            Err(_) => return false,
        },
    };
    is_whitelist_debt_only_contents(&head_content, &staged_content)
}

pub(crate) fn is_root_escalation_path(path: &str) -> bool {
    workspace_manifest::is_root_escalation_path(path)
}

pub(crate) fn select_touched_members(
    all_staged: &[String],
    workspace_members: &[String],
) -> Vec<String> {
    if all_staged.iter().any(|p| is_root_escalation_path(p)) {
        return workspace_members.to_vec();
    }
    let mut touched = Vec::new();
    for member in workspace_members {
        let prefix = format!("{member}/");
        let manifest = format!("{member}/Cargo.toml");
        if all_staged
            .iter()
            .any(|p| p == &manifest || p.starts_with(&prefix))
        {
            touched.push(member.clone());
        }
    }
    touched
}

pub(crate) fn select_touched_policy_members_scoped(
    all_staged: &[String],
    workspace_members: &[String],
) -> Vec<String> {
    let mut touched = Vec::new();
    for member in workspace_members {
        let prefix = format!("{member}/");
        let manifest = format!("{member}/Cargo.toml");
        let is_touched = all_staged.iter().any(|p| {
            p == &manifest
                || (p.starts_with(&prefix)
                    && (p.ends_with(".rs") || p.ends_with(".md") || p.ends_with("/Cargo.toml")))
        });
        if is_touched {
            touched.push(member.clone());
        }
    }
    touched
}

#[cfg(test)]
pub(crate) fn select_touched_policy_members(
    all_staged: &[String],
    workspace_members: &[String],
) -> Vec<String> {
    if all_staged.iter().any(|p| is_root_escalation_path(p)) {
        return workspace_members.to_vec();
    }
    select_touched_policy_members_scoped(all_staged, workspace_members)
}

pub(crate) fn print_debt_items(debt: Vec<String>) -> bool {
    let passed = debt.is_empty();
    for item in debt {
        println!("{}", item);
    }
    passed
}

pub fn run_traceability_with_cache(
    auto_fix: bool,
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> bool {
    match oxidize_traceability::traceability::run_workspace_traceability_with_cache(auto_fix, cache)
    {
        Ok(passed) => passed,
        Err(err) => {
            eprintln!("Error scanning repository: {}", err);
            false
        }
    }
}

pub fn run_traceability_in_process(args: &[String]) -> bool {
    let auto_fix = args.iter().any(|arg| arg == "--auto-fix");
    let mut cache = oxidize_traceability::traceability::AstCache::new();
    run_traceability_with_cache(auto_fix, &mut cache)
}
