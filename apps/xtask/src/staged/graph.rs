use super::WorkspaceCrate;
use std::fs;
use std::path::Path;

pub(crate) fn is_root_config_escalation(path: &str) -> bool {
    workspace_manifest::is_root_escalation_path(path)
}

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

pub(crate) fn is_whitelist_debt_only_contents(head_content: &str, staged_content: &str) -> bool {
    strip_verification_debt_sections(head_content)
        == strip_verification_debt_sections(staged_content)
}

pub(crate) fn is_whitelist_debt_only_staged(repo_root: &Path, snapshot_dir: &Path) -> bool {
    let Ok(head_out) = std::process::Command::new("git")
        .current_dir(repo_root)
        .args([
            "--no-optional-locks",
            "show",
            "HEAD:verification_whitelist.toml",
        ])
        .output()
    else {
        return false;
    };
    if !head_out.status.success() {
        return false;
    }
    let Ok(staged_content) = fs::read_to_string(snapshot_dir.join("verification_whitelist.toml"))
    else {
        return false;
    };
    is_whitelist_debt_only_contents(&String::from_utf8_lossy(&head_out.stdout), &staged_content)
}

#[cfg(test)]
pub(crate) fn parse_workspace_members(root_manifest: &str) -> Vec<String> {
    workspace_manifest::parse_workspace_members_std(root_manifest).unwrap_or_default()
}

pub(crate) fn load_workspace_crates(root: &Path) -> Vec<WorkspaceCrate> {
    workspace_manifest::load_workspace_crates(root)
}

pub(crate) fn expand_reverse_dependents<'a>(
    direct: &[&'a WorkspaceCrate],
    crates: &'a [WorkspaceCrate],
) -> Vec<&'a WorkspaceCrate> {
    workspace_manifest::expand_reverse_dependents(direct, crates)
}
