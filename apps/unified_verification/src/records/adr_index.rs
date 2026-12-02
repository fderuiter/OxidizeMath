use super::DiffSource;
use super::git_range::{commit_oid, git_stdout, inspect_staged_index};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

pub(crate) const ADR_INDEX_REL: &str = "docs/adr/README.md";

/// Returns `true` when `rel_path` refers to the directory ADR index (`docs/adr/README.md`).
pub(crate) fn is_adr_index_rel_path(rel_path: &str) -> bool {
    let clean = rel_path.trim().replace('\\', "/");
    clean
        .trim_start_matches("./")
        .eq_ignore_ascii_case(ADR_INDEX_REL)
}

fn load_adr_index_for_source(
    repo_dir: &Path,
    source: &DiffSource,
) -> Result<Option<String>, String> {
    match source {
        DiffSource::Staged => {
            let Some(out) = git_stdout(repo_dir, &["ls-files", "--", ADR_INDEX_REL]) else {
                return Ok(None);
            };
            if out.lines().all(|l| l.trim().is_empty()) {
                return Ok(None);
            }
            git_stdout(repo_dir, &["show", &format!(":{ADR_INDEX_REL}")])
                .map(Some)
                .ok_or_else(|| format!("Failed to read staged blob for {ADR_INDEX_REL}"))
        }
        DiffSource::Range { head, .. }
            if commit_oid(repo_dir, head) != commit_oid(repo_dir, "HEAD") =>
        {
            let Some(out) = git_stdout(
                repo_dir,
                &["ls-tree", "--name-only", head, "--", ADR_INDEX_REL],
            ) else {
                return Ok(None);
            };
            if out.lines().all(|l| l.trim().is_empty()) {
                return Ok(None);
            }
            git_stdout(repo_dir, &["show", &format!("{head}:{ADR_INDEX_REL}")])
                .map(Some)
                .ok_or_else(|| format!("Failed to read {head}:{ADR_INDEX_REL}"))
        }
        DiffSource::CachedBase(_) => {
            let is_staged = inspect_staged_index(repo_dir)
                .lines()
                .any(is_adr_index_rel_path);
            if is_staged
                && let Some(blob) = git_stdout(repo_dir, &["show", &format!(":{ADR_INDEX_REL}")])
            {
                return Ok(Some(blob));
            }
            read_working_tree_index(repo_dir)
        }
        DiffSource::Range { .. } | DiffSource::Head => read_working_tree_index(repo_dir),
    }
}

fn read_working_tree_index(repo_dir: &Path) -> Result<Option<String>, String> {
    let index_path = repo_dir.join(ADR_INDEX_REL);
    if !index_path.is_file() {
        return Ok(None);
    }
    fs::read_to_string(&index_path)
        .map(Some)
        .map_err(|err| format!("Failed to read {}: {err}", index_path.display()))
}

fn extract_adr_bullet_target(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if !trimmed.starts_with("- [") && !trimmed.starts_with("* [") {
        return None;
    }
    let (_, after_open) = trimmed.rsplit_once("](")?;
    let raw_target = after_open.strip_suffix(')')?.trim();
    let target = raw_target.split('#').next().unwrap_or(raw_target).trim();
    if target.is_empty()
        || target.starts_with("../")
        || target.starts_with("http://")
        || target.starts_with("https://")
    {
        return None;
    }
    Some(target.trim_start_matches("./"))
}

/// Validates `docs/adr/README.md` (when present) for broken ADR targets and duplicate index entries.
pub(crate) fn validate_adr_index_for_source(
    repo_dir: &Path,
    source: &DiffSource,
    adrs: &BTreeMap<String, String>,
) -> Result<Vec<String>, String> {
    let Some(content) = load_adr_index_for_source(repo_dir, source)? else {
        return Ok(Vec::new());
    };
    let mut violations = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for (idx, line) in content.lines().enumerate() {
        let Some(target) = extract_adr_bullet_target(line) else {
            continue;
        };
        let adr_rel = format!("docs/adr/{target}");
        if !adrs.contains_key(&adr_rel) {
            violations.push(format!(
                "{ADR_INDEX_REL}:{}: Indexed ADR target '{target}' does not exist under docs/adr/",
                idx + 1
            ));
        } else if !seen.insert(adr_rel) {
            violations.push(format!(
                "{ADR_INDEX_REL}:{}: Duplicate ADR index entry for '{target}'",
                idx + 1
            ));
        }
    }
    Ok(violations)
}
