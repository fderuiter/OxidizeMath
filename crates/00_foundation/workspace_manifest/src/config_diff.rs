//! Pure-`std` diff classifier for root verification and traceability configuration files.
//!
//! Shared between `xtask` (`lint-staged`/`lint-push`) and `unified_verification` (`batch-staged`)
//! so routine `[verification_debt]`, `[doc_verification.min_src_doctests]`, and additive
//! `traceability.toml` `[links]` / `[modules]` edits stay crate-scoped instead of escalating
//! across all workspace crates.

use crate::graph::WorkspaceCrate;
use crate::toml_lite::{strip_toml_comment, unquote_str_slice};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;

/// Classification result for a diff of a root configuration file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigDiffScope {
    /// Effective TOML content is unchanged (comments or whitespace only).
    Noop,
    /// Edits are confined to crate-scoped entries or `[verification_debt]` tables.
    /// Contains the set of directly affected workspace package names.
    Scoped(BTreeSet<String>),
    /// Edits touch global policy, non-additive traceability entries, unrecognized sections,
    /// or could not be safely classified (fail-closed).
    FullWorkspace,
}

impl ConfigDiffScope {
    /// Returns `true` when this classification requires full-workspace escalation.
    #[must_use]
    pub const fn is_full_workspace(&self) -> bool {
        matches!(self, Self::FullWorkspace)
    }
}

#[derive(Default)]
struct ParsedSections {
    /// Normalized non-comment lines per section header (preserving order for `[[...]]` arrays).
    raw_lines: BTreeMap<String, Vec<String>>,
    /// Key-value maps for flat table sections.
    kv_tables: BTreeMap<String, BTreeMap<String, String>>,
    /// Sections that contained malformed or multi-line entries incompatible with key-level diffing.
    complex_sections: BTreeSet<String>,
}

fn parse_toml_sections(src: &str) -> ParsedSections {
    let mut parsed = ParsedSections::default();
    let mut current = String::new();
    let mut nesting: i32 = 0;

    for raw_line in src.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if nesting == 0 && line.starts_with('[') && line.ends_with(']') {
            let header = line.trim_start_matches('[').trim_end_matches(']').trim();
            current = header.to_string();
            parsed.raw_lines.entry(current.clone()).or_default();
            if line.starts_with("[[") {
                parsed
                    .raw_lines
                    .entry(current.clone())
                    .or_default()
                    .push(line.to_string());
            }
            continue;
        }
        parsed
            .raw_lines
            .entry(current.clone())
            .or_default()
            .push(line.to_string());

        let prev_nesting = nesting;
        update_bracket_nesting(line, &mut nesting);
        if prev_nesting != 0 || nesting != 0 {
            parsed.complex_sections.insert(current.clone());
            continue;
        }
        if let Some((raw_k, raw_v)) = line.split_once('=') {
            let key = normalize_toml_key(raw_k);
            let val = raw_v.trim().to_string();
            if key.is_empty() || val.is_empty() {
                parsed.complex_sections.insert(current.clone());
            } else {
                parsed
                    .kv_tables
                    .entry(current.clone())
                    .or_default()
                    .insert(key, val);
            }
        } else {
            parsed.complex_sections.insert(current.clone());
        }
    }
    parsed
}

fn normalize_toml_key(raw_key: &str) -> String {
    unquote_str_slice(raw_key)
        .unwrap_or_else(|| raw_key.trim())
        .to_string()
}

fn update_bracket_nesting(line: &str, depth: &mut i32) {
    let mut in_quotes = false;
    let mut escaped = false;
    for ch in line.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
        } else if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if ch == '[' || ch == '{' {
                *depth += 1;
            } else if ch == ']' || ch == '}' {
                *depth = (*depth - 1).max(0);
            }
        }
    }
}

fn is_debt_section(section: &str) -> bool {
    section == "verification_debt" || section.starts_with("verification_debt.")
}

fn collect_changed_keys(
    head: Option<&BTreeMap<String, String>>,
    staged: Option<&BTreeMap<String, String>>,
) -> Vec<String> {
    let mut keys = BTreeSet::new();
    if let Some(m) = head {
        keys.extend(m.keys().cloned());
    }
    if let Some(m) = staged {
        keys.extend(m.keys().cloned());
    }
    keys.into_iter()
        .filter(|k| head.and_then(|m| m.get(k)) != staged.and_then(|m| m.get(k)))
        .collect()
}

fn resolve_known_package(pkg: &str, crates: &[WorkspaceCrate]) -> Option<String> {
    crates
        .iter()
        .find(|c| c.package_name == pkg)
        .map(|c| c.package_name.clone())
}

fn resolve_module_owner_packages(key: &str, crates: &[WorkspaceCrate]) -> Vec<String> {
    crates
        .iter()
        .filter(|c| {
            c.package_name == key
                || c.metadata.facade_module.as_deref() == Some(key)
                || c.package_name.strip_prefix("domain_") == Some(key)
        })
        .map(|c| c.package_name.clone())
        .collect()
}

fn classify_debt_section_changes(
    section: &str,
    head: &ParsedSections,
    staged: &ParsedSections,
    crates: &[WorkspaceCrate],
    scoped: &mut BTreeSet<String>,
) {
    if !matches!(
        section,
        "verification_debt.crate_opt_out_caps" | "verification_debt.file_opt_out_caps"
    ) {
        return;
    }
    for key in collect_changed_keys(head.kv_tables.get(section), staged.kv_tables.get(section)) {
        let pkg_candidate = key.split(':').next().unwrap_or(&key);
        if let Some(pkg) = resolve_known_package(pkg_candidate, crates) {
            scoped.insert(pkg);
        }
    }
}

fn classify_min_src_doctests_changes(
    head: &ParsedSections,
    staged: &ParsedSections,
    crates: &[WorkspaceCrate],
    scoped: &mut BTreeSet<String>,
) -> bool {
    const SECTION: &str = "doc_verification.min_src_doctests";
    if head.complex_sections.contains(SECTION) || staged.complex_sections.contains(SECTION) {
        return false;
    }
    for key in collect_changed_keys(head.kv_tables.get(SECTION), staged.kv_tables.get(SECTION)) {
        let Some(pkg) = resolve_known_package(&key, crates) else {
            return false;
        };
        scoped.insert(pkg);
    }
    true
}

/// Classifies a diff of `verification_whitelist.toml` between `head_content` and `staged_content`.
///
/// Edits confined to `[verification_debt]` / `[verification_debt.*]` or known package keys under
/// `[doc_verification.min_src_doctests]` return [`ConfigDiffScope::Scoped`]. Any edit to global
/// policy sections (`[verify_suite]`, `[security]`, `[entropy_guard]`, `[doc_verification]`, etc.)
/// or unrecognized sections fails closed to [`ConfigDiffScope::FullWorkspace`].
#[must_use]
pub fn classify_whitelist_diff(
    head_content: &str,
    staged_content: &str,
    crates: &[WorkspaceCrate],
) -> ConfigDiffScope {
    let head = parse_toml_sections(head_content);
    let staged = parse_toml_sections(staged_content);
    let all_sections: BTreeSet<&str> = head
        .raw_lines
        .keys()
        .chain(staged.raw_lines.keys())
        .map(String::as_str)
        .collect();

    let mut any_change = false;
    let mut scoped = BTreeSet::new();
    for section in all_sections {
        if head.raw_lines.get(section) == staged.raw_lines.get(section) {
            continue;
        }
        any_change = true;
        if is_debt_section(section) {
            classify_debt_section_changes(section, &head, &staged, crates, &mut scoped);
        } else if section == "doc_verification.min_src_doctests" {
            if !classify_min_src_doctests_changes(&head, &staged, crates, &mut scoped) {
                return ConfigDiffScope::FullWorkspace;
            }
        } else {
            return ConfigDiffScope::FullWorkspace;
        }
    }

    if any_change {
        ConfigDiffScope::Scoped(scoped)
    } else {
        ConfigDiffScope::Noop
    }
}

fn classify_additive_traceability_section(
    section: &str,
    head: &ParsedSections,
    staged: &ParsedSections,
    crates: &[WorkspaceCrate],
    scoped: &mut BTreeSet<String>,
) -> bool {
    if head.complex_sections.contains(section) || staged.complex_sections.contains(section) {
        return false;
    }
    let empty = BTreeMap::new();
    let head_map = head.kv_tables.get(section).unwrap_or(&empty);
    let staged_map = staged.kv_tables.get(section).unwrap_or(&empty);

    for (k, head_val) in head_map {
        if staged_map.get(k) != Some(head_val) {
            return false;
        }
    }
    for k in staged_map.keys() {
        if head_map.contains_key(k) {
            continue;
        }
        let owners = resolve_module_owner_packages(k, crates);
        if owners.is_empty() {
            return false;
        }
        scoped.extend(owners);
    }
    true
}

/// Classifies a diff of `traceability.toml` between `head_content` and `staged_content`.
///
/// Strictly additive entries in `[links]` and `[modules]` that map to known workspace crates
/// return [`ConfigDiffScope::Scoped`]. Modifications/removals of existing entries, edits to
/// `[semver_lock]`, or unrecognized sections fail closed to [`ConfigDiffScope::FullWorkspace`].
#[must_use]
pub fn classify_traceability_diff(
    head_content: &str,
    staged_content: &str,
    crates: &[WorkspaceCrate],
) -> ConfigDiffScope {
    let head = parse_toml_sections(head_content);
    let staged = parse_toml_sections(staged_content);
    let all_sections: BTreeSet<&str> = head
        .raw_lines
        .keys()
        .chain(staged.raw_lines.keys())
        .map(String::as_str)
        .collect();

    let mut any_change = false;
    let mut scoped = BTreeSet::new();
    for section in all_sections {
        if head.raw_lines.get(section) == staged.raw_lines.get(section) {
            continue;
        }
        any_change = true;
        if matches!(section, "links" | "modules") {
            if !classify_additive_traceability_section(section, &head, &staged, crates, &mut scoped)
            {
                return ConfigDiffScope::FullWorkspace;
            }
        } else {
            return ConfigDiffScope::FullWorkspace;
        }
    }

    if any_change {
        ConfigDiffScope::Scoped(scoped)
    } else {
        ConfigDiffScope::Noop
    }
}

fn read_staged_config_content(
    repo_root: &Path,
    staged_root: &Path,
    rel_path: &str,
) -> Option<String> {
    if staged_root != repo_root {
        return fs::read_to_string(staged_root.join(rel_path)).ok();
    }
    let index_spec = format!(":{rel_path}");
    if let Ok(out) = Command::new("git")
        .current_dir(repo_root)
        .args(["--no-optional-locks", "show", &index_spec])
        .output()
        && out.status.success()
    {
        return Some(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    fs::read_to_string(repo_root.join(rel_path)).ok()
}

pub(crate) fn classify_staged_config_diff_with<F, G>(
    rel_path: &str,
    crates: &[WorkspaceCrate],
    read_head: F,
    read_staged: G,
) -> ConfigDiffScope
where
    F: FnOnce(&str) -> Option<String>,
    G: FnOnce(&str) -> Option<String>,
{
    let norm = rel_path.trim().replace('\\', "/");
    let clean = norm.trim_start_matches("./");
    if !matches!(clean, "verification_whitelist.toml" | "traceability.toml") {
        return ConfigDiffScope::FullWorkspace;
    }

    let Some(head_content) = read_head(clean) else {
        return ConfigDiffScope::FullWorkspace;
    };
    let Some(staged_content) = read_staged(clean) else {
        return ConfigDiffScope::FullWorkspace;
    };

    match clean {
        "verification_whitelist.toml" => {
            classify_whitelist_diff(&head_content, &staged_content, crates)
        }
        "traceability.toml" => classify_traceability_diff(&head_content, &staged_content, crates),
        _ => ConfigDiffScope::FullWorkspace,
    }
}

/// Classifies a staged root config edit (`verification_whitelist.toml` or `traceability.toml`)
/// against `HEAD` in `repo_root`, failing closed to [`ConfigDiffScope::FullWorkspace`] if `git show`
/// fails or the staged file cannot be read.
#[must_use]
pub fn classify_staged_config_diff(
    repo_root: &Path,
    staged_root: &Path,
    rel_path: &str,
    crates: &[WorkspaceCrate],
) -> ConfigDiffScope {
    classify_staged_config_diff_with(
        rel_path,
        crates,
        |clean| {
            let head_spec = format!("HEAD:{clean}");
            let head_out = Command::new("git")
                .current_dir(repo_root)
                .args(["--no-optional-locks", "show", &head_spec])
                .output()
                .ok()?;
            head_out
                .status
                .success()
                .then(|| String::from_utf8_lossy(&head_out.stdout).into_owned())
        },
        |clean| read_staged_config_content(repo_root, staged_root, clean),
    )
}

#[cfg(test)]
#[path = "config_diff_tests.rs"]
mod tests;
