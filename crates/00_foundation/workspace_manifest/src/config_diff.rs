//! Pure-`std` diff classifier for root verification and traceability configuration files.
//!
//! Shared between `xtask` (`lint-staged`/`lint-push`) and `unified_verification` (`batch-staged`)
//! so routine `[verification_debt]`, `[doc_verification.min_src_doctests]`, and additive
//! `traceability.toml` `[links]` / `[modules]` edits stay crate-scoped instead of escalating
//! across all workspace crates.

mod parse;

use crate::graph::WorkspaceCrate;
use crate::toml_lite::unquote_str_slice;
use parse::{ParsedSections, collect_changed_keys, parse_array_table_entries, parse_toml_sections};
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

fn is_debt_section(section: &str) -> bool {
    section == "verification_debt" || section.starts_with("verification_debt.")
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

fn resolve_workspace_path_package(path: &str, crates: &[WorkspaceCrate]) -> Option<String> {
    let norm = path.trim().replace('\\', "/");
    let clean = norm.trim_start_matches("./");
    if clean.is_empty() || clean.split('/').any(|seg| seg == "..") {
        return None;
    }
    crates
        .iter()
        .filter(|c| {
            let dir = c.dir.trim_end_matches('/');
            clean == dir
                || clean
                    .strip_prefix(dir)
                    .is_some_and(|rest| rest.starts_with('/'))
        })
        .max_by_key(|c| c.dir.len())
        .map(|c| c.package_name.clone())
}

fn resolve_crate_prefix_package(key: &str, crates: &[WorkspaceCrate]) -> Option<String> {
    let (pkg, rest) = key.split_once(':')?;
    if rest.trim().is_empty() {
        return None;
    }
    resolve_known_package(pkg.trim(), crates)
}

fn resolve_crate_or_path_package(key: &str, crates: &[WorkspaceCrate]) -> Option<String> {
    if key.contains(':') {
        resolve_crate_prefix_package(key, crates)
    } else {
        resolve_workspace_path_package(key, crates)
    }
}

fn classify_debt_section_changes(
    section: &str,
    head: &ParsedSections,
    staged: &ParsedSections,
    crates: &[WorkspaceCrate],
    scoped: &mut BTreeSet<String>,
) -> bool {
    if !matches!(
        section,
        "verification_debt.crate_opt_out_caps"
            | "verification_debt.file_opt_out_caps"
            | "verification_debt.crate_alloc_ok_caps"
    ) {
        return true;
    }
    if head.complex_sections.contains(section) || staged.complex_sections.contains(section) {
        return false;
    }
    for key in collect_changed_keys(head.kv_tables.get(section), staged.kv_tables.get(section)) {
        let resolved = if section == "verification_debt.file_opt_out_caps" {
            resolve_crate_or_path_package(&key, crates)
        } else {
            resolve_known_package(key.split(':').next().unwrap_or(&key), crates)
        };
        let Some(pkg) = resolved else {
            return false;
        };
        scoped.insert(pkg);
    }
    true
}

fn classify_keyed_section_changes<F>(
    section: &str,
    head: &ParsedSections,
    staged: &ParsedSections,
    crates: &[WorkspaceCrate],
    scoped: &mut BTreeSet<String>,
    resolver: F,
) -> bool
where
    F: Fn(&str, &[WorkspaceCrate]) -> Option<String>,
{
    if head.complex_sections.contains(section) || staged.complex_sections.contains(section) {
        return false;
    }
    for key in collect_changed_keys(head.kv_tables.get(section), staged.kv_tables.get(section)) {
        let Some(pkg) = resolver(&key, crates) else {
            return false;
        };
        scoped.insert(pkg);
    }
    true
}

fn classify_index_guard_exemptions(
    head: &ParsedSections,
    staged: &ParsedSections,
    crates: &[WorkspaceCrate],
    scoped: &mut BTreeSet<String>,
) -> bool {
    const SECTION: &str = "index_guard.exemptions";
    const HEADER: &str = "[[index_guard.exemptions]]";
    if head.complex_sections.contains(SECTION) || staged.complex_sections.contains(SECTION) {
        return false;
    }
    let empty = Vec::new();
    let Some(head_counts) =
        parse_array_table_entries(head.raw_lines.get(SECTION).unwrap_or(&empty), HEADER)
    else {
        return false;
    };
    let Some(staged_counts) =
        parse_array_table_entries(staged.raw_lines.get(SECTION).unwrap_or(&empty), HEADER)
    else {
        return false;
    };
    for entry in head_counts.keys().chain(staged_counts.keys()) {
        if head_counts.get(entry) == staged_counts.get(entry) {
            continue;
        }
        let Some(raw_file) = entry.get("file") else {
            return false;
        };
        let Some(file_path) = unquote_str_slice(raw_file) else {
            return false;
        };
        let Some(pkg) = resolve_crate_or_path_package(file_path, crates) else {
            return false;
        };
        scoped.insert(pkg);
    }
    true
}

/// Classifies a diff of `verification_whitelist.toml` between `head_content` and `staged_content`.
///
/// Edits confined to `[verification_debt]` / `[verification_debt.*]` or known crate-scoped ratchet
/// tables (`[doc_verification.min_src_doctests]`, `[doc_verification.approved_ignore_fences]`,
/// `[missing_docs.files]`, `[cohesion.impl_shard_caps]`, `[cohesion.unguarded_path_caps]`, and
/// `[[index_guard.exemptions]]`) return [`ConfigDiffScope::Scoped`]. Any edit to global policy
/// sections (`[verify_suite]`, `[security]`, `[entropy_guard]`, `[doc_verification]`, etc.) or
/// unknown/unrecognized entries fails closed to [`ConfigDiffScope::FullWorkspace`].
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
        let ok = match section {
            s if is_debt_section(s) => {
                classify_debt_section_changes(s, &head, &staged, crates, &mut scoped)
            }
            "doc_verification.min_src_doctests" => classify_keyed_section_changes(
                section,
                &head,
                &staged,
                crates,
                &mut scoped,
                resolve_known_package,
            ),
            "cohesion.impl_shard_caps" => classify_keyed_section_changes(
                section,
                &head,
                &staged,
                crates,
                &mut scoped,
                resolve_crate_prefix_package,
            ),
            "missing_docs.files"
            | "cohesion.unguarded_path_caps"
            | "doc_verification.approved_ignore_fences" => classify_keyed_section_changes(
                section,
                &head,
                &staged,
                crates,
                &mut scoped,
                resolve_crate_or_path_package,
            ),
            "index_guard.exemptions" => {
                classify_index_guard_exemptions(&head, &staged, crates, &mut scoped)
            }
            _ => false,
        };
        if !ok {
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
