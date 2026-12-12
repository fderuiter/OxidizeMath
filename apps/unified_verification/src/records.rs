mod adr_validation;
pub(crate) mod comment_scanner;
mod git_range;
mod trigger_policy;

#[cfg(test)]
mod adr_conflict_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trigger_policy_tests;

pub(crate) use trigger_policy::is_core_path;

use std::env;
use std::path::Path;

/// Source of Git changes inspected during ADR verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DiffSource {
    /// Staged index only (`git diff --cached`).
    Staged,
    /// Staged index and branch commits relative to a resolved merge-base (`git diff --cached <base>`).
    CachedBase(String),
    /// Explicit commit range (`git diff <base>...<head>`).
    Range { base: String, head: String },
    /// Single `HEAD` commit (`git diff-tree` / `git show HEAD`).
    Head,
}

/// CLI entrypoint for `unified_verification verify-records`.
pub fn verify_records(args: &[String]) -> bool {
    let force_staged = args.iter().any(|a| a == "--staged");
    let raw_base = env::var("BASE_SHA").ok();
    let raw_head = env::var("HEAD_SHA").ok();
    let root = crate::manifest_cache::workspace_root_dir();
    verify_records_in_dir_opts(
        &root,
        raw_base.as_deref(),
        raw_head.as_deref(),
        force_staged,
    )
}

#[cfg(test)]
pub fn verify_records_in_dir(
    repo_dir: &Path,
    raw_base: Option<&str>,
    raw_head: Option<&str>,
) -> bool {
    verify_records_in_dir_opts(repo_dir, raw_base, raw_head, false)
}

/// Verifies ADR structure, unique prefixes, and core-crate ADR update rules inside `repo_dir`.
pub fn verify_records_in_dir_opts(
    repo_dir: &Path,
    raw_base: Option<&str>,
    raw_head: Option<&str>,
    force_staged: bool,
) -> bool {
    let base_sha = git_range::sanitize_sha(raw_base);
    let head_sha = git_range::sanitize_sha(raw_head);

    let Some((changed_files, source)) = git_range::select_changed_files(
        repo_dir,
        base_sha.as_deref(),
        head_sha.as_deref(),
        force_staged,
    ) else {
        return false;
    };

    let repo_adrs_ok = adr_validation::validate_repository_adrs(repo_dir, &source);
    let active_additions_ok = adr_validation::validate_no_new_legacy_adrs(repo_dir, &source);
    if !repo_adrs_ok || !active_additions_ok {
        return false;
    }

    let changed_files = changed_files.replace('\\', "/");
    println!("Changed files:\n{}", changed_files);

    let changed_lines: Vec<&str> = changed_files
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let assessment = trigger_policy::evaluate_adr_triggers(repo_dir, &source, &changed_lines);
    if !assessment.requires_adr() {
        println!(
            "No ADR-triggering changes detected (added production Rust lines: {} <= {}). Skipping ADR requirement.",
            assessment.added_production_lines,
            trigger_policy::MAX_PRODUCTION_LINES_WITHOUT_ADR
        );
        return true;
    }

    println!(
        "ADR-triggering changes detected (added production Rust lines: {}, structural triggers: {:?}).",
        assessment.added_production_lines, assessment.structural_triggers
    );
    let active_files = git_range::active_changed_files(repo_dir, &source);
    let adr_modified = active_files
        .iter()
        .any(|p| adr_validation::is_valid_adr_rel_path(p));
    if !adr_modified {
        println!(
            "Verification failed! An active Markdown ADR in docs/adr/ (docs/adr/YYYYMMDD-slug.md) must be created or updated when adding > {} production Rust lines or modifying api_baseline*, traceability.toml, or runtime Cargo.toml tables.",
            trigger_policy::MAX_PRODUCTION_LINES_WITHOUT_ADR
        );
        return false;
    }
    println!("ADR verification passed.");
    true
}
