use super::{audit_single_member, doctests, lint_policy, resolve_active_whitelist_path};
use std::path::Path;

#[cfg(test)]
pub(crate) fn run_policy_audit_with_whitelist(members: &[&str], whitelist_path: &Path) -> bool {
    let ws_root = whitelist_path.parent().unwrap_or_else(|| Path::new("."));
    run_policy_audit_in_dir_with_whitelist(ws_root, members, whitelist_path)
}

#[cfg(test)]
pub(crate) fn run_policy_audit_in_dir_with_whitelist(
    ws_root: &Path,
    members: &[&str],
    whitelist_path: &Path,
) -> bool {
    let (mut cache, mut manifest_cache) = (
        oxidize_traceability::traceability::AstCache::new(),
        crate::manifest_cache::ManifestCache::new(),
    );
    run_policy_audit_in_dir_with_whitelist_and_caches(
        ws_root,
        members,
        whitelist_path,
        &mut cache,
        &mut manifest_cache,
    )
}

pub(crate) fn run_policy_audit_in_dir_with_whitelist_and_caches(
    ws_root: &Path,
    members: &[&str],
    whitelist_path: &Path,
    cache: &mut oxidize_traceability::traceability::AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    let whitelist = match crate::whitelist::load_whitelist_strict(None, &[whitelist_path]) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("[!] {}", err);
            return false;
        }
    };
    let max_fn_lines = lint_policy::load_too_many_lines_threshold_in(ws_root);
    let mut success = true;
    println!(
        "Running Policy Audit for lint inheritance, Clippy/dead-code bypasses, and unused dependencies..."
    );
    for member in members {
        if !audit_single_member(
            ws_root,
            member,
            &whitelist,
            max_fn_lines,
            cache,
            manifest_cache,
        ) {
            success = false;
        }
    }
    success
}

pub(crate) fn audit_staged_markdown_fences(staged_md_paths: &[String]) -> bool {
    let whitelist_path = resolve_active_whitelist_path();
    let whitelist = match crate::whitelist::load_whitelist_strict(None, &[whitelist_path]) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("[!] {}", err);
            return false;
        }
    };
    let max_fn_lines = lint_policy::load_too_many_lines_threshold();
    doctests::audit_staged_markdown_fences_with_whitelist(staged_md_paths, &whitelist, max_fn_lines)
}
