//! Scoped citation and module-registration verification for staged `.rs` files in `batch-staged`.
//!
//! Full workspace traceability (global assertion density, orphan paper detection, and
//! cross-file semantic integrity) runs in `xtask lint-push`, `xtask lint-all`, and whenever
//! `traceability.toml`, `papers/`, or root workspace configs are staged.

use crate::whitelist::VerifySuiteConfig;
use oxidize_traceability::ast_visitor::is_dedicated_test_path;
use oxidize_traceability::traceability::{AstCache, FileAstSummary};
use oxidize_traceability::workspace::{
    ReleaseRole, WorkspacePackageMeta, discover_workspace_packages_std,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

pub(crate) fn requires_full_traceability(all_staged: &[String], escalate: bool) -> bool {
    escalate
        || all_staged.iter().any(|p| {
            let norm = p.replace('\\', "/");
            let rel = norm.trim_start_matches("./");
            rel == "traceability.toml" || rel.starts_with("papers/")
        })
}

fn is_traced_module_rs_path(rel: &str, packages: &[WorkspacePackageMeta]) -> bool {
    if !rel.ends_with(".rs") {
        return false;
    }
    packages.iter().any(|pkg| {
        pkg.participates_in_traceability()
            && rel.starts_with(&format!(
                "{}/{}/",
                pkg.member_path,
                pkg.traceability_subdir()
            ))
    })
}

fn is_first_party_rs_path(rel: &str, packages: &[WorkspacePackageMeta]) -> bool {
    if !rel.ends_with(".rs") || rel.contains("/target/") {
        return false;
    }
    if packages.is_empty() {
        return (rel.starts_with("crates/") || rel.starts_with("apps/"))
            && !rel.contains("unified_verification/");
    }
    packages.iter().any(|pkg| {
        pkg.package_name != "unified_verification"
            && pkg.effective_release_role() != Some(ReleaseRole::Vendored)
            && rel.starts_with(&format!("{}/", pkg.member_path))
    })
}

struct RegistrySnapshot {
    registered_modules: HashSet<String>,
    broken_registry_entries: Vec<(String, String)>,
}

fn load_registry_snapshot(workspace_root: &Path) -> Result<Option<RegistrySnapshot>, String> {
    let registry_path = workspace_root.join("traceability.toml");
    if !registry_path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&registry_path)
        .map_err(|e| format!("Failed to read {}: {e}", registry_path.display()))?;
    let table: toml::Table = raw
        .parse()
        .map_err(|e| format!("Invalid TOML in {}: {e}", registry_path.display()))?;

    let mut valid_papers = HashSet::new();
    if let Ok(entries) = fs::read_dir(workspace_root.join("papers")) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str()
                && name.ends_with(".tex")
            {
                valid_papers.insert(name.to_string());
            }
        }
    }

    let mut registered_modules = HashSet::new();
    let mut broken_registry_entries = Vec::new();
    if let Some(links) = table.get("links").and_then(toml::Value::as_table) {
        let mut links_map = HashMap::new();
        for (mod_name, val) in links {
            let Some(target) = val.as_str() else {
                broken_registry_entries.push((mod_name.clone(), "INVALID_FORMAT".to_string()));
                continue;
            };
            links_map.insert(mod_name.clone(), target.to_string());
            if valid_papers.contains(target)
                || target.starts_with("spec:")
                || target.starts_with("registry:")
            {
                registered_modules.insert(mod_name.clone());
            } else {
                broken_registry_entries.push((mod_name.clone(), target.to_string()));
            }
        }
    }
    Ok(Some(RegistrySnapshot {
        registered_modules,
        broken_registry_entries,
    }))
}

fn collect_summary_traceability_errors(
    rel: &str,
    summary: &FileAstSummary,
    valid_cites: &[String],
    has_inherited_opt_out: bool,
    registered_modules: &HashSet<String>,
    errors: &mut Vec<String>,
) {
    if summary.has_vacuous_bypass && rel.contains("domain_ai") {
        let line = summary.vacuous_bypass_line.unwrap_or(1);
        errors.push(format!(
            "[!] Vacuous bypass detected in AI module at {rel}:{line}"
        ));
    }
    for (module, tier) in &summary.module_tiers {
        if rel.contains("pure_math") && tier != "Deterministic" {
            let line = summary.module_spans.get(module).copied().unwrap_or(1);
            errors.push(format!(
                "[!] Invalid verification tier `{tier}` for `{module}` at {rel}:{line}"
            ));
        }
    }
    let is_mod_entry = rel.ends_with("mod.rs") || rel.contains("/tabs/") || rel.ends_with("lib.rs");
    if is_mod_entry {
        for module in valid_cites.iter().chain(&summary.verified_modules) {
            if !registered_modules.contains(module) {
                let line = summary.module_spans.get(module).copied().unwrap_or(1);
                errors.push(format!(
                    "   [!] UNLINKED module `{module}` at {rel}:{line}\n       Hint: Register `{module} = \"<paper>.tex\"` under `[links]` in `traceability.toml`."
                ));
            }
        }
    }
    if is_dedicated_test_path(Path::new(rel)) {
        return;
    }
    let effective_opted_out = summary.opted_out || has_inherited_opt_out;
    let opted_out_funcs = if has_inherited_opt_out {
        summary.opted_out_funcs + summary.unscoped_unverified_funcs
    } else {
        summary.opted_out_funcs
    };
    let unopted_funcs = summary.total_funcs.saturating_sub(opted_out_funcs);
    if unopted_funcs > 0
        && summary.verified_funcs == 0
        && summary.verified_modules.is_empty()
        && valid_cites.is_empty()
        && !effective_opted_out
    {
        let (fn_name, line) = summary
            .first_unverified_fn
            .clone()
            .unwrap_or_else(|| ("<unknown>".to_string(), 1));
        errors.push(format!(
            "[!] Unverified module {rel}:{line} (fn `{fn_name}`) missing `#[verified]` / `theory_verification!` or opt-out."
        ));
    }
}

fn check_single_staged_rs_file(
    workspace_root: &Path,
    rel: &str,
    is_traced_module_file: bool,
    registered_modules: &HashSet<String>,
    verify_suite: &VerifySuiteConfig,
    cache: &mut AstCache,
) -> Vec<String> {
    let mut errors = Vec::new();
    let full_path = crate::manifest_cache::resolve_workspace_path_from(workspace_root, rel);
    let path = full_path.as_path();
    let Some(citations) = cache
        .get_or_load_summary_fs(path)
        .map(|s| s.citations.clone())
    else {
        return errors;
    };
    let mut valid_cites = Vec::new();
    for (cite, line) in citations {
        if registered_modules.contains(&cite) {
            valid_cites.push(cite);
        } else {
            errors.push(format!(
                "   [!] INVALID citation: `{cite}` at {rel}:{line}\n       Hint: Add `{cite} = \"<paper>.tex\"` under `[links]` in `traceability.toml`."
            ));
        }
    }

    if !is_traced_module_file {
        return errors;
    }
    let is_dedicated_test = is_dedicated_test_path(path);
    let inherited_opt_out = if is_dedicated_test {
        None
    } else {
        crate::opt_out_scope::resolve_inherited_opt_out(path, verify_suite, cache)
    };
    let Some(summary) = cache.get_or_load_summary_fs(path).filter(|s| s.parsed_ok) else {
        return errors;
    };
    collect_summary_traceability_errors(
        rel,
        summary,
        &valid_cites,
        inherited_opt_out.is_some(),
        registered_modules,
        &mut errors,
    );
    errors
}

/// Validates citations and module registrations on staged `.rs` files in an explicit workspace root.
pub(crate) fn run_staged_traceability_in_dir_with_cache(
    workspace_root: &Path,
    existing_staged: &[String],
    _workspace_members: &[String],
    cache: &mut AstCache,
) -> bool {
    let packages = discover_workspace_packages_std(workspace_root).unwrap_or_default();
    let staged_rs: Vec<String> = existing_staged
        .iter()
        .map(|p| p.replace('\\', "/"))
        .map(|p| p.trim_start_matches("./").to_string())
        .filter(|rel| {
            is_first_party_rs_path(rel, &packages)
                && crate::manifest_cache::resolve_workspace_path_from(workspace_root, rel).is_file()
        })
        .collect();
    if staged_rs.is_empty() {
        return true;
    }

    let snapshot = match load_registry_snapshot(workspace_root) {
        Ok(Some(snap)) => snap,
        Ok(None) => return true,
        Err(err) => {
            eprintln!("[!] {err}");
            return false;
        }
    };

    let mut errors = Vec::new();
    for (mod_name, target) in &snapshot.broken_registry_entries {
        errors.push(format!(
            "   [!] INVALID registry link in traceability.toml: `{mod_name}` -> `{target}`"
        ));
    }

    let verify_suite = crate::opt_out_scope::load_workspace_verify_suite();
    for rel in &staged_rs {
        let is_traced = is_traced_module_rs_path(rel, &packages);
        errors.extend(check_single_staged_rs_file(
            workspace_root,
            rel,
            is_traced,
            &snapshot.registered_modules,
            &verify_suite,
            cache,
        ));
    }

    if errors.is_empty() {
        println!(
            "Scoped traceability check passed ({} staged Rust file(s) verified).",
            staged_rs.len()
        );
        true
    } else {
        println!("=== Scoped Traceability Failures ===");
        for err in &errors {
            println!("{err}");
        }
        false
    }
}
