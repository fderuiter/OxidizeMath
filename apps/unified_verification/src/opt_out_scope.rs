use crate::whitelist::{
    VerifySuiteConfig, WORKSPACE_WHITELIST_CANDIDATES, load_whitelist_or_default,
};
use oxidize_traceability::ast_visitor::{file_level_opt_out_reason, is_dedicated_test_path};
use oxidize_traceability::traceability::AstCache;
use std::path::{Path, PathBuf};

fn normalize_rel(path: &Path) -> String {
    let norm = crate::whitelist::lossy_slash_path(path);
    norm.strip_prefix("./").unwrap_or(&norm).to_string()
}

fn candidate_parent_module_files(current: &Path) -> Vec<PathBuf> {
    let Some(parent_dir) = current.parent() else {
        return Vec::new();
    };
    let stem = current.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let is_dir_entry = matches!(stem, "mod" | "lib" | "main");

    let mut out = Vec::new();
    if !is_dir_entry {
        out.push(parent_dir.join("mod.rs"));
        if let Some(dir_name) = parent_dir.file_name().and_then(|s| s.to_str())
            && let Some(grandparent) = parent_dir.parent()
        {
            out.push(grandparent.join(format!("{dir_name}.rs")));
        }
        out.push(parent_dir.join("lib.rs"));
        out.push(parent_dir.join("main.rs"));
    } else if let Some(grandparent) = parent_dir.parent() {
        out.push(grandparent.join("mod.rs"));
        if let Some(gp_name) = grandparent.file_name().and_then(|s| s.to_str())
            && let Some(ggp) = grandparent.parent()
        {
            out.push(ggp.join(format!("{gp_name}.rs")));
        }
        out.push(grandparent.join("lib.rs"));
        out.push(grandparent.join("main.rs"));
    }
    out
}

fn is_within_src_tree(path: &Path) -> bool {
    path.components()
        .any(|c| c.as_os_str().to_str() == Some("src"))
}

/// Resolves an authorized parent-module file-level `opt_out` reason inherited by `file_path`
/// under `[[verify_suite.opt_outs]]`, returning `None` for dedicated test paths or files with
/// no authorized ancestor opt-out.
pub(crate) fn resolve_inherited_opt_out(
    file_path: &Path,
    verify_suite: &VerifySuiteConfig,
    cache: &mut AstCache,
) -> Option<String> {
    if is_dedicated_test_path(file_path) || !is_within_src_tree(file_path) {
        return None;
    }
    let entry = cache.get_or_load_fs(file_path)?;
    if !oxidize_traceability::traceability::TraceabilityEngine::<
        oxidize_traceability::vfs::DefaultVfs,
    >::extract_citations(&entry.content)
    .is_empty()
    {
        return None;
    }
    if let Some(ast) = entry.ast.as_ref() {
        if file_level_opt_out_reason(ast).is_some() {
            return None;
        }
        let mut probe = oxidize_traceability::ast_visitor::AstVisitor::new();
        syn::visit::Visit::visit_file(&mut probe, ast);
        if probe.prod_funcs == 0 || probe.verified_funcs > 0 || !probe.verified_modules.is_empty() {
            return None;
        }
    }

    let norm_target = normalize_rel(file_path);
    let mut current = file_path.to_path_buf();
    for _ in 0..16 {
        let mut next_parent: Option<PathBuf> = None;
        for cand in candidate_parent_module_files(&current) {
            if !is_within_src_tree(&cand) || !cand.is_file() {
                continue;
            }
            if let Some(reason) = cache
                .get_or_load_fs(&cand)
                .and_then(|e| e.ast.as_ref())
                .and_then(file_level_opt_out_reason)
            {
                return verify_suite
                    .is_opt_out_allowed(&norm_target, &reason)
                    .then_some(reason);
            }
            if next_parent.is_none() {
                next_parent = Some(cand);
            }
        }
        match next_parent {
            Some(p)
                if p.file_name().and_then(|s| s.to_str()) != Some("lib.rs")
                    && p.file_name().and_then(|s| s.to_str()) != Some("main.rs") =>
            {
                current = p;
            }
            _ => break,
        }
    }
    None
}

/// Loads `[verify_suite]` from workspace `verification_whitelist.toml` (falling back to empty rules).
pub(crate) fn load_workspace_verify_suite() -> VerifySuiteConfig {
    load_whitelist_or_default(None, WORKSPACE_WHITELIST_CANDIDATES)
        .verify_suite
        .unwrap_or_default()
}
