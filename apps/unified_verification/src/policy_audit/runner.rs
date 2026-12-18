use super::dependencies::DependencyVisitor;
use super::{
    DeadCodeVisitor, MemberAuditContext, audit_single_member, cohesion, doctests, gui_opt_out,
    lint_policy, missing_docs, resolve_active_whitelist_path,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use syn::visit::Visit;

#[derive(Default)]
struct MemberAuditAccum {
    matched_missing_docs_keys: HashSet<String>,
    matched_path_keys: HashSet<String>,
    impl_type_files: BTreeMap<String, BTreeSet<String>>,
}

fn audit_member_file(
    path: &Path,
    ctx: &MemberAuditContext<'_>,
    verify_suite: &crate::whitelist::VerifySuiteConfig,
    dep_visitor: &mut DependencyVisitor,
    visited_md: &mut HashSet<PathBuf>,
    accum: &mut MemberAuditAccum,
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> bool {
    let file_path = crate::whitelist::lossy_slash_path(path);
    if cache
        .get_or_load_fs(path)
        .and_then(|e| e.ast.as_ref())
        .is_none()
    {
        return true;
    }
    let inherited = gui_opt_out::is_math_explorer_gui_src_file(&file_path, ctx.package_name)
        .then(|| crate::opt_out_scope::resolve_inherited_opt_out(path, verify_suite, cache))
        .flatten();
    let Some(ast) = cache.get_or_load_fs(path).and_then(|e| e.ast.as_ref()) else {
        return true;
    };
    if !dep_visitor.all_deps_matched() {
        dep_visitor.visit_file(ast);
    }
    if !dep_visitor.all_deps_matched() {
        doctests::audit_rs_doctests(ast, path, ctx.member_dir, visited_md, dep_visitor);
    }
    let mut dc_visitor = DeadCodeVisitor::new(&file_path, &ctx.whitelist.dead_code);
    dc_visitor.visit_file(ast);
    let mut ok = !dc_visitor.has_unauthorized;
    ok &= gui_opt_out::audit_headless_gui_opt_out_with_inherited(
        ast,
        &file_path,
        ctx.package_name,
        inherited.as_deref(),
    );
    let is_vendored_file = ctx.whitelist.is_vendored_file(path);
    if ctx.check_missing_docs && !is_vendored_file {
        ok &= missing_docs::audit_file_missing_docs(
            ast,
            &file_path,
            ctx.reject_item_level_missing_docs,
            ctx.whitelist,
            &mut accum.matched_missing_docs_keys,
        );
    }
    if ctx.check_clippy_bypasses && !is_vendored_file {
        let mut clippy_visitor =
            lint_policy::ClippyBypassVisitor::new(file_path.clone(), ctx.max_fn_lines);
        clippy_visitor.visit_file(ast);
        ok &= !clippy_visitor.has_unauthorized;
        ok &= cohesion::audit_file_cohesion(
            ast,
            &file_path,
            ctx.whitelist,
            &mut accum.impl_type_files,
            &mut accum.matched_path_keys,
        );
    }
    ok
}

pub(super) fn audit_member_sources(
    ctx: &MemberAuditContext<'_>,
    dep_visitor: &mut DependencyVisitor,
    visited_md: &mut HashSet<PathBuf>,
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> bool {
    let mut success = true;
    let mut accum = MemberAuditAccum::default();
    let verify_suite = ctx.whitelist.verify_suite.clone().unwrap_or_default();
    for path in crate::utils::collect_rs_files_filtered(&[ctx.member_dir], &["target"]) {
        success &= audit_member_file(
            &path,
            ctx,
            &verify_suite,
            dep_visitor,
            visited_md,
            &mut accum,
            cache,
        );
    }
    if ctx.check_clippy_bypasses {
        success &= cohesion::audit_member_impl_shards(
            ctx.package_name,
            ctx.member_dir,
            &accum.impl_type_files,
            ctx.whitelist,
            true,
        );
        success &= cohesion::check_stale_member_unguarded_path_caps(
            ctx.member_dir,
            ctx.whitelist,
            &accum.matched_path_keys,
        );
    }
    if ctx.check_missing_docs {
        success &= missing_docs::check_stale_member_missing_docs_caps(
            ctx.member_dir,
            ctx.whitelist,
            &accum.matched_missing_docs_keys,
        );
    }
    success
}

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
