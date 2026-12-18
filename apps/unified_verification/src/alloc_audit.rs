mod heap_scanner;

#[cfg(test)]
mod tests;

use crate::api_drift::collect_crate_roots;
use crate::api_drift::traversal::child_module_dir_for_file;
use crate::ast_helpers::format_file_line;
use heap_scanner::{parse_verified_attr_flags, scan_non_test_module_items};
use oxidize_traceability::ast_visitor::attrs_require_cfg_test;
use oxidize_traceability::traceability::AstCache;
use quote::ToTokens;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use syn::visit::{self, Visit};

const MAX_MODULES_PER_CRATE: usize = 10_000;
const SKIPPED_ALLOC_AUDIT_CRATES: &[&str] = &["math_diagnostics_derive", "verified_engine_macros"];

#[derive(Default)]
struct TargetAllocatorScanner {
    has_global_allocator: bool,
    lock_calls: Vec<(usize, String)>,
}

impl TargetAllocatorScanner {
    fn check_call(&mut self, ident: &str, line: usize) {
        if matches!(ident, "run_verified" | "lock_allocations") {
            self.lock_calls.push((line, ident.to_string()));
        }
    }
}

fn static_installs_verified_allocator(item: &syn::ItemStatic) -> bool {
    let has_ga = item.attrs.iter().any(|attr| {
        if attr.path().is_ident("global_allocator") {
            return true;
        }
        if attr.path().is_ident("cfg_attr")
            && let Ok(nested) = attr.parse_args_with(
                syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
            )
        {
            return nested
                .iter()
                .skip(1)
                .any(|m| matches!(m, syn::Meta::Path(p) if p.is_ident("global_allocator")));
        }
        false
    });
    if !has_ga {
        return false;
    }
    let ty_str = item.ty.to_token_stream().to_string();
    let expr_str = item.expr.to_token_stream().to_string();
    ty_str.contains("VerifiedAllocator")
        || ty_str.contains("CountingVerifiedAllocator")
        || expr_str.contains("VerifiedAllocator")
        || expr_str.contains("CountingVerifiedAllocator")
}

impl<'ast> Visit<'ast> for TargetAllocatorScanner {
    fn visit_item_static(&mut self, node: &'ast syn::ItemStatic) {
        if static_installs_verified_allocator(node) {
            self.has_global_allocator = true;
        }
        visit::visit_item_static(self, node);
    }

    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if let syn::Expr::Path(ref ep) = *node.func
            && let Some(seg) = ep.path.segments.last()
        {
            self.check_call(&seg.ident.to_string(), seg.ident.span().start().line);
        }
        visit::visit_expr_call(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        self.check_call(&node.method.to_string(), node.method.span().start().line);
        visit::visit_expr_method_call(self, node);
    }
}

fn collect_rs_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_rs_files_recursive(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

fn audit_file_group(
    workspace_root: &Path,
    target_label: &str,
    files: &[PathBuf],
    cache: &mut AstCache,
    violations: &mut Vec<String>,
) {
    let mut has_allocator = false;
    let mut calls: Vec<(String, usize, String)> = Vec::new();
    for file in files {
        let rel = file
            .strip_prefix(workspace_root)
            .unwrap_or(file)
            .to_string_lossy()
            .replace('\\', "/");
        let Some(ast) = cache
            .get_or_load_fs(file)
            .and_then(|entry| entry.ast.as_ref())
        else {
            continue;
        };
        let mut scanner = TargetAllocatorScanner::default();
        scanner.visit_file(ast);
        if scanner.has_global_allocator {
            has_allocator = true;
        }
        if !rel.ends_with("verified_engine/src/engine.rs")
            && !rel.ends_with("verified_engine/tests/unhooked_allocator_panics.rs")
        {
            for (line, fn_name) in scanner.lock_calls {
                calls.push((rel.clone(), line, fn_name));
            }
        }
    }
    if !has_allocator {
        for (rel, line, fn_name) in calls {
            let loc = format_file_line(&rel, line);
            violations.push(format!(
                "[!] Missing #[global_allocator] (VerifiedAllocator) in target `{target_label}` required by `{fn_name}` call at {loc}"
            ));
        }
    }
}

fn audit_member_test_allocators(
    workspace_root: &Path,
    member: &str,
    cache: &mut AstCache,
    violations: &mut Vec<String>,
) {
    let member_norm = member.replace('\\', "/");
    let pkg_tail = member_norm.rsplit('/').next().unwrap_or(&member_norm);
    if SKIPPED_ALLOC_AUDIT_CRATES.contains(&pkg_tail) {
        return;
    }
    let member_dir = workspace_root.join(member);
    let src_dir = member_dir.join("src");
    if src_dir.is_dir() {
        let mut src_files = Vec::new();
        collect_rs_files_recursive(&src_dir, &mut src_files);
        let label = format!("{member_norm}/src");
        audit_file_group(workspace_root, &label, &src_files, cache, violations);
    }

    let tests_dir = member_dir.join("tests");
    let Ok(entries) = std::fs::read_dir(&tests_dir) else {
        return;
    };
    let mut items: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    items.sort();
    for entry in items {
        if entry.is_file() && entry.extension().and_then(|s| s.to_str()) == Some("rs") {
            let stem = entry.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let mut group = vec![entry.clone()];
            let companion_dir = tests_dir.join(stem);
            if companion_dir.is_dir() {
                collect_rs_files_recursive(&companion_dir, &mut group);
            }
            let label = format!("{member_norm}/tests/{stem}.rs");
            audit_file_group(workspace_root, &label, &group, cache, violations);
        } else if entry.is_dir() && entry.join("main.rs").is_file() {
            let dir_name = entry.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if tests_dir.join(format!("{dir_name}.rs")).is_file() {
                continue;
            }
            let mut group = Vec::new();
            collect_rs_files_recursive(&entry, &mut group);
            let label = format!("{member_norm}/tests/{dir_name}/main.rs");
            audit_file_group(workspace_root, &label, &group, cache, violations);
        }
    }
}

fn crate_name_for_lib(crate_lib: &Path) -> String {
    let Some(crate_dir) = crate_lib.parent().and_then(Path::parent) else {
        return String::new();
    };
    if let Ok(raw) = std::fs::read_to_string(crate_dir.join("Cargo.toml"))
        && let Some(name) = oxidize_traceability::workspace::parse_package_name_std(&raw)
    {
        return name;
    }
    crate_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn audit_crate_verified_heap_allocs(
    crate_lib: &Path,
    workspace_root: &Path,
    cache: &mut AstCache,
    violations: &mut Vec<String>,
) {
    if !crate_lib.is_file() {
        return;
    }
    let crate_name = crate_name_for_lib(crate_lib);
    if SKIPPED_ALLOC_AUDIT_CRATES.contains(&crate_name.as_str()) {
        return;
    }
    let mut visited = BTreeSet::new();
    let mut worklist = vec![crate_lib.to_path_buf()];
    visited.insert(crate_lib.to_path_buf());
    let mut steps = 0usize;

    while let Some(file_path) = worklist.pop() {
        if steps >= MAX_MODULES_PER_CRATE {
            break;
        }
        steps += 1;
        let file_dir = file_path.parent().unwrap_or(workspace_root);
        let mod_dir = child_module_dir_for_file(&file_path);
        let rel = file_path
            .strip_prefix(workspace_root)
            .unwrap_or(&file_path)
            .to_string_lossy()
            .replace('\\', "/");

        let mut child_mods = Vec::new();
        {
            let Some(ast) = cache
                .get_or_load_fs(&file_path)
                .and_then(|entry| entry.ast.as_ref())
            else {
                continue;
            };
            if attrs_require_cfg_test(&ast.attrs) {
                continue;
            }
            let file_exempt = parse_verified_attr_flags(&ast.attrs).is_exempt
                || crate::whitelist::is_vendored_file_in_root(workspace_root, &file_path);
            scan_non_test_module_items(
                &ast.items,
                &rel,
                file_dir,
                &mod_dir,
                file_exempt,
                violations,
                &mut child_mods,
            );
        }
        for child in child_mods {
            if visited.insert(child.clone()) {
                worklist.push(child);
            }
        }
    }
}

pub(crate) fn collect_alloc_audit_violations_in_dir(
    workspace_root: &Path,
    members: &[String],
    cache: &mut AstCache,
) -> Vec<String> {
    let mut violations = Vec::new();
    for member in members {
        audit_member_test_allocators(workspace_root, member, cache, &mut violations);
    }
    for crate_lib in collect_crate_roots(workspace_root) {
        audit_crate_verified_heap_allocs(&crate_lib, workspace_root, cache, &mut violations);
    }
    violations.sort();
    violations.dedup();
    violations
}

pub(crate) fn run_alloc_audit_with_cache(members: &[String], cache: &mut AstCache) -> bool {
    let root = crate::manifest_cache::workspace_root_dir();
    let violations = collect_alloc_audit_violations_in_dir(&root, members, cache);
    for msg in &violations {
        println!("{msg}");
    }
    violations.is_empty()
}
