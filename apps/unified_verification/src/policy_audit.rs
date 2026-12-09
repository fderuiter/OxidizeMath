pub(crate) mod dependencies;
pub(crate) mod doctests;
pub(crate) mod gui_opt_out;
pub(crate) mod lint_policy;
pub(crate) mod missing_docs;
pub(crate) mod staged_member;

pub use crate::whitelist::DeadCodeEntry;
use crate::whitelist::{PathMatchOptions, ROOT_ONLY_WHITELIST_CANDIDATES, VerificationWhitelist};
use dependencies::{
    DependencyVisitor, collect_expected_dependencies, is_whitelisted_unused_dep,
    manifest_package_name,
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use syn::spanned::Spanned;
use syn::visit::Visit;

fn is_dead_code_lint_name(ident: &syn::Ident) -> bool {
    ident == "dead_code" || ident == "unused" || ident == "warnings"
}

fn is_dead_code_lint_path(path: &syn::Path) -> bool {
    if path.segments.iter().any(|seg| !seg.arguments.is_empty()) {
        return false;
    }
    match path.segments.len() {
        1 => is_dead_code_lint_name(&path.segments[0].ident),
        2 => path.segments[0].ident == "rust" && is_dead_code_lint_name(&path.segments[1].ident),
        _ => false,
    }
}

fn attr_suppresses_dead_code(attr: &syn::Attribute) -> bool {
    crate::ast_helpers::find_suppressed_lint_in_attr(attr, |lint_path| {
        is_dead_code_lint_path(lint_path).then_some(())
    })
    .is_some()
}

pub(super) struct DeadCodeVisitor<'a> {
    file_path: &'a str,
    allowed: &'a [DeadCodeEntry],
    pub(super) has_unauthorized: bool,
    violations: Vec<String>,
}

impl<'a> DeadCodeVisitor<'a> {
    pub(super) fn new(file_path: &'a str, allowed: &'a [DeadCodeEntry]) -> Self {
        Self {
            file_path,
            allowed,
            has_unauthorized: false,
            violations: Vec::new(),
        }
    }

    fn is_authorized(&self, ident: Option<&str>) -> bool {
        let opts = PathMatchOptions {
            trim_dot_slash: false,
            require_non_empty: false,
            match_file_name: false,
        };
        let actual_path = Path::new(self.file_path);
        for entry in self.allowed {
            if crate::whitelist::path_matches_lossy(actual_path, &entry.file, opts) {
                match (&entry.identifier, ident) {
                    (None, _) => return true,
                    (Some(allowed_id), Some(id)) if allowed_id == id => return true,
                    _ => {}
                }
            }
        }
        false
    }

    fn record_violation(&mut self, line: usize, ident: Option<&str>) {
        let loc = crate::ast_helpers::format_file_line(self.file_path, line);
        let (scope, wl_snippet) = match ident {
            Some(id) => (
                format!("identifier `{id}`"),
                format!("file = \"{}\", identifier = \"{id}\"", self.file_path),
            ),
            None => (
                "crate/module scope".to_string(),
                format!("file = \"{}\"", self.file_path),
            ),
        };
        let msg = format!(
            "[!] Unauthorized dead code bypass at {loc} ({scope})\n  Hint: Gate test-only items with `#[cfg(test)]`, remove unused code, or add `[[dead_code]]` ({wl_snippet}) in `verification_whitelist.toml`."
        );
        println!("{msg}");
        self.violations.push(msg);
        self.has_unauthorized = true;
    }

    fn check_attrs(&mut self, attrs: &[syn::Attribute], ident: Option<&str>) {
        for attr in attrs {
            if attr_suppresses_dead_code(attr) && !self.is_authorized(ident) {
                self.record_violation(attr.span().start().line, ident);
            }
        }
    }

    fn check_ident_attrs(&mut self, attrs: &[syn::Attribute], ident: &syn::Ident) {
        if attrs.iter().any(attr_suppresses_dead_code) {
            let name = ident.to_string();
            self.check_attrs(attrs, Some(&name));
        }
    }
}

impl<'ast> Visit<'ast> for DeadCodeVisitor<'_> {
    fn visit_file(&mut self, i: &'ast syn::File) {
        self.check_attrs(&i.attrs, None);
        syn::visit::visit_file(self, i);
    }
    fn visit_item_fn(&mut self, i: &'ast syn::ItemFn) {
        self.check_ident_attrs(&i.attrs, &i.sig.ident);
        syn::visit::visit_item_fn(self, i);
    }
    fn visit_item_struct(&mut self, i: &'ast syn::ItemStruct) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_item_struct(self, i);
    }
    fn visit_item_enum(&mut self, i: &'ast syn::ItemEnum) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_item_enum(self, i);
    }
    fn visit_item_union(&mut self, i: &'ast syn::ItemUnion) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_item_union(self, i);
    }
    fn visit_item_type(&mut self, i: &'ast syn::ItemType) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_item_type(self, i);
    }
    fn visit_item_mod(&mut self, i: &'ast syn::ItemMod) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_item_mod(self, i);
    }
    fn visit_item_const(&mut self, i: &'ast syn::ItemConst) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_item_const(self, i);
    }
    fn visit_item_static(&mut self, i: &'ast syn::ItemStatic) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_item_static(self, i);
    }
    fn visit_item_trait(&mut self, i: &'ast syn::ItemTrait) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_item_trait(self, i);
    }
    fn visit_item_trait_alias(&mut self, i: &'ast syn::ItemTraitAlias) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_item_trait_alias(self, i);
    }
    fn visit_item_impl(&mut self, i: &'ast syn::ItemImpl) {
        if i.attrs.iter().any(attr_suppresses_dead_code) {
            let ident = crate::ast_helpers::impl_base_ident(&i.self_ty);
            self.check_attrs(&i.attrs, ident.as_deref());
        }
        syn::visit::visit_item_impl(self, i);
    }
    fn visit_item_use(&mut self, i: &'ast syn::ItemUse) {
        self.check_attrs(&i.attrs, None);
        syn::visit::visit_item_use(self, i);
    }
    fn visit_item_macro(&mut self, i: &'ast syn::ItemMacro) {
        if i.attrs.iter().any(attr_suppresses_dead_code) {
            let ident = i.ident.as_ref().map(ToString::to_string);
            self.check_attrs(&i.attrs, ident.as_deref());
        }
        syn::visit::visit_item_macro(self, i);
    }
    fn visit_item_foreign_mod(&mut self, i: &'ast syn::ItemForeignMod) {
        self.check_attrs(&i.attrs, None);
        syn::visit::visit_item_foreign_mod(self, i);
    }
    fn visit_field(&mut self, i: &'ast syn::Field) {
        if let Some(ident) = &i.ident {
            self.check_ident_attrs(&i.attrs, ident);
        } else {
            self.check_attrs(&i.attrs, None);
        }
        syn::visit::visit_field(self, i);
    }
    fn visit_variant(&mut self, i: &'ast syn::Variant) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_variant(self, i);
    }
    fn visit_impl_item_fn(&mut self, i: &'ast syn::ImplItemFn) {
        self.check_ident_attrs(&i.attrs, &i.sig.ident);
        syn::visit::visit_impl_item_fn(self, i);
    }
    fn visit_impl_item_const(&mut self, i: &'ast syn::ImplItemConst) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_impl_item_const(self, i);
    }
    fn visit_impl_item_type(&mut self, i: &'ast syn::ImplItemType) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_impl_item_type(self, i);
    }
    fn visit_trait_item_fn(&mut self, i: &'ast syn::TraitItemFn) {
        self.check_ident_attrs(&i.attrs, &i.sig.ident);
        syn::visit::visit_trait_item_fn(self, i);
    }
    fn visit_trait_item_const(&mut self, i: &'ast syn::TraitItemConst) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_trait_item_const(self, i);
    }
    fn visit_trait_item_type(&mut self, i: &'ast syn::TraitItemType) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_trait_item_type(self, i);
    }
    fn visit_foreign_item_fn(&mut self, i: &'ast syn::ForeignItemFn) {
        self.check_ident_attrs(&i.attrs, &i.sig.ident);
        syn::visit::visit_foreign_item_fn(self, i);
    }
    fn visit_foreign_item_static(&mut self, i: &'ast syn::ForeignItemStatic) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_foreign_item_static(self, i);
    }
    fn visit_foreign_item_type(&mut self, i: &'ast syn::ForeignItemType) {
        self.check_ident_attrs(&i.attrs, &i.ident);
        syn::visit::visit_foreign_item_type(self, i);
    }
    fn visit_local(&mut self, i: &'ast syn::Local) {
        if i.attrs.iter().any(attr_suppresses_dead_code) {
            let ident = crate::ast_helpers::pat_ident_name(&i.pat);
            self.check_attrs(&i.attrs, ident.as_deref());
        }
        syn::visit::visit_local(self, i);
    }
}

struct MemberAuditContext<'a> {
    member_dir: &'a Path,
    package_name: Option<&'a str>,
    whitelist: &'a VerificationWhitelist,
    check_clippy_bypasses: bool,
    check_missing_docs: bool,
    reject_item_level_missing_docs: bool,
    max_fn_lines: usize,
}

fn audit_member_sources(
    ctx: &MemberAuditContext<'_>,
    dep_visitor: &mut DependencyVisitor,
    visited_md: &mut HashSet<PathBuf>,
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> bool {
    let mut success = true;
    let mut matched_missing_docs_keys = HashSet::new();
    let verify_suite = ctx.whitelist.verify_suite.clone().unwrap_or_default();
    for path in crate::utils::collect_rs_files_filtered(&[ctx.member_dir], &["target"]) {
        let file_path = crate::whitelist::lossy_slash_path(&path);
        let inherited = gui_opt_out::is_math_explorer_gui_src_file(&file_path, ctx.package_name)
            .then(|| crate::opt_out_scope::resolve_inherited_opt_out(&path, &verify_suite, cache))
            .flatten();
        let Some(ast) = cache.get_or_load_fs(&path).and_then(|e| e.ast.as_ref()) else {
            continue;
        };
        if !dep_visitor.all_deps_matched() {
            dep_visitor.visit_file(ast);
        }
        if !dep_visitor.all_deps_matched() {
            doctests::audit_rs_doctests(ast, &path, ctx.member_dir, visited_md, dep_visitor);
        }
        let mut dc_visitor = DeadCodeVisitor::new(&file_path, &ctx.whitelist.dead_code);
        dc_visitor.visit_file(ast);
        success &= !dc_visitor.has_unauthorized;
        success &= gui_opt_out::audit_headless_gui_opt_out_with_inherited(
            ast,
            &file_path,
            ctx.package_name,
            inherited.as_deref(),
        );
        if ctx.check_missing_docs {
            success &= missing_docs::audit_file_missing_docs(
                ast,
                &file_path,
                ctx.reject_item_level_missing_docs,
                ctx.whitelist,
                &mut matched_missing_docs_keys,
            );
        }
        if ctx.check_clippy_bypasses {
            let mut clippy_visitor =
                lint_policy::ClippyBypassVisitor::new(file_path, ctx.max_fn_lines);
            clippy_visitor.visit_file(ast);
            success &= !clippy_visitor.has_unauthorized;
        }
    }
    if ctx.check_missing_docs
        && !missing_docs::check_stale_member_missing_docs_caps(
            ctx.member_dir,
            ctx.whitelist,
            &matched_missing_docs_keys,
        )
    {
        success = false;
    }
    success
}

fn audit_single_member(
    ws_root: &Path,
    member: &str,
    whitelist: &VerificationWhitelist,
    max_fn_lines: usize,
    cache: &mut oxidize_traceability::traceability::AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    let member_dir = lint_policy::resolve_member_dir_in(ws_root, member);
    let cargo_toml_path = member_dir.join("Cargo.toml");
    let parsed = match manifest_cache.get_or_load(&cargo_toml_path) {
        Ok(cached) => cached.parsed.clone(),
        Err(err) => {
            eprintln!("{err}");
            return false;
        }
    };

    let mut success = manifest_cache.check_manifest_lints_once(member, &cargo_toml_path, &parsed);
    let check_clippy_bypasses = !lint_policy::is_vendored_egui_plot_exempt(member, &parsed);
    let check_missing_docs =
        !missing_docs::is_vendored_missing_docs_exempt(member, &parsed, whitelist);
    let reject_item_level_missing_docs =
        missing_docs::member_has_lib_target(&member_dir, &parsed) && !member.starts_with("apps/");
    let expected_deps = collect_expected_dependencies(&parsed);
    let package_name = manifest_package_name(&parsed);
    let mut dep_visitor = DependencyVisitor::new(expected_deps.clone());
    let mut visited_md = HashSet::new();

    let ctx = MemberAuditContext {
        member_dir: &member_dir,
        package_name,
        whitelist,
        check_clippy_bypasses,
        check_missing_docs,
        reject_item_level_missing_docs,
        max_fn_lines,
    };
    if !audit_member_sources(&ctx, &mut dep_visitor, &mut visited_md, cache) {
        success = false;
    }

    if doctests::is_markdown_tests_crate(member, package_name) {
        if !dep_visitor.all_deps_matched() {
            doctests::audit_workspace_markdown_files(
                &member_dir,
                &mut visited_md,
                &mut dep_visitor,
            );
        }
        if !dependencies::check_markdown_tests_library_coverage(
            &member_dir,
            &cargo_toml_path,
            &expected_deps,
        ) {
            success = false;
        }
    }

    if !report_unused_dependencies(
        member,
        &cargo_toml_path,
        package_name,
        expected_deps,
        &dep_visitor.used_deps,
        &whitelist.unused_dependencies,
    ) {
        success = false;
    }

    success
}

fn report_unused_dependencies(
    member: &str,
    cargo_toml_path: &Path,
    package_name: Option<&str>,
    expected_deps: HashSet<String>,
    used_deps: &HashSet<String>,
    whitelist_entries: &[crate::whitelist::UnusedDependencyEntry],
) -> bool {
    let mut success = true;
    let manifest_rel = crate::whitelist::lossy_slash_path(cargo_toml_path);
    let mut sorted_expected: Vec<String> = expected_deps.into_iter().collect();
    sorted_expected.sort();
    for expected in sorted_expected {
        if !used_deps.contains(&expected)
            && !is_whitelisted_unused_dep(member, package_name, &expected, whitelist_entries)
        {
            println!(
                "[!] Unused dependency detected in {manifest_rel} ({member}): `{expected}`\n  Hint: Remove `{expected}` from `{manifest_rel}`, move test-only dependencies under `[dev-dependencies]` (`#[cfg(test)]`), or add `[[unused_dependencies]]` (`crate_name = \"{member}\"`, `dependency = \"{expected}\"`) in `verification_whitelist.toml`."
            );
            success = false;
        }
    }
    success
}

pub fn run_policy_audit(members: &[&str]) -> bool {
    run_policy_audit_in_dir(&crate::manifest_cache::workspace_root_dir(), members)
}

pub fn run_policy_audit_in_dir(ws_root: &Path, members: &[&str]) -> bool {
    let mut cache = oxidize_traceability::traceability::AstCache::new();
    let mut manifest_cache = crate::manifest_cache::ManifestCache::new();
    let wl = crate::manifest_cache::resolve_workspace_path_from(ws_root, crate::whitelist::WHITELIST_FILE_NAME);
    run_policy_audit_in_dir_with_whitelist_and_caches(ws_root, members, &wl, &mut cache, &mut manifest_cache)
}

pub fn run_policy_audit_with_cache(
    members: &[&str],
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> bool {
    let mut manifest_cache = crate::manifest_cache::ManifestCache::new();
    run_policy_audit_with_caches(members, cache, &mut manifest_cache)
}

fn resolve_active_whitelist_path() -> PathBuf {
    let resolved = if lint_policy::cwd_is_member_crate_dir() {
        crate::whitelist::find_whitelist_path()
    } else {
        crate::whitelist::resolve_whitelist_path(ROOT_ONLY_WHITELIST_CANDIDATES)
    };
    resolved.unwrap_or_else(|| Path::new(crate::whitelist::WHITELIST_FILE_NAME).to_path_buf())
}

pub(crate) fn run_policy_audit_with_caches(
    members: &[&str],
    cache: &mut oxidize_traceability::traceability::AstCache,
    manifest_cache: &mut crate::manifest_cache::ManifestCache,
) -> bool {
    let ws_root = crate::manifest_cache::workspace_root_dir();
    let whitelist_path = resolve_active_whitelist_path();
    run_policy_audit_in_dir_with_whitelist_and_caches(&ws_root, members, &whitelist_path, cache, manifest_cache)
}

#[cfg(test)]
pub(crate) fn run_policy_audit_with_whitelist(members: &[&str], whitelist_path: &Path) -> bool {
    let ws_root = whitelist_path.parent().unwrap_or_else(|| Path::new("."));
    run_policy_audit_in_dir_with_whitelist(ws_root, members, whitelist_path)
}

#[cfg(test)]
pub(crate) fn run_policy_audit_in_dir_with_whitelist(ws_root: &Path, members: &[&str], whitelist_path: &Path) -> bool {
    let (mut cache, mut manifest_cache) = (oxidize_traceability::traceability::AstCache::new(), crate::manifest_cache::ManifestCache::new());
    run_policy_audit_in_dir_with_whitelist_and_caches(ws_root, members, whitelist_path, &mut cache, &mut manifest_cache)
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
    println!("Running Policy Audit for lint inheritance, Clippy/dead-code bypasses, and unused dependencies...");
    for member in members {
        if !audit_single_member(ws_root, member, &whitelist, max_fn_lines, cache, manifest_cache) {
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

#[cfg(test)]
mod dep_doctest_tests;
#[cfg(test)]
mod gui_opt_out_tests;
#[cfg(test)]
mod missing_docs_tests;
#[cfg(test)]
mod tests;
