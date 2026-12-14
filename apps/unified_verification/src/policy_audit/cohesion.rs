use crate::ast_helpers::impl_base_ident;
use crate::records::comment_scanner::has_cfg_test_attr;
use crate::whitelist::{PathMatchOptions, VerificationWhitelist, path_matches_lossy};
use oxidize_traceability::ast_visitor::is_dedicated_test_path;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};

pub(crate) const DEFAULT_MAX_INHERENT_IMPL_FILES: usize = 4;

const PATH_MATCH_OPTS: PathMatchOptions = PathMatchOptions {
    trim_dot_slash: true,
    require_non_empty: true,
    match_file_name: false,
};

fn cfg_meta_mentions_target_platform(meta: &syn::Meta) -> bool {
    match meta {
        syn::Meta::NameValue(nv) => {
            nv.path.is_ident("target_arch") || nv.path.is_ident("target_os")
        }
        syn::Meta::List(list)
            if list.path.is_ident("all")
                || list.path.is_ident("any")
                || list.path.is_ident("not") =>
        {
            list.parse_args_with(
                syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
            )
            .is_ok_and(|nested| nested.iter().any(cfg_meta_mentions_target_platform))
        }
        _ => false,
    }
}

fn cfg_meta_is_test_guard(meta: &syn::Meta) -> bool {
    match meta {
        syn::Meta::Path(p) => p.is_ident("test"),
        syn::Meta::List(list) if list.path.is_ident("all") => list
            .parse_args_with(
                syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
            )
            .is_ok_and(|nested| nested.iter().any(cfg_meta_is_test_guard)),
        _ => false,
    }
}

fn cfg_meta_guards_path(meta: &syn::Meta) -> bool {
    cfg_meta_is_test_guard(meta) || cfg_meta_mentions_target_platform(meta)
}

fn has_path_guard_attr(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        attr.path().is_ident("cfg")
            && attr
                .parse_args::<syn::Meta>()
                .is_ok_and(|meta| cfg_meta_guards_path(&meta))
    })
}

fn cfg_attr_sets_unguarded_path(attr: &syn::Attribute) -> bool {
    if !attr.path().is_ident("cfg_attr") {
        return false;
    }
    let Ok(nested) = attr.parse_args_with(
        syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
    ) else {
        return false;
    };
    let mut iter = nested.iter();
    let Some(pred) = iter.next() else {
        return false;
    };
    if cfg_meta_guards_path(pred) {
        return false;
    }
    iter.any(|m| matches!(m, syn::Meta::NameValue(nv) if nv.path.is_ident("path")))
}

/// AST visitor collecting inherent `impl` target types and unguarded `#[path = "..."]` attributes.
pub(crate) struct CohesionFileVisitor {
    in_cfg_test: bool,
    is_dedicated_test: bool,
    pub(crate) inherent_impl_types: BTreeSet<String>,
    pub(crate) unguarded_path_lines: Vec<usize>,
}

impl CohesionFileVisitor {
    pub(crate) fn new(file_path: &str) -> Self {
        Self {
            in_cfg_test: false,
            is_dedicated_test: is_dedicated_test_path(Path::new(file_path)),
            inherent_impl_types: BTreeSet::new(),
            unguarded_path_lines: Vec::new(),
        }
    }

    fn inspect_mod_path_attrs(&mut self, attrs: &[syn::Attribute]) {
        if self.in_cfg_test || self.is_dedicated_test || has_path_guard_attr(attrs) {
            return;
        }
        for attr in attrs {
            if attr.path().is_ident("path") || cfg_attr_sets_unguarded_path(attr) {
                self.unguarded_path_lines
                    .push(attr.span().start().line.max(1));
            }
        }
    }
}

impl<'ast> Visit<'ast> for CohesionFileVisitor {
    fn visit_file(&mut self, file: &'ast syn::File) {
        let prev = self.in_cfg_test;
        if has_cfg_test_attr(&file.attrs) {
            self.in_cfg_test = true;
        }
        visit::visit_file(self, file);
        self.in_cfg_test = prev;
    }

    fn visit_item_mod(&mut self, item_mod: &'ast syn::ItemMod) {
        self.inspect_mod_path_attrs(&item_mod.attrs);
        let prev = self.in_cfg_test;
        if has_cfg_test_attr(&item_mod.attrs) {
            self.in_cfg_test = true;
        }
        visit::visit_item_mod(self, item_mod);
        self.in_cfg_test = prev;
    }

    fn visit_item_impl(&mut self, item_impl: &'ast syn::ItemImpl) {
        if !self.in_cfg_test
            && !self.is_dedicated_test
            && !has_cfg_test_attr(&item_impl.attrs)
            && item_impl.trait_.is_none()
            && let Some(ident) = impl_base_ident(&item_impl.self_ty)
        {
            self.inherent_impl_types.insert(ident);
        }
        visit::visit_item_impl(self, item_impl);
    }
}

fn lookup_unguarded_path_cap<'a>(
    file_path: &str,
    whitelist: &'a VerificationWhitelist,
) -> Option<(&'a str, usize)> {
    let cfg = whitelist.cohesion.as_ref()?;
    let actual = Path::new(file_path);
    cfg.unguarded_path_caps
        .iter()
        .find(|(key, _)| path_matches_lossy(actual, key, PATH_MATCH_OPTS))
        .map(|(key, &cap)| (key.as_str(), cap))
}

pub(crate) fn record_existing_unguarded_path_cap(
    file_path: &str,
    whitelist: &VerificationWhitelist,
    matched_keys: &mut HashSet<String>,
) {
    if let Some((key, _)) = lookup_unguarded_path_cap(file_path, whitelist) {
        matched_keys.insert(key.to_string());
    }
}

pub(crate) fn audit_file_cohesion(
    ast: &syn::File,
    file_path: &str,
    whitelist: &VerificationWhitelist,
    type_files: &mut BTreeMap<String, BTreeSet<String>>,
    matched_path_keys: &mut HashSet<String>,
) -> bool {
    let mut visitor = CohesionFileVisitor::new(file_path);
    visitor.visit_file(ast);

    for ty in visitor.inherent_impl_types {
        type_files
            .entry(ty)
            .or_default()
            .insert(file_path.to_string());
    }

    let count = visitor.unguarded_path_lines.len();
    let matched = lookup_unguarded_path_cap(file_path, whitelist);
    if let Some((key, _)) = matched {
        matched_path_keys.insert(key.to_string());
    }
    let cap = matched.map_or(0, |(_, c)| c);
    if count > cap {
        println!(
            "[!] Unguarded `#[path = \"...\"]` module attribute in {file_path} (lines {:?}): found {count}, whitelisted cap is {cap}\n  Hint: Replace `#[path]` with standard `mod` directory layout (`foo.rs` + `foo/bar.rs`), or pair with `#[cfg(target_arch = ...)]`, `#[cfg(target_os = ...)]`, or `#[cfg(test)]`.",
            visitor.unguarded_path_lines
        );
        return false;
    }
    if count < cap {
        println!(
            "[!] Unratcheted unguarded `#[path]` cap in {file_path}: found {count}, but verification_debt.toml allows {cap}; lower or remove the entry in [cohesion.unguarded_path_caps] in the crate's verification_debt.toml"
        );
        return false;
    }
    true
}

pub(crate) fn collect_file_inherent_impl_types(
    ast: &syn::File,
    file_path: &str,
) -> BTreeSet<String> {
    let mut visitor = CohesionFileVisitor::new(file_path);
    visitor.visit_file(ast);
    visitor.inherent_impl_types
}

fn impl_shard_key_matches(
    key: &str,
    package_name: Option<&str>,
    member_dir: &Path,
    ty: &str,
) -> bool {
    let Some((scope, key_ty)) = key.split_once(':') else {
        return false;
    };
    if key_ty.trim() != ty {
        return false;
    }
    let scope = scope.trim();
    package_name.is_some_and(|pkg| pkg == scope)
        || path_matches_lossy(member_dir, scope, PATH_MATCH_OPTS)
}

fn impl_shard_key_belongs_to_member(
    key: &str,
    package_name: Option<&str>,
    member_dir: &Path,
) -> bool {
    let Some((scope, _)) = key.split_once(':') else {
        return false;
    };
    let scope = scope.trim();
    package_name.is_some_and(|pkg| pkg == scope)
        || path_matches_lossy(member_dir, scope, PATH_MATCH_OPTS)
}

pub(crate) fn audit_member_impl_shards(
    package_name: Option<&str>,
    member_dir: &Path,
    type_files: &BTreeMap<String, BTreeSet<String>>,
    whitelist: &VerificationWhitelist,
    check_stale: bool,
) -> bool {
    let default_max = whitelist
        .cohesion
        .as_ref()
        .map_or(DEFAULT_MAX_INHERENT_IMPL_FILES, |c| {
            c.max_inherent_impl_files
        });
    let shard_caps = whitelist.cohesion.as_ref().map(|c| &c.impl_shard_caps);
    let pkg_label = package_name.unwrap_or_else(|| {
        member_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("<member>")
    });

    let mut matched_keys = HashSet::new();
    let mut ok = true;
    for (ty, files) in type_files {
        let matched = shard_caps.and_then(|caps| {
            caps.iter()
                .find(|(k, _)| impl_shard_key_matches(k, package_name, member_dir, ty))
                .map(|(k, &v)| (k.as_str(), v))
        });
        if let Some((key, _)) = matched {
            matched_keys.insert(key.to_string());
        }
        let cap = matched.map_or(default_max, |(_, c)| c);
        if files.len() > cap {
            let file_list: Vec<&str> = files.iter().map(String::as_str).collect();
            println!(
                "[!] Inherent `impl` shard limit exceeded for `{pkg_label}:{ty}`: spans {} distinct files (limit {cap})\n  Files: {}\n  Hint: Place methods on an owned sub-struct or consolidate inherent `impl {ty}` blocks to {default_max} or fewer files.",
                files.len(),
                file_list.join(", ")
            );
            ok = false;
        } else if let Some((key, whitelisted_cap)) = matched
            && files.len() < whitelisted_cap
        {
            println!(
                "[!] Unratcheted impl shard cap for `{key}`: spans {} distinct files, but verification_debt.toml allows {whitelisted_cap}; lower or remove the entry in [cohesion.impl_shard_caps] in the crate's verification_debt.toml",
                files.len()
            );
            ok = false;
        }
    }

    if check_stale && let Some(caps) = shard_caps {
        for (key, &cap) in caps {
            if impl_shard_key_belongs_to_member(key, package_name, member_dir)
                && !matched_keys.contains(key)
            {
                println!(
                    "[!] Stale impl shard cap `{key}` (cap = {cap}) in verification_debt.toml; remove the entry from [cohesion.impl_shard_caps] in the crate's verification_debt.toml"
                );
                ok = false;
            }
        }
    }
    ok
}

pub(crate) fn check_stale_member_unguarded_path_caps(
    member_dir: &Path,
    whitelist: &VerificationWhitelist,
    matched_keys: &HashSet<String>,
) -> bool {
    let Some(cfg) = &whitelist.cohesion else {
        return true;
    };
    let ws_root = oxidize_traceability::workspace::find_workspace_root_from(member_dir)
        .unwrap_or_else(crate::manifest_cache::workspace_root_dir);
    let mut ok = true;
    for (key, &cap) in &cfg.unguarded_path_caps {
        let Some(crate_prefix) = super::missing_docs::crate_prefix_of_whitelist_key(key, &ws_root)
        else {
            continue;
        };
        if path_matches_lossy(member_dir, &crate_prefix, PATH_MATCH_OPTS)
            && !matched_keys.contains(key)
        {
            println!(
                "[!] Stale unguarded `#[path]` cap in verification_debt.toml for missing file {key} (cap = {cap}); remove the entry from [cohesion.unguarded_path_caps] in the crate's verification_debt.toml"
            );
            ok = false;
        }
    }
    ok
}
