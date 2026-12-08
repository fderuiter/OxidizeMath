//! Standard Rust module tree and `#[path = "..."]` submodule resolution helpers.

pub(super) struct ExternalSubmodule {
    pub ident: String,
    pub custom_path: Option<String>,
}

#[derive(Default)]
struct SubmoduleCollector {
    submodules: Vec<ExternalSubmodule>,
}

fn extract_path_attr(attrs: &[syn::Attribute]) -> Option<String> {
    for attr in attrs {
        if attr.path().is_ident("path")
            && let syn::Meta::NameValue(nv) = &attr.meta
            && let syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(s),
                ..
            }) = &nv.value
        {
            return Some(s.value());
        }
    }
    None
}

impl<'ast> syn::visit::Visit<'ast> for SubmoduleCollector {
    fn visit_item(&mut self, node: &'ast syn::Item) {
        if let syn::Item::Mod(item_mod) = node
            && crate::ast_visitor::attrs_require_cfg_test(&item_mod.attrs)
        {
            return;
        }
        syn::visit::visit_item(self, node);
    }

    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        if crate::ast_visitor::attrs_require_cfg_test(&node.attrs) {
            return;
        }
        if node.content.is_none() {
            self.submodules.push(ExternalSubmodule {
                ident: node.ident.to_string(),
                custom_path: extract_path_attr(&node.attrs),
            });
        }
        syn::visit::visit_item_mod(self, node);
    }
}

fn is_dedicated_test_entry(name: &str) -> bool {
    if name == "tests" {
        return true;
    }
    let Some(stem) = name.strip_suffix(".rs") else {
        return false;
    };
    stem == "tests" || stem.ends_with("_tests") || stem.starts_with("tests_")
}

pub(super) fn collect_external_submodules(ast: Option<&syn::File>) -> Vec<ExternalSubmodule> {
    let Some(ast) = ast else {
        return Vec::new();
    };
    if crate::ast_visitor::attrs_require_cfg_test(&ast.attrs) {
        return Vec::new();
    }
    let mut collector = SubmoduleCollector::default();
    syn::visit::Visit::visit_file(&mut collector, ast);
    collector.submodules
}

pub(super) fn module_parent_dir(norm_file_path: &str) -> String {
    norm_file_path
        .rsplit_once('/')
        .map_or_else(String::new, |(parent, _)| parent.to_string())
}

pub(super) fn module_child_dir(norm_file_path: &str) -> String {
    let mut dir_parts: Vec<&str> = norm_file_path.split('/').collect();
    let is_mod_rs = norm_file_path.ends_with("mod.rs")
        || norm_file_path.ends_with("lib.rs")
        || norm_file_path.ends_with("main.rs");
    if is_mod_rs {
        dir_parts.pop();
    } else if let Some(stem) = dir_parts.pop().map(|s| s.strip_suffix(".rs").unwrap_or(s)) {
        dir_parts.push(stem);
    }
    dir_parts.join("/")
}

impl<V: crate::vfs::VirtualFileSystem> super::TraceabilityEngine<V> {
    pub(super) async fn gather_active_files(
        &self,
        code_dirs: &[&str],
        active_files: &mut std::collections::HashSet<String>,
        inherited_opt_outs: &mut std::collections::HashMap<String, String>,
        opt_out_rules: &[super::debt_floors::OptOutAllowRule],
        cache: &mut super::AstCache,
    ) -> Result<(), std::io::Error> {
        for dir in code_dirs {
            let normalized = crate::path_utils::normalize_path(dir);
            let mut has_entrypoint = false;
            for entry_name in ["lib.rs", "main.rs", "mod.rs"] {
                let entry = crate::path_utils::join_and_normalize(&normalized, entry_name);
                if self.load_cached_optional(&entry, cache).await? {
                    self.parse_module_tree(
                        &entry,
                        active_files,
                        inherited_opt_outs,
                        opt_out_rules,
                        cache,
                    )
                    .await?;
                    has_entrypoint = true;
                }
            }
            if !has_entrypoint {
                self.gather_files_fallback(&normalized, active_files)
                    .await?;
            }
        }
        Ok(())
    }

    async fn gather_files_fallback(
        &self,
        start_dir: &str,
        active_files: &mut std::collections::HashSet<String>,
    ) -> Result<(), std::io::Error> {
        let mut stack = vec![start_dir.to_string()];
        while let Some(current_dir) = stack.pop() {
            let entries = match self.vfs.list_dir(&current_dir).await {
                Ok(entries) => entries,
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    continue;
                }
                Err(err) => return Err(err),
            };
            for name in entries {
                if is_dedicated_test_entry(&name) {
                    continue;
                }
                let path = crate::path_utils::join_and_normalize(&current_dir, &name);
                if name.ends_with(".rs") {
                    active_files.insert(path);
                } else if !name.contains('.') {
                    stack.push(path);
                }
            }
        }
        Ok(())
    }

    async fn resolve_submodule_target(
        &self,
        parent_dir: &str,
        dir_path: &str,
        submodule: ExternalSubmodule,
        cache: &mut super::AstCache,
    ) -> Result<Option<String>, std::io::Error> {
        if let Some(rel_path) = submodule.custom_path {
            let custom = crate::path_utils::join_and_normalize(
                parent_dir,
                rel_path.trim_start_matches("./"),
            );
            return Ok(self
                .load_cached_optional(&custom, cache)
                .await?
                .then_some(custom));
        }
        let path1 =
            crate::path_utils::join_and_normalize(dir_path, format!("{}.rs", submodule.ident));
        if self.load_cached_optional(&path1, cache).await? {
            return Ok(Some(path1));
        }
        let path2 =
            crate::path_utils::join_and_normalize(dir_path, format!("{}/mod.rs", submodule.ident));
        Ok(self
            .load_cached_optional(&path2, cache)
            .await?
            .then_some(path2))
    }

    async fn parse_module_tree(
        &self,
        file_path: &str,
        active_files: &mut std::collections::HashSet<String>,
        inherited_opt_outs: &mut std::collections::HashMap<String, String>,
        opt_out_rules: &[super::debt_floors::OptOutAllowRule],
        cache: &mut super::AstCache,
    ) -> Result<(), std::io::Error> {
        let mut stack: Vec<(String, Option<String>)> =
            vec![(crate::path_utils::normalize_path(file_path), None)];
        while let Some((norm_file_path, parent_opt_out)) = stack.pop() {
            if active_files.contains(&norm_file_path) {
                continue;
            }
            let key = super::AstCache::normalize_key(&norm_file_path);
            if cache.get(&key).is_none() {
                let content = self.vfs.read_to_string(&norm_file_path).await?;
                cache.insert_source(key.clone(), content);
            }
            let ast = cache.get(&key).and_then(|e| e.ast.as_ref());
            if ast.is_some_and(|a| crate::ast_visitor::attrs_require_cfg_test(&a.attrs)) {
                continue;
            }
            let own_opt_out = ast.and_then(crate::ast_visitor::file_level_opt_out_reason);
            let child_has_own_verification_or_no_prod_fns = cache.get(&key).is_some_and(|entry| {
                if !Self::extract_citations(&entry.content).is_empty() {
                    return true;
                }
                entry.ast.as_ref().is_some_and(|a| {
                    let mut probe = crate::ast_visitor::AstVisitor::new();
                    syn::visit::Visit::visit_file(&mut probe, a);
                    probe.prod_funcs == 0
                        || probe.verified_funcs > 0
                        || !probe.verified_modules.is_empty()
                })
            });
            if own_opt_out.is_none()
                && !child_has_own_verification_or_no_prod_fns
                && let Some(reason) = &parent_opt_out
                && super::debt_floors::is_opt_out_rule_allowed(
                    opt_out_rules,
                    &norm_file_path,
                    reason,
                )
            {
                inherited_opt_outs.insert(norm_file_path.clone(), reason.clone());
            }
            let effective_opt_out = own_opt_out.or(parent_opt_out);
            active_files.insert(norm_file_path.clone());

            let submodules = collect_external_submodules(ast);
            let parent_dir = module_parent_dir(&norm_file_path);
            let dir_path = module_child_dir(&norm_file_path);
            for submodule in submodules.into_iter().rev() {
                if let Some(target) = self
                    .resolve_submodule_target(&parent_dir, &dir_path, submodule, cache)
                    .await?
                {
                    stack.push((target, effective_opt_out.clone()));
                }
            }
        }
        Ok(())
    }
}
