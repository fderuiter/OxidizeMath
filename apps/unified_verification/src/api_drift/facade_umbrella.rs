use super::extract_defined_error_idents;
use crate::api_drift::ApiItem;
use crate::api_drift::facade::{
    FacadeContext, ParsedSignatureMap, is_any_facade_pkg_file, is_facade_reachable_file,
    is_tier2_engine_file, split_api_key,
};
use crate::api_drift::traversal::has_cfg_test;
use crate::api_drift::umbrella_contracts::{
    audit_manual_diagnostic_domain_key, collect_define_umbrella_from_sources,
    extract_define_umbrella_enum_ident, is_macro_named, last_ident_in_stream,
};
use oxidize_traceability::traceability::AstCache;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use syn::visit::Visit;

#[path = "facade_umbrella_attrs.rs"]
mod attrs;

fn last_type_ident(ty: &syn::Type) -> Option<String> {
    if let syn::Type::Path(tp) = ty {
        tp.path.segments.last().map(|s| s.ident.to_string())
    } else {
        None
    }
}

fn extract_from_impl_source(imp: &syn::ItemImpl, target_ident: &str) -> Option<String> {
    if last_type_ident(&imp.self_ty).as_deref() != Some(target_ident) {
        return None;
    }
    let (_, trait_path, _) = imp.trait_.as_ref()?;
    let last_seg = trait_path.segments.last()?;
    if last_seg.ident != "From" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last_seg.arguments else {
        return None;
    };
    args.args.iter().find_map(|arg| match arg {
        syn::GenericArgument::Type(ty) => last_type_ident(ty),
        _ => None,
    })
}

fn collect_macro_from_sources(tokens: proc_macro2::TokenStream, out: &mut BTreeSet<String>) {
    let items: Vec<proc_macro2::TokenTree> = tokens.into_iter().collect();
    for idx in 0..items.len() {
        if let proc_macro2::TokenTree::Group(group) = &items[idx] {
            collect_macro_from_sources(group.stream(), out);
        }
        if idx + 2 < items.len()
            && let (
                proc_macro2::TokenTree::Ident(err_id),
                proc_macro2::TokenTree::Punct(eq),
                proc_macro2::TokenTree::Punct(gt),
            ) = (&items[idx], &items[idx + 1], &items[idx + 2])
            && eq.as_char() == '='
            && gt.as_char() == '>'
        {
            out.insert(err_id.to_string());
        }
    }
}

fn collect_define_facade_error_sources(
    tokens: proc_macro2::TokenStream,
    out: &mut BTreeSet<String>,
) {
    let items: Vec<proc_macro2::TokenTree> = tokens.into_iter().collect();
    let mut idx = 0;
    while idx < items.len() {
        if let proc_macro2::TokenTree::Punct(p) = &items[idx]
            && p.as_char() == '#'
            && idx + 1 < items.len()
            && let proc_macro2::TokenTree::Group(g) = &items[idx + 1]
            && g.delimiter() == proc_macro2::Delimiter::Bracket
        {
            idx += 2;
            continue;
        }
        match &items[idx] {
            proc_macro2::TokenTree::Group(group)
                if group.delimiter() == proc_macro2::Delimiter::Brace =>
            {
                collect_define_facade_error_sources(group.stream(), out);
            }
            proc_macro2::TokenTree::Ident(_)
                if idx + 1 < items.len()
                    && let proc_macro2::TokenTree::Group(group) = &items[idx + 1]
                    && group.delimiter() == proc_macro2::Delimiter::Parenthesis =>
            {
                if let Some(ty_ident) = last_ident_in_stream(group.stream()) {
                    out.insert(ty_ident);
                }
                idx += 2;
                continue;
            }
            _ => {}
        }
        idx += 1;
    }
}

fn discover_umbrella_file_and_ident(
    workspace_root: &Path,
    member_dir: &str,
    cache: &mut AstCache,
) -> Option<(String, String)> {
    for suffix in ["src/error/umbrella.rs", "src/error.rs"] {
        let rel = format!("{member_dir}/{suffix}");
        let full = workspace_root.join(&rel);
        if !full.is_file() {
            continue;
        }
        let ast = cache.get_or_load_fs(&full).and_then(|e| e.ast.as_ref())?;
        for item in &ast.items {
            match item {
                syn::Item::Enum(en)
                    if matches!(en.vis, syn::Visibility::Public(_))
                        && en.ident.to_string().ends_with("Error") =>
                {
                    return Some((rel, en.ident.to_string()));
                }
                syn::Item::Macro(mac) if is_macro_named(&mac.mac.path, "define_umbrella_error") => {
                    if let Some(name) = extract_define_umbrella_enum_ident(mac.mac.tokens.clone()) {
                        return Some((rel, name));
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn parse_supported_from_idents(
    path: &Path,
    umbrella_ident: &str,
    cache: &mut AstCache,
) -> BTreeSet<String> {
    let mut supported = BTreeSet::new();
    let Some(ast) = cache.get_or_load_fs(path).and_then(|e| e.ast.as_ref()) else {
        return supported;
    };
    for item in &ast.items {
        match item {
            syn::Item::Enum(en) if en.ident == umbrella_ident => {
                attrs::collect_diagnostic_forward_sources(&en.attrs, &mut supported);
                for variant in &en.variants {
                    for field in &variant.fields {
                        let has_from = field.attrs.iter().any(|a| a.path().is_ident("from"));
                        if has_from && let Some(src) = last_type_ident(&field.ty) {
                            supported.insert(src);
                        }
                    }
                }
            }
            syn::Item::Impl(imp) => {
                if let Some(src) = extract_from_impl_source(imp, umbrella_ident) {
                    supported.insert(src);
                }
            }
            syn::Item::Macro(mac) if mac.mac.path.is_ident("impl_error_from") => {
                collect_macro_from_sources(mac.mac.tokens.clone(), &mut supported);
            }
            syn::Item::Macro(mac) if is_macro_named(&mac.mac.path, "define_facade_error") => {
                collect_define_facade_error_sources(mac.mac.tokens.clone(), &mut supported);
            }
            syn::Item::Macro(mac) if is_macro_named(&mac.mac.path, "define_umbrella_error") => {
                collect_define_umbrella_from_sources(mac.mac.tokens.clone(), &mut supported);
            }
            syn::Item::Macro(mac)
                if mac
                    .ident
                    .as_ref()
                    .is_some_and(|id| id.to_string().starts_with("facade_error_shard_")) =>
            {
                collect_define_facade_error_sources(mac.mac.tokens.clone(), &mut supported);
            }
            syn::Item::Macro(mac)
                if mac.mac.path.is_ident("macro_rules")
                    && mac.ident.as_ref().is_some_and(|id| {
                        id == "with_core_error_variants" || id == "with_domain_error_variants"
                    }) =>
            {
                collect_define_facade_error_sources(mac.mac.tokens.clone(), &mut supported);
            }
            _ => {}
        }
    }
    supported
}

#[derive(Default)]
struct ResultErrorVisitor {
    errors: Vec<String>,
}

impl<'ast> Visit<'ast> for ResultErrorVisitor {
    fn visit_path_segment(&mut self, seg: &'ast syn::PathSegment) {
        if seg.ident == "MathResult" {
            self.errors.push("MathError".to_string());
        } else if seg.ident == "Result"
            && let syn::PathArguments::AngleBracketed(args) = &seg.arguments
            && args.args.len() >= 2
            && let Some(syn::GenericArgument::Type(err_ty)) = args.args.iter().nth(1)
            && let Some(id) = last_type_ident(err_ty)
            && id.ends_with("Error")
        {
            self.errors.push(id);
        }
        syn::visit::visit_path_segment(self, seg);
    }
}

struct EngineErrorUsageVisitor<'a> {
    candidates: &'a BTreeMap<String, String>,
    found: BTreeSet<String>,
}

impl<'ast> Visit<'ast> for EngineErrorUsageVisitor<'_> {
    fn visit_item_mod(&mut self, i: &'ast syn::ItemMod) {
        if !has_cfg_test(&i.attrs) {
            syn::visit::visit_item_mod(self, i);
        }
    }

    fn visit_item_fn(&mut self, i: &'ast syn::ItemFn) {
        if !has_cfg_test(&i.attrs) {
            syn::visit::visit_item_fn(self, i);
        }
    }

    fn visit_item_impl(&mut self, i: &'ast syn::ItemImpl) {
        if !has_cfg_test(&i.attrs) {
            syn::visit::visit_item_impl(self, i);
        }
    }

    fn visit_path_segment(&mut self, seg: &'ast syn::PathSegment) {
        let name = seg.ident.to_string();
        if self.candidates.contains_key(&name) {
            self.found.insert(name);
        }
        syn::visit::visit_path_segment(self, seg);
    }

    fn visit_use_name(&mut self, node: &'ast syn::UseName) {
        let name = node.ident.to_string();
        if self.candidates.contains_key(&name) {
            self.found.insert(name);
        }
    }

    fn visit_use_rename(&mut self, node: &'ast syn::UseRename) {
        let name = node.ident.to_string();
        if self.candidates.contains_key(&name) {
            self.found.insert(name);
        }
    }
}

fn collect_non_error_src_files(dir: &Path, src_root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == "error" && dir == src_root {
                continue;
            }
            if name == "tests" {
                continue;
            }
            collect_non_error_src_files(&path, src_root, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if (dir == src_root && (name == "lib.rs" || name == "error.rs"))
                || name == "tests.rs"
                || name.ends_with("_tests.rs")
            {
                continue;
            }
            out.push(path);
        }
    }
}

fn collect_referenced_engine_errors_for_pkg(
    workspace_root: &Path,
    member_dir: &str,
    tier2_errors: &BTreeMap<String, String>,
    cache: &mut AstCache,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    if tier2_errors.is_empty() {
        return out;
    }
    let src_root = workspace_root.join(member_dir).join("src");
    let mut files = Vec::new();
    collect_non_error_src_files(&src_root, &src_root, &mut files);
    for file_path in files {
        let Some(ast) = cache
            .get_or_load_fs(&file_path)
            .and_then(|e| e.ast.as_ref())
        else {
            continue;
        };
        if has_cfg_test(&ast.attrs) {
            continue;
        }
        let mut visitor = EngineErrorUsageVisitor {
            candidates: tier2_errors,
            found: BTreeSet::new(),
        };
        visitor.visit_file(ast);
        if !visitor.found.is_empty() {
            let rel = file_path
                .strip_prefix(workspace_root)
                .unwrap_or(&file_path)
                .to_string_lossy()
                .replace('\\', "/");
            for err_name in visitor.found {
                out.entry(err_name)
                    .or_insert_with(|| format!("Tier 2 engine reference in `{rel}`"));
            }
        }
    }
    out
}

fn collect_defined_errors_matching(
    ctx: &FacadeContext,
    apis: &BTreeMap<String, Vec<ApiItem>>,
    parsed_sigs: &ParsedSignatureMap<'_>,
    pred: impl Fn(&str) -> bool,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (path, items) in apis {
        if !pred(path) {
            continue;
        }
        for item in items {
            if item.signature.starts_with("pub mod __doctest_facade") {
                continue;
            }
            let Some(Some(file)) = parsed_sigs.get(item.signature.as_str()) else {
                continue;
            };
            for name in extract_defined_error_idents(ctx, file, path) {
                if name.ends_with("Error") {
                    out.entry(name).or_insert_with(|| path.clone());
                }
            }
        }
    }
    out
}

fn collect_signature_result_errors_for_pkg(
    apis: &BTreeMap<String, Vec<ApiItem>>,
    parsed_sigs: &ParsedSignatureMap<'_>,
    pkg_name: &str,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (path, items) in apis {
        if split_api_key(path).map(|(p, _)| p) != Some(pkg_name) {
            continue;
        }
        for item in items {
            if item.signature.starts_with("pub mod __doctest_facade") {
                continue;
            }
            let Some(Some(file)) = parsed_sigs.get(item.signature.as_str()) else {
                continue;
            };
            let mut visitor = ResultErrorVisitor::default();
            visitor.visit_file(file);
            for err_id in visitor.errors {
                out.entry(err_id)
                    .or_insert_with(|| format!("`{path}` (`{}`)", item.signature));
            }
        }
    }
    out
}

pub(super) fn audit_crate_umbrella_conversions(
    ctx: &FacadeContext,
    workspace_root: &Path,
    apis: &BTreeMap<String, Vec<ApiItem>>,
    parsed_sigs: &ParsedSignatureMap<'_>,
    cache: &mut AstCache,
    violations: &mut Vec<String>,
) {
    let tier2_errors =
        collect_defined_errors_matching(ctx, apis, parsed_sigs, |p| is_tier2_engine_file(ctx, p));

    for (pkg_name, member_dir) in &ctx.umbrella_crates {
        let Some((umbrella_rel, umbrella_ident)) =
            discover_umbrella_file_and_ident(workspace_root, member_dir, cache)
        else {
            continue;
        };
        let umbrella_path = workspace_root.join(&umbrella_rel);
        if let Some(ast) = cache
            .get_or_load_fs(&umbrella_path)
            .and_then(|e| e.ast.as_ref())
        {
            attrs::audit_umbrella_adr_invariants(&umbrella_rel, &umbrella_ident, ast, violations);
            audit_manual_diagnostic_domain_key(&umbrella_rel, &umbrella_ident, ast, violations);
        }
        let supported = parse_supported_from_idents(&umbrella_path, &umbrella_ident, cache);
        let mut required = collect_referenced_engine_errors_for_pkg(
            workspace_root,
            member_dir,
            &tier2_errors,
            cache,
        );
        for (err, p) in collect_defined_errors_matching(ctx, apis, parsed_sigs, |p| {
            split_api_key(p).map(|(k, _)| k) == Some(pkg_name.as_str())
        }) {
            required
                .entry(err)
                .or_insert_with(|| format!("crate error in `{p}`"));
        }
        for (err, origin) in collect_signature_result_errors_for_pkg(apis, parsed_sigs, pkg_name) {
            required.entry(err).or_insert(origin);
        }
        required.remove(&umbrella_ident);

        for (err_name, origin) in required {
            if !supported.contains(&err_name) {
                violations.push(format!(
                    "Umbrella conversion gap: `{umbrella_ident}` in `{umbrella_rel}` lacks `From<{err_name}>` required by {origin}"
                ));
            }
        }
    }

    audit_facade_conversions_file(ctx, workspace_root, apis, parsed_sigs, cache, violations);
}

fn audit_facade_conversions_file(
    ctx: &FacadeContext,
    workspace_root: &Path,
    apis: &BTreeMap<String, Vec<ApiItem>>,
    parsed_sigs: &ParsedSignatureMap<'_>,
    cache: &mut AstCache,
    violations: &mut Vec<String>,
) {
    let facade_err_rel = format!("{}/src/error.rs", ctx.facade_dir);
    let facade_err_path = workspace_root.join(&facade_err_rel);
    let facade_conv_rel = format!("{}/src/error/conversions.rs", ctx.facade_dir);
    let facade_err_dir = workspace_root.join(format!("{}/src/error", ctx.facade_dir));

    let mut supported = parse_supported_from_idents(&facade_err_path, "Error", cache);
    let has_root_macro_table = !supported.is_empty();
    let mut has_submodules = false;
    if let Ok(entries) = fs::read_dir(&facade_err_dir) {
        let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == "tests.rs" || name.ends_with("_tests.rs") {
                continue;
            }
            has_submodules = true;
            supported.extend(parse_supported_from_idents(&path, "Error", cache));
        }
    }
    if !has_root_macro_table && !has_submodules {
        return;
    }

    let report_rel = if has_root_macro_table || !workspace_root.join(&facade_conv_rel).is_file() {
        &facade_err_rel
    } else {
        &facade_conv_rel
    };
    let all_reachable = collect_defined_errors_matching(ctx, apis, parsed_sigs, |p| {
        (is_facade_reachable_file(ctx, p) || is_tier2_engine_file(ctx, p))
            && !is_any_facade_pkg_file(ctx, p)
    });
    for (err_name, path) in all_reachable {
        if !supported.contains(&err_name) {
            violations.push(format!(
                "Umbrella conversion gap: `Error` in `{report_rel}` lacks `From<{err_name}>` for `{path}`"
            ));
        }
    }
}
