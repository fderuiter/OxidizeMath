use oxidize_traceability::traceability::AstCache;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use syn::visit::Visit;

pub(crate) fn is_macro_named(path: &syn::Path, name: &str) -> bool {
    path.segments.last().is_some_and(|seg| seg.ident == name)
}

pub(crate) fn extract_define_umbrella_enum_ident(
    tokens: proc_macro2::TokenStream,
) -> Option<String> {
    let items: Vec<proc_macro2::TokenTree> = tokens.into_iter().collect();
    for idx in 0..items.len().saturating_sub(2) {
        if let (
            proc_macro2::TokenTree::Ident(kw_pub),
            proc_macro2::TokenTree::Ident(kw_enum),
            proc_macro2::TokenTree::Ident(name),
        ) = (&items[idx], &items[idx + 1], &items[idx + 2])
            && kw_pub == "pub"
            && kw_enum == "enum"
        {
            return Some(name.to_string());
        }
    }
    None
}

pub(crate) fn macro_defined_enum_ident(i: &syn::ItemMacro) -> Option<String> {
    if is_macro_named(&i.mac.path, "define_facade_error")
        || is_macro_named(&i.mac.path, "define_sharded_facade_error")
    {
        return Some("Error".to_string());
    }
    if is_macro_named(&i.mac.path, "define_umbrella_error") {
        return extract_define_umbrella_enum_ident(i.mac.tokens.clone());
    }
    None
}

pub(crate) fn last_ident_in_stream(tokens: proc_macro2::TokenStream) -> Option<String> {
    let mut last = None;
    for tt in tokens {
        if let proc_macro2::TokenTree::Ident(id) = tt {
            last = Some(id.to_string());
        }
    }
    last
}

fn collect_variant_types_from_brace(tokens: proc_macro2::TokenStream, out: &mut BTreeSet<String>) {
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
        if let proc_macro2::TokenTree::Ident(_) = &items[idx]
            && idx + 1 < items.len()
            && let proc_macro2::TokenTree::Group(group) = &items[idx + 1]
            && group.delimiter() == proc_macro2::Delimiter::Parenthesis
        {
            if let Some(ty_ident) = last_ident_in_stream(group.stream()) {
                out.insert(ty_ident);
            }
            idx += 2;
            continue;
        }
        idx += 1;
    }
}

fn collect_arrow_sources(tokens: proc_macro2::TokenStream, out: &mut BTreeSet<String>) {
    let items: Vec<proc_macro2::TokenTree> = tokens.into_iter().collect();
    for idx in 0..items.len().saturating_sub(2) {
        if let (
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

pub(crate) fn collect_define_umbrella_from_sources(
    tokens: proc_macro2::TokenStream,
    out: &mut BTreeSet<String>,
) {
    let items: Vec<proc_macro2::TokenTree> = tokens.into_iter().collect();
    let mut idx = 0;
    while idx < items.len() {
        if idx + 3 < items.len()
            && let (
                proc_macro2::TokenTree::Ident(kw_pub),
                proc_macro2::TokenTree::Ident(kw_enum),
                proc_macro2::TokenTree::Ident(_),
                proc_macro2::TokenTree::Group(body),
            ) = (
                &items[idx],
                &items[idx + 1],
                &items[idx + 2],
                &items[idx + 3],
            )
            && kw_pub == "pub"
            && kw_enum == "enum"
            && body.delimiter() == proc_macro2::Delimiter::Brace
        {
            collect_variant_types_from_brace(body.stream(), out);
            idx += 4;
            continue;
        }
        if idx + 2 < items.len()
            && let (
                proc_macro2::TokenTree::Ident(kw_trans),
                proc_macro2::TokenTree::Punct(colon),
                proc_macro2::TokenTree::Group(body),
            ) = (&items[idx], &items[idx + 1], &items[idx + 2])
            && kw_trans == "transitive"
            && colon.as_char() == ':'
            && body.delimiter() == proc_macro2::Delimiter::Brace
        {
            collect_arrow_sources(body.stream(), out);
            idx += 3;
            continue;
        }
        idx += 1;
    }
}

pub(crate) fn collect_rs_files_in_dir(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("rs"))
        .collect();
    files.sort();
    files
}

#[derive(Default)]
struct RecordStrKeyVisitor {
    recorded_domain: bool,
    recorded_umbrella_type: bool,
}

impl<'ast> Visit<'ast> for RecordStrKeyVisitor {
    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        if call.method == "record_str"
            && let Some(syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(s),
                ..
            })) = call.args.first()
        {
            match s.value().as_str() {
                "domain" => self.recorded_domain = true,
                "umbrella_type" => self.recorded_umbrella_type = true,
                _ => {}
            }
        }
        syn::visit::visit_expr_method_call(self, call);
    }
}

fn attr_is_error_transparent(attr: &syn::Attribute) -> bool {
    if !attr.path().is_ident("error") {
        return false;
    }
    let syn::Meta::List(list) = &attr.meta else {
        return false;
    };
    list.tokens
        .clone()
        .into_iter()
        .any(|tt| matches!(tt, proc_macro2::TokenTree::Ident(id) if id == "transparent"))
}

fn check_handwritten_enum_contract(
    en: &syn::ItemEnum,
    umbrella_rel: &str,
    umbrella_ident: &str,
    violations: &mut Vec<String>,
) {
    let has_non_exhaustive = en.attrs.iter().any(|a| a.path().is_ident("non_exhaustive"));
    if !has_non_exhaustive {
        violations.push(format!(
            "Umbrella contract violation: `{umbrella_ident}` in `{umbrella_rel}` must carry `#[non_exhaustive]` (ADR 20261123)"
        ));
    }
    for variant in &en.variants {
        if variant.attrs.iter().any(attr_is_error_transparent) {
            violations.push(format!(
                "Umbrella contract violation: `{umbrella_ident}::{}` in `{umbrella_rel}` uses `#[error(transparent)]`, which drops `.source()` (ADR 20261123)",
                variant.ident
            ));
        }
    }
}

fn check_diagnostic_impl_contract(
    imp: &syn::ItemImpl,
    umbrella_rel: &str,
    umbrella_ident: &str,
    violations: &mut Vec<String>,
) {
    let Some((_, trait_path, _)) = &imp.trait_ else {
        return;
    };
    if trait_path
        .segments
        .last()
        .is_none_or(|s| s.ident != "Diagnostic")
    {
        return;
    }
    let syn::Type::Path(tp) = &*imp.self_ty else {
        return;
    };
    if tp
        .path
        .segments
        .last()
        .is_none_or(|s| s.ident != umbrella_ident)
    {
        return;
    }
    let mut visitor = RecordStrKeyVisitor::default();
    visitor.visit_item_impl(imp);
    if visitor.recorded_domain {
        violations.push(format!(
            "Umbrella contract violation: `{umbrella_ident}` in `{umbrella_rel}` records `\"domain\"` instead of `\"umbrella_type\"` in `Diagnostic::visit_fields` (ADR 20261123)"
        ));
    } else if !visitor.recorded_umbrella_type {
        violations.push(format!(
            "Umbrella contract violation: `{umbrella_ident}` in `{umbrella_rel}` omits `\"umbrella_type\"` in `Diagnostic::visit_fields` (ADR 20261123)"
        ));
    }
}

pub(crate) fn audit_umbrella_contract_invariants(
    umbrella_path: &Path,
    umbrella_rel: &str,
    umbrella_ident: &str,
    cache: &mut AstCache,
    violations: &mut Vec<String>,
) {
    if !umbrella_rel.ends_with("/src/error/umbrella.rs") {
        return;
    }
    let Some(ast) = cache
        .get_or_load_fs(umbrella_path)
        .and_then(|e| e.ast.as_ref())
    else {
        return;
    };
    for item in &ast.items {
        match item {
            syn::Item::Enum(en) if en.ident == umbrella_ident => {
                check_handwritten_enum_contract(en, umbrella_rel, umbrella_ident, violations);
            }
            syn::Item::Impl(imp) => {
                check_diagnostic_impl_contract(imp, umbrella_rel, umbrella_ident, violations);
            }
            _ => {}
        }
    }
}
