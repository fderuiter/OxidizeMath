use crate::ast_helpers::format_file_line;
use oxidize_traceability::ast_visitor::{attrs_mark_test_fn, attrs_require_cfg_test};
use quote::ToTokens;
use std::path::{Path, PathBuf};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{Attribute, Block, ExprCall, ExprMethodCall, ImplItem, Item, Macro, TraitItem};

#[derive(Default)]
pub(super) struct VerifiedAttrFlags {
    pub is_verified: bool,
    pub is_exempt: bool,
}

fn inspect_verified_meta_list(list: &syn::MetaList, flags: &mut VerifiedAttrFlags) {
    flags.is_verified = true;
    let _ = list.parse_nested_meta(|meta| {
        if meta.path.is_ident("opt_out") || meta.path.is_ident("alloc_ok") {
            flags.is_exempt = true;
        }
        if meta.input.peek(syn::Token![=]) {
            let _: syn::Expr = meta.value()?.parse()?;
        }
        Ok(())
    });
}

fn inspect_single_meta(meta: &syn::Meta, flags: &mut VerifiedAttrFlags) {
    let is_verified_path =
        |p: &syn::Path| p.segments.last().is_some_and(|seg| seg.ident == "verified");
    match meta {
        syn::Meta::Path(p) if is_verified_path(p) => {
            flags.is_verified = true;
        }
        syn::Meta::List(list) if is_verified_path(&list.path) => {
            inspect_verified_meta_list(list, flags);
        }
        syn::Meta::List(list) if list.path.is_ident("cfg_attr") => {
            let Ok(nested) = list.parse_args_with(
                syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
            ) else {
                return;
            };
            let Some(pred) = nested.first() else {
                return;
            };
            let pred_str = pred.to_token_stream().to_string();
            if pred_str.starts_with("any") && pred_str.contains("()") {
                for item in nested.iter().skip(1) {
                    let mut inner = VerifiedAttrFlags::default();
                    inspect_single_meta(item, &mut inner);
                    if inner.is_exempt {
                        flags.is_exempt = true;
                    }
                }
                return;
            }
            if pred_str == "test" {
                return;
            }
            for item in nested.iter().skip(1) {
                inspect_single_meta(item, flags);
            }
        }
        _ => {}
    }
}

pub(super) fn parse_verified_attr_flags(attrs: &[Attribute]) -> VerifiedAttrFlags {
    let mut flags = VerifiedAttrFlags::default();
    for attr in attrs {
        inspect_single_meta(&attr.meta, &mut flags);
    }
    flags
}

fn is_container_ctor(type_ident: &str, method_ident: &str) -> bool {
    match type_ident {
        "Vec" => matches!(
            method_ident,
            "new" | "with_capacity" | "from" | "from_elem" | "from_iter"
        ),
        "Box" => matches!(method_ident, "new" | "from"),
        "DMatrix" => matches!(
            method_ident,
            "zeros"
                | "from_element"
                | "from_vec"
                | "from_row_slice"
                | "from_column_slice"
                | "from_fn"
                | "identity"
                | "from_diagonal"
        ),
        "DVector" => matches!(
            method_ident,
            "zeros"
                | "from_element"
                | "from_vec"
                | "from_row_slice"
                | "from_column_slice"
                | "from_fn"
        ),
        "OwnedByteArena" => matches!(
            method_ident,
            "new" | "with_capacity" | "try_with_capacity" | "from_layout"
        ),
        "BTreeMap" | "BTreeSet" | "HashMap" | "HashSet" | "VecDeque" | "BinaryHeap" => {
            matches!(method_ident, "new" | "with_capacity" | "from" | "from_iter")
        }
        _ => false,
    }
}

fn is_string_ctor(type_ident: &str, method_ident: &str) -> bool {
    type_ident == "String"
        && matches!(
            method_ident,
            "new" | "with_capacity" | "from" | "from_utf8" | "from_utf8_lossy"
        )
}

#[derive(Default)]
struct BlockHeapScanner {
    in_error_ctor: usize,
    first_hit: Option<(usize, String)>,
}

impl BlockHeapScanner {
    fn record_hit(&mut self, line: usize, desc: impl Into<String>) {
        if self.first_hit.is_none() {
            self.first_hit = Some((line, desc.into()));
        }
    }

    fn check_ctor_path(&mut self, path: &syn::Path, line: usize) -> bool {
        let segs = &path.segments;
        if segs.len() < 2 {
            return false;
        }
        let ty = segs[segs.len() - 2].ident.to_string();
        let method = segs[segs.len() - 1].ident.to_string();
        if is_container_ctor(&ty, &method) {
            self.record_hit(line, format!("{ty}::{method}"));
            return true;
        }
        if self.in_error_ctor == 0 && is_string_ctor(&ty, &method) {
            self.record_hit(line, format!("{ty}::{method}"));
            return true;
        }
        false
    }
}

impl<'ast> Visit<'ast> for BlockHeapScanner {
    fn visit_item(&mut self, _node: &'ast Item) {
        // Nested items have independent #[verified] attributes.
    }

    fn visit_expr_path(&mut self, node: &'ast syn::ExprPath) {
        if self.first_hit.is_some() {
            return;
        }
        let line = node.span().start().line;
        if self.check_ctor_path(&node.path, line) {
            return;
        }
        visit::visit_expr_path(self, node);
    }

    fn visit_expr_call(&mut self, node: &'ast ExprCall) {
        if self.first_hit.is_some() {
            return;
        }
        let mut enters_err = false;
        if let syn::Expr::Path(ref ep) = *node.func {
            let segs = &ep.path.segments;
            if segs.len() == 1 && segs[0].ident == "Err" {
                enters_err = true;
            } else if self.check_ctor_path(&ep.path, node.span().start().line) {
                return;
            }
        }
        if enters_err {
            self.in_error_ctor += 1;
        }
        visit::visit_expr_call(self, node);
        if enters_err {
            self.in_error_ctor -= 1;
        }
    }

    fn visit_expr_method_call(&mut self, node: &'ast ExprMethodCall) {
        if self.first_hit.is_some() {
            return;
        }
        let method = node.method.to_string();
        let line = node.method.span().start().line;
        if matches!(
            method.as_str(),
            "to_vec" | "into_boxed_slice" | "collect" | "join" | "resize"
        ) || (method == "reserve" && node.turbofish.is_none())
        {
            self.record_hit(line, format!(".{method}()"));
            return;
        }
        if self.in_error_ctor == 0 && matches!(method.as_str(), "to_string" | "to_owned") {
            self.record_hit(line, format!(".{method}()"));
            return;
        }
        let enters_err = matches!(method.as_str(), "map_err" | "ok_or_else");
        visit::visit_expr(self, &node.receiver);
        if enters_err {
            self.in_error_ctor += 1;
        }
        for arg in &node.args {
            visit::visit_expr(self, arg);
        }
        if enters_err {
            self.in_error_ctor -= 1;
        }
    }

    fn visit_macro(&mut self, node: &'ast Macro) {
        if self.first_hit.is_some() {
            return;
        }
        if let Some(seg) = node.path.segments.last() {
            let ident = seg.ident.to_string();
            let line = seg.ident.span().start().line;
            if ident == "vec" {
                self.record_hit(line, "vec![...]");
                return;
            }
            if self.in_error_ctor == 0 && ident == "format" {
                self.record_hit(line, "format!(...)");
            }
        }
    }
}

fn check_fn_body(
    rel_path: &str,
    fn_label: &str,
    attrs: &[Attribute],
    block: &Block,
    scope_exempt: bool,
    violations: &mut Vec<String>,
) {
    if scope_exempt || attrs_require_cfg_test(attrs) || attrs_mark_test_fn(attrs) {
        return;
    }
    let flags = parse_verified_attr_flags(attrs);
    if !flags.is_verified || flags.is_exempt {
        return;
    }
    let mut scanner = BlockHeapScanner::default();
    scanner.visit_block(block);
    if let Some((line, desc)) = scanner.first_hit {
        let loc = format_file_line(rel_path, line);
        violations.push(format!(
            "[!] Unannotated heap allocation in #[verified] `{fn_label}` at {loc}: `{desc}` (use zero-allocation workspace slice or #[verified(alloc_ok = \"reason\")])"
        ));
    }
}

fn resolve_child_mod_path(
    attrs: &[Attribute],
    file_dir: &Path,
    mod_dir: &Path,
    name: &str,
) -> Option<PathBuf> {
    for attr in attrs {
        if attr.path().is_ident("path")
            && let syn::Meta::NameValue(nv) = &attr.meta
            && let syn::Expr::Lit(el) = &nv.value
            && let syn::Lit::Str(ls) = &el.lit
        {
            let sibling = file_dir.join(ls.value());
            if sibling.is_file() {
                return Some(sibling);
            }
            let nested = mod_dir.join(ls.value());
            if nested.is_file() {
                return Some(nested);
            }
        }
    }
    [
        mod_dir.join(format!("{name}.rs")),
        mod_dir.join(name).join("mod.rs"),
    ]
    .into_iter()
    .find(|cand| cand.is_file())
}

fn scan_impl_item(
    imp: &syn::ItemImpl,
    rel_path: &str,
    scope_exempt: bool,
    violations: &mut Vec<String>,
) {
    if attrs_require_cfg_test(&imp.attrs) {
        return;
    }
    let imp_exempt = scope_exempt || parse_verified_attr_flags(&imp.attrs).is_exempt;
    let owner =
        crate::ast_helpers::impl_base_ident(&imp.self_ty).unwrap_or_else(|| "<impl>".to_string());
    for sub in &imp.items {
        if let ImplItem::Fn(m) = sub {
            let label = format!("{owner}::{}", m.sig.ident);
            check_fn_body(rel_path, &label, &m.attrs, &m.block, imp_exempt, violations);
        }
    }
}

fn scan_trait_item(
    tr: &syn::ItemTrait,
    rel_path: &str,
    scope_exempt: bool,
    violations: &mut Vec<String>,
) {
    if attrs_require_cfg_test(&tr.attrs) {
        return;
    }
    let tr_exempt = scope_exempt || parse_verified_attr_flags(&tr.attrs).is_exempt;
    for sub in &tr.items {
        if let TraitItem::Fn(m) = sub
            && let Some(ref block) = m.default
        {
            let label = format!("{}::{}", tr.ident, m.sig.ident);
            check_fn_body(rel_path, &label, &m.attrs, block, tr_exempt, violations);
        }
    }
}

pub(super) fn scan_non_test_module_items(
    items: &[Item],
    rel_path: &str,
    file_dir: &Path,
    mod_dir: &Path,
    scope_exempt: bool,
    violations: &mut Vec<String>,
    child_mods: &mut Vec<PathBuf>,
) {
    for item in items {
        match item {
            Item::Fn(f) => check_fn_body(
                rel_path,
                &f.sig.ident.to_string(),
                &f.attrs,
                &f.block,
                scope_exempt,
                violations,
            ),
            Item::Impl(imp) => scan_impl_item(imp, rel_path, scope_exempt, violations),
            Item::Trait(tr) => scan_trait_item(tr, rel_path, scope_exempt, violations),
            Item::Mod(m) => {
                if attrs_require_cfg_test(&m.attrs) {
                    continue;
                }
                let mod_exempt = scope_exempt || parse_verified_attr_flags(&m.attrs).is_exempt;
                let name = m.ident.to_string();
                if let Some((_, ref inline_items)) = m.content {
                    let sub_dir = mod_dir.join(&name);
                    scan_non_test_module_items(
                        inline_items,
                        rel_path,
                        &sub_dir,
                        &sub_dir,
                        mod_exempt,
                        violations,
                        child_mods,
                    );
                } else if !mod_exempt
                    && let Some(child) = resolve_child_mod_path(&m.attrs, file_dir, mod_dir, &name)
                {
                    child_mods.push(child);
                }
            }
            _ => {}
        }
    }
}
