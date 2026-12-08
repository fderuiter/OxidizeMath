use super::attrs::{
    attrs_mark_test_fn, attrs_require_cfg_test, attrs_require_cfg_test_filtered,
    extract_opt_outs_filtered, extract_path_attr, is_assertion_macro_ident,
};
use super::maturity::{
    EvidenceMacroKind, classify_evidence_macro_ident, collect_item_maturity_decls,
    inspect_evidence_ident, is_zero_alloc_call_ident, item_static_installs_verified_allocator,
    token_stream_has_ascii_digit,
};
use super::{AstVisitor, ExternalSubmodule, pyramid};
use syn::visit::{self, Visit};
use syn::{Attribute, ImplItem, ImplItemFn, Item, ItemFn, ItemMacro, TraitItem, TraitItemFn};

fn non_fn_item_attrs(node: &syn::Item) -> Option<&[Attribute]> {
    match node {
        syn::Item::Fn(_) => None,
        syn::Item::Const(i) => Some(&i.attrs),
        syn::Item::Enum(i) => Some(&i.attrs),
        syn::Item::ExternCrate(i) => Some(&i.attrs),
        syn::Item::ForeignMod(i) => Some(&i.attrs),
        syn::Item::Impl(i) => Some(&i.attrs),
        syn::Item::Macro(i) => Some(&i.attrs),
        syn::Item::Mod(i) => Some(&i.attrs),
        syn::Item::Static(i) => Some(&i.attrs),
        syn::Item::Struct(i) => Some(&i.attrs),
        syn::Item::Trait(i) => Some(&i.attrs),
        syn::Item::TraitAlias(i) => Some(&i.attrs),
        syn::Item::Type(i) => Some(&i.attrs),
        syn::Item::Union(i) => Some(&i.attrs),
        syn::Item::Use(i) => Some(&i.attrs),
        _ => Some(&[]),
    }
}

fn non_fn_impl_item_attrs(node: &syn::ImplItem) -> Option<&[Attribute]> {
    match node {
        syn::ImplItem::Fn(_) => None,
        syn::ImplItem::Const(i) => Some(&i.attrs),
        syn::ImplItem::Type(i) => Some(&i.attrs),
        syn::ImplItem::Macro(i) => Some(&i.attrs),
        _ => Some(&[]),
    }
}

fn non_fn_trait_item_attrs(node: &syn::TraitItem) -> Option<&[Attribute]> {
    match node {
        syn::TraitItem::Fn(_) => None,
        syn::TraitItem::Const(i) => Some(&i.attrs),
        syn::TraitItem::Type(i) => Some(&i.attrs),
        syn::TraitItem::Macro(i) => Some(&i.attrs),
        _ => Some(&[]),
    }
}

impl<'ast> Visit<'ast> for AstVisitor {
    fn visit_file(&mut self, node: &'ast syn::File) {
        let reasons = extract_opt_outs_filtered(&node.attrs, true, false);
        if let Some(first_reason) = reasons.first().cloned() {
            self.opted_out = true;
            self.in_opt_out_scope = true;
            self.active_opt_out_reason = Some(first_reason);
            self.opt_outs.extend(reasons);
        }
        if attrs_require_cfg_test_filtered(&node.attrs, true, false) {
            self.in_test_scope = true;
        }
        visit::visit_file(self, node);
    }

    fn visit_item(&mut self, node: &'ast Item) {
        let Some(attrs) = non_fn_item_attrs(node) else {
            visit::visit_item(self, node);
            return;
        };
        let allow_inner = matches!(node, Item::Mod(m) if m.content.is_some());
        let prev = self.push_attr_scope(attrs, allow_inner);
        if !self.in_test_scope {
            collect_item_maturity_decls(node, &mut self.declared_item_maturities);
        }
        visit::visit_item(self, node);
        self.pop_attr_scope(prev);
    }

    fn visit_impl_item(&mut self, node: &'ast ImplItem) {
        let Some(attrs) = non_fn_impl_item_attrs(node) else {
            visit::visit_impl_item(self, node);
            return;
        };
        let prev = self.push_attr_scope(attrs, false);
        visit::visit_impl_item(self, node);
        self.pop_attr_scope(prev);
    }

    fn visit_trait_item(&mut self, node: &'ast TraitItem) {
        let Some(attrs) = non_fn_trait_item_attrs(node) else {
            visit::visit_trait_item(self, node);
            return;
        };
        let prev = self.push_attr_scope(attrs, false);
        visit::visit_trait_item(self, node);
        self.pop_attr_scope(prev);
    }

    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        if !self.in_test_scope && !attrs_require_cfg_test(&node.attrs) && node.content.is_none() {
            let ident = node.ident.to_string();
            self.active_submodules.push(ident.clone());
            self.external_submodules.push(ExternalSubmodule {
                ident,
                custom_path: extract_path_attr(&node.attrs),
            });
        }
        visit::visit_item_mod(self, node);
    }

    fn visit_item_static(&mut self, node: &'ast syn::ItemStatic) {
        if item_static_installs_verified_allocator(node) {
            self.has_global_allocator = true;
            if self.has_zero_alloc_call {
                self.has_zero_alloc_proof = true;
            }
        }
        visit::visit_item_static(self, node);
    }

    fn visit_item_const(&mut self, node: &'ast syn::ItemConst) {
        self.has_golden_fixture = true;
        visit::visit_item_const(self, node);
    }

    fn visit_impl_item_const(&mut self, node: &'ast syn::ImplItemConst) {
        self.has_golden_fixture = true;
        visit::visit_impl_item_const(self, node);
    }

    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if let syn::Expr::Path(ref expr_path) = *node.func
            && let Some(seg) = expr_path.path.segments.last()
            && is_zero_alloc_call_ident(&seg.ident)
        {
            self.record_zero_alloc_call();
        }
        visit::visit_expr_call(self, node);
    }

    fn visit_path(&mut self, node: &'ast syn::Path) {
        for seg in &node.segments {
            inspect_evidence_ident(
                &seg.ident,
                &mut self.has_seeded_rng,
                &mut self.has_unseeded_rng,
            );
        }
        visit::visit_path(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        inspect_evidence_ident(
            &node.method,
            &mut self.has_seeded_rng,
            &mut self.has_unseeded_rng,
        );
        if is_zero_alloc_call_ident(&node.method) {
            self.record_zero_alloc_call();
        }
        visit::visit_expr_method_call(self, node);
    }

    fn visit_macro(&mut self, node: &'ast syn::Macro) {
        if let Some(ident) = node.path.segments.last().map(|s| &s.ident) {
            if is_assertion_macro_ident(ident)
                && let Some(slot) = self.fn_assert_stack.last_mut()
            {
                *slot += 1;
            }
            match classify_evidence_macro_ident(ident) {
                EvidenceMacroKind::GoldenAssert => {
                    self.has_golden_fixture = true;
                    self.maturity_asserts += 1;
                }
                EvidenceMacroKind::DigitCheckedAssert => {
                    if !self.has_golden_fixture && token_stream_has_ascii_digit(&node.tokens) {
                        self.has_golden_fixture = true;
                    }
                    self.maturity_asserts += 1;
                }
                EvidenceMacroKind::GoldenInclude => {
                    self.has_golden_fixture = true;
                }
                EvidenceMacroKind::Other => {}
            }
        }
        visit::visit_macro(self, node);
    }

    fn visit_item_macro(&mut self, node: &'ast ItemMacro) {
        pyramid::record_verification_macro(self, node);
        visit::visit_item_macro(self, node);
    }

    fn visit_item_fn(&mut self, node: &'ast ItemFn) {
        let guard = self.enter_fn_scope(&node.sig.ident, &node.attrs);
        visit::visit_item_fn(self, node);
        self.exit_fn_scope(guard);
    }

    fn visit_impl_item_fn(&mut self, node: &'ast ImplItemFn) {
        let guard = self.enter_fn_scope(&node.sig.ident, &node.attrs);
        visit::visit_impl_item_fn(self, node);
        self.exit_fn_scope(guard);
    }

    fn visit_trait_item_fn(&mut self, node: &'ast TraitItemFn) {
        if node.default.is_none() {
            let fn_in_test = self.in_test_scope || attrs_mark_test_fn(&node.attrs);
            if !fn_in_test {
                let name = node.sig.ident.to_string();
                if name.ends_with("_legacy") {
                    self.legacy_funcs.push(name);
                }
            }
            self.opt_outs
                .extend(extract_opt_outs_filtered(&node.attrs, false, true));
            visit::visit_trait_item_fn(self, node);
            return;
        }
        let guard = self.enter_fn_scope(&node.sig.ident, &node.attrs);
        visit::visit_trait_item_fn(self, node);
        self.exit_fn_scope(guard);
    }
}
