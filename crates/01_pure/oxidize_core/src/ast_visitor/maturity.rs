//! AST evidence extraction for `Experimental`, `Validated`, and `Certified` maturity tiers.

use super::vacuous::span_line;
use scientific_metadata::theory::MaturityTier;
use syn::Macro;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};

/// Parsed structure of a `theory_verification!` macro invocation.
pub(super) struct TheoryVerificationInfo {
    pub has_non_empty_constants: bool,
    pub has_non_empty_test: bool,
}

fn parse_theory_verification_body(
    input: syn::parse::ParseStream<'_>,
) -> syn::Result<TheoryVerificationInfo> {
    let mut has_non_empty_constants = false;
    let mut has_non_empty_test = false;
    while !input.is_empty() {
        if input.peek(syn::Ident) {
            let ident: syn::Ident = input.parse()?;
            if ident == "constants" && input.peek(syn::Token![=]) {
                let _: syn::Token![=] = input.parse()?;
                if input.peek(syn::token::Brace) {
                    let content;
                    syn::braced!(content in input);
                    let tokens: proc_macro2::TokenStream = content.parse()?;
                    has_non_empty_constants = !tokens.is_empty();
                    continue;
                }
            } else if ident == "test" && input.peek(syn::Token![=]) {
                let _: syn::Token![=] = input.parse()?;
                if input.peek(syn::token::Brace) {
                    let content;
                    syn::braced!(content in input);
                    let tokens: proc_macro2::TokenStream = content.parse()?;
                    has_non_empty_test = !tokens.is_empty();
                    continue;
                }
            }
            continue;
        }
        input.step(|cursor| {
            cursor
                .token_tree()
                .map(|(_, next)| ((), next))
                .ok_or_else(|| cursor.error("unexpected end of macro tokens"))
        })?;
    }
    Ok(TheoryVerificationInfo {
        has_non_empty_constants,
        has_non_empty_test,
    })
}

pub(super) fn inspect_theory_verification_macro(mac: &Macro) -> TheoryVerificationInfo {
    mac.parse_body_with(parse_theory_verification_body)
        .unwrap_or(TheoryVerificationInfo {
            has_non_empty_constants: false,
            has_non_empty_test: false,
        })
}

/// Extracts `#[theory(..., maturity = "...")]` declarations on structs or enums.
pub(super) fn extract_item_theory_maturity(
    item_name: &str,
    attrs: &[syn::Attribute],
) -> Option<(String, MaturityTier, usize)> {
    for attr in attrs {
        if !attr.path().is_ident("theory") {
            continue;
        }
        let mut found: Option<MaturityTier> = None;
        let _ = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("maturity") {
                let lit: syn::LitStr = meta.value()?.parse()?;
                found = MaturityTier::parse_label(&lit.value());
            } else if meta.input.peek(syn::Token![=]) {
                let _: syn::Expr = meta.value()?.parse()?;
            }
            Ok(())
        });
        if let Some(tier) = found {
            return Some((item_name.to_string(), tier, span_line(attr.span())));
        }
    }
    None
}

fn extract_self_type_name(ty: &syn::Type) -> Option<String> {
    match ty {
        syn::Type::Path(tp) => tp.path.segments.last().map(|s| s.ident.to_string()),
        syn::Type::Paren(p) => extract_self_type_name(&p.elem),
        syn::Type::Group(g) => extract_self_type_name(&g.elem),
        syn::Type::Reference(r) => extract_self_type_name(&r.elem),
        _ => None,
    }
}

#[derive(Default)]
struct MaturityVariantFinder {
    found: Option<MaturityTier>,
}

impl<'ast> Visit<'ast> for MaturityVariantFinder {
    fn visit_path(&mut self, node: &'ast syn::Path) {
        let len = node.segments.len();
        if len >= 2 && node.segments[len - 2].ident == "MaturityTier" {
            let variant = node.segments[len - 1].ident.to_string();
            if let Some(tier) = MaturityTier::parse_label(&variant) {
                self.found = Some(tier);
            }
        }
        visit::visit_path(self, node);
    }
}

/// Extracts explicit `MaturityTier::<Variant>` returns inside `fn maturity_tier(&self)`.
pub(super) fn extract_impl_maturity_method(
    self_ty: &syn::Type,
    method: &syn::ImplItemFn,
) -> Option<(String, MaturityTier, usize)> {
    if method.sig.ident != "maturity_tier" {
        return None;
    }
    let ty_name = extract_self_type_name(self_ty)?;
    let mut finder = MaturityVariantFinder::default();
    finder.visit_block(&method.block);
    let tier = finder.found?;
    Some((ty_name, tier, span_line(method.sig.ident.span())))
}

/// Appends any explicit `MaturityTier` declarations attached to `node` into `out`.
pub(super) fn collect_item_maturity_decls(
    node: &syn::Item,
    out: &mut Vec<(String, MaturityTier, usize)>,
) {
    match node {
        syn::Item::Struct(s) => {
            if let Some(decl) = extract_item_theory_maturity(&s.ident.to_string(), &s.attrs) {
                out.push(decl);
            }
        }
        syn::Item::Enum(e) => {
            if let Some(decl) = extract_item_theory_maturity(&e.ident.to_string(), &e.attrs) {
                out.push(decl);
            }
        }
        syn::Item::Impl(imp) if imp.trait_.is_some() => {
            for item in &imp.items {
                if let syn::ImplItem::Fn(m) = item
                    && let Some(decl) = extract_impl_maturity_method(&imp.self_ty, m)
                {
                    out.push(decl);
                }
            }
        }
        _ => {}
    }
}

use std::collections::{BTreeMap, BTreeSet};

/// Checks whether a `static` item installs `VerifiedAllocator` (or `CountingVerifiedAllocator`) via `#[global_allocator]`.
pub(crate) fn item_static_installs_verified_allocator(item: &syn::ItemStatic) -> bool {
    let has_ga_attr = item.attrs.iter().any(|attr| {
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
    if !has_ga_attr {
        return false;
    }
    struct AllocIdentVisitor(bool);
    impl<'ast> syn::visit::Visit<'ast> for AllocIdentVisitor {
        fn visit_ident(&mut self, ident: &'ast syn::Ident) {
            if ident == "VerifiedAllocator" || ident == "CountingVerifiedAllocator" {
                self.0 = true;
            }
        }
    }
    let mut visitor = AllocIdentVisitor(false);
    syn::visit::Visit::visit_type(&mut visitor, &item.ty);
    syn::visit::Visit::visit_expr(&mut visitor, &item.expr);
    visitor.0
}

/// Tracks which crate `--lib` targets and integration test targets install `#[global_allocator]`
/// so `has_zero_alloc_proof` is only credited when `run_verified` / `lock_allocations` executes
/// under `VerifiedAllocator`.
#[derive(Default)]
pub(crate) struct ZeroAllocTargetTracker {
    installed_targets: BTreeSet<String>,
    pending_calls: Vec<(String, Option<String>, Vec<String>)>,
}

impl ZeroAllocTargetTracker {
    fn target_key(rel_path: &str, crate_name: Option<&str>) -> String {
        if let Some((prefix, rest)) = rel_path.split_once("/tests/") {
            let first = rest.split('/').next().unwrap_or(rest);
            let stem = first.strip_suffix(".rs").unwrap_or(first);
            return format!("test:{prefix}/tests/{stem}");
        }
        if let Some(rest) = rel_path.strip_prefix("tests/") {
            let first = rest.split('/').next().unwrap_or(rest);
            let stem = first.strip_suffix(".rs").unwrap_or(first);
            return format!("test:tests/{stem}");
        }
        format!("lib:{}", crate_name.unwrap_or("<root>"))
    }

    pub(crate) fn record_file(
        &mut self,
        rel_path: &str,
        crate_name: Option<&str>,
        path_mods: &[String],
        has_global_allocator: bool,
        has_zero_alloc_call: bool,
    ) {
        if has_global_allocator {
            self.installed_targets
                .insert(Self::target_key(rel_path, crate_name));
        }
        if has_zero_alloc_call {
            self.pending_calls.push((
                rel_path.to_string(),
                crate_name.map(str::to_string),
                path_mods.to_vec(),
            ));
        }
    }

    pub(crate) fn apply_verified_proofs(
        &self,
        crate_evidence: &mut BTreeMap<String, crate::traceability::MaturityEvidence>,
        module_evidence: &mut BTreeMap<String, crate::traceability::MaturityEvidence>,
    ) {
        for (rel_path, crate_name, path_mods) in &self.pending_calls {
            let key = Self::target_key(rel_path, crate_name.as_deref());
            if !self.installed_targets.contains(&key) {
                continue;
            }
            if let Some(c) = crate_name {
                crate_evidence
                    .entry(c.clone())
                    .or_default()
                    .has_zero_alloc_proof = true;
            }
            for m in path_mods {
                module_evidence
                    .entry(m.clone())
                    .or_default()
                    .has_zero_alloc_proof = true;
            }
        }
    }
}

/// Visitor scanning a file or function AST for zero-allocation, RNG seeding, golden fixtures, and assertions.
#[derive(Default)]
pub(super) struct FileEvidenceScanner {
    pub has_global_allocator: bool,
    pub has_zero_alloc_call: bool,
    pub has_zero_alloc_proof: bool,
    pub has_seeded_rng: bool,
    pub has_unseeded_rng: bool,
    pub has_golden_fixture: bool,
    pub maturity_asserts: usize,
}

impl FileEvidenceScanner {
    fn inspect_ident(&mut self, ident: &str) {
        match ident {
            "from_seed" | "seed_from_u64" | "OxidizeRng" | "ChaCha8Rng" => {
                self.has_seeded_rng = true;
            }
            "thread_rng" => {
                self.has_unseeded_rng = true;
            }
            _ => {}
        }
    }

    fn inspect_call_ident(&mut self, ident: &str) {
        if matches!(ident, "run_verified" | "lock_allocations") {
            self.has_zero_alloc_call = true;
            if self.has_global_allocator {
                self.has_zero_alloc_proof = true;
            }
        }
    }
}

impl<'ast> Visit<'ast> for FileEvidenceScanner {
    fn visit_item_static(&mut self, node: &'ast syn::ItemStatic) {
        if item_static_installs_verified_allocator(node) {
            self.has_global_allocator = true;
            if self.has_zero_alloc_call {
                self.has_zero_alloc_proof = true;
            }
        }
        visit::visit_item_static(self, node);
    }

    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if let syn::Expr::Path(ref expr_path) = *node.func
            && let Some(seg) = expr_path.path.segments.last()
        {
            self.inspect_call_ident(&seg.ident.to_string());
        }
        visit::visit_expr_call(self, node);
    }

    fn visit_path(&mut self, node: &'ast syn::Path) {
        for seg in &node.segments {
            self.inspect_ident(&seg.ident.to_string());
        }
        visit::visit_path(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        let m = node.method.to_string();
        self.inspect_ident(&m);
        self.inspect_call_ident(&m);
        visit::visit_expr_method_call(self, node);
    }

    fn visit_item_const(&mut self, node: &'ast syn::ItemConst) {
        self.has_golden_fixture = true;
        visit::visit_item_const(self, node);
    }

    fn visit_impl_item_const(&mut self, node: &'ast syn::ImplItemConst) {
        self.has_golden_fixture = true;
        visit::visit_impl_item_const(self, node);
    }

    fn visit_macro(&mut self, node: &'ast Macro) {
        if let Some(ident) = node.path.segments.last().map(|s| &s.ident) {
            let name = ident.to_string();
            match name.as_str() {
                "assert_eq" | "assert_relative_eq" | "assert_abs_diff_eq" => {
                    self.has_golden_fixture = true;
                    self.maturity_asserts += 1;
                }
                "assert" | "assert_ne" | "debug_assert" | "debug_assert_eq" | "debug_assert_ne" => {
                    if node.tokens.to_string().chars().any(|c| c.is_ascii_digit()) {
                        self.has_golden_fixture = true;
                    }
                    self.maturity_asserts += 1;
                }
                "include_str" | "include_bytes" => {
                    self.has_golden_fixture = true;
                }
                _ => {}
            }
        }
        visit::visit_macro(self, node);
    }
}
