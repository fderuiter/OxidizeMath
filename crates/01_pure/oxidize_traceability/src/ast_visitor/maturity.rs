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

/// Classification of macro identifiers relevant to maturity evidence.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EvidenceMacroKind {
    GoldenAssert,
    DigitCheckedAssert,
    GoldenInclude,
    Other,
}

/// Checks RNG seeding/unseeded identifiers without allocating `String`s.
pub(super) fn inspect_evidence_ident(
    ident: &syn::Ident,
    has_seeded_rng: &mut bool,
    has_unseeded_rng: &mut bool,
) {
    if ident == "from_seed"
        || ident == "seed_from_u64"
        || ident == "OxidizeRng"
        || ident == "ChaCha8Rng"
    {
        *has_seeded_rng = true;
    } else if ident == "thread_rng" || ident == "make_rng" || ident == "SysRng" {
        *has_unseeded_rng = true;
    }
}

/// Returns `true` when `ident` invokes a zero-allocation verification entry point.
pub(super) fn is_zero_alloc_call_ident(ident: &syn::Ident) -> bool {
    ident == "run_verified" || ident == "lock_allocations"
}

/// Classifies macro identifiers for maturity assertion and golden fixture tracking without heap allocation.
pub(super) fn classify_evidence_macro_ident(ident: &syn::Ident) -> EvidenceMacroKind {
    if ident == "assert_eq" || ident == "assert_relative_eq" || ident == "assert_abs_diff_eq" {
        EvidenceMacroKind::GoldenAssert
    } else if ident == "assert"
        || ident == "assert_ne"
        || ident == "debug_assert"
        || ident == "debug_assert_eq"
        || ident == "debug_assert_ne"
    {
        EvidenceMacroKind::DigitCheckedAssert
    } else if ident == "include_str" || ident == "include_bytes" {
        EvidenceMacroKind::GoldenInclude
    } else {
        EvidenceMacroKind::Other
    }
}

/// Returns `true` if `stream` contains any ASCII digit token without formatting the whole stream.
pub(super) fn token_stream_has_ascii_digit(stream: &proc_macro2::TokenStream) -> bool {
    let mut stack = vec![stream.clone()];
    while let Some(ts) = stack.pop() {
        for tt in ts {
            match tt {
                proc_macro2::TokenTree::Group(g) => stack.push(g.stream()),
                proc_macro2::TokenTree::Literal(lit) => {
                    if lit.to_string().bytes().any(|b| b.is_ascii_digit()) {
                        return true;
                    }
                }
                proc_macro2::TokenTree::Ident(id) => {
                    if id.to_string().bytes().any(|b| b.is_ascii_digit()) {
                        return true;
                    }
                }
                proc_macro2::TokenTree::Punct(_) => {}
            }
        }
    }
    false
}
